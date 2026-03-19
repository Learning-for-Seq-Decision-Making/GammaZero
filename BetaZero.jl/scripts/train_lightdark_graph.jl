# train_lightdark_graph.jl - Main training script for LightDark with Graph Neural Networks

using Distributed

# Add workers if needed (do this BEFORE loading modules)
#if nworkers() < 4
#    addprocs(4 - nworkers() + 1)
#end

# Load modules on all workers
@everywhere begin
    # Add the src directory to the load path
    push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
    
    # Load all required packages
    using Revise
    using BetaZero  # For MCTS solvers
    using LightDark
    using POMDPs
    using POMDPTools
    using ParticleFilters
    using ParticleBeliefs
    using MCTS
    using Random
    using Statistics
    using StatsBase
    using Flux
    using GraphNeuralNetworks
    using ProgressMeter
    using Plots
end

# Now load GammaZero on all workers
@everywhere include(joinpath(@__DIR__, "..", "src", "GammaZero.jl"))
@everywhere using .GammaZero

# Load conversion modules on all workers
@everywhere include(joinpath(@__DIR__, "lightdark_graph_conversion.jl"))
@everywhere include(joinpath(@__DIR__, "lightdark_graph.jl"))

# Enhanced MCTS integration for data collection
@everywhere mutable struct LightDarkMCTSCollector
    mcts_solver::PUCTSolver  # From BetaZero
    bmdp::BeliefMDP
    pomdp::LightDarkPOMDP
end

@everywhere function create_mcts_collector(pomdp::LightDarkPOMDP, updater;
                              n_iterations::Int=100,
                              exploration_constant::Float64=1.0,
                              k_action::Float64=2.0,
                              alpha_action::Float64=0.25)
    
    # Create belief MDP
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    
    # Create MCTS solver (using BetaZero's PUCT)
    mcts_solver = PUCTSolver(
        n_iterations=n_iterations,
        exploration_constant=exploration_constant,
        k_action=k_action,
        alpha_action=alpha_action,
        k_state=2.0,
        alpha_state=0.1,
        tree_in_info=true,
        counts_in_info=true,
        show_progress=false,
        final_criterion=MaxZQN(zq=1, zn=1),
        estimate_value=(bmdp, b, d) -> 0.0  # Will be replaced with GNN later
    )
    
    return LightDarkMCTSCollector(mcts_solver, bmdp, pomdp)
end

# Override GammaZero functions for MCTS integration
@everywhere function GammaZero.solve_for_action_value(collector::LightDarkMCTSCollector, belief)
    # Solve MCTS for this belief
    planner = solve(collector.mcts_solver, collector.bmdp)
    
    # Get action and value from MCTS tree
    tree_info = action_info(planner, belief; tree_in_info=true, counts_in_info=true)
    action = tree_info.action
    
    # Extract value from tree
    if haskey(tree_info, :tree)
        tree = tree_info.tree
        value = tree.v[1]  # Root value
    elseif haskey(tree_info, :counts)
        counts = tree_info.counts
        # Calculate value as weighted average of Q-values
        values = [cv[2] for cv in values(counts)]
        weights = [cv[1] for cv in values(counts)]
        value = sum(values .* weights) / sum(weights)
    else
        value = 0.0
    end
    
    return action, value
end

@everywhere function GammaZero.compute_policy_vector(collector::LightDarkMCTSCollector, belief, pomdp::LightDarkPOMDP)
    # Run MCTS
    planner = solve(collector.mcts_solver, collector.bmdp)
    tree_info = action_info(planner, belief; tree_in_info=true, counts_in_info=true)
    
    action_space = actions(pomdp)
    policy_vec = zeros(Float32, length(action_space))
    
    if haskey(tree_info, :counts)
        counts_dict = tree_info.counts
        total_visits = 0
        
        for (a, (n, v)) in counts_dict
            idx = findfirst(x -> x == a, action_space)
            if !isnothing(idx)
                policy_vec[idx] = n
                total_visits += n
            end
        end
        
        # Normalize
        if total_visits > 0
            policy_vec ./= total_visits
        else
            policy_vec .= 1.0 / length(action_space)
        end
    else
        # Uniform if no counts available
        policy_vec .= 1.0 / length(action_space)
    end
    
    # Add exploration noise for training
    ϵ = 0.1
    policy_vec = (1 - ϵ) * policy_vec + ϵ / length(action_space)
    
    return policy_vec
end

# Define the worker function for parallel data collection
@everywhere function collect_episode_data(ep::Int, pomdp::LightDarkPOMDP, 
                                         n_mcts_iterations::Int, max_steps::Int)
    Random.seed!(ep + 1000)  # Reproducible randomness
    
    # Create local updater and collector for this worker
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Create belief MDP
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    
    # Create MCTS solver
    mcts_solver = PUCTSolver(
        n_iterations=n_mcts_iterations,
        exploration_constant=1.0,
        k_action=2.0,
        alpha_action=0.25,
        k_state=2.0,
        alpha_state=0.1,
        tree_in_info=true,
        counts_in_info=true,
        show_progress=false,
        final_criterion=MaxZQN(zq=1, zn=1),
        estimate_value=(bmdp, b, d) -> 0.0
    )
    
    collector = LightDarkMCTSCollector(mcts_solver, bmdp, pomdp)
    
    # Initialize episode
    s0 = rand(initialstate(pomdp))
    particles_init = [rand(initialstate(pomdp)) for _ in 1:500]
    weights_init = ones(length(particles_init)) / length(particles_init)
    #b0 = ParticleHistoryBelief(particles_init, weights_init, Float64[], Int[])
    particle_collection = ParticleCollection(particles_init)
    b0 = ParticleHistoryBelief(particle_collection, [], [])
    
    episode_graphs = GammaZero.GraphData[]
    
    s = s0
    b = b0
    
    for t in 1:max_steps
        # Convert belief to graph
        particles = ParticleFilters.particles(b)
        #weights = ParticleFilters.weights(b.weights)
        weights = ones(length(particles)) / length(particles)
        
        ld_particles = [LightDarkBeliefParticle(p.y, w) 
                      for (p, w) in zip(particles, weights)]
        ld_belief = LightDarkBelief(ld_particles)
        graph = lightdark_belief_to_graph(ld_belief, 20)
        
        # Get optimal action and value from MCTS
        a, v = GammaZero.solve_for_action_value(collector, b)
        π = GammaZero.compute_policy_vector(collector, b, pomdp)
        
        # Create GNN graph
        gnn_graph = GammaZero.belief_graph_to_gnn(graph)
        
        # Store graph data
        graph_data = GammaZero.GraphData(
            gnn_graph, 
            Float32(v), 
            Float32.(π),
            Dict(:timestep => t, :action => a, :episode => ep)
        )
        push!(episode_graphs, graph_data)
        
        # Step environment
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        bp = update(updater, b, a, o)
        
        # Check terminal
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        b = bp
    end
    
    return episode_graphs
end

# Sequential data collection (more stable alternative)
function collect_lightdark_graph_data_sequential(pomdp::LightDarkPOMDP, 
                                                collector::LightDarkMCTSCollector,
                                                updater;
                                                n_episodes::Int=1000,
                                                max_steps::Int=100)
    
    all_graph_data = GammaZero.GraphData[]
    
    # Progress bar
    progress = Progress(n_episodes, desc="Collecting data: ")
    
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)  # Reproducible randomness
        
        # Initialize episode
        s0 = rand(initialstate(pomdp))
        b0 = initialize_belief(updater, initialstate(pomdp))
        
        s = s0
        b = b0
        
        for t in 1:max_steps
            # Convert belief to graph
            particles = ParticleFilters.particles(b)
            weights = ParticleFilters.weights(b)
            
            ld_particles = [LightDarkBeliefParticle(p.y, w) 
                          for (p, w) in zip(particles, weights)]
            ld_belief = LightDarkBelief(ld_particles)
            graph = lightdark_belief_to_graph(ld_belief, 20)
            
            # Get optimal action and value from MCTS
            a, v = GammaZero.solve_for_action_value(collector, b)
            π = GammaZero.compute_policy_vector(collector, b, pomdp)
            
            # Create GNN graph
            gnn_graph = GammaZero.belief_graph_to_gnn(graph)
            
            # Store graph data
            graph_data = GammaZero.GraphData(
                gnn_graph, 
                Float32(v), 
                Float32.(π),
                Dict(:timestep => t, :action => a, :episode => ep)
            )
            push!(all_graph_data, graph_data)
            
            # Step environment
            sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
            bp = update(updater, b, a, o)
            
            # Check terminal
            if isterminal(pomdp, sp)
                break
            end
            
            s = sp
            b = bp
        end
        
        next!(progress)
    end
    
    return all_graph_data
end

# Enhanced parallel data collection with proper error handling
function collect_lightdark_graph_data_parallel(pomdp::LightDarkPOMDP, 
                                              n_mcts_iterations::Int;
                                              n_episodes::Int=1000,
                                              max_steps::Int=100,
                                              use_parallel::Bool=true)
    
    if !use_parallel || nworkers() == 1
        # Fall back to sequential collection
        @info "Using sequential data collection (single worker)"
        updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
        collector = create_mcts_collector(pomdp, updater; n_iterations=n_mcts_iterations)
        return collect_lightdark_graph_data_sequential(pomdp, collector, updater;
                                                      n_episodes=n_episodes,
                                                      max_steps=max_steps)
    end
    
    @info "Using parallel data collection with $(nworkers()) workers"
    
    # Progress bar
    progress = Progress(n_episodes, desc="Collecting data: ")
    
    # Parallel data collection using pmap
    episode_results = pmap(1:n_episodes) do ep
        result = collect_episode_data(ep, pomdp, n_mcts_iterations, max_steps)
        next!(progress)
        result
    end
    
    # Flatten results
    all_graph_data = vcat(episode_results...)
    
    return all_graph_data
end

# Main training function with enhanced features
function train_lightdark_gnn_enhanced(;
    use_lightdark_5::Bool=false,
    n_collect::Int=1000,
    n_epochs::Int=100,
    batch_size::Int=32,
    learning_rate::Float64=1e-3,
    n_mcts_iterations::Int=100,
    save_dir::String="lightdark_gnn_results/",
    load_pretrained::String="",
    use_parallel::Bool=true)
    
    # Create save directory
    mkpath(save_dir)
    
    # Setup problem
    if use_lightdark_5
        pomdp = LightDarkPOMDP(
            light_loc=5,
            sigma = y->abs(y - 5)/sqrt(2) + 1e-2,
            correct_r=10,
            incorrect_r=-10
        )
        @info "Using LightDark(5)"
    else
        pomdp = LightDarkPOMDP()
        @info "Using LightDark(10)"
    end
    
    # Setup belief updater
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Create MCTS collector (for main process)
    collector = create_mcts_collector(pomdp, updater;
                                     n_iterations=n_mcts_iterations)
    
    # Setup GammaZero solver
    gnn_params = GammaZero.GNNParameters(
        node_feature_dim=5,
        edge_feature_dim=1,
        n_actions=3,
        conv_type=:GCN,
        n_layers=3,
        hidden_dim=128,
        dropout=0.1,
        aggregation=:mean,
        use_batch_norm=true,
        use_residual=true
    )
    
    params = GammaZero.GammaZeroParameters(
        n_collect=n_collect,
        n_buffer=n_collect * 50,  # Average 50 steps per episode
        max_steps=100,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        training_split=0.8,
        verbose=true,
        save_frequency=10
    )
    
    # Graph converter function
    function graph_converter(b, pomdp_ref)
        particles = ParticleFilters.particles(b)
        #weights = ParticleFilters.weights(b)
        weights = ones(length(particles)) / length(particles)
        
        ld_particles = [LightDarkBeliefParticle(p.y, w) 
                       for (p, w) in zip(particles, weights)]
        ld_belief = LightDarkBelief(ld_particles)
        
        return lightdark_belief_to_graph(ld_belief, 20)
    end
    
    solver = GammaZero.GammaZeroSolver(
        pomdp=pomdp,
        base_solver=collector,
        params=params,
        gnn_params=gnn_params,
        graph_converter=graph_converter,
        belief_updater=updater
    )
    
    # Load pretrained model if specified
    if !isempty(load_pretrained)
        @info "Loading pretrained model from $load_pretrained"
        pretrained = GammaZero.load_gnn_policy(load_pretrained)
        solver.gnn_model = pretrained.gnn_model
    else
        # Create new model
        solver.gnn_model = create_lightdark_gnn(gnn_params)
    end
    
    # Collect data
    @info "Collecting graph data..."
    graph_data = collect_lightdark_graph_data_parallel(
        pomdp, n_mcts_iterations;
        n_episodes=n_collect,
        max_steps=100,
        use_parallel=use_parallel
    )
    
    @info "Collected $(length(graph_data)) graph samples"
    
    # Add to buffer
    for data in graph_data
        push!(solver.graph_buffer, data)
    end
    
    # Create dataset
    GammaZero.create_dataset!(solver)
    @info "Created dataset with $(length(solver.dataset.data)) samples"
    
    # Train GNN
    @info "Training GNN..."
    model = GammaZero.train_gnn(solver)
    
    # Create policy
    policy = GammaZero.GammaZeroPolicy(
        model,
        params,
        gnn_params,
        graph_converter
    )
    
    # Save everything
    GammaZero.save_gnn_policy(policy, joinpath(save_dir, "policy.bson"))
    GammaZero.save_graph_data(solver.dataset, joinpath(save_dir, "dataset.jld2"))
    
    # Save training curves if available
    if hasfield(typeof(solver), :training_losses) && !isempty(solver.training_losses)
        p_loss = plot(solver.training_losses, 
                      label="Training Loss",
                      xlabel="Epoch",
                      ylabel="Loss",
                      title="Training Progress")
        if hasfield(typeof(solver), :validation_losses) && !isempty(solver.validation_losses)
            plot!(p_loss, solver.validation_losses, 
                  label="Validation Loss")
        end
        savefig(p_loss, joinpath(save_dir, "training_curves.png"))
    end
    
    # Evaluate final policy
    @info "Evaluating final policy..."
    results = evaluate_gnn_policy(pomdp, policy, updater; n_episodes=100)
    
    # Save results
    open(joinpath(save_dir, "results.txt"), "w") do f
        println(f, "Training Results")
        println(f, "================")
        println(f, "Mean Return: $(results.mean_return) ± $(results.std_return)")
        println(f, "Accuracy: $(results.mean_accuracy * 100)%")
        println(f, "Training Episodes: $n_collect")
        println(f, "Training Epochs: $n_epochs")
    end
    
    return policy, solver, results
end

# Evaluation function
function evaluate_gnn_policy(pomdp::LightDarkPOMDP, 
                            policy::GammaZero.GammaZeroPolicy,
                            updater;
                            n_episodes::Int=100)
    
    returns = Float64[]
    accuracies = Bool[]
    
    for ep in 1:n_episodes
        s0 = rand(initialstate(pomdp))
        b0 = initialize_belief(updater, initialstate(pomdp))
        
        total_reward = 0.0
        γ = discount(pomdp)
        
        s = s0
        b = b0
        
        for t in 0:99  # Max 100 steps
            # Get action from GNN policy
            a = action(policy, b)
            
            # Step environment
            sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
            total_reward += γ^t * r
            
            # Check terminal
            if isterminal(pomdp, sp)
                # Check accuracy
                accuracy = r == pomdp.correct_r
                push!(accuracies, accuracy)
                break
            end
            
            # Update belief
            bp = update(updater, b, a, o)
            s = sp
            b = bp
        end
        
        push!(returns, total_reward)
    end
    
    mean_return = mean(returns)
    std_return = std(returns)
    mean_accuracy = mean(accuracies)
    
    @info "Evaluation Results:"
    @info "  Mean Return: $(round(mean_return, digits=2)) ± $(round(std_return/sqrt(n_episodes), digits=2))"
    @info "  Accuracy: $(round(mean_accuracy*100, digits=1))%"
    
    return (returns=returns, accuracies=accuracies,
            mean_return=mean_return, std_return=std_return,
            mean_accuracy=mean_accuracy)
end

# Initialize belief helper
function initialize_belief(updater::ParticleHistoryBeliefUpdater, dist)
    particles = [rand(dist) for _ in 1:updater.pf.n_init]
    #weights = ones(length(particles)) / length(particles)
    #return ParticleHistoryBelief(particles, weights, Float64[], Int[])
    particle_collection = ParticleCollection(particles)
    return ParticleHistoryBelief(particle_collection, [], [])

end

# Export the main functions
export train_lightdark_gnn_enhanced, evaluate_gnn_policy, initialize_belief