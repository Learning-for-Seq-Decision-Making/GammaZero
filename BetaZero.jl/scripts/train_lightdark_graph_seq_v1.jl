# train_lightdark_graph_sequential.jl - Sequential training without any parallel processing

using Flux
using GraphNeuralNetworks
using Plots
using StatsBase
using MCTS
using Flux

# Use BetaZero's approach with a simpler MCTS solver
using BetaZero: BeliefMDP, MCTSSolver, DPWSolver

# MCTS data collector using BetaZero's BeliefMDP
mutable struct LightDarkMCTSCollector
    mcts_solver
    bmdp::BeliefMDP
    pomdp::LightDarkPOMDP
    updater
end

function create_mcts_collector(pomdp::LightDarkPOMDP, updater;
                              n_iterations::Int=100,
                              exploration_constant::Float64=1.0,
                              k_action::Float64=2.0,
                              alpha_action::Float64=0.25)
    
    # Create belief MDP using BetaZero's approach
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    
    # Use DPWSolver which works with BeliefMDP
    mcts_solver = DPWSolver(
        n_iterations=n_iterations,
        depth=50,
        exploration_constant=exploration_constant,
        k_action=k_action,
        alpha_action=alpha_action,
        k_state=2.0,
        alpha_state=0.1,
        tree_in_info=true,
        show_progress=false,
        estimate_value=(bmdp, b, d) -> 0.0
    )
    
    return LightDarkMCTSCollector(mcts_solver, bmdp, pomdp, updater)
end

# Override GammaZero functions for MCTS integration
function GammaZero.solve_for_action_value(collector::LightDarkMCTSCollector, belief)
    # Solve MCTS for this belief using BetaZero's solver
    planner = solve(collector.mcts_solver, collector.bmdp)
    
    # Get action from MCTS
    a = action(planner, belief)
    
    # Try to get tree info for value extraction
    value = 0.0
    try
        info = action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            # DPW tree structure
            if hasproperty(tree, :q) && !isempty(tree.q)
                # Find the root node's Q-value
                root_idx = tree.s_lookup[belief]
                if haskey(tree.q, (root_idx, a))
                    value = tree.q[(root_idx, a)]
                end
            elseif hasproperty(tree, :v) && !isempty(tree.v)
                value = tree.v[1]
            end
        end
    catch e
        # If we can't get tree info, just use the action with zero value
        @debug "Could not extract value from tree: $e"
    end
    
    return a, value
end

function GammaZero.compute_policy_vector(collector::LightDarkMCTSCollector, belief, pomdp::LightDarkPOMDP)
    # Run MCTS using BetaZero's solver
    planner = solve(collector.mcts_solver, collector.bmdp)
    
    action_space = actions(pomdp)
    policy_vec = zeros(Float32, length(action_space))
    
    # Try to extract visit counts from tree
    try
        info = action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            
            # For DPW tree
            if hasproperty(tree, :n) && hasproperty(tree, :s_lookup)
                root_idx = get(tree.s_lookup, belief, 0)
                
                if root_idx > 0
                    total_visits = 0
                    
                    for (i, a) in enumerate(action_space)
                        key = (root_idx, a)
                        if haskey(tree.n, key)
                            n = tree.n[key]
                            policy_vec[i] = n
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
                    # Root not in tree, use uniform
                    policy_vec .= 1.0 / length(action_space)
                end
            else
                # Tree structure not as expected, use uniform
                policy_vec .= 1.0 / length(action_space)
            end
        else
            # No tree info, use uniform
            policy_vec .= 1.0 / length(action_space)
        end
    catch e
        @debug "Could not extract policy from tree: $e"
        # Default to uniform if extraction fails
        policy_vec .= 1.0 / length(action_space)
    end
    
    # Add exploration noise for training
    ϵ = 0.1
    policy_vec = (1 - ϵ) * policy_vec .+ ϵ / length(action_space)
    
    return policy_vec
end

# Sequential data collection
function collect_lightdark_graph_data_sequential(pomdp::LightDarkPOMDP, 
                                                collector::LightDarkMCTSCollector,
                                                updater;
                                                n_episodes::Int=1000,
                                                max_steps::Int=100)
    
    all_graph_data = GammaZero.GraphData[]
    
    # Progress bar
    progress = Progress(n_episodes, desc="Collecting data (sequential): ")
    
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
            #weights = ParticleFilters.weights(b)
            weights = ones(length(particles)) / length(particles)
            
            ld_particles = [LightDarkBeliefParticle(p.y, w) 
                          for (p, w) in zip(particles, weights)]
            ld_belief = LightDarkBelief(ld_particles)
            graph = lightdark_belief_to_hetero_graph(ld_belief, 20)
           
            # Get optimal action and value from MCTS
            a, v = GammaZero.solve_for_action_value(collector, b)
            π = GammaZero.compute_policy_vector(collector, b, pomdp)
            
            # Create GNN graph
            gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
            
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

# Main training function - purely sequential
function train_lightdark_gnn_sequential(;
    use_lightdark_5::Bool=false,
    n_collect::Int=1000,
    n_epochs::Int=100,
    batch_size::Int=32,
    learning_rate::Float64=1e-3,
    n_mcts_iterations::Int=100,
    save_dir::String="lightdark_gnn_results/",
    load_pretrained::String="")
    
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
        println("Using LightDark(5)")
    else
        pomdp = LightDarkPOMDP()
        println("Using LightDark(10)")
    end
    
    # Setup belief updater
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Create MCTS collector
    collector = create_mcts_collector(pomdp, updater;
                                     n_iterations=n_mcts_iterations)
    
    # Setup GammaZero solver
    gnn_params = GammaZero.GNNParameters(
        node_feature_dim=16,        # Updated from 5 to 16 (homogeneous features)
        edge_feature_dim=4,         # Updated from 1 to 4 (if using HomogeneousGraphEdge)
        global_feature_dim=16,      # New global feature dimension

        hidden_dim=128,             # Keep 128 hidden dim
        dropout=0.1,                # Keep 0.1 dropout
        gnn_rounds=3,                 # Keep 3 layers

        attn_dropout=0.0,           # No attention dropout
        n_heads=2                   # Use 2 attention heads 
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

    #println("DEBUG: FINISHED creating GammaZeroParameters.")
    #println("DEBUG: Now initializing the main solver...")
    
    # Graph converter function
    function graph_converter(b, pomdp_ref)
        particles = ParticleFilters.particles(b)
        #weights = ParticleFilters.weights(b)
        #TODO : HANDLE WEIGHTS PROPERLY LATER
        weights = ones(length(particles)) / length(particles)
        
        ld_particles = [LightDarkBeliefParticle(p.y, w) 
                       for (p, w) in zip(particles, weights)]
        ld_belief = LightDarkBelief(ld_particles)
        
        return lightdark_belief_to_hetero_graph(ld_belief, 20)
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
        #@info "Loading pretrained model from $load_pretrained"
        println("Loading pretrained model from $load_pretrained")
        pretrained = GammaZero.load_gnn_policy(load_pretrained)
        solver.gnn_model = pretrained.gnn_model
    else
        # Create new model
        #solver.gnn_model = create_lightdark_gnn(gnn_params)
        solver.gnn_model = GammaZero.create_hetero_gnn_val(gnn_params)
    end

    
    # Collect data sequentially
    #@info "Collecting graph data (sequential mode)..."
    println("Collecting graph data (sequential mode)...")
    graph_data = collect_lightdark_graph_data_sequential(
        pomdp, collector, updater;
        n_episodes=n_collect,
        max_steps=100
    )
    
    #@info "Collected $(length(graph_data)) graph samples"
    println("Collected $(length(graph_data)) graph samples")
    
    # Add to buffer
    for data in graph_data
        push!(solver.graph_buffer, data)
    end

    ##### VERY IMPORTANT CODE FOR TESTING #####
    #GammaZero.test_batch_collation(solver)
    #exit()
    
    batch_size = 2
    # Create dataset AND DataLoaders in one go
    GammaZero.create_dataset!(solver, batch_size=batch_size)
    #@info "Created dataloaders with batch size $batch_size"
    println("Created dataloaders with batch size $batch_size")
    
    # Train GNN
    #@info "Training GNN..."
    println("Training GNN...")
    model = GammaZero.train_gnn(solver )
    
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
    #@info "Evaluating final policy..."
    println("Evaluating final policy...")
    results = evaluate_gnn_policy(pomdp, policy, updater; n_episodes=100)
    
    # Save results
    open(joinpath(save_dir, "results.txt"), "w") do f
        println(f, "Training Results (Sequential)")
        println(f, "==============================")
        println(f, "Mean Return: $(results.mean_return) ± $(results.std_return)")
        println(f, "Accuracy: $(results.mean_accuracy * 100)%")
        println(f, "Training Episodes: $n_collect")
        println(f, "Training Epochs: $n_epochs")
        println(f, "Mode: Sequential")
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
    
    progress = Progress(n_episodes, desc="Evaluating policy: ")
    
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
        next!(progress)
    end
    
    mean_return = mean(returns)
    std_return = std(returns)
    mean_accuracy = mean(accuracies)
    
    println("\nEvaluation Results:")
    #@info "  Mean Return: $(round(mean_return, digits=2)) ± $(round(std_return/sqrt(n_episodes), digits=2))"
    #@info "  Accuracy: $(round(mean_accuracy*100, digits=1))%"
    println("  Mean Return: $(round(mean_return, digits=2)) ± $(round(std_return/sqrt(n_episodes), digits=2))")
    println("  Accuracy: $(round(mean_accuracy*100, digits=1))%")
    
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
export train_lightdark_gnn_sequential, evaluate_gnn_policy, initialize_belief