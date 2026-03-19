# scripts/train_lightdark_graph_seq.jl
# Main training functions for GammaZero on LightDark problem

using POMDPs
using POMDPTools
using ParticleFilters
using ParticleBeliefs 
using Random
using Statistics
using ProgressMeter
using Plots
using BSON
using JLD2
using StatsBase

# Import evaluation modes
using ..GammaZeroEvaluation: EvalMode, VALUE_ONLY, POLICY_ONLY, VALUE_AND_POLICY, RAW_POLICY, RAW_VALUE

# MCTS data collector using BetaZero's BeliefMDP
mutable struct LightDarkMCTSCollector
    mcts_solver
    bmdp::BeliefMDP
    pomdp::LightDarkPOMDP
    updater
end

"""
    create_mcts_collector(pomdp, updater; kwargs...)

Create an MCTS collector for generating training data.
"""
function create_mcts_collector(pomdp::LightDarkPOMDP, updater;
                              n_iterations::Int=100,
                              exploration_constant::Float64=1.0,
                              k_action::Float64=2.0,
                              alpha_action::Float64=0.25)
    
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    
    mcts_solver = BetaZero.DPWSolver(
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
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    a = POMDPs.action(planner, belief)
    
    value = 0.0
    try
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            if hasproperty(tree, :q) && !isempty(tree.q)
                root_idx = tree.s_lookup[belief]
                if haskey(tree.q, (root_idx, a))
                    value = tree.q[(root_idx, a)]
                end
            elseif hasproperty(tree, :v) && !isempty(tree.v)
                value = tree.v[1]
            end
        end
    catch e
        @debug "Could not extract value from tree: $e"
    end
    
    return a, value
end

function GammaZero.compute_policy_vector(collector::LightDarkMCTSCollector, belief, pomdp::LightDarkPOMDP)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    
    action_space = POMDPs.actions(pomdp)
    policy_vec = zeros(Float32, length(action_space))
    
    try
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            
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
                    
                    if total_visits > 0
                        policy_vec ./= total_visits
                    else
                        policy_vec .= 1.0 / length(action_space)
                    end
                else
                    policy_vec .= 1.0 / length(action_space)
                end
            else
                policy_vec .= 1.0 / length(action_space)
            end
        else
            policy_vec .= 1.0 / length(action_space)
        end
    catch e
        @debug "Could not extract policy from tree: $e"
        policy_vec .= 1.0 / length(action_space)
    end
    
    # Add exploration noise
    ϵ = 0.1
    policy_vec = (1 - ϵ) * policy_vec .+ ϵ / length(action_space)
    
    return policy_vec
end

"""
    collect_lightdark_graph_data_sequential(pomdp, collector, updater; kwargs...)

Collect training data sequentially using MCTS rollouts.
"""
function collect_lightdark_graph_data_sequential(pomdp::LightDarkPOMDP, 
                                                collector::LightDarkMCTSCollector,
                                                updater;
                                                n_episodes::Int=1000,
                                                max_steps::Int=100)
    
    all_graph_data = GammaZero.GraphData[]
    
    progress = Progress(n_episodes, desc="Collecting data (sequential): ")
    
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        
        s0 = rand(POMDPs.initialstate(pomdp))
        b0 = initialize_belief(updater, POMDPs.initialstate(pomdp))
        
        s = s0
        b = b0
        
        for t in 1:max_steps
            # Convert belief to graph
            particles = ParticleFilters.particles(b)
            weights = ones(length(particles)) / length(particles)
            
            ld_particles = [LightDarkBeliefParticle(p.y, w) 
                          for (p, w) in zip(particles, weights)]
            ld_belief = LightDarkBelief(ld_particles)
            
            # First convert to intermediate graph representation
            graph = lightdark_belief_to_hetero_graph(ld_belief, 20)
            
            # CRITICAL: Convert to GNNHeteroGraph that the GNN can process
            gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
           
            # Get optimal action and value from MCTS
            a, v = GammaZero.solve_for_action_value(collector, b)
            π = GammaZero.compute_policy_vector(collector, b, pomdp)
            
            # Store graph data with the GNNHeteroGraph
            graph_data = GammaZero.GraphData(
                gnn_graph,  # Use the GNNHeteroGraph, not the intermediate graph
                Float32(v), 
                Float32.(π),
                Dict(:timestep => t, :action => a, :episode => ep)
            )
            push!(all_graph_data, graph_data)
            
            # Step environment
            sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
            bp = POMDPs.update(updater, b, a, o)
            
            # Check terminal
            if POMDPs.isterminal(pomdp, sp)
                break
            end
            
            s = sp
            b = bp
        end
        
        ProgressMeter.next!(progress)
    end
    
    return all_graph_data
end

"""
    train_lightdark_gnn_sequential(; kwargs...)

Main training function for GammaZero on LightDark problem.
"""
function train_lightdark_gnn_sequential(;
    use_lightdark_5::Bool=false,
    n_collect::Int=1000,
    n_epochs::Int=100,
    batch_size::Int=32,
    learning_rate::Float64=1e-3,
    n_mcts_iterations_train::Int=100,
    n_mcts_iterations_eval::Int=100,
    n_eval_episodes::Int=100,
    eval_modes::Vector{EvalMode}=[VALUE_AND_POLICY],
    save_dir::String="lightdark_gnn_results/",
    load_pretrained::String="",
    verbose::Bool=true)
    
    mkpath(save_dir)
    
    # Setup problem
    if use_lightdark_5
        pomdp = LightDarkPOMDP(
            light_loc=5,
            sigma = y->abs(y - 5)/sqrt(2) + 1e-2,
            correct_r=10,
            incorrect_r=-10
        )
        verbose && println("Using LightDark(5)")
    else
        pomdp = LightDarkPOMDP()
        verbose && println("Using LightDark(10)")
    end
    
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Create MCTS collector for data generation
    collector = create_mcts_collector(pomdp, updater;
                                     n_iterations=n_mcts_iterations_train)
    
    # Setup GammaZero parameters
    gnn_params = GammaZero.GNNParameters(
        node_feature_dim=16,
        edge_feature_dim=4,
        global_feature_dim=16,
        hidden_dim=128,
        dropout=0.1f0,
        gnn_rounds=3,
        attn_dropout=0.0f0,
        n_heads=2
    )
    
    params = GammaZero.GammaZeroParameters(
        n_collect=n_collect,
        n_buffer=n_collect * 50,
        max_steps=100,
        n_epochs=n_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        training_split=0.8,
        verbose=verbose,
        save_frequency=10
    )
    
    # Graph converter function that returns GNNHeteroGraph
    function graph_converter(b, pomdp_ref)
        particles = ParticleFilters.particles(b)
        weights = ones(length(particles)) / length(particles)
        
        ld_particles = [LightDarkBeliefParticle(p.y, w) 
                       for (p, w) in zip(particles, weights)]
        ld_belief = LightDarkBelief(ld_particles)
        
        # First get intermediate graph representation
        graph = lightdark_belief_to_hetero_graph(ld_belief, 20)
        
        # CRITICAL: Convert to GNNHeteroGraph for GNN processing
        gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
        
        return gnn_graph
    end
    
    solver = GammaZero.GammaZeroSolver(
        pomdp=pomdp,
        base_solver=collector,
        params=params,
        gnn_params=gnn_params,
        graph_converter=graph_converter,
        belief_updater=updater
    )
    
    # Load or create model
    if !isempty(load_pretrained)
        verbose && println("Loading pretrained model from $load_pretrained")
        pretrained = GammaZero.load_gnn_policy(load_pretrained)
        solver.gnn_model = pretrained.gnn_model
    else
        solver.gnn_model = GammaZero.create_hetero_gnn_val(gnn_params)
    end
    
    # Collect training data
    verbose && println("Collecting graph data (sequential mode)...")
    graph_data = collect_lightdark_graph_data_sequential(
        pomdp, collector, updater;
        n_episodes=n_collect,
        max_steps=100
    )
    
    verbose && println("Collected $(length(graph_data)) graph samples")
    
    # Add to buffer and create dataset
    for data in graph_data
        push!(solver.graph_buffer, data)
    end
    
    GammaZero.create_dataset!(solver, batch_size=batch_size)
    verbose && println("Created dataloaders with batch size $batch_size")
    
    # Train GNN
    verbose && println("Training GNN...")
    model = GammaZero.train_gnn(solver)
    
    # Create policy
    policy = GammaZero.GammaZeroPolicy(
        model,
        params,
        gnn_params,
        graph_converter
    )
    
    # Save model and data
    GammaZero.save_gnn_policy(policy, joinpath(save_dir, "policy.bson"))
    GammaZero.save_graph_data(solver.dataset, joinpath(save_dir, "dataset.jld2"))
    
    # Save training curves
    if !isempty(solver.training_losses)
        p_loss = plot(solver.training_losses, 
                      label="Training Loss",
                      xlabel="Epoch",
                      ylabel="Loss",
                      title="Training Progress")
        if !isempty(solver.validation_losses)
            plot!(p_loss, solver.validation_losses, 
                  label="Validation Loss")
        end
        savefig(p_loss, joinpath(save_dir, "training_curves.png"))
    end
    
    # Comprehensive evaluation
    verbose && println("\n" * "="^60)
    verbose && println("FINAL POLICY EVALUATION")
    verbose && println("="^60)
    
    # Define accuracy function for LightDark
    accuracy_fn = (pomdp, r, sp) -> r == pomdp.correct_r
    
    all_results = Dict{EvalMode, Any}()
    
    for eval_mode in eval_modes
        verbose && println("\nEvaluating with mode: $eval_mode")
        results = GammaZeroEvaluation.evaluate_gammazero_policy(
            pomdp, policy, updater;
            n_episodes = n_eval_episodes,
            eval_mode = eval_mode,
            n_mcts_iterations = n_mcts_iterations_eval,
            exploration_constant = 1.0,
            use_mcts = (eval_mode ∉ [RAW_POLICY, RAW_VALUE]),
            max_steps = 100,
            verbose = verbose,
            accuracy_fn = accuracy_fn
        )
        all_results[eval_mode] = results
    end
    
    # Save detailed results
    open(joinpath(save_dir, "results.txt"), "w") do f
        println(f, "Training Results (Sequential)")
        println(f, "="^60)
        println(f, "Training Episodes: $n_collect")
        println(f, "Training Epochs: $n_epochs")
        println(f, "MCTS Iterations (train): $n_mcts_iterations_train")
        println(f, "MCTS Iterations (eval): $n_mcts_iterations_eval")
        println(f, "")
        println(f, "Evaluation Results:")
        println(f, "-"^60)
        
        for (mode, results) in all_results
            println(f, "\nMode: $mode")
            println(f, "  Mean Return: $(results.mean_return) ± $(results.stderr_return)")
            println(f, "  Accuracy: $(results.mean_accuracy * 100)%")
            println(f, "  Mean Actions: $(results.mean_actions)")
        end
    end
    
    # Print comparison if multiple modes
    if length(eval_modes) > 1 && verbose
        println("\n" * "="^60)
        println("COMPARISON OF EVALUATION MODES")
        println("="^60)
        println("Mode              | Return (±SE)    | Accuracy | Actions")
        println("-"^60)
        
        for mode in eval_modes
            r = all_results[mode]
            mode_str = rpad(string(mode), 17)
            return_str = rpad("$(round(r.mean_return, digits=2)) ± $(round(r.stderr_return, digits=2))", 15)
            acc_str = rpad("$(round(r.mean_accuracy*100, digits=1))%", 8)
            action_str = "$(round(r.mean_actions, digits=1))"
            
            println("$mode_str | $return_str | $acc_str | $action_str")
        end
        println("="^60)
    end
    
    return policy, solver, all_results
end

"""
    evaluate_existing_policy(policy_path; kwargs...)

Evaluate an existing trained policy with comprehensive comparison.
"""
function evaluate_existing_policy(policy_path::String; 
                                 n_episodes::Int=100,
                                 n_mcts_iterations::Int=100,
                                 use_lightdark_5::Bool=false)
    # Load policy
    println("Loading policy from $policy_path")
    policy_data = BSON.load(policy_path)
    policy = policy_data[:policy]
    
    # Setup problem
    pomdp = use_lightdark_5 ? 
        LightDarkPOMDP(
            light_loc=5,
            sigma = y->abs(y - 5)/sqrt(2) + 1e-2,
            correct_r=10,
            incorrect_r=-10
        ) : LightDarkPOMDP()
    
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Define accuracy function
    accuracy_fn = (pomdp, r, sp) -> r == pomdp.correct_r
    
    # Run comprehensive comparison
    results = GammaZeroEvaluation.compare_evaluation_modes(
        pomdp, policy, updater;
        n_episodes = n_episodes,
        n_mcts_iterations = n_mcts_iterations,
        verbose = true,
        accuracy_fn = accuracy_fn
    )
    
    return results
end

# Helper function for belief initialization
function initialize_belief(updater::ParticleHistoryBeliefUpdater, dist)
    particles = [rand(dist) for _ in 1:updater.pf.n_init]
    particle_collection = ParticleCollection(particles)
    return ParticleHistoryBelief(particle_collection, [], [])
end

# Also define in GammaZeroEvaluation module
function GammaZeroEvaluation.initialize_belief(updater::ParticleHistoryBeliefUpdater, dist)
    initialize_belief(updater, dist)
end

# Export functions
export train_lightdark_gnn_sequential
export evaluate_existing_policy
export create_mcts_collector
export collect_lightdark_graph_data_sequential
export initialize_belief