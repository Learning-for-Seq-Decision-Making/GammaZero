# ============================================================================
# self_play.jl - Multi-config implementation
# ============================================================================

module SelfPlay

using BetaZero
using ..GammaZero
using ..GammaZeroEvaluation
using ..GammaZeroUtils
using ..TrainingConfig
using POMDPs
using POMDPTools
using ParticleFilters
using BetaZero: BeliefMDP
using ProgressMeter
using Statistics
using Random
using DataStructures: CircularBuffer
using StatsBase: sample, Weights
using CUDA
using Distributed
using StaticArrays

export SelfPlayManager, run_self_play_iteration

# ============================================================================
# Data Buffer Management
# ============================================================================

mutable struct DataBuffer
    buffer::CircularBuffer{GammaZero.GraphData}
    max_size::Int
    sample_recent::Int
end

DataBuffer(max_size::Int, sample_recent::Int) = DataBuffer(
    CircularBuffer{GammaZero.GraphData}(max_size), max_size, sample_recent
)

# ============================================================================
# Self-Play Manager (Multi-Config)
# ============================================================================

mutable struct SelfPlayManager
    solver::GammaZero.GammaZeroSolver
    current_model::Any
    best_model::Any
    n_iterations::Int
    n_episodes_per_iter::Int
    data_buffer_train::DataBuffer
    data_buffer_valid::DataBuffer
    performance_history::Vector{Float64}
    best_performance::Float64
    iteration::Int
    use_data_collection_policy::Bool
    holdout_scores::Vector{Float64}
    training_split::Float64
    n_samples_per_training::Int
    train_configs::Vector{Dict}
    test_configs::Vector{Dict}
    domain_name::String
end

function SelfPlayManager(solver::GammaZero.GammaZeroSolver;
                        n_iterations::Int = 10,
                        n_episodes_per_iter::Int = 100,
                        buffer_size::Int = 10000,
                        sample_recent::Int = 2000,
                        use_data_collection_policy::Bool = false,
                        training_split::Float64 = 0.8,
                        n_samples_per_training::Int = 5000,
                        train_configs::Vector{Dict{Symbol,Any}} =nothing ,
                        test_configs::Vector{Dict{Symbol,Any}} = nothing)
    
    train_buffer_size = Int(ceil(buffer_size * training_split))
    valid_buffer_size = buffer_size - train_buffer_size
    
    data_buffer_train = DataBuffer(train_buffer_size, Int(ceil(sample_recent * training_split)))
    data_buffer_valid = DataBuffer(valid_buffer_size, Int(ceil(sample_recent * (1 - training_split))))
    
    initial_model = solver.gnn_model
    domain_name = solver.params.domain_name
    
    # Ensure configs are provided
    if isempty(train_configs)
        error("Training configurations must be provided for self-play")
    end
    if isempty(test_configs)
        test_configs = train_configs  # Use train configs for testing if not provided
    end
    
    return SelfPlayManager(
        solver, initial_model, deepcopy(initial_model),
        n_iterations, n_episodes_per_iter,
        data_buffer_train, data_buffer_valid,
        Float64[], -Inf, 0,
        use_data_collection_policy, Float64[],
        training_split, n_samples_per_training,
        train_configs, test_configs, domain_name
    )
end

# ============================================================================
# Main Self-Play Iteration
# ============================================================================

function run_self_play_iteration(manager::SelfPlayManager)
    manager.iteration += 1
    
    iteration_training_epochs = 100
    println("\n" * "="^60)
    println("Self-Play Iteration $(manager.iteration)/$(manager.n_iterations)")
    println("Using $(length(manager.train_configs)) training configurations")
    println("="^60)
    
    # Step 1: Evaluate and select best model (skip on first iteration)
    if manager.iteration > 1
        #manager.best_model = evaluate_and_select_best_model(manager)
        #manager.best_model = evaluate_and_select_best_model_parallel(manager)
        manager.best_model = evaluate_and_select_best_model(manager)
    end
    
    # Step 2: Run holdout test
    holdout_score = run_holdout_test(manager)
    push!(manager.holdout_scores, holdout_score)
    println("Holdout test score: $(round(holdout_score, digits=3))")
    
    # Step 3: Generate data using best model
    use_different_policy = (manager.iteration == 1) && manager.use_data_collection_policy
    println("Generating data with $(use_different_policy ? "data collection policy" : "best model")...")
    
    time_start = time()
    new_data = collect_self_play_data_multi_config(
    #new_data = collect_self_play_data_multi_config_parallel(
        manager,
        manager.best_model;
        use_different_policy = use_different_policy
    )
    println("Data collection done, time = $(round(time()-time_start, digits=2))s")
    
    # Step 4: Store data in buffers
    store_data_in_buffers!(manager, new_data)
    
    # Step 5: Sample from buffers and update dataset
    update_dataset_from_buffers!(manager)
    
    # Step 6: Train new model if not last iteration
    if manager.iteration <= manager.n_iterations
        println("Training new model...")
        manager.solver.gnn_model = deepcopy(manager.best_model)
        manager.current_model = GammaZero.train_gnn(manager.solver, n_epochs=iteration_training_epochs)

        # MOVE MODEL TO CPU AFTER TRAINING
        if CUDA.functional()
            try
                manager.current_model = manager.current_model |> cpu
                println("Moved trained model to CPU for evaluation")
            catch e
                @debug "Error moving model to CPU: $e"
            end
        end
    end
    
    return manager.best_model
end

# ============================================================================
# Multi-Config Data Collection
# ============================================================================

function collect_self_play_data_multi_config(manager::SelfPlayManager, model;
                                            use_different_policy::Bool = false)
    
    configs = manager.train_configs
    total_episodes = manager.n_episodes_per_iter
    
    # Distribute episodes across configurations
    eps_per_config = total_episodes ÷ length(configs)
    remainder = total_episodes % length(configs)
    
    all_graph_data = GammaZero.GraphData[]
    progress = Progress(total_episodes, desc="Self-play episodes: ")
    
    for (idx, config) in enumerate(configs)
        # Add remainder episodes to last config
        current_eps = idx == length(configs) ? eps_per_config + remainder : eps_per_config
        
        println("  Config $idx/$(length(configs)): $config ($(current_eps) episodes)")
        
        # Create POMDP and updater for this configuration
        pomdp_temp, updater_temp = GammaZeroUtils.create_pomdp_and_updater(
            manager.domain_name, config
        )
        
        # Create temporary collector for this configuration
        collector_temp = if use_different_policy && !isnothing(manager.solver.base_solver)
            GammaZeroUtils.create_temp_collector_dpw(
                manager.solver.base_solver.mcts_solver, 
                pomdp_temp, 
                updater_temp
            )
        else
            nothing
        end
        
        # Get graph converter for this configuration
        graph_converter = GammaZeroUtils.get_domain_graph_converter(
            manager.domain_name, pomdp_temp, updater_temp
        )
        
        # Collect episodes for this configuration
        for ep in 1:current_eps
            Random.seed!(ep + idx * 1000 + manager.iteration * 10000)
            
            s0 = rand(initialstate(pomdp_temp))
            b0 = GammaZeroUtils.initialize_belief(updater_temp, initialstate(pomdp_temp))
            
            episode_data = collect_episode_with_mcts(
                pomdp_temp, manager.solver, model, updater_temp, graph_converter,
                b0, s0, manager.solver.params.max_steps;
                collector = collector_temp,
                use_different_policy = use_different_policy,
                config_metadata = config
            )
            
            append!(all_graph_data, episode_data)
            next!(progress)
        end
    end
    
    return all_graph_data
end

function collect_self_play_data_multi_config_parallel(manager::SelfPlayManager, model;
                                            use_different_policy::Bool = false)
    
    configs = manager.train_configs
    total_episodes = manager.n_episodes_per_iter
    
    # Distribute episodes across configurations
    eps_per_config = total_episodes ÷ length(configs)
    remainder = total_episodes % length(configs)
    
    println("  Total episodes: $total_episodes across $(length(configs)) configs")
    
    # Prepare all episode parameters
    episode_params = []
    for (idx, config) in enumerate(configs)
        current_eps = idx == length(configs) ? eps_per_config + remainder : eps_per_config
        
        for ep in 1:current_eps
            push!(episode_params, (
                config = config,
                config_idx = idx,
                episode_idx = ep,
                seed = ep + idx * 1000 + manager.iteration * 10000
            ))
        end
    end
    
    # Setup progress tracking
    progress = Progress(total_episodes, desc="Self-play episodes: ")
    channel = RemoteChannel(()->Channel{Bool}(), 1)
    
    @async while take!(channel)
        next!(progress)
    end
    
    # Parallel data collection
    println("  Running parallel data collection on $(nworkers()) workers...")
    
    parallel_results = pmap(episode_params) do params
        # Each worker collects one episode
        collect_single_episode(
            manager.domain_name,
            params.config,
            params.seed,
            model,
            manager.solver,
            use_different_policy,
            params.config_idx,
            params.episode_idx,
            manager.iteration
        ) # Returns episode_data
    end |> (results -> begin
        # Update progress for each completed episode
        for _ in results
            put!(channel, true)
        end
        results
    end)
    
    put!(channel, false)  # Stop progress tracking
    
    # Flatten results
    all_graph_data = vcat(parallel_results...)
    
    println("  Collected $(length(all_graph_data)) graph samples")
    
    return all_graph_data
end

# New helper function for single episode collection
function collect_single_episode(domain_name::String, config::Dict, seed::Int, 
                               model, solver, use_different_policy::Bool,
                               config_idx::Int, episode_idx::Int, iteration::Int)
    
    Random.seed!(seed)
    
    # Create POMDP and updater for this configuration
    pomdp_temp, updater_temp = GammaZeroUtils.create_pomdp_and_updater(
        domain_name, config
    )
    
    # Create temporary collector if needed
    collector_temp = if use_different_policy && !isnothing(solver.base_solver)
        GammaZeroUtils.create_temp_collector_dpw(
            solver.base_solver.mcts_solver, 
            pomdp_temp, 
            updater_temp
        )
    else
        nothing
    end
    
    # Get graph converter
    graph_converter = GammaZeroUtils.get_domain_graph_converter(
        domain_name, pomdp_temp, updater_temp
    )
    
    # Initialize episode
    s0 = rand(initialstate(pomdp_temp))
    b0 = GammaZeroUtils.initialize_belief(updater_temp, initialstate(pomdp_temp))
    
    # Collect episode data
    episode_data = collect_episode_with_mcts(
        pomdp_temp, solver, model, updater_temp, graph_converter,
        b0, s0, solver.params.max_steps;
        collector = collector_temp,
        use_different_policy = use_different_policy,
        config_metadata = config
    )
    
    return episode_data
end

function collect_episode_with_mcts(pomdp::POMDP, solver, model, updater,
                                  graph_converter::Function, b0, s0, max_steps::Int;
                                  collector=nothing,
                                  use_different_policy::Bool = false,
                                  config_metadata::Dict = Dict())
    
    episode_data = GammaZero.GraphData[]
    s = s0
    b = b0
    trajectory_rewards = Float64[]
    
    # Create MCTS planner
    if use_different_policy && !isnothing(collector)
        planner = collector
    else
        mcts_planner = GammaZeroEvaluation.create_gammazero_planner(
            pomdp, model, graph_converter, updater;
            eval_mode = GammaZeroEvaluation.VALUE_AND_POLICY,
            n_iterations = solver.params.n_mcts_iterations,
            exploration_constant = 1.0
        )
        belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
        bmdp = BeliefMDP(pomdp, updater, belief_reward)
        planner = POMDPs.solve(mcts_planner.solver, bmdp)
    end
    
    for t in 1:max_steps
        gnn_graph = graph_converter(b)
        a, info = POMDPTools.action_info(planner, b; tree_in_info=true)
        policy = Float32.(1:length(actions(pomdp)) .== a)
        
        # Store with config metadata
        metadata = Dict(:timestep => t, :action => a, :source_config => config_metadata)
        
        push!(episode_data, GammaZero.GraphData(
            gnn_graph, Float32(0), Float32.(policy), metadata
        ))
        
        # Step environment
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        push!(trajectory_rewards, r)
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    # Compute returns and update values
    γ = discount(pomdp)
    returns = compute_returns(trajectory_rewards, γ)
    
    for (i, data) in enumerate(episode_data)
        episode_data[i] = GammaZero.GraphData(
            data.graph,
            Float32(returns[i]),
            data.policy,
            data.metadata
        )
    end
    
    return episode_data
end

# ============================================================================
# Model Evaluation (Multi-Config)
# ============================================================================

function evaluate_and_select_best_model(manager::SelfPlayManager)
    println("Evaluating models on $(min(2, length(manager.test_configs))) test configurations...")
    
    best_returns = Float64[]
    current_returns = Float64[]
    
    # Sample up to 2 test configs for efficiency
    eval_configs = manager.test_configs[1:min(2, length(manager.test_configs))]
    
    for config in eval_configs
        println("  Config: $config")
        
        pomdp_temp, updater_temp = GammaZeroUtils.create_pomdp_and_updater(
            manager.domain_name, config
        )
        graph_converter = GammaZeroUtils.get_domain_graph_converter(
            manager.domain_name, pomdp_temp, updater_temp
        )
        
        for ep in 1:5  # 5 episodes per config
            Random.seed!(ep + 999999)
            s0 = rand(initialstate(pomdp_temp))
            b0 = GammaZeroUtils.initialize_belief(updater_temp, initialstate(pomdp_temp))
            
            # Evaluate best model
            best_reward = evaluate_episode_deterministic(
                pomdp_temp, manager.best_model,
                graph_converter, updater_temp,
                b0, s0, manager.solver.params.max_steps
            )
            push!(best_returns, best_reward)
            
            # Evaluate current model
            current_reward = evaluate_episode_deterministic(
                pomdp_temp, manager.current_model,
                graph_converter, updater_temp,
                b0, s0, manager.solver.params.max_steps
            )
            push!(current_returns, current_reward)
        end
    end
    
    best_perf = mean(best_returns)
    current_perf = mean(current_returns)
    
    println("Best model: $(round(best_perf, digits=3)) ± $(round(std(best_returns)/sqrt(length(best_returns)), digits=3))")
    println("Current model: $(round(current_perf, digits=3)) ± $(round(std(current_returns)/sqrt(length(current_returns)), digits=3))")
    
    if current_perf > best_perf
        println("✓ New model is better!")
        manager.best_performance = current_perf
        push!(manager.performance_history, current_perf)
        return deepcopy(manager.current_model)
    else
        println("✗ Previous model remains best.")
        push!(manager.performance_history, best_perf)
        return manager.best_model
    end
end

function run_holdout_test(manager::SelfPlayManager)
    # Test on first test config
    config = manager.test_configs[1]
    pomdp_temp, updater_temp = GammaZeroUtils.create_pomdp_and_updater(
        manager.domain_name, config
    )
    graph_converter = GammaZeroUtils.get_domain_graph_converter(
        manager.domain_name, pomdp_temp, updater_temp
    )
    
    holdout_returns = Float64[]
    for ep in 1:1
        Random.seed!(ep + 7777777)
        s0 = rand(initialstate(pomdp_temp))
        b0 = GammaZeroUtils.initialize_belief(updater_temp, initialstate(pomdp_temp))

        total_reward = evaluate_episode_deterministic(
            pomdp_temp, manager.best_model,
            graph_converter, updater_temp,
            b0, s0, manager.solver.params.max_steps
        )
        push!(holdout_returns, total_reward)
    end
    
    return mean(holdout_returns)
end

function evaluate_episode_deterministic(pomdp::POMDP, model, graph_converter::Function,
                                       updater, b0, s0, max_steps::Int)
    # Create MCTS with deterministic final selection
    mcts_planner = GammaZeroEvaluation.create_gammazero_planner(
        pomdp, model, graph_converter, updater;
        eval_mode = GammaZeroEvaluation.VALUE_AND_POLICY,
        n_iterations = 10,
        exploration_constant = 1.0
    )
    
    mcts_planner.solver.final_criterion = BetaZero.MCTS.MaxN()
    
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    policy = POMDPs.solve(mcts_planner.solver, bmdp)
    
    # Run episode
    total_reward = 0.0
    γ = discount(pomdp)
    s = s0
    b = b0
    
    for t in 0:(max_steps-1)
        a = action(policy, b)
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    return total_reward
end


function evaluate_and_select_best_model_parallel(manager::SelfPlayManager)
    println("Evaluating models on $(min(2, length(manager.test_configs))) test configurations...")
    
    # Prepare evaluation parameters
    eval_params = []
    eval_configs = manager.test_configs[1:min(2, length(manager.test_configs))]
    
    for config in eval_configs
        for ep in 1:5  # 5 episodes per config
            for model_type in [:best, :current]
                push!(eval_params, (
                    config = config,
                    episode = ep,
                    model_type = model_type,
                    seed = ep + 999999
                ))
            end
        end
    end
    
    # Parallel evaluation
    println("  Running parallel evaluation on $(nworkers()) workers...")
    
    parallel_results = pmap(eval_params) do params
        evaluate_single_episode(
            manager.domain_name,
            params.config,
            params.seed,
            params.model_type == :best ? manager.best_model : manager.current_model,
            manager.solver.params.max_steps
        )
    end
    
    # Separate results by model type
    best_returns = Float64[]
    current_returns = Float64[]
    
    for (params, result) in zip(eval_params, parallel_results)
        if params.model_type == :best
            push!(best_returns, result)
        else
            push!(current_returns, result)
        end
    end
    
    best_perf = mean(best_returns)
    current_perf = mean(current_returns)
    
    println("Best model: $(round(best_perf, digits=3)) ± $(round(std(best_returns)/sqrt(length(best_returns)), digits=3))")
    println("Current model: $(round(current_perf, digits=3)) ± $(round(std(current_returns)/sqrt(length(current_returns)), digits=3))")
    
    if current_perf > best_perf
        println("✓ New model is better!")
        manager.best_performance = current_perf
        push!(manager.performance_history, current_perf)
        return deepcopy(manager.current_model)
    else
        println("✗ Previous model remains best.")
        push!(manager.performance_history, best_perf)
        return manager.best_model
    end
end

# Helper for single episode evaluation
function evaluate_single_episode(domain_name::String, config::Dict, seed::Int,
                                model, max_steps::Int)
    Random.seed!(seed)
    
    # Create POMDP and updater
    pomdp_temp, updater_temp = GammaZeroUtils.create_pomdp_and_updater(
        domain_name, config
    )
    graph_converter = GammaZeroUtils.get_domain_graph_converter(
        domain_name, pomdp_temp, updater_temp
    )
    
    # Initialize episode
    s0 = rand(initialstate(pomdp_temp))
    b0 = GammaZeroUtils.initialize_belief(updater_temp, initialstate(pomdp_temp))
    
    # Run deterministic evaluation
    total_reward = evaluate_episode_deterministic(
        pomdp_temp, model,
        graph_converter, updater_temp,
        b0, s0, max_steps
    )
    
    return total_reward
end

# ============================================================================
# Helper Functions
# ============================================================================

function compute_returns(rewards::Vector{Float64}, γ::Float64)
    T = length(rewards)
    returns = zeros(Float64, T)
    for t in reverse(1:T)
        returns[t] = t == T ? rewards[t] : rewards[t] + γ * returns[t+1]
    end
    return returns
end

function store_data_in_buffers!(manager::SelfPlayManager, new_data::Vector{GammaZero.GraphData})
    n_data = length(new_data)
    n_train = Int(ceil(n_data * manager.training_split))
    
    indices = shuffle(1:n_data)
    train_indices = indices[1:n_train]
    valid_indices = indices[n_train+1:end]
    
    for idx in train_indices
        push!(manager.data_buffer_train.buffer, new_data[idx])
    end
    
    for idx in valid_indices
        push!(manager.data_buffer_valid.buffer, new_data[idx])
    end
    
    println("Added $(n_train) to train buffer, $(length(valid_indices)) to validation buffer")
end

function update_dataset_from_buffers!(manager::SelfPlayManager)
    solver = manager.solver
    
    # Sample from recent data
    train_data = sample_from_buffer(manager.data_buffer_train, manager.n_samples_per_training)
    valid_data = sample_from_buffer(manager.data_buffer_valid,
                                   Int(ceil(manager.n_samples_per_training * (1 - manager.training_split))))
    
    # Clear and repopulate solver's buffer
    empty!(solver.graph_buffer)
    for data in train_data
        push!(solver.graph_buffer, data)
    end
    for data in valid_data
        push!(solver.graph_buffer, data)
    end
    
    # Create dataset
    GammaZero.create_dataset!(solver, batch_size=solver.params.batch_size)
    
    println("Dataset updated: $(length(train_data)) train, $(length(valid_data)) validation samples")
end

function sample_from_buffer(data_buffer::DataBuffer, n_samples::Int)
    buffer_data = collect(data_buffer.buffer)
    
    if isempty(buffer_data)
        return GammaZero.GraphData[]
    end
    
    # Sample from recent data only
    recent_cutoff = max(1, length(buffer_data) - data_buffer.sample_recent)
    recent_data = buffer_data[recent_cutoff:end]
    
    # Sample with replacement if needed
    actual_samples = min(n_samples, length(recent_data))
    if actual_samples < n_samples && !isempty(recent_data)
        sampled_indices = rand(1:length(recent_data), n_samples)
        return recent_data[sampled_indices]
    else
        sampled_indices = randperm(length(recent_data))[1:actual_samples]
        return recent_data[sampled_indices]
    end
end

end # module SelfPlay