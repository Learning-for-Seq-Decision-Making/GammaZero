# ============================================================================
# self_play.jl - Complete minimal implementation
# ============================================================================

module SelfPlay

using BetaZero
using ..GammaZero
using ..GammaZeroEvaluation
using ..GammaZeroUtils
#using ..EvaluationFramework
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

export SelfPlayManager, run_self_play_iteration

# ============================================================================
# Data Buffer Management (BetaZero style)
# ============================================================================

mutable struct DataBuffer
    buffer::CircularBuffer{GammaZero.GraphData}
    max_size::Int
    sample_recent::Int  # How many recent samples to consider for sampling
end

DataBuffer(max_size::Int, sample_recent::Int) = DataBuffer(
    CircularBuffer{GammaZero.GraphData}(max_size), max_size, sample_recent
)

# ============================================================================
# Self-Play Manager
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
end

function SelfPlayManager(solver::GammaZero.GammaZeroSolver;
                        n_iterations::Int = 10,
                        n_episodes_per_iter::Int = 100,
                        buffer_size::Int = 10000,
                        sample_recent::Int = 2000,
                        use_data_collection_policy::Bool = false,
                        training_split::Float64 = 0.8,
                        n_samples_per_training::Int = 5000)
    
    # Create separate buffers for train/validation
    train_buffer_size = Int(ceil(buffer_size * training_split))
    valid_buffer_size = buffer_size - train_buffer_size
    
    data_buffer_train = DataBuffer(train_buffer_size, Int(ceil(sample_recent * training_split)))
    data_buffer_valid = DataBuffer(valid_buffer_size, Int(ceil(sample_recent * (1 - training_split))))
    
    initial_model = solver.gnn_model
    
    return SelfPlayManager(
        solver, initial_model, deepcopy(initial_model),
        n_iterations, n_episodes_per_iter,
        data_buffer_train, data_buffer_valid,
        Float64[], -Inf, 0,
        use_data_collection_policy, Float64[],
        training_split, n_samples_per_training
    )
end

# ============================================================================
# Main Self-Play Iteration
# ============================================================================

function run_self_play_iteration(manager::SelfPlayManager)
    manager.iteration += 1
    
    println("\n" * "="^60)
    println("Self-Play Iteration $(manager.iteration)/$(manager.n_iterations)")
    println("="^60)
    
    # Step 1: Evaluate and select best model (skip on first iteration)
    if manager.iteration > 1
        manager.best_model = evaluate_and_select_best_model(manager)
    end
    
    # Step 2: Run holdout test
    holdout_score = run_holdout_test(manager)
    push!(manager.holdout_scores, holdout_score)
    println("Holdout test score: $(round(holdout_score, digits=3))")
    
    # Step 3: Generate data using BEST model
    use_different_policy = (manager.iteration == 1) && manager.use_data_collection_policy
    println("Generating data with $(use_different_policy ? "data collection policy" : "best model")...")
    
    time_1 = time()
    new_data = collect_self_play_data(
        manager.solver,
        manager.best_model,
        manager.n_episodes_per_iter;
        use_different_policy = use_different_policy
    )

    println("data collector done, time = ", time()-time_1)
    exit()
    
    # Step 4: Store data in buffers
    store_data_in_buffers!(manager, new_data)

    println("data buffer done :")
    
    # Step 5: Sample from buffers and update dataset
    update_dataset_from_buffers!(manager)

    println("update buffer done :")
    
    # Step 6: Train new model if not last iteration
    if manager.iteration < manager.n_iterations
        println("Training new model...")
        manager.solver.gnn_model = deepcopy(manager.best_model)
        manager.current_model = GammaZero.train_gnn(manager.solver, n_epochs=50)
    end
    
    return manager.best_model
end

# ============================================================================
# Model Evaluation and Selection
# ============================================================================

function evaluate_and_select_best_model(manager::SelfPlayManager)
    println("Evaluating models...")
    n_eval = 5
    
    best_returns = Float64[]
    current_returns = Float64[]
    
    for ep in 1:n_eval
        Random.seed!(ep + 999999)
        s0 = rand(initialstate(manager.solver.pomdp))
        b0 = GammaZeroUtils.initialize_belief(manager.solver.belief_updater, initialstate(manager.solver.pomdp))
        
        # Evaluate best model (deterministic)
        best_reward = evaluate_episode_deterministic(
            manager.solver.pomdp, manager.best_model,
            manager.solver.graph_converter, manager.solver.belief_updater,
            b0, s0, manager.solver.params.max_steps
        )
        push!(best_returns, best_reward)
        
        # Evaluate current model (deterministic)
        current_reward = evaluate_episode_deterministic(
            manager.solver.pomdp, manager.current_model,
            manager.solver.graph_converter, manager.solver.belief_updater,
            b0, s0, manager.solver.params.max_steps
        )
        push!(current_returns, current_reward)
    end
    
    best_perf = mean(best_returns)
    current_perf = mean(current_returns)
    
    println("Best model: $(round(best_perf, digits=3)) ± $(round(std(best_returns)/sqrt(n_eval), digits=3))")
    println("Current model: $(round(current_perf, digits=3)) ± $(round(std(current_returns)/sqrt(n_eval), digits=3))")
    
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
    n_holdout = 1
    holdout_returns = Float64[]
    
    for ep in 1:n_holdout
        Random.seed!(ep + 7777777)
        s0 = rand(initialstate(manager.solver.pomdp))
        b0 = GammaZeroUtils.initialize_belief(manager.solver.belief_updater, initialstate(manager.solver.pomdp))

        total_reward = evaluate_episode_deterministic(
            manager.solver.pomdp, manager.best_model,
            manager.solver.graph_converter, manager.solver.belief_updater,
            b0, s0, manager.solver.params.max_steps
        )
        push!(holdout_returns, total_reward)
        println("holdout test done")
    end
    
    return mean(holdout_returns)
end

function evaluate_episode_deterministic(pomdp::POMDP, model, graph_converter::Function,
                                       updater, b0, s0, max_steps::Int)
    # Create MCTS with deterministic final selection (τ=0)
    mcts_planner = GammaZeroEvaluation.create_gammazero_planner(
        pomdp, model, graph_converter, updater;
        eval_mode = GammaZeroEvaluation.VALUE_AND_POLICY,
        n_iterations = 10,  # Use full MCTS iterations
        exploration_constant = 1.0
    )
    
    # Make it deterministic by using MaxN criterion (always pick max count)
    mcts_planner.solver.final_criterion = BetaZero.MCTS.MaxN()

    #println("mcts solver params ", mcts_planner.solver)
    
    # Solve to get policy
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    policy = POMDPs.solve(mcts_planner.solver, bmdp)
    
    # Run episode with MCTS (deterministic due to MaxN)
    total_reward = 0.0
    γ = discount(pomdp)
    s = s0
    b = b0
    #println("inside evaluating, max steps ", max_steps)
    
    for t in 0:(max_steps-1)
        a = action(policy, b)  # MCTS with deterministic selection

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

# ============================================================================
# Data Collection
# ============================================================================

function collect_self_play_data(solver::GammaZero.GammaZeroSolver, model, n_episodes::Int;
                               use_different_policy::Bool = false)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    graph_converter = solver.graph_converter
    max_steps = solver.params.max_steps

    all_graph_data = GammaZero.GraphData[]
    progress = Progress(n_episodes, desc="Self-play episodes: ")

    collector_temp = create_temp_collector_dpw(solver.base_solver.mcts_solver, pomdp, updater)

    println("n episodes of data to collect : ", n_episodes)
    
    for ep in 1:n_episodes
        Random.seed!(ep + solver.params.seed * 1000)
        
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        #episode_data = collect_episode_with_mcts_fast(
        episode_data = collect_episode_with_mcts(
            pomdp, solver, model, updater, graph_converter,
            b0, s0, max_steps;
            collector=collector_temp,
            use_different_policy = use_different_policy
        )
        
        append!(all_graph_data, episode_data)
        next!(progress)
    end
    return all_graph_data
end

function collect_episode_with_mcts(pomdp::POMDP, solver, model, updater,
                                  graph_converter::Function, b0, s0, max_steps::Int;
                                  collector=nothing,
                                  use_different_policy::Bool = false,
                                  )
    
    episode_data = GammaZero.GraphData[]
    s = s0
    b = b0
    trajectory_rewards = Float64[]

    start_time = time()
    
    # Create MCTS planner
    if use_different_policy && !isnothing(solver.base_solver)
        # Use base solver (DPW) for initial data collection
        planner = solver.base_solver
    else
        # Create MCTS with model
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
    creation_time = time()
    print("creation time : ", creation_time - start_time)
    
    for t in 1:max_steps
        int_0 = time()
        gnn_graph = graph_converter(b)
        int_1 = time()
        a, info = POMDPTools.action_info(planner, b; tree_in_info=true)
        int_2 = time()
        policy = Float32.(1:length(actions(pomdp)) .== a)

        int_3 = time()
        # Store temporary data
        push!(episode_data, GammaZero.GraphData(
            gnn_graph, Float32(0), Float32.(policy),
            Dict(:timestep => t, :action => a)
        ))
        
        int_4 = time()
        # Step environment
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        push!(trajectory_rewards, r)
        int_5 = time()
        
        if isterminal(pomdp, sp)
            break
        end
        
        int_6 = time()
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
        int_7 = time()

        println(" depth : ", t)
        println("Time taken for part 0 : ", int_1 - int_0)
        println("Time taken for part 1 : ", int_2 - int_1)
        println("Time taken for part 2 : ", int_3 - int_2)
        println("Time taken for part 3 : ", int_4 - int_3)
        println("Time taken for part 4 : ", int_5 - int_4)
        println("Time taken for part 5 : ", int_6 - int_5)
        println("Time taken for part 6 : ", int_7 - int_6)
        println(" -----------------------------------------")
    end

    end_time = time()
    println("time taken for one episode collection : ", end_time-start_time)
    println("time taken for search : ", end_time - creation_time)
    exit()
    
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

function compute_returns(rewards::Vector{Float64}, γ::Float64)
    T = length(rewards)
    returns = zeros(Float64, T)
    for t in reverse(1:T)
        returns[t] = t == T ? rewards[t] : rewards[t] + γ * returns[t+1]
    end
    return returns
end

# ============================================================================
# Buffer Management
# ============================================================================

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
