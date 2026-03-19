# src/self_play.jl
module SelfPlay

using ..GammaZero
using ..GammaZeroEvaluation
using ..GammaZeroUtils
using POMDPs
using POMDPTools
using ParticleFilters
using ProgressMeter
using Random
using Statistics
using BetaZero: BeliefMDP, PUCTSolver

export SelfPlayManager, run_self_play_iteration, collect_self_play_data

mutable struct SelfPlayManager
    solver::GammaZero.GammaZeroSolver
    current_model::Any
    n_iterations::Int
    n_episodes_per_iter::Int
    update_frequency::Int
    evaluation_frequency::Int
    buffer_size::Int
    data_buffer::CircularBuffer{GammaZero.GraphData}
    performance_history::Vector{Float64}
    iteration::Int
end

function SelfPlayManager(solver::GammaZero.GammaZeroSolver;
                         n_iterations::Int = 10,
                         n_episodes_per_iter::Int = 100,
                         update_frequency::Int = 1,
                         evaluation_frequency::Int = 5,
                         buffer_size::Int = 10000)
    
    data_buffer = CircularBuffer{GammaZero.GraphData}(buffer_size)
    
    return SelfPlayManager(
        solver, solver.gnn_model, n_iterations, n_episodes_per_iter,
        update_frequency, evaluation_frequency, buffer_size,
        data_buffer, Float64[], 0
    )
end

"""
    run_self_play_iteration(manager::SelfPlayManager)
    
Run one iteration of self-play training.
"""
function run_self_play_iteration(manager::SelfPlayManager)
    manager.iteration += 1
    
    println("\n" * "="^60)
    println("Self-Play Iteration $(manager.iteration)/$(manager.n_iterations)")
    println("="^60)
    
    # Generate data using current policy with MCTS
    println("Generating self-play data...")
    new_data = collect_self_play_data(
        manager.solver,
        manager.current_model,
        manager.n_episodes_per_iter
    )
    
    # Add to buffer
    for data in new_data
        push!(manager.data_buffer, data)
    end
    
    # Update dataset from buffer
    all_data = collect(manager.data_buffer)
    empty!(manager.solver.graph_buffer)
    for d in all_data
        push!(manager.solver.graph_buffer, d)
    end
    GammaZero.create_dataset!(manager.solver, batch_size=manager.solver.params.batch_size)
    
    # Train model if update frequency reached
    if manager.iteration % manager.update_frequency == 0
        println("Training model on self-play data...")
        manager.current_model = GammaZero.train_gnn(
            manager.solver,
            n_epochs = 50
        )
        manager.solver.gnn_model = manager.current_model
    end
    
    # Evaluate if needed
    if manager.iteration % manager.evaluation_frequency == 0
        performance = evaluate_self_play_model(manager.solver, manager.current_model)
        push!(manager.performance_history, performance)
        println("Performance: $(round(performance, digits=3))")
    end
    
    return manager.current_model
end

"""
    collect_self_play_data(solver, model, n_episodes)
    
Collect data through self-play using MCTS with the current model.
"""
function collect_self_play_data(solver::GammaZero.GammaZeroSolver,
                               model::Any,
                               n_episodes::Int)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    graph_converter = solver.graph_converter
    
    # Create MCTS planner using GammaZero utilities
    planner = GammaZeroEvaluation.create_gammazero_planner(
        pomdp, model, graph_converter, updater;
        eval_mode = GammaZeroEvaluation.VALUE_AND_POLICY,
        n_iterations = solver.params.n_mcts_iterations,
        exploration_constant = 1.0
    )
    
    # Solve to get MCTS policy
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    mcts_policy = POMDPs.solve(planner.solver, bmdp)
    
    # Collect data
    all_graph_data = GammaZero.GraphData[]
    progress = Progress(n_episodes, desc="Self-play episodes: ")
    
    for ep in 1:n_episodes
        Random.seed!(ep + solver.params.seed * 1000)
        
        s0 = rand(initialstate(pomdp))
        b0 = ParticleFilters.initialize_belief(updater, initialstate(pomdp))
        
        episode_data = collect_episode_with_mcts(
            pomdp, mcts_policy, updater, graph_converter,
            b0, s0, solver.params.max_steps
        )
        
        append!(all_graph_data, episode_data)
        next!(progress)
    end
    
    return all_graph_data
end

"""
    collect_episode_with_mcts(pomdp, mcts_policy, updater, graph_converter, b0, s0, max_steps)
    
Collect data from one episode using MCTS policy.
"""
function collect_episode_with_mcts(pomdp::POMDP, mcts_policy, updater,
                                  graph_converter::Function,
                                  b0, s0, max_steps::Int)
    
    episode_data = GammaZero.GraphData[]
    s = s0
    b = b0
    trajectory_rewards = Float64[]
    trajectory_data = []
    
    for t in 1:max_steps
        # Get action and info from MCTS
        a, info = POMDPTools.action_info(mcts_policy, b; tree_in_info=true, counts_in_info=true)
        
        # Extract policy from counts
        n_actions = length(actions(pomdp))
        policy = ones(Float32, n_actions) / n_actions
        
        if haskey(info, :counts)
            counts = info[:counts]
            total_counts = sum(values(counts))
            if total_counts > 0
                for (action, (count, _)) in counts
                    action_idx = findfirst(==(action), actions(pomdp))
                    if !isnothing(action_idx)
                        policy[action_idx] = Float32(count / total_counts)
                    end
                end
            end
        end
        
        # Store data for later processing
        push!(trajectory_data, (graph_converter(b), policy))
        
        # Step environment
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        push!(trajectory_rewards, r)
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    # Compute returns
    γ = discount(pomdp)
    returns = compute_returns(trajectory_rewards, γ)
    
    # Create training data
    for (i, (graph, policy)) in enumerate(trajectory_data)
        graph_data = GammaZero.GraphData(
            graph, Float32(returns[i]), policy,
            Dict(:timestep => i)
        )
        push!(episode_data, graph_data)
    end
    
    return episode_data
end

"""
    compute_returns(rewards, γ)
    
Compute discounted returns from rewards.
"""
function compute_returns(rewards::Vector{Float64}, γ::Float64)
    T = length(rewards)
    returns = zeros(Float64, T)
    for t in reverse(1:T)
        returns[t] = t == T ? rewards[t] : rewards[t] + γ * returns[t+1]
    end
    return returns
end

"""
    evaluate_self_play_model(solver, model)
    
Evaluate the current self-play model using existing evaluation functions.
"""
function evaluate_self_play_model(solver::GammaZero.GammaZeroSolver, model)
    # Reuse existing evaluation infrastructure
    n_eval = 10
    returns = Float64[]
    
    for ep in 1:n_eval
        Random.seed!(ep + 999999)
        s0 = rand(initialstate(solver.pomdp))
        b0 = ParticleFilters.initialize_belief(solver.belief_updater, initialstate(solver.pomdp))
        
        # Use existing raw policy evaluation
        total_reward, _, _ = GammaZeroUtils.run_raw_policy_episode(
            solver.pomdp, model, solver.graph_converter,
            solver.belief_updater, b0, s0, solver.params.max_steps
        )
        
        push!(returns, total_reward)
    end
    
    return mean(returns)
end

end # module SelfPlay