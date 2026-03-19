# src/gammazero_evaluation.jl
# Evaluation module for GammaZero that integrates with MCTS

module GammaZeroEvaluation

using POMDPs
using POMDPTools
using ParticleFilters
using Statistics
using ProgressMeter
using Random
using StatsBase
using MCTS
using BetaZero
using Flux

# Import necessary components from parent modules
using ..GammaZero
import ..GammaZero: BatchedHeteroGraph

# You'll need BetaZero for BeliefMDP and MCTS solvers
using BetaZero: BeliefMDP, PUCTSolver, DPWSolver

export EvalMode, VALUE_ONLY, POLICY_ONLY, VALUE_AND_POLICY, RAW_POLICY, RAW_VALUE
export GammaZeroMCTSPlanner, create_gammazero_planner
export evaluate_gammazero_policy, compare_evaluation_modes
export gnn_value_lookup, gnn_policy_lookup

# Evaluation modes enum
@enum EvalMode begin
    VALUE_ONLY      # Use only learned value function in MCTS
    POLICY_ONLY     # Use only learned policy for action priors
    VALUE_AND_POLICY # Use both value and policy (full AlphaZero style)
    RAW_POLICY      # Use policy network directly without search
    RAW_VALUE       # Greedy action selection based on value estimates
end

"""
    GammaZeroMCTSPlanner

MCTS planner that integrates GNN-based value and policy networks.
"""
mutable struct GammaZeroMCTSPlanner
    solver::Any  # AbstractMCTSSolver
    bmdp::BeliefMDP
    gnn_model::Any
    graph_converter::Function
    eval_mode::EvalMode
    use_dirichlet_noise::Bool
    dirichlet_alpha::Float32
    dirichlet_epsilon::Float32
    override_model_train_mode::Union{String, Nothing}  
end

"""
    create_gammazero_planner(pomdp, gnn_model, graph_converter, updater; kwargs...)

Create an MCTS planner that uses the learned GNN for value estimation and/or policy priors.
"""
function create_gammazero_planner(
    pomdp::POMDP,
    gnn_model,
    graph_converter::Function,
    updater;
    eval_mode::EvalMode = VALUE_AND_POLICY,
    n_iterations::Int = 100,
    exploration_constant::Float64 = 1.0,
    #exploration_constant::Float64 = 50.0,
    k_action::Float64 = 2.0,
    alpha_action::Float64 = 0.25,
    k_state::Float64 = 2.0,
    alpha_state::Float64 = 0.1,
    use_dirichlet_noise::Bool = false,
    dirichlet_alpha::Float32 = 0.25f0,
    dirichlet_epsilon::Float32 = 0.25f0,
    use_value_cache::Bool = false,
    belief_selection_mode::Symbol = :combined,
    belief_value_weight::Float64 = 0.5,
    override_model_train_mode::Union{String, Nothing} = nothing,  
)
    # Create belief MDP
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    
    # Configure MCTS solver based on evaluation mode
    if eval_mode in [VALUE_ONLY, VALUE_AND_POLICY]
        estimate_value = (bmdp, b, d) -> gnn_value_lookup(gnn_model, graph_converter, b,
        override_model_train_mode)
    else
        estimate_value = (bmdp, b, d) -> 0.0
    end
    
    mcts_solver = PUCTSolver(
        n_iterations = n_iterations,
        #n_iterations = 10,
        exploration_constant = exploration_constant,
        #exploration_constant= 50.0,
        k_action = k_action,
        alpha_action = alpha_action,
        k_state = k_state,
        alpha_state = alpha_state,
        tree_in_info = true,
        counts_in_info = false,
        show_progress = false,
        estimate_value = estimate_value,
        estimate_policy = (bmdp, b) -> gnn_policy_lookup(gnn_model,
        graph_converter, b,bmdp, override_model_train_mode ),
        next_action = (bmdp, b, bnode) -> gnn_guided_action_selection(
            bmdp, b, gnn_model, graph_converter, bnode, eval_mode,
            override_model_train_mode
        ),
        use_value_cache = use_value_cache,
        belief_selection_mode = belief_selection_mode,
        belief_value_weight = belief_value_weight,
        #enable_action_pw = false ,
        #enable_state_pw = false ,
        depth = 10,
        #estimate_policy = (bmdp, b) -> ones(length(actions(bmdp))) / length(actions(bmdp)),  # Uniform policy
        final_criterion = BetaZero.MCTS.MaxN(), 
    )

    return GammaZeroMCTSPlanner(
        mcts_solver, bmdp, gnn_model, graph_converter, 
        eval_mode, use_dirichlet_noise, dirichlet_alpha, dirichlet_epsilon,
        override_model_train_mode,
    )
end

"""
    gnn_value_lookup(model, graph_converter, belief)

Extract value estimate from GNN for a given belief.
Handles both old (value-only) and new (value+policy) model outputs.
"""
function gnn_value_lookup(model, graph_converter::Function, belief,
    override_model_train_mode::Union{String, Nothing} = nothing)

    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end

    
    # If in policy_only mode, return 0 (no value guidance)
    if effective_train_mode == "policy_only"
        return 0.0
    end

    # Convert belief to GNNHeteroGraph using the graph_converter
    gnn_graph = graph_converter(belief)
    
    # Create batched graph for single sample
    batched_graph = GammaZero.BatchedHeteroGraph([gnn_graph])
    
    # Forward pass through GNN
    output = model(batched_graph)

    # Handle different output types based on model structure
    if isa(output, NamedTuple) && hasproperty(output, :value)
        # New model with separate value and policy heads
        return Float64(vec(output.value)[1])
    else
        # Old model or value-only output
        return Float64(vec(output)[1])
    end
end


#=
"""
    gnn_policy_lookup(model, graph_converter, belief)

Extract policy vector from GNN for a given belief.
"""
function gnn_policy_lookup(model, graph_converter::Function, belief, bmdp)
    # For now, return uniform if model doesn't have policy head

    #TODO _CHAMGE BACK TO NOT NEEDING BMDP and NOPT UNIFORM
    n_actions = length(POMDPs.actions(bmdp))
    
    # TODO: When you add a policy head to your GNN:
    # gnn_graph = graph_converter(belief, nothing)
    # batched_graph = BatchedHeteroGraph([gnn_graph])
    # output = model(batched_graph)
    # return softmax(output.policy)
    
    return ones(n_actions) / n_actions
end
=#

"""
    gnn_policy_lookup(model, graph_converter, belief, bmdp)

Extract policy vector from GNN for a given belief.
Returns uniform distribution if model doesn't have policy head or is in value_only mode.
"""
function gnn_policy_lookup(model, graph_converter::Function, belief, bmdp,
    override_model_train_mode::Union{String, Nothing} = nothing)
    n_actions = length(POMDPs.actions(bmdp))
    
    # Check if model has train_mode field to determine capabilities
    #=
    has_policy_head = if hasproperty(model, :train_mode)
        model.train_mode != "value_only"
    else
        # Check if model has action_decoder (indicates policy capability)
        hasproperty(model, :action_decoder) && !isnothing(model.action_decoder)
    end
    =#
    # Use override if provided, otherwise fall back to model's train_mode
    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"  # default assumption
    end

    # Check if we should use policy based on effective mode
    has_policy_head = effective_train_mode != "value_only"
    
    if !has_policy_head
        # Model doesn't have policy head, return uniform
        return ones(n_actions) / n_actions
    end
    
    # Convert belief to graph and run through model
    gnn_graph = graph_converter(belief)
    batched_graph = GammaZero.BatchedHeteroGraph([gnn_graph])

    output = model(batched_graph)

    #println("value output : ", output.value)

    if isa(output, NamedTuple) && hasproperty(output, :policy)
        # Extract policy from new model structure
        policy_matrix = output.policy
        
        # Policy is (n_actions, batch_size), we want first (and only) batch
        policy_vec = vec(policy_matrix[:, 1])
        
        # Ensure it's normalized (should already be from softmax)
        if sum(policy_vec) ≈ 0
            return ones(n_actions) / n_actions
        else
            return policy_vec / sum(policy_vec)
        end
    else
        # Model output doesn't have policy, return uniform
        return ones(n_actions) / n_actions
    end
end

#=
"""
    gnn_guided_action_selection(bmdp, b, model, graph_converter, bnode, eval_mode)

Select next action using GNN policy guidance.
"""
function gnn_guided_action_selection(bmdp, b, model, graph_converter, bnode, eval_mode)
    if eval_mode in [POLICY_ONLY, VALUE_AND_POLICY]
        policy_probs = gnn_policy_lookup(model, graph_converter, b, bmdp)
        action_space = POMDPs.actions(bmdp)
        return action_space[sample(1:length(action_space), Weights(policy_probs))]
    else
        return rand(POMDPs.actions(bmdp))
    end
end
=#
"""
    gnn_guided_action_selection(bmdp, b, model, graph_converter, bnode, eval_mode)

Select next action using GNN policy guidance.
Respects the model's train_mode when determining how to select actions.
"""
function gnn_guided_action_selection(bmdp, b, model, graph_converter, bnode, eval_mode,
    override_model_train_mode::Union{String, Nothing} = nothing)
    action_space = POMDPs.actions(bmdp)
    
    # Use override if provided
    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end
    
    # Determine if we should/can use policy
    use_policy = if effective_train_mode == "policy_only"
        true
    elseif effective_train_mode == "value_only"
        false  # Force random actions when in value_only mode
    elseif eval_mode in [:POLICY_ONLY, :VALUE_AND_POLICY]
        true
    else
        false
    end
    
    if use_policy
        policy_probs = gnn_policy_lookup(model, graph_converter, b, bmdp)
        
        # Sample action from policy distribution
        if sum(policy_probs) > 0
            return action_space[sample(1:length(action_space), Weights(policy_probs))]
        else
            @warn "Policy probabilities sum to zero, using random action"
            return rand(action_space)
        end
    else
        # Random action selection for value-only mode or when policy not requested
        return rand(action_space)
    end
end

"""
    evaluate_gammazero_policy(pomdp, policy, updater; kwargs...)

Comprehensive evaluation function for GammaZero policies.
"""
function evaluate_gammazero_policy(
    pomdp::POMDP,
    policy::GammaZero.GammaZeroPolicy,
    updater;
    n_episodes::Int = 100,
    eval_mode::EvalMode = VALUE_AND_POLICY,
    n_mcts_iterations::Int = 100,
    exploration_constant::Float64 = 1.0,
    use_mcts::Bool = true,
    max_steps::Int = 100,
    verbose::Bool = true,
    seed::Union{Nothing, Int} = nothing,
    accuracy_fn::Function = (pomdp, r, sp) -> r > 0  # Default accuracy check
)
    returns = Float64[]
    accuracies = Bool[]
    action_counts = Int[]
    
    !isnothing(seed) && Random.seed!(seed)
    
    progress = Progress(n_episodes, desc="Evaluating policy (mode: $eval_mode): ", enabled=verbose)
    
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        
        # Initialize episode
        s0 = rand(POMDPs.initialstate(pomdp))
        b0 = initialize_belief(updater, POMDPs.initialstate(pomdp))
        
        # Create appropriate planner based on mode
        if use_mcts && eval_mode != RAW_POLICY && eval_mode != RAW_VALUE
            planner = create_gammazero_planner(
                pomdp, policy.gnn_model, policy.graph_converter, updater;
                eval_mode = eval_mode,
                n_iterations = n_mcts_iterations,
                exploration_constant = exploration_constant,
                use_dirichlet_noise = false
            )
            mcts_planner = POMDPs.solve(planner.solver, planner.bmdp)
        else
            planner = nothing
            mcts_planner = nothing
        end
        
        total_reward = 0.0
        γ = POMDPs.discount(pomdp)
        
        s = s0
        b = b0
        n_actions = 0
        
        for t in 0:(max_steps-1)
            # Get action based on evaluation mode
            if eval_mode == RAW_POLICY
                a = POMDPs.action(policy, b)
            elseif eval_mode == RAW_VALUE
                a = greedy_value_action(pomdp, policy, b, updater)
            else
                a = POMDPs.action(mcts_planner, b)
            end
            
            n_actions += 1
            
            # Step environment
            sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
            total_reward += γ^t * r
            
            # Check terminal
            if POMDPs.isterminal(pomdp, sp)
                accuracy = accuracy_fn(pomdp, r, sp)
                push!(accuracies, accuracy)
                break
            end
            
            # Update belief
            bp = POMDPs.update(updater, b, a, o)
            s = sp
            b = bp
        end

        # Force GC every 10 episodes
        if ep % 10 == 0
            GC.gc()
        end
        
        push!(returns, total_reward)
        push!(action_counts, n_actions)
        ProgressMeter.next!(progress)
    end
    
    # Compute statistics
    mean_return = mean(returns)
    std_return = std(returns)
    stderr_return = std_return / sqrt(n_episodes)
    mean_accuracy = isempty(accuracies) ? 0.0 : mean(accuracies)
    mean_actions = mean(action_counts)
    
    if verbose
        println("\nEvaluation Results ($(eval_mode)):")
        println("  Mean Return: $(round(mean_return, digits=2)) ± $(round(stderr_return, digits=2))")
        println("  Accuracy: $(round(mean_accuracy*100, digits=1))%")
        println("  Mean Actions: $(round(mean_actions, digits=1))")
    end
    
    return (
        returns = returns,
        accuracies = accuracies,
        action_counts = action_counts,
        mean_return = mean_return,
        std_return = std_return,
        stderr_return = stderr_return,
        mean_accuracy = mean_accuracy,
        mean_actions = mean_actions,
        eval_mode = eval_mode
    )
end

"""
    greedy_value_action(pomdp, policy, belief, updater)

Select action greedily based on value estimates.
"""
function greedy_value_action(pomdp::POMDP, policy::GammaZero.GammaZeroPolicy, belief, updater)
    action_space = POMDPs.actions(pomdp)
    best_value = -Inf
    best_action = first(action_space)
    
    for a in action_space
        value_est = estimate_action_value(pomdp, policy, belief, a, updater)
        
        if value_est > best_value
            best_value = value_est
            best_action = a
        end
    end
    
    return best_action
end

"""
    estimate_action_value(pomdp, policy, belief, action, updater)

Estimate Q(b,a) using the value network.
"""
function estimate_action_value(pomdp::POMDP, policy::GammaZero.GammaZeroPolicy, belief, action, updater)
    particles = ParticleFilters.particles(belief)
    n_samples = min(10, length(particles))
    sample_indices = sample(1:length(particles), n_samples, replace=false)
    
    total_value = 0.0
    for idx in sample_indices
        s = particles[idx]
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, action)
        
        # Update belief
        bp = POMDPs.update(updater, belief, action, o)
        
        # Get value estimate for next belief
        v = gnn_value_lookup(policy.gnn_model, policy.graph_converter, bp)
        
        total_value += r + POMDPs.discount(pomdp) * v
    end
    
    return total_value / n_samples
end

"""
    compare_evaluation_modes(pomdp, policy, updater; kwargs...)

Run evaluation with all modes and compare results.
"""
function compare_evaluation_modes(
    pomdp::POMDP,
    policy::GammaZero.GammaZeroPolicy,
    updater;
    n_episodes::Int = 100,
    n_mcts_iterations::Int = 100,
    verbose::Bool = true,
    accuracy_fn::Function = (pomdp, r, sp) -> r > 0
)
    results = Dict{EvalMode, Any}()
    
    modes = [RAW_POLICY, RAW_VALUE, VALUE_ONLY, POLICY_ONLY, VALUE_AND_POLICY]
    
    for mode in modes
        println("\n" * "="^50)
        println("Evaluating mode: $mode")
        println("="^50)
        
        result = evaluate_gammazero_policy(
            pomdp, policy, updater;
            n_episodes = n_episodes,
            eval_mode = mode,
            n_mcts_iterations = n_mcts_iterations,
            use_mcts = (mode ∉ [RAW_POLICY, RAW_VALUE]),
            verbose = verbose,
            accuracy_fn = accuracy_fn
        )
        
        results[mode] = result
    end
    
    # Print comparison table
    println("\n" * "="^60)
    println("COMPARISON OF EVALUATION MODES")
    println("="^60)
    println("Mode              | Return (±SE)    | Accuracy | Actions")
    println("-"^60)
    
    for mode in modes
        r = results[mode]
        mode_str = rpad(string(mode), 17)
        return_str = rpad("$(round(r.mean_return, digits=2)) ± $(round(r.stderr_return, digits=2))", 15)
        acc_str = rpad("$(round(r.mean_accuracy*100, digits=1))%", 8)
        action_str = "$(round(r.mean_actions, digits=1))"
        
        println("$mode_str | $return_str | $acc_str | $action_str")
    end
    println("="^60)
    
    return results
end

# Helper function for belief initialization
function initialize_belief(updater, dist)
    # This is a fallback - should be overridden by problem-specific implementation
    return dist
end

end # module GammaZeroEvaluation