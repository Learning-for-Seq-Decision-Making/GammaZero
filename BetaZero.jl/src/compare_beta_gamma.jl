"""
Comparative analysis framework for BetaZero and GammaZero value and policy functions.
This code allows you to run episodes using one method while collecting value/policy
estimates from both methods for direct comparison.
"""

using Statistics
using DataFrames
using Plots
using Printf
using BetaZero, Statistics, POMDPs
using StatsBase
using LightDark
using ParticleFilters
using ParticleBeliefs
using BetaZero
using POMDPTools

# Structure to hold comparison data
mutable struct ComparisonData
    beliefs::Vector{Any}
    states::Vector{Any}
    actions::Vector{Any}
    
    # BetaZero estimates
    beta_values::Vector{Float64}
    beta_policies::Vector{Vector{Float64}}
    beta_q_values::Vector{Vector{Float64}}  # Q-values for each action
    
    # GammaZero estimates  
    gamma_values::Vector{Float64}
    gamma_policies::Vector{Vector{Float64}}
    gamma_q_values::Vector{Vector{Float64}}
    
    # Actual outcomes
    rewards::Vector{Float64}
    returns::Vector{Float64}
    
    # MCTS tree statistics
    beta_tree_stats::Vector{Dict}
    gamma_tree_stats::Vector{Dict}
end

"""
Run comparative analysis episode using BetaZero's policy while collecting both estimates
"""
function run_comparative_episode(pomdp, beta_planner, gamma_model, gamma_converter, 
                                updater, b0, s0; max_steps=100, verbose=false)
    
    comp_data = ComparisonData()
    γ = discount(pomdp)
    action_space = actions(pomdp)
    
    # Initialize
    b = b0
    s = s0
    t = 0
    total_reward = 0.0
    
    while t < max_steps && !isterminal(pomdp, s)
        # Store current belief/state
        push!(comp_data.beliefs, b)
        push!(comp_data.states, s)
        
        # Get BetaZero estimates (runs MCTS internally)
        a, info = action_info(beta_planner, b, tree_in_info=true, counts_in_info=true)
        
        if haskey(info, :tree)
            beta_tree = info[:tree]
            beta_val, beta_pol, beta_q, beta_stats = extract_betazero_estimates(
                beta_tree, 1, action_space, beta_planner.value_estimate
            )
        else
            # Fallback if tree not available
            beta_val = 0.0
            beta_pol = ones(length(action_space)) / length(action_space)
            beta_q = zeros(length(action_space))
            beta_stats = Dict()
        end
        
        # Get GammaZero estimates (direct GNN evaluation)
        gamma_val, gamma_pol, gamma_q, gamma_stats = extract_gammazero_estimates(
            gamma_model, gamma_converter, b, pomdp
        )
        
        # Store estimates
        push!(comp_data.beta_values, beta_val)
        push!(comp_data.beta_policies, beta_pol)
        push!(comp_data.beta_q_values, beta_q)
        push!(comp_data.beta_tree_stats, beta_stats)
        
        push!(comp_data.gamma_values, gamma_val)
        push!(comp_data.gamma_policies, gamma_pol)
        push!(comp_data.gamma_q_values, gamma_q)
        push!(comp_data.gamma_tree_stats, gamma_stats)
        
        push!(comp_data.actions, a)
        
        # Environment step
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        push!(comp_data.rewards, r)
        total_reward += γ^t * r
        
        if verbose && t % 10 == 0
            @printf("Step %d: BetaV=%.3f, GammaV=%.3f, R=%.3f\n", 
                    t, beta_val, gamma_val, r)
        end
        
        # Update for next step
        b = update(updater, b, a, o)
        s = sp
        t += 1
    end
    
    # Compute returns
    comp_data.returns = compute_returns(comp_data.rewards, γ=γ)
    
    return comp_data, total_reward
end

"""
Run comparative analysis with role reversal (GammaZero leads, BetaZero follows)
"""
function run_reverse_comparative_episode(pomdp, gamma_planner, beta_solver, beta_surrogate,
                                        updater, b0, s0; max_steps=100, verbose=false)
    
    comp_data = ComparisonData()
    γ = discount(pomdp)
    action_space = actions(pomdp)
    
    # Create BetaZero components for value/policy extraction
    fill_bmdp!(beta_solver)
    bmdp = beta_solver.bmdp
    attach_surrogate!(beta_solver, beta_surrogate)
    
    b = b0
    s = s0
    t = 0
    total_reward = 0.0
    
    while t < max_steps && !isterminal(pomdp, s)
        push!(comp_data.beliefs, b)
        push!(comp_data.states, s)
        
        # Get GammaZero action and estimates
        a = action(gamma_planner, b)
        
        # Extract GammaZero estimates
        gamma_val, gamma_pol, gamma_q, gamma_stats = extract_gammazero_estimates(
            gamma_planner.gnn_model, gamma_planner.graph_converter, b, pomdp
        )
        
        # Get BetaZero estimates (without running full MCTS, just value network)
        beta_val = value_lookup(beta_surrogate, b)
        beta_pol = policy_lookup(beta_surrogate, b, action_space)
        beta_q = [beta_val + advantage_estimate(beta_surrogate, b, a) for a in action_space]
        beta_stats = Dict(:value_only => true)
        
        # Store all data
        push!(comp_data.beta_values, beta_val)
        push!(comp_data.beta_policies, beta_pol)
        push!(comp_data.beta_q_values, beta_q)
        push!(comp_data.beta_tree_stats, beta_stats)
        
        push!(comp_data.gamma_values, gamma_val)
        push!(comp_data.gamma_policies, gamma_pol)
        push!(comp_data.gamma_q_values, gamma_q)
        push!(comp_data.gamma_tree_stats, gamma_stats)
        
        push!(comp_data.actions, a)
        
        # Environment step
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        push!(comp_data.rewards, r)
        total_reward += γ^t * r
        
        if verbose && t % 10 == 0
            @printf("Step %d: GammaV=%.3f, BetaV=%.3f, R=%.3f\n", 
                    t, gamma_val, beta_val, r)
        end
        
        b = update(updater, b, a, o)
        s = sp
        t += 1
    end
    
    comp_data.returns = compute_returns(comp_data.rewards, γ=γ)
    
    return comp_data, total_reward
end

"""
Analyze comparison data and generate insights
"""
function analyze_comparison(comp_data::ComparisonData; plot_results=true)
    n_steps = length(comp_data.beta_values)
    
    # Compute statistics
    results = Dict()
    
    # Value prediction errors (using actual returns as ground truth)
    results[:beta_value_mae] = mean(abs.(comp_data.beta_values .- comp_data.returns[1:n_steps]))
    results[:gamma_value_mae] = mean(abs.(comp_data.gamma_values .- comp_data.returns[1:n_steps]))
    
    # Value correlation with returns
    results[:beta_value_corr] = cor(comp_data.beta_values, comp_data.returns[1:n_steps])
    results[:gamma_value_corr] = cor(comp_data.gamma_values, comp_data.returns[1:n_steps])
    
    # Policy divergence (KL divergence between policies)
    kl_divs = Float64[]
    for i in 1:n_steps
        beta_p = comp_data.beta_policies[i]
        gamma_p = comp_data.gamma_policies[i]
        kl = sum(beta_p .* log.((beta_p .+ 1e-8) ./ (gamma_p .+ 1e-8)))
        push!(kl_divs, kl)
    end
    results[:mean_policy_kl] = mean(kl_divs)
    results[:max_policy_kl] = maximum(kl_divs)
    
    # Action agreement
    beta_actions = [argmax(p) for p in comp_data.beta_policies]
    gamma_actions = [argmax(p) for p in comp_data.gamma_policies]
    results[:action_agreement] = mean(beta_actions .== gamma_actions)
    
    # Q-value analysis
    beta_q_max = [maximum(q) for q in comp_data.beta_q_values]
    gamma_q_max = [maximum(q) for q in comp_data.gamma_q_values]
    results[:q_value_correlation] = cor(beta_q_max, gamma_q_max)
    
    # Confidence analysis (policy entropy)
    beta_entropy = [-sum(p .* log.(p .+ 1e-8)) for p in comp_data.beta_policies]
    gamma_entropy = [-sum(p .* log.(p .+ 1e-8)) for p in comp_data.gamma_policies]
    results[:beta_avg_entropy] = mean(beta_entropy)
    results[:gamma_avg_entropy] = mean(gamma_entropy)
    
    if plot_results
        create_comparison_plots(comp_data, results)
    end
    
    return results
end

"""
Create visualization plots for comparison
"""
function create_comparison_plots(comp_data::ComparisonData, results::Dict)
    n_steps = length(comp_data.beta_values)
    steps = 1:n_steps
    
    # Create 2x3 subplot layout
    p1 = plot(steps, comp_data.beta_values, label="BetaZero", lw=2)
    plot!(p1, steps, comp_data.gamma_values, label="GammaZero", lw=2)
    plot!(p1, steps, comp_data.returns[1:n_steps], label="Actual Returns", lw=2, ls=:dash)
    xlabel!(p1, "Step")
    ylabel!(p1, "Value Estimate")
    title!(p1, "Value Function Comparison")
    
    # Policy entropy over time
    beta_entropy = [-sum(p .* log.(p .+ 1e-8)) for p in comp_data.beta_policies]
    gamma_entropy = [-sum(p .* log.(p .+ 1e-8)) for p in comp_data.gamma_policies]
    
    p2 = plot(steps, beta_entropy, label="BetaZero", lw=2)
    plot!(p2, steps, gamma_entropy, label="GammaZero", lw=2)
    xlabel!(p2, "Step")
    ylabel!(p2, "Policy Entropy")
    title!(p2, "Policy Confidence")
    
    # KL divergence over time
    kl_divs = [sum(comp_data.beta_policies[i] .* 
                  log.((comp_data.beta_policies[i] .+ 1e-8) ./ 
                       (comp_data.gamma_policies[i] .+ 1e-8))) 
               for i in 1:n_steps]
    
    p3 = plot(steps, kl_divs, lw=2, color=:red)
    xlabel!(p3, "Step")
    ylabel!(p3, "KL(Beta||Gamma)")
    title!(p3, "Policy Divergence")
    
    # Q-value comparison
    beta_q_max = [maximum(q) for q in comp_data.beta_q_values]
    gamma_q_max = [maximum(q) for q in comp_data.gamma_q_values]
    
    p4 = plot(steps, beta_q_max, label="BetaZero", lw=2)
    plot!(p4, steps, gamma_q_max, label="GammaZero", lw=2)
    xlabel!(p4, "Step")
    ylabel!(p4, "Max Q-value")
    title!(p4, "Q-value Estimates")
    
    # Value prediction error
    beta_errors = abs.(comp_data.beta_values .- comp_data.returns[1:n_steps])
    gamma_errors = abs.(comp_data.gamma_values .- comp_data.returns[1:n_steps])
    
    p5 = plot(steps, beta_errors, label="BetaZero", lw=2)
    plot!(p5, steps, gamma_errors, label="GammaZero", lw=2)
    xlabel!(p5, "Step")
    ylabel!(p5, "Absolute Error")
    title!(p5, "Value Prediction Error")
    
    # Summary statistics bar plot
    categories = ["Value MAE", "Value Corr", "Action Agreement", "Q Corr"]
    beta_stats = [results[:beta_value_mae], results[:beta_value_corr], 
                  results[:action_agreement], results[:q_value_correlation]]
    gamma_stats = [results[:gamma_value_mae], results[:gamma_value_corr],
                   results[:action_agreement], results[:q_value_correlation]]
    
    p6 = groupedbar(categories, [beta_stats gamma_stats], 
                    label=["BetaZero" "GammaZero"],
                    ylabel="Score", title="Performance Metrics")
    
    # Combine all plots
    final_plot = plot(p1, p2, p3, p4, p5, p6, layout=(3,2), size=(1200, 900))
    
    return final_plot
end

"""
Run full comparative analysis between BetaZero and GammaZero
"""
function run_full_comparison(pomdp, beta_solver, beta_surrogate, 
                            gamma_policy, gamma_model, gamma_converter,
                            updater; n_episodes=10, verbose=true)
    
    all_results = []
    all_comp_data = []
    
    # Setup BetaZero planner
    fill_bmdp!(beta_solver)
    attach_surrogate!(beta_solver, beta_surrogate)
    beta_planner = solve(beta_solver.mcts_solver, beta_solver.bmdp)
    
    println("Running comparative analysis...")
    println("="^50)
    
    for ep in 1:n_episodes
        if verbose
            println("\nEpisode $ep/$n_episodes")
        end
        
        # Random initial state
        s0 = rand(initialstate(pomdp))
        b0 = initialize_belief(updater, initialstate(pomdp))
        
        # Run with BetaZero leading
        comp_data_beta, return_beta = run_comparative_episode(
            pomdp, beta_planner, gamma_model, gamma_converter,
            updater, b0, s0, verbose=false
        )
        
        # Run with GammaZero leading (optional)
        comp_data_gamma, return_gamma = run_reverse_comparative_episode(
            pomdp, gamma_policy, beta_solver, beta_surrogate,
            updater, b0, s0, verbose=false
        )
        
        # Analyze episode
        results_beta = analyze_comparison(comp_data_beta, plot_results=false)
        results_gamma = analyze_comparison(comp_data_gamma, plot_results=false)
        
        push!(all_results, (beta_lead=results_beta, gamma_lead=results_gamma,
                           beta_return=return_beta, gamma_return=return_gamma))
        push!(all_comp_data, (beta_lead=comp_data_beta, gamma_lead=comp_data_gamma))
        
        if verbose
            println("  Beta leads: Return = $(round(return_beta, digits=3))")
            println("  Gamma leads: Return = $(round(return_gamma, digits=3))")
            println("  Value MAE - Beta: $(round(results_beta[:beta_value_mae], digits=3)), " *
                   "Gamma: $(round(results_beta[:gamma_value_mae], digits=3))")
            println("  Action Agreement: $(round(results_beta[:action_agreement]*100, digits=1))%")
        end
    end
    
    # Aggregate results
    println("\n" * "="^50)
    println("AGGREGATE RESULTS ($n_episodes episodes)")
    println("="^50)
    
    beta_returns = [r.beta_return for r in all_results]
    gamma_returns = [r.gamma_return for r in all_results]
    
    println("\nReturns when Beta leads:")
    println("  Mean: $(round(mean(beta_returns), digits=3)) ± $(round(std(beta_returns)/sqrt(n_episodes), digits=3))")
    
    println("\nReturns when Gamma leads:")
    println("  Mean: $(round(mean(gamma_returns), digits=3)) ± $(round(std(gamma_returns)/sqrt(n_episodes), digits=3))")
    
    # Average metrics
    avg_beta_mae = mean([r.beta_lead[:beta_value_mae] for r in all_results])
    avg_gamma_mae = mean([r.beta_lead[:gamma_value_mae] for r in all_results])
    avg_agreement = mean([r.beta_lead[:action_agreement] for r in all_results])
    avg_policy_kl = mean([r.beta_lead[:mean_policy_kl] for r in all_results])
    
    println("\nValue Prediction MAE:")
    println("  BetaZero: $(round(avg_beta_mae, digits=3))")
    println("  GammaZero: $(round(avg_gamma_mae, digits=3))")
    
    println("\nPolicy Metrics:")
    println("  Action Agreement: $(round(avg_agreement*100, digits=1))%")
    println("  Mean KL Divergence: $(round(avg_policy_kl, digits=3))")
    
    # Create aggregate visualization
    if n_episodes > 0
        sample_data = all_comp_data[1].beta_lead
        sample_results = all_results[1].beta_lead
        final_plot = create_comparison_plots(sample_data, sample_results)
        display(final_plot)
    end
    
    return all_results, all_comp_data
end

# Helper function to compute tree depth
function compute_tree_depth(tree, node_idx, depth=0, max_depth=20)
    if depth >= max_depth
        return depth
    end
    
    if !haskey(tree.children, node_idx) || isempty(tree.children[node_idx])
        return depth
    end
    
    max_child_depth = depth
    for child_idx in tree.children[node_idx]
        if haskey(tree.transitions, child_idx)
            for (next_node, _) in tree.transitions[child_idx]
                child_depth = compute_tree_depth(tree, next_node, depth + 1, max_depth)
                max_child_depth = max(max_child_depth, child_depth)
            end
        end
    end
    
    return max_child_depth
end

# Helper for policy lookup from neural network
function policy_lookup(surrogate, belief, action_space)
    # Extract policy from neural network
    input = input_representation(belief)
    output = surrogate(input)
    
    # Assuming output format is [value, policy...]
    policy_logits = output[2:end]
    policy = softmax(policy_logits)
    
    return policy
end

# Helper for value lookup
function value_lookup(surrogate, belief)
    input = input_representation(belief)
    output = surrogate(input)
    return output[1]  # First element is value
end

# Advantage estimation (simplified)
function advantage_estimate(surrogate, belief, action)
    # This is a simplified version - you may need to adapt based on your actual implementation
    value = value_lookup(surrogate, belief)
    return 0.0  # Placeholder - implement actual advantage computation
end

# Example usage:
#
# results, comp_data = run_full_comparison(
#     pomdp, beta_solver, beta_surrogate,
#     gamma_policy, gamma_model, gamma_converter,
#     updater,
#     n_episodes=20,
#     verbose=true
# )