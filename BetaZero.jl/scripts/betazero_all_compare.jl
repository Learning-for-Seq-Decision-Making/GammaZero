using BetaZero, Statistics, POMDPs
using StatsBase

# Setup
include("launch_lightdark.jl")
include("solver_lightdark.jl")
policy = BetaZero.load_policy("policy_lightdark.bson")

# Helper function for evaluation
function evaluate_mode(pomdp, solver, surrogate, mode_name;
                      use_raw_policy=false, use_raw_value=false, n_obs=5)
    solver_copy = deepcopy(solver)
    solver_copy.params.use_raw_policy_network = use_raw_policy
    solver_copy.params.use_raw_value_network = use_raw_value
    solver_copy.params.raw_value_network_n_obs = n_obs
    solver_copy.verbose = false # Reduce output
    
    println("Evaluating: $mode_name")
    data, metrics = BetaZero.generate_data(
        pomdp, solver_copy, surrogate;
        inner_iter=100,
        holdout_criteria=true # Deterministic evaluation
    )
    
    returns = data.G
    accuracies = [m.accuracy for m in metrics]
    μ_r = mean(returns)
    se_r = std(returns)/sqrt(length(returns))
    μ_a = mean(accuracies)
    se_a = std(accuracies)/sqrt(length(accuracies))
    
    println("  Returns: $μ_r ± $se_r")
    println("  Accuracy: $μ_a ± $se_a")
    println()
    
    return (returns=returns, accuracies=accuracies,
            mean_return=μ_r, mean_accuracy=μ_a)
end

# Function to create solver with cache settings
function create_cache_solver(base_solver, use_cache, selection_mode, weight=0.5)
    solver_copy = deepcopy(base_solver)
    
    # Update cache settings
    solver_copy.use_value_cache = use_cache
    solver_copy.belief_selection_mode = selection_mode
    solver_copy.belief_value_weight = weight
    
    # Update the MCTS solver with new cache settings
    solver_copy.mcts_solver = PUCTSolver(
        n_iterations=1000,
        check_repeat_action=true,
        exploration_constant=1.0,
        k_action=2.0,
        alpha_action=0.25,
        k_state=2.0,
        alpha_state=0.1,
        tree_in_info=false,
        counts_in_info=true,
        show_progress=false,
        final_criterion=MaxZQN(zq=1, zn=1),
        estimate_value=(bmdp,b,d)->0.0,
        use_value_cache=solver_copy.use_value_cache,
        belief_selection_mode=solver_copy.belief_selection_mode,
        belief_value_weight=solver_copy.belief_value_weight
    )
    
    return solver_copy
end

# Create different solver configurations
solvers = Dict()

# 1. Original solver (no caching, random selection)
solvers["baseline"] = create_cache_solver(solver, false, :random, 0.5)

# 2. Cache with value-only selection (weight=1.0)
solvers["cache_value_only"] = create_cache_solver(solver, true, :combined, 1.0)

# 3. Cache with count-only selection (weight=0.0) 
solvers["cache_count_only"] = create_cache_solver(solver, true, :combined, 0.0)

# 4. Cache with balanced selection (weight=0.5)
solvers["cache_balanced"] = create_cache_solver(solver, true, :combined, 0.5)

# Run experiments for each solver configuration
all_results = Dict()

for (solver_name, test_solver) in solvers
    println("="^60)
    println("TESTING SOLVER: $solver_name")
    println("  Cache enabled: $(test_solver.use_value_cache)")
    println("  Selection mode: $(test_solver.belief_selection_mode)")
    println("  Value weight: $(test_solver.belief_value_weight)")
    println("="^60)
    
    results = Dict()
    
    # 1. Full BetaZero (default)
    results["BetaZero"] = evaluate_mode(
        pomdp, test_solver, policy.surrogate,
        "BetaZero (MCTS + Networks)"
    )
    
    #=
    # 2. Raw Policy
    results["RawPolicy"] = evaluate_mode(
        pomdp, test_solver, policy.surrogate,
        "Raw Policy Network",
        use_raw_policy=true
    )
    
    # 3. Raw Value (with different n_obs settings)
    n_obs_list = [1, 5] # Reduced for quicker testing
    for n_obs in n_obs_list
        results["RawValue_$n_obs"] = evaluate_mode(
            pomdp, test_solver, policy.surrogate,
            "Raw Value Network (n_obs=$n_obs)",
            use_raw_value=true, n_obs=n_obs
        )
    end
    =#
    
    # Store results for this solver
    all_results[solver_name] = results
    
    # Summary for this solver with timing
    #=
    println("-"^40)
    println("SUMMARY FOR $solver_name")
    println("  Total time: $(round(solver_total_time, digits=2)) seconds")
    println("-"^40)
    for (name, res) in results
        timing = solver_timings[name]
        println("$name: Return=$(round(res.mean_return, digits=3)), Accuracy=$(round(res.mean_accuracy, digits=3)) [$(round(timing, digits=2))s]")
    end
    println("  Profile saved to: $solver_profile_file")
    println()
    =#
end

exit()

# Calculate total experiment time
total_experiment_time = time() - total_start_time

# Timing summary
println("="^80)
println("TIMING SUMMARY")
println("="^80)
println("Total experiment time: $(round(total_experiment_time, digits=2)) seconds ($(round(total_experiment_time/60, digits=2)) minutes)")
println()

println("Time breakdown by solver:")
for (solver_name, timings) in timing_results
    total_solver_time = timings["TOTAL"]
    println("$solver_name: $(round(total_solver_time, digits=2))s ($(round(total_solver_time/total_experiment_time*100, digits=1))%)")
    for (mode, time_val) in timings
        if mode != "TOTAL"
            println("  $mode: $(round(time_val, digits=2))s")
        end
    end
end

println("\nAverage time per mode across all solvers:")
mode_times = Dict()
modes = ["BetaZero", "RawPolicy", "RawValue_1", "RawValue_5"]
for mode in modes
    times = [timing_results[solver][mode] for solver in keys(timing_results) if haskey(timing_results[solver], mode)]
    if !isempty(times)
        mode_times[mode] = (mean=mean(times), std=std(times))
        println("$mode: $(round(mode_times[mode].mean, digits=2)) ± $(round(mode_times[mode].std, digits=2))s")
    end
end

# Performance vs. Time analysis
println("\nPERFORMANCE vs. TIME ANALYSIS:")
for mode in modes
    println("\n$mode mode:")
    solver_performance = []
    for solver_name in keys(all_results)
        if haskey(all_results[solver_name], mode) && haskey(timing_results[solver_name], mode)
            perf = all_results[solver_name][mode].mean_return
            time_taken = timing_results[solver_name][mode]
            efficiency = perf / time_taken  # Return per second
            push!(solver_performance, (solver=solver_name, performance=perf, time=time_taken, efficiency=efficiency))
        end
    end
    
    # Sort by efficiency (performance per time)
    sort!(solver_performance, by=x->x.efficiency, rev=true)
    
    println("  Efficiency ranking (return per second):")
    for (i, sp) in enumerate(solver_performance)
        println("    $i. $(sp.solver): $(round(sp.efficiency, digits=4)) ($(round(sp.performance, digits=3)) return in $(round(sp.time, digits=2))s)")
    end
end

# Final comprehensive comparison
println("="^80)
println("COMPREHENSIVE COMPARISON ACROSS ALL SOLVER CONFIGURATIONS")
println("="^80)

# Create comparison table
modes = ["BetaZero" ]
solver_names = ["baseline", "cache_value_only", "cache_count_only", "cache_balanced"]

println("\nRETURNS COMPARISON:")
println("Mode".ljust(15), [name.ljust(18) for name in solver_names]...)
for mode in modes
    print(mode.ljust(15))
    for solver_name in solver_names
        if haskey(all_results[solver_name], mode)
            val = round(all_results[solver_name][mode].mean_return, digits=3)
            print("$val".ljust(18))
        else
            print("N/A".ljust(18))
        end
    end
    println()
end

println("\nACCURACY COMPARISON:")
println("Mode".ljust(15), [name.ljust(18) for name in solver_names]...)
for mode in modes
    print(mode.ljust(15))
    for solver_name in solver_names
        if haskey(all_results[solver_name], mode)
            val = round(all_results[solver_name][mode].mean_accuracy, digits=3)
            print("$val".ljust(18))
        else
            print("N/A".ljust(18))
        end
    end
    println()
end

# Find best performing configurations
println("\nBEST PERFORMING CONFIGURATIONS:")
for mode in modes
    best_return = -Inf
    best_accuracy = -Inf
    best_return_solver = ""
    best_accuracy_solver = ""
    
    for solver_name in solver_names
        if haskey(all_results[solver_name], mode)
            ret = all_results[solver_name][mode].mean_return
            acc = all_results[solver_name][mode].mean_accuracy
            if ret > best_return
                best_return = ret
                best_return_solver = solver_name
            end
            if acc > best_accuracy
                best_accuracy = acc
                best_accuracy_solver = solver_name
            end
        end
    end
    
    println("$mode:")
    println("  Best Return: $best_return_solver ($(round(best_return, digits=3)))")
    println("  Best Accuracy: $best_accuracy_solver ($(round(best_accuracy, digits=3)))")
end

println("\nExperiment completed!")