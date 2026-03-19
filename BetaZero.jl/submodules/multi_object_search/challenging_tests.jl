using MultiObjectSearch
using POMDPs
using POMDPSimulators
using Random
using Statistics
using DataFrames
using BasicPOMCP
using POMCPOW
using Printf

include("test_all_components.jl")

"""
Comprehensive test suite with varying difficulty levels
Tests POMCP's ability to handle:
- Large state spaces
- Limited sensor range
- Sensor noise
- Many objects
- Obstacles
"""

struct TestConfig
    name::String
    map_size::Tuple{Int,Int}
    n_objects::Int
    n_obstacles::Int
    sensor_range::Float64
    epsilon::Float64  # Sensor accuracy (1.0 = perfect, 0.5 = very noisy)
    max_steps::Int
    description::String
end

# Define test scenarios from easy to very hard
function get_test_scenarios()
    return [
        # EASY: Small map, few objects, good sensor
        TestConfig(
            "Easy",
            (5, 5),
            2,
            1,
            3.0,
            1.0,
            50,
            "Small map, 2 objects, perfect sensor, good range"
        ),
        
        # MEDIUM: Larger map, limited sensor range
        TestConfig(
            "Medium-Limited-Range",
            (10, 10),
            3,
            3,
            2.0,  # Limited range (was 3.0)
            1.0,
            100,
            "Medium map, 3 objects, perfect sensor, LIMITED range"
        ),
        
        # MEDIUM: Noisy sensor
        TestConfig(
            "Medium-Noisy-Sensor",
            (10, 10),
            3,
            3,
            3.0,
            0.85,  # 85% accuracy - some false negatives
            100,
            "Medium map, 3 objects, NOISY sensor (85% accuracy)"
        ),
        
        # HARD: Large map, many objects
        TestConfig(
            "Hard-Many-Objects",
            (15, 15),
            6,
            5,
            2.5,
            0.9,
            150,
            "Large map, 6 objects, slightly noisy sensor, medium range"
        ),
        
        # HARD: Very limited sensor range
        TestConfig(
            "Hard-Tiny-Range",
            (12, 12),
            4,
            4,
            1.5,  # Very small range - only adjacent cells
            1.0,
            150,
            "Medium-large map, 4 objects, VERY limited sensor range (1.5)"
        ),
        
        # VERY HARD: Large map, many objects, limited range, noisy
        TestConfig(
            "Very-Hard",
            (20, 20),
            8,
            8,
            2.0,
            0.8,  # 80% accuracy
            200,
            "Large map, 8 objects, noisy sensor, limited range"
        ),
        
        # EXTREME: Paper-like scenario
        TestConfig(
            "Extreme-Paper-Like",
            (30, 30),
            10,
            12,
            3.0,
            0.95,
            300,
            "Very large map, 10 objects, slightly noisy, obstacles"
        ),
    ]
end

"""
Run a single test scenario and return detailed results
"""
function run_scenario_test(config::TestConfig, solver, solver_name; n_trials=10, seed=42)
    println("\n" * "="^70)
    println("SCENARIO: $(config.name)")
    println("="^70)
    println("Description: $(config.description)")
    println("Map: $(config.map_size), Objects: $(config.n_objects), Obstacles: $(config.n_obstacles)")
    println("Sensor: range=$(config.sensor_range), accuracy=$(config.epsilon)")
    println()
    
    # Create POMDP
    rng = MersenneTwister(seed)
    pomdp = MOSPOMDP(
        config.map_size,
        config.n_objects,
        config.n_obstacles,
        rng
    )
    
    # Update sensor parameters
    pomdp = MOSPOMDP(
        map_size = config.map_size,
        robot_init_pos = MOSPos2D(pomdp.robot_init_state.pose[1], pomdp.robot_init_state.pose[2]),
        #target_positions = [obj.pose for obj in pomdp.target_objects],
        target_positions = collect([obj.pose for obj in pomdp.target_objects]),
        #obstacle_positions = [obs.pose for obs in pomdp.obstacles],
        obstacle_positions = collect([obs.pose for obs in pomdp.obstacles]),
        sensor_range = config.sensor_range,
        epsilon = config.epsilon,
        find_reward = 1000.0,
        false_find_penalty = -1000.0,
        move_cost = -1.0,
        look_cost = -1.0,
        discount_factor = 0.95
    )
    
    # Solve
    policy = solve(solver, pomdp)
    updater = MOSParticleFilter(pomdp, 1000, rng=MersenneTwister(seed))
    
    # Run trials
    results = Dict(
        "rewards" => Float64[],
        "steps" => Int[],
        "found" => Int[],
        "wasted_looks" => Int[],
        "redundant_searches" => Int[],
        "success" => Bool[]
    )
    
    for trial in 1:n_trials
        sim = HistoryRecorder(max_steps=config.max_steps, rng=MersenneTwister(seed + trial))
        hist = simulate(sim, pomdp, policy, updater)
        
        # Analyze episode
        metrics = analyze_episode(hist, pomdp)
        
        push!(results["rewards"], metrics.discounted_reward)
        push!(results["steps"], metrics.num_steps)
        push!(results["found"], metrics.objects_found)
        push!(results["wasted_looks"], metrics.wasted_looks)
        push!(results["redundant_searches"], metrics.redundant_searches)
        push!(results["success"], metrics.objects_found == config.n_objects)
        
        if trial <= 3
            println("Trial $trial: reward=$(round(metrics.discounted_reward, digits=1)), " *
                   "found=$(metrics.objects_found)/$(config.n_objects), " *
                   "steps=$(metrics.num_steps)")
        end
    end
    
    # Summary statistics
    println("\n--- Results for $(config.name) ---")
    println("Success Rate: $(sum(results["success"])/n_trials * 100)% ($(sum(results["success"]))/$n_trials)")
    println("Average Reward: $(round(mean(results["rewards"]), digits=1)) ± $(round(std(results["rewards"]), digits=1))")
    println("Average Steps: $(round(mean(results["steps"]), digits=1)) ± $(round(std(results["steps"]), digits=1))")
    println("Average Found: $(round(mean(results["found"]), digits=1))/$(config.n_objects)")
    println("Wasted LOOKs: $(round(mean(results["wasted_looks"]), digits=1))")
    println("Redundant Searches: $(round(mean(results["redundant_searches"]), digits=1))")
    
    return results
end

"""
Run comprehensive test suite across all difficulty levels
"""
function run_comprehensive_difficulty_tests(; n_trials=10, seed=42)
    scenarios = get_test_scenarios()
    
    println("\n" * "═"^70)
    println("COMPREHENSIVE POMCP DIFFICULTY TEST SUITE")
    println("═"^70)
    println("Testing $(length(scenarios)) scenarios with increasing difficulty")
    println("Trials per scenario: $n_trials")
    println()
    
    # Test different solver configurations
    solver_configs = [
        (
            "POMCP-1K",
            POMCPSolver(tree_queries=1000, c=100.0, max_depth=50, rng=MersenneTwister(seed))
        ),
        (
            "POMCP-5K",
            POMCPSolver(tree_queries=5000, c=100.0, max_depth=50, rng=MersenneTwister(seed))
        ),
        (
            "POMCPOW-2K",
            POMCPOWSolver(tree_queries=2000, criterion=MaxUCB(100.0), max_depth=50, rng=MersenneTwister(seed))
        ),
    ]
    
    all_results = Dict()
    
    for (solver_name, solver) in solver_configs
        println("\n" * "█"^70)
        println("TESTING: $solver_name")
        println("█"^70)
        
        solver_results = Dict()
        
        for config in scenarios
            results = run_scenario_test(config, solver, solver_name, n_trials=n_trials, seed=seed)
            solver_results[config.name] = results
        end
        
        all_results[solver_name] = solver_results
    end
    
    # Generate comparison table
    print_comparison_table(all_results, scenarios)
    
    return all_results
end

"""
Print comparison table across all scenarios and solvers
"""
function print_comparison_table(all_results, scenarios)
    println("\n\n" * "═"^70)
    println("PERFORMANCE COMPARISON TABLE")
    println("═"^70)
    println()
    
    # Header
    println("Scenario".ljust(25) * " | " * join([name.ljust(15) for (name, _) in all_results], " | "))
    println("─"^70)
    
    # Success rates
    println("\n--- Success Rate (%) ---")
    for scenario in scenarios
        row = scenario.name.ljust(25) * " | "
        for (solver_name, solver_results) in all_results
            success_rate = sum(solver_results[scenario.name]["success"]) / length(solver_results[scenario.name]["success"]) * 100
            row *= @sprintf("%.1f%%", success_rate).ljust(15) * " | "
        end
        println(row)
    end
    
    # Average rewards
    println("\n--- Average Reward ---")
    for scenario in scenarios
        row = scenario.name.ljust(25) * " | "
        for (solver_name, solver_results) in all_results
            avg_reward = mean(solver_results[scenario.name]["rewards"])
            row *= @sprintf("%.0f", avg_reward).ljust(15) * " | "
        end
        println(row)
    end
    
    # Average steps
    println("\n--- Average Steps ---")
    for scenario in scenarios
        row = scenario.name.ljust(25) * " | "
        for (solver_name, solver_results) in all_results
            avg_steps = mean(solver_results[scenario.name]["steps"])
            row *= @sprintf("%.1f", avg_steps).ljust(15) * " | "
        end
        println(row)
    end
    
    # Average objects found
    println("\n--- Average Objects Found ---")
    for scenario in scenarios
        row = scenario.name.ljust(25) * " | "
        for (solver_name, solver_results) in all_results
            avg_found = mean(solver_results[scenario.name]["found"])
            total = scenario.n_objects
            row *= @sprintf("%.1f/%d", avg_found, total).ljust(15) * " | "
        end
        println(row)
    end
end

"""
Test sensor range impact specifically
"""
function test_sensor_range_impact(; map_size=(15,15), n_objects=5, n_trials=10)
    println("\n" * "═"^70)
    println("SENSOR RANGE IMPACT ANALYSIS")
    println("═"^70)
    println("Fixed: map=$(map_size), objects=$n_objects")
    println("Varying: sensor_range from 1.0 to 5.0")
    println()
    
    ranges = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    
    solver = POMCPSolver(tree_queries=2000, c=100.0, max_depth=50, rng=MersenneTwister(42))
    
    results_by_range = Dict()
    
    for sensor_range in ranges
        println("\n--- Sensor Range: $sensor_range ---")
        
        pomdp = MOSPOMDP(
            map_size = map_size,
            robot_init_pos = MOSPos2D(1, 1),
            target_positions = [MOSPos2D(rand(1:map_size[1]), rand(1:map_size[2])) for _ in 1:n_objects],
            sensor_range = sensor_range,
            epsilon = 1.0
        )
        
        policy = solve(solver, pomdp)
        updater = MOSParticleFilter(pomdp, 1000)
        
        successes = 0
        rewards = Float64[]
        steps = Int[]
        
        for trial in 1:n_trials
            sim = HistoryRecorder(max_steps=150, rng=MersenneTwister(trial))
            hist = simulate(sim, pomdp, policy, updater)
            
            final_sp = hist[end][:sp]
            found = length(final_sp.robot_state.objects_found)
            
            push!(rewards, discounted_reward(hist))
            push!(steps, length(hist))
            
            if found == n_objects
                successes += 1
            end
        end
        
        results_by_range[sensor_range] = Dict(
            "success_rate" => successes / n_trials,
            "avg_reward" => mean(rewards),
            "avg_steps" => mean(steps)
        )
        
        println("Success: $(successes)/$n_trials, Reward: $(round(mean(rewards), digits=1)), Steps: $(round(mean(steps), digits=1))")
    end
    
    # Plot-style summary
    println("\n--- Summary ---")
    println("Range | Success% | Avg Reward | Avg Steps")
    println("─"^50)
    for sensor_range in ranges
        res = results_by_range[sensor_range]
        @printf("%.1f   | %6.1f%% | %10.0f | %9.1f\n", 
                sensor_range, 
                res["success_rate"] * 100, 
                res["avg_reward"], 
                res["avg_steps"])
    end
    
    return results_by_range
end

"""
Test noise impact specifically
"""
function test_noise_impact(; map_size=(12,12), n_objects=4, n_trials=10)
    println("\n" * "═"^70)
    println("SENSOR NOISE IMPACT ANALYSIS")
    println("═"^70)
    println("Fixed: map=$(map_size), objects=$n_objects, range=2.5")
    println("Varying: epsilon (accuracy) from 0.5 to 1.0")
    println()
    
    epsilons = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
    
    solver = POMCPSolver(tree_queries=2000, c=100.0, max_depth=50, rng=MersenneTwister(42))
    
    results_by_epsilon = Dict()
    
    for eps in epsilons
        println("\n--- Epsilon (accuracy): $eps ---")
        
        pomdp = MOSPOMDP(
            map_size = map_size,
            robot_init_pos = MOSPos2D(1, 1),
            target_positions = [MOSPos2D(rand(1:map_size[1]), rand(1:map_size[2])) for _ in 1:n_objects],
            sensor_range = 2.5,
            epsilon = eps
        )
        
        policy = solve(solver, pomdp)
        updater = MOSParticleFilter(pomdp, 1000)
        
        successes = 0
        rewards = Float64[]
        steps = Int[]
        
        for trial in 1:n_trials
            sim = HistoryRecorder(max_steps=150, rng=MersenneTwister(trial))
            hist = simulate(sim, pomdp, policy, updater)
            
            final_sp = hist[end][:sp]
            found = length(final_sp.robot_state.objects_found)
            
            push!(rewards, discounted_reward(hist))
            push!(steps, length(hist))
            
            if found == n_objects
                successes += 1
            end
        end
        
        results_by_epsilon[eps] = Dict(
            "success_rate" => successes / n_trials,
            "avg_reward" => mean(rewards),
            "avg_steps" => mean(steps)
        )
        
        println("Success: $(successes)/$n_trials, Reward: $(round(mean(rewards), digits=1)), Steps: $(round(mean(steps), digits=1))")
    end
    
    # Summary
    println("\n--- Summary ---")
    println("Epsilon | Success% | Avg Reward | Avg Steps")
    println("─"^50)
    for eps in epsilons
        res = results_by_epsilon[eps]
        @printf("%.2f    | %6.1f%% | %10.0f | %9.1f\n", 
                eps, 
                res["success_rate"] * 100, 
                res["avg_reward"], 
                res["avg_steps"])
    end
    
    return results_by_epsilon
end

# Example usage:
println("Running comprehensive difficulty tests...")
results = run_comprehensive_difficulty_tests(n_trials=10)

println("\n\nRunning sensor range analysis...")
range_results = test_sensor_range_impact(n_trials=10)

println("\n\nRunning sensor noise analysis...")
noise_results = test_noise_impact(n_trials=10)