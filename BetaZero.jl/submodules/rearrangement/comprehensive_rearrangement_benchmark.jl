# comprehensive_rearrangement_benchmark.jl
# Comprehensive benchmarking for rearrangement domain
# Tests how far POMCP and OO-POMCP can scale and compares performance

using Rearrangement
using MultiObjectSearch: MOSPos2D, MOSPos
using POMDPs
using POMDPSimulators
using BasicPOMCP
using Random
using Statistics
using StaticArrays
using ParticleFilters
using Printf
using DataFrames
using CSV
using Dates

  include("../multi_object_search/src/factored_belief_updater.jl")
  include("../multi_object_search/src/oo_pomcp_solver.jl")

# ============================================================================
# BENCHMARK CONFIGURATION
# ============================================================================

"""
Defines a benchmark scenario with specific difficulty characteristics.
"""
Base.@kwdef struct BenchmarkScenario
    name::String
    map_size::Tuple{Int,Int}
    n_objects::Int
    n_obstacles::Int
    max_capacity::Int
    sensor_type::Symbol  # :laser or :proximity
    sensor_range::Float64
    epsilon::Float64  # Detection accuracy
    
    # Spatial configuration
    objects_clustered::Bool = false  # Are objects close together?
    goals_clustered::Bool = false    # Are goals close together?
    obstacle_density::Float64 = 0.0  # 0.0 to 1.0
    
    # Description
    description::String = ""
end

"""
Solver configuration for benchmarking.
"""
Base.@kwdef struct SolverConfig
    name::String
    tree_queries::Int
    exploration_const::Float64
    max_depth::Int
    n_particles::Int = 1000
    max_time_per_action::Float64 = 10.0  # seconds
end

"""
Results from a single trial.
"""
Base.@kwdef mutable struct TrialResult
    success::Bool = false
    total_reward::Float64 = 0.0
    discounted_reward::Float64 = 0.0
    n_steps::Int = 0
    n_objects_placed::Int = 0
    
    # Efficiency metrics
    n_picks::Int = 0
    n_places::Int = 0
    n_looks::Int = 0
    n_moves::Int = 0
    n_rotations::Int = 0
    
    # Computational metrics
    total_planning_time::Float64 = 0.0
    avg_planning_time::Float64 = 0.0
    max_planning_time::Float64 = 0.0
    
    # Quality metrics
    wasted_actions::Int = 0  # Actions that didn't progress task
    revisited_cells::Int = 0
    path_efficiency::Float64 = 0.0  # Ratio of optimal to actual path length
    
    # Termination reason
    termination::String = "timeout"  # "success", "timeout", "failure"
end

"""
Aggregate results across multiple trials.
"""
Base.@kwdef struct AggregateResults
    scenario::BenchmarkScenario
    solver::SolverConfig
    n_trials::Int
    
    # Success metrics
    success_rate::Float64
    mean_reward::Float64
    std_reward::Float64
    mean_steps::Float64
    
    # Efficiency metrics
    mean_picks::Float64
    mean_places::Float64
    mean_looks::Float64
    
    # Computational metrics
    mean_planning_time::Float64
    total_compute_time::Float64
    
    # Raw trial data
    trials::Vector{TrialResult}
end

# ============================================================================
# PREDEFINED BENCHMARK SCENARIOS
# ============================================================================

"""
Generates a comprehensive suite of benchmark scenarios.
"""
function get_benchmark_suite()
    scenarios = BenchmarkScenario[]
    
    # ========== CATEGORY 1: SMALL - Proof of Concept ==========
    push!(scenarios, BenchmarkScenario(
        name = "tiny_2obj",
        description = "Tiny 5x5, 2 objects - Sanity check",
        map_size = (5, 5),
        n_objects = 2,
        n_obstacles = 0,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 3.0,
        epsilon = 1.0
    ))
    
    push!(scenarios, BenchmarkScenario(
        name = "small_3obj",
        description = "Small 8x8, 3 objects - Basic complexity",
        map_size = (8, 8),
        n_objects = 3,
        n_obstacles = 2,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 4.0,
        epsilon = 0.95
    ))
    
    # ========== CATEGORY 2: MEDIUM - Typical Cases ==========
    push!(scenarios, BenchmarkScenario(
        name = "medium_4obj",
        description = "Medium 12x12, 4 objects - Standard difficulty",
        map_size = (12, 12),
        n_objects = 4,
        n_obstacles = 4,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 5.0,
        epsilon = 0.9
    ))
    
    push!(scenarios, BenchmarkScenario(
        name = "medium_5obj_cap2",
        description = "Medium 12x12, 5 objects, capacity 2",
        map_size = (12, 12),
        n_objects = 5,
        n_obstacles = 3,
        max_capacity = 2,
        sensor_type = :laser,
        sensor_range = 6.0,
        epsilon = 0.9
    ))
    
    # ========== CATEGORY 3: LARGE - Challenging (Max 20x20) ==========
    push!(scenarios, BenchmarkScenario(
        name = "large_6obj",
        description = "Large 20x20, 6 objects - High complexity",
        map_size = (20, 20),
        n_objects = 6,
        n_obstacles = 8,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 7.0,
        epsilon = 0.85
    ))
    
    push!(scenarios, BenchmarkScenario(
        name = "large_8obj_cap2",
        description = "Large 20x20, 8 objects, capacity 2",
        map_size = (20, 20),
        n_objects = 8,
        n_obstacles = 10,
        max_capacity = 2,
        sensor_type = :laser,
        sensor_range = 8.0,
        epsilon = 0.85
    ))
    
    # ========== CATEGORY 4: SENSOR VARIATIONS ==========
    push!(scenarios, BenchmarkScenario(
        name = "medium_limited_sensor",
        description = "Medium with limited sensor range",
        map_size = (12, 12),
        n_objects = 4,
        n_obstacles = 4,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 3.0,  # Limited!
        epsilon = 0.9
    ))
    
    push!(scenarios, BenchmarkScenario(
        name = "medium_noisy_sensor",
        description = "Medium with noisy sensor",
        map_size = (12, 12),
        n_objects = 4,
        n_obstacles = 4,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 6.0,
        epsilon = 0.7  # Noisy!
    ))
    
    push!(scenarios, BenchmarkScenario(
        name = "medium_proximity",
        description = "Medium with proximity sensor",
        map_size = (12, 12),
        n_objects = 4,
        n_obstacles = 4,
        max_capacity = 1,
        sensor_type = :proximity,  # Different sensor!
        sensor_range = 5.0,
        epsilon = 0.9
    ))
    
    return scenarios
end

"""
Get standard solver configurations.
"""
function get_solver_configs()
    return [
        # Fast but lower quality
        SolverConfig(
            name = "POMCP_Fast",
            tree_queries = 500,  # Reduced from 1000
            exploration_const = 100.0,
            max_depth = 30,
            n_particles = 500
        ),
        
        # Medium quality
        SolverConfig(
            name = "POMCP_Medium",
            tree_queries = 2000,  # Reduced from 5000
            exploration_const = 500.0,
            max_depth = 40,  # Reduced from 50
            n_particles = 1000
        ),
        
        # High quality (for small problems)
        SolverConfig(
            name = "POMCP_High",
            tree_queries = 5000,  # Reduced from 20000
            exploration_const = 1000.0,
            max_depth = 50,  # Reduced from 75
            n_particles = 1000  # Reduced from 2000
        ),
    ]
end

# ============================================================================
# POMDP GENERATION WITH SPATIAL CONSTRAINTS
# ============================================================================

"""
Generate a RearrangePOMDP from a scenario with specified spatial properties.
"""
function generate_pomdp(scenario::BenchmarkScenario, seed::Int)
    rng = MersenneTwister(seed)
    
    map_w, map_h = scenario.map_size
    
    # Generate robot position (near center to avoid bias)
    center_w, center_h = map_w ÷ 2, map_h ÷ 2
    robot_pos = MOSPos2D(
        center_w + rand(rng, -2:2),
        center_h + rand(rng, -2:2)
    )
    
    # Generate obstacles
    obstacle_positions = MOSPos2D[]
    if scenario.n_obstacles > 0
        for _ in 1:scenario.n_obstacles
            pos = MOSPos2D(rand(rng, 1:map_w), rand(rng, 1:map_h))
            # Ensure not at robot position
            while pos == robot_pos || pos in obstacle_positions
                pos = MOSPos2D(rand(rng, 1:map_w), rand(rng, 1:map_h))
            end
            push!(obstacle_positions, pos)
        end
    end
    
    # Generate target positions
    target_positions = MOSPos2D[]
    if scenario.objects_clustered
        # Generate in a cluster
        cluster_center = MOSPos2D(
            rand(rng, map_w ÷ 4 : 3 * map_w ÷ 4),
            rand(rng, map_h ÷ 4 : 3 * map_h ÷ 4)
        )
        for _ in 1:scenario.n_objects
            pos = MOSPos2D(
                cluster_center[1] + rand(rng, -3:3),
                cluster_center[2] + rand(rng, -3:3)
            )
            pos = MOSPos2D(
                clamp(pos[1], 1, map_w),
                clamp(pos[2], 1, map_h)
            )
            while pos == robot_pos || pos in obstacle_positions || pos in target_positions
                pos = MOSPos2D(
                    cluster_center[1] + rand(rng, -3:3),
                    cluster_center[2] + rand(rng, -3:3)
                )
                pos = MOSPos2D(
                    clamp(pos[1], 1, map_w),
                    clamp(pos[2], 1, map_h)
                )
            end
            push!(target_positions, pos)
        end
    else
        # Generate randomly
        for _ in 1:scenario.n_objects
            pos = MOSPos2D(rand(rng, 1:map_w), rand(rng, 1:map_h))
            while pos == robot_pos || pos in obstacle_positions || pos in target_positions
                pos = MOSPos2D(rand(rng, 1:map_w), rand(rng, 1:map_h))
            end
            push!(target_positions, pos)
        end
    end
    
    # Generate goal positions
    goal_positions = MOSPos2D[]
    if scenario.goals_clustered
        cluster_center = MOSPos2D(
            rand(rng, map_w ÷ 4 : 3 * map_w ÷ 4),
            rand(rng, map_h ÷ 4 : 3 * map_h ÷ 4)
        )
        for _ in 1:scenario.n_objects
            pos = MOSPos2D(
                cluster_center[1] + rand(rng, -3:3),
                cluster_center[2] + rand(rng, -3:3)
            )
            pos = MOSPos2D(
                clamp(pos[1], 1, map_w),
                clamp(pos[2], 1, map_h)
            )
            while pos in target_positions || pos == robot_pos || 
                  pos in obstacle_positions || pos in goal_positions
                pos = MOSPos2D(
                    cluster_center[1] + rand(rng, -3:3),
                    cluster_center[2] + rand(rng, -3:3)
                )
                pos = MOSPos2D(
                    clamp(pos[1], 1, map_w),
                    clamp(pos[2], 1, map_h)
                )
            end
            push!(goal_positions, pos)
        end
    else
        for _ in 1:scenario.n_objects
            pos = MOSPos2D(rand(rng, 1:map_w), rand(rng, 1:map_h))
            while pos in target_positions || pos == robot_pos || 
                  pos in obstacle_positions || pos in goal_positions
                pos = MOSPos2D(rand(rng, 1:map_w), rand(rng, 1:map_h))
            end
            push!(goal_positions, pos)
        end
    end
    
    # Create POMDP
    return RearrangePOMDP(
        map_size = scenario.map_size,
        robot_init_pos = robot_pos,
        robot_init_theta = 0,
        target_positions = target_positions,
        goal_positions = goal_positions,
        obstacle_positions = obstacle_positions,
        sensor_type = scenario.sensor_type,
        sensor_range = scenario.sensor_range,
        epsilon = scenario.epsilon,
        max_capacity = scenario.max_capacity,
        discount_factor = 0.95,
        move_cost = -1.0,
        pick_cost = -5.0,
        place_cost = -5.0,
        goal_reward = 100.0,
        terminal_bonus = 500.0
    )
end

# ============================================================================
# RUNNING TRIALS
# ============================================================================

"""
Run a single trial with timing and detailed metrics.
"""
function run_single_trial(
    pomdp::RearrangePOMDP,
    policy,
    updater,
    scenario::BenchmarkScenario,
    max_steps::Int,
    seed::Int
)
    result = TrialResult()
    rng = MersenneTwister(seed)
    
    # Initialize
    s = rand(rng, initialstate(pomdp))
    b = POMDPs.initialize_belief(updater, initialstate(pomdp))
    
    visited_cells = Set{Tuple{Int,Int}}()
    discount = 1.0
    
    for step in 1:max_steps
        # Record visited cells
        robot_pos = (s.robot_state.pose[1], s.robot_state.pose[2])
        if robot_pos in visited_cells
            result.revisited_cells += 1
        end
        push!(visited_cells, robot_pos)
        
        # Plan action (with timing)
        t_start = time()
        a = action(policy, b)
        t_elapsed = time() - t_start
        
        result.total_planning_time += t_elapsed
        result.max_planning_time = max(result.max_planning_time, t_elapsed)
        
        # Check timeout
        if t_elapsed > 60.0  # 1 minute per action is too long
            result.termination = "timeout_planning"
            break
        end
        
        # Count action types
        if a == LOOK
            result.n_looks += 1
        elseif a == PICK
            result.n_picks += 1
        elseif a >= PLACE_ACTION(1) && a <= PLACE_ACTION(100)  # Place actions are integers in a range
            result.n_places += 1
        elseif a in [ROTATE_LEFT, ROTATE_RIGHT]
            result.n_rotations += 1
        else
            result.n_moves += 1
        end
        
        # Execute action
        sp = rand(rng, transition(pomdp, s, a))
        o = rand(rng, observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        result.total_reward += r
        result.discounted_reward += discount * r
        discount *= 0.95
        
        # Update belief
        b = update(updater, b, a, o)
        s = sp
        result.n_steps = step
        
        # Check termination
        if isterminal(pomdp, s)
            result.success = true
            result.termination = "success"
            result.n_objects_placed = length(pomdp.target_objects)
            break
        end
    end
    
    # Compute derived metrics
    if result.n_steps > 0
        result.avg_planning_time = result.total_planning_time / result.n_steps
    end
    
    # Count objects actually placed at goals
    result.n_objects_placed = count(
        obj.pose == obj.goal_pose for obj in s.object_states
    )
    
    if result.n_steps == max_steps && !result.success
        result.termination = "timeout_steps"
    end
    
    return result
end

"""
Run multiple trials for a scenario and solver combination.
"""
function run_benchmark(
    scenario::BenchmarkScenario,
    solver_config::SolverConfig,
    n_trials::Int = 5,  # Reduced from 10 for faster testing
    max_steps::Int = 200,  # Reduced from 300
    base_seed::Int = 42,
    verbose::Bool = true
)
    if verbose
        println("\n" * "="^80)
        println("Benchmarking: $(scenario.name) with $(solver_config.name)")
        println("="^80)
        println(scenario.description)
        println("Map: $(scenario.map_size), Objects: $(scenario.n_objects), " *
                "Obstacles: $(scenario.n_obstacles)")
    end
    
    trials = TrialResult[]
    
    for trial in 1:n_trials
        trial_seed = base_seed + trial * 1000
        
        # Generate POMDP
        pomdp = generate_pomdp(scenario, trial_seed)
        
        # Create solver and policy
        if contains(solver_config.name, "OO")
            # Use OO-POMCP (factored beliefs)
            solver = OO_POMCP_Solver(
                tree_queries = solver_config.tree_queries,
                c = solver_config.exploration_const,
                max_depth = solver_config.max_depth,
                rng = MersenneTwister(trial_seed)
            )
            policy = solve(solver, pomdp)
            updater = POMDPs.updater(policy)
        else
            solver = POMCPSolver(
                tree_queries = solver_config.tree_queries,
                c = solver_config.exploration_const,
                max_depth = solver_config.max_depth,
                rng = MersenneTwister(trial_seed)
            )
        end
        
        policy = solve(solver, pomdp)
        
        # Create updater (particle filter)
        particles = [rand(MersenneTwister(trial_seed + i), initialstate(pomdp)) 
                     for i in 1:solver_config.n_particles]
        updater = BootstrapFilter(pomdp, solver_config.n_particles, 
                                  MersenneTwister(trial_seed))
        
        # Run trial
        if verbose && trial <= 3
            println("\nTrial $trial:")
        end
        
        result = run_single_trial(
            pomdp, policy, updater, scenario, max_steps, trial_seed
        )
        
        push!(trials, result)
        
        if verbose && trial <= 3
            println("  Result: $(result.termination), " *
                   "Steps: $(result.n_steps), " *
                   "Reward: $(round(result.discounted_reward, digits=1)), " *
                   "Placed: $(result.n_objects_placed)/$(scenario.n_objects)")
        end
    end
    
    # Aggregate results
    success_rate = count(t -> t.success, trials) / n_trials
    mean_reward = mean(t -> t.discounted_reward, trials)
    std_reward = std([t.discounted_reward for t in trials])
    mean_steps = mean([t.n_steps for t in trials])
    mean_picks = mean([t.n_picks for t in trials])
    mean_places = mean([t.n_places for t in trials])
    mean_looks = mean([t.n_looks for t in trials])
    mean_planning = mean([t.avg_planning_time for t in trials])
    total_compute = sum(t -> t.total_planning_time, trials)
    
    aggregate = AggregateResults(
        scenario = scenario,
        solver = solver_config,
        n_trials = n_trials,
        success_rate = success_rate,
        mean_reward = mean_reward,
        std_reward = std_reward,
        mean_steps = mean_steps,
        mean_picks = mean_picks,
        mean_places = mean_places,
        mean_looks = mean_looks,
        mean_planning_time = mean_planning,
        total_compute_time = total_compute,
        trials = trials
    )
    
    if verbose
        print_aggregate_results(aggregate)
    end
    
    return aggregate
end

# ============================================================================
# RESULT ANALYSIS AND REPORTING
# ============================================================================

"""
Print aggregate results in a nice format.
"""
function print_aggregate_results(results::AggregateResults)
    println("\n" * "-"^80)
    println("RESULTS SUMMARY")
    println("-"^80)
    println(@sprintf("%-25s: %s", "Scenario", results.scenario.name))
    println(@sprintf("%-25s: %s", "Solver", results.solver.name))
    println(@sprintf("%-25s: %d", "Trials", results.n_trials))
    println()
    println("Performance Metrics:")
    println(@sprintf("  %-23s: %.1f%%", "Success Rate", results.success_rate * 100))
    println(@sprintf("  %-23s: %.1f ± %.1f", "Mean Reward", 
            results.mean_reward, results.std_reward))
    println(@sprintf("  %-23s: %.1f", "Mean Steps", results.mean_steps))
    println()
    println("Action Breakdown:")
    println(@sprintf("  %-23s: %.1f", "Mean Picks", results.mean_picks))
    println(@sprintf("  %-23s: %.1f", "Mean Places", results.mean_places))
    println(@sprintf("  %-23s: %.1f", "Mean Looks", results.mean_looks))
    println()
    println("Computational Cost:")
    println(@sprintf("  %-23s: %.3f s", "Mean Planning/Action", 
            results.mean_planning_time))
    println(@sprintf("  %-23s: %.1f s", "Total Compute Time", 
            results.total_compute_time))
    println("-"^80)
end

"""
Compare two solvers on the same scenario.
"""
function compare_solvers(
    scenario::BenchmarkScenario,
    solver1::SolverConfig,
    solver2::SolverConfig,
    n_trials::Int = 10
)
    println("\n" * "="^80)
    println("SOLVER COMPARISON")
    println("="^80)
    println("Scenario: $(scenario.name)")
    println()
    
    results1 = run_benchmark(scenario, solver1, n_trials, verbose=false)
    results2 = run_benchmark(scenario, solver2, n_trials, verbose=false)
    
    println("\n" * "="^80)
    println("COMPARISON RESULTS")
    println("="^80)
    
    # Create comparison table
    headers = ["Metric", solver1.name, solver2.name, "Difference"]
    rows = []
    
    push!(rows, [
        "Success Rate (%)",
        @sprintf("%.1f", results1.success_rate * 100),
        @sprintf("%.1f", results2.success_rate * 100),
        @sprintf("%+.1f", (results2.success_rate - results1.success_rate) * 100)
    ])
    
    push!(rows, [
        "Mean Reward",
        @sprintf("%.1f", results1.mean_reward),
        @sprintf("%.1f", results2.mean_reward),
        @sprintf("%+.1f", results2.mean_reward - results1.mean_reward)
    ])
    
    push!(rows, [
        "Mean Steps",
        @sprintf("%.1f", results1.mean_steps),
        @sprintf("%.1f", results2.mean_steps),
        @sprintf("%+.1f", results2.mean_steps - results1.mean_steps)
    ])
    
    push!(rows, [
        "Planning Time (s)",
        @sprintf("%.3f", results1.mean_planning_time),
        @sprintf("%.3f", results2.mean_planning_time),
        @sprintf("%+.3f", results2.mean_planning_time - results1.mean_planning_time)
    ])
    
    # Print table
    col_widths = [25, 20, 20, 15]
    
    println(@sprintf("%-25s | %-20s | %-20s | %-15s", headers...))
    println("-"^80)
    for row in rows
        println(@sprintf("%-25s | %-20s | %-20s | %-15s", row...))
    end
    
    println("\n" * "="^80)
    
    # Determine winner
    if results2.success_rate > results1.success_rate + 0.05
        println("Winner: $(solver2.name) (higher success rate)")
    elseif results1.success_rate > results2.success_rate + 0.05
        println("Winner: $(solver1.name) (higher success rate)")
    elseif results2.mean_reward > results1.mean_reward + 10.0
        println("Winner: $(solver2.name) (higher reward)")
    elseif results1.mean_reward > results2.mean_reward + 10.0
        println("Winner: $(solver1.name) (higher reward)")
    else
        println("Result: Tie (performance similar)")
    end
    println("="^80)
    
    return (results1, results2)
end

"""
Generate a CSV report of all benchmark results.
"""
function save_results_to_csv(all_results::Vector{AggregateResults}, filename::String)
    rows = []
    
    for result in all_results
        row = (
            scenario = result.scenario.name,
            solver = result.solver.name,
            map_size = "$(result.scenario.map_size[1])x$(result.scenario.map_size[2])",
            n_objects = result.scenario.n_objects,
            n_obstacles = result.scenario.n_obstacles,
            max_capacity = result.scenario.max_capacity,
            sensor_type = result.scenario.sensor_type,
            sensor_range = result.scenario.sensor_range,
            epsilon = result.scenario.epsilon,
            tree_queries = result.solver.tree_queries,
            success_rate = result.success_rate,
            mean_reward = result.mean_reward,
            std_reward = result.std_reward,
            mean_steps = result.mean_steps,
            mean_picks = result.mean_picks,
            mean_places = result.mean_places,
            mean_looks = result.mean_looks,
            mean_planning_time = result.mean_planning_time,
            total_compute_time = result.total_compute_time
        )
        push!(rows, row)
    end
    
    df = DataFrame(rows)
    CSV.write(filename, df)
    println("Results saved to: $filename")
end

# ============================================================================
# MAIN BENCHMARK RUNNERS
# ============================================================================

"""
Run comprehensive benchmark suite - tests all scenarios with all solvers.
"""
function run_comprehensive_benchmark(;
    n_trials::Int = 5,  # Reduced from 10 for faster testing
    max_steps::Int = 200,  # Reduced from 300
    output_dir::String = "benchmark_results"
)
    println("\n" * "="^80)
    println("COMPREHENSIVE REARRANGEMENT BENCHMARK")
    println("="^80)
    println("Timestamp: $(Dates.now())")
    println("Trials per scenario: $n_trials")
    println("Max steps per trial: $max_steps")
    println()
    
    # Create output directory
    mkpath(output_dir)
    
    # Get scenarios and solvers
    scenarios = get_benchmark_suite()
    solvers = get_solver_configs()
    
    println("Scenarios: $(length(scenarios))")
    println("Solvers: $(length(solvers))")
    println("Total experiments: $(length(scenarios) * length(solvers))")
    println()
    
    # Run all combinations
    all_results = AggregateResults[]
    
    for (i, scenario) in enumerate(scenarios)
        println("\n" * "█"^80)
        println("SCENARIO $i/$(length(scenarios)): $(scenario.name)")
        println("█"^80)
        
        for solver in solvers
            result = run_benchmark(scenario, solver, n_trials, max_steps, 42, true)
            push!(all_results, result)
        end
    end
    
    # Save results
    timestamp = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
    csv_file = joinpath(output_dir, "benchmark_results_$timestamp.csv")
    save_results_to_csv(all_results, csv_file)
    
    # Generate summary report
    generate_summary_report(all_results, output_dir, timestamp)
    
    println("\n" * "="^80)
    println("BENCHMARK COMPLETE!")
    println("="^80)
    println("Results saved to: $output_dir")
    
    return all_results
end

"""
Run scalability study - how far can each solver go?
"""
function run_scalability_study(;
    base_scenario::BenchmarkScenario = BenchmarkScenario(
        name = "scalability_test",
        description = "Testing scalability limits",
        map_size = (15, 15),  # Reduced from (10, 10) but still reasonable
        n_objects = 2,
        n_obstacles = 2,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 5.0,
        epsilon = 0.9
    ),
    object_counts = [2, 3, 4, 5, 6, 8],  # Max 8 objects
    n_trials::Int = 5
)
    println("\n" * "="^80)
    println("SCALABILITY STUDY")
    println("="^80)
    
    results_by_size = Dict()
    
    for n_obj in object_counts
        scenario = BenchmarkScenario(
            name = "scale_$(n_obj)obj",
            description = "Scalability test with $n_obj objects",
            map_size = base_scenario.map_size,
            n_objects = n_obj,
            n_obstacles = base_scenario.n_obstacles,
            max_capacity = base_scenario.max_capacity,
            sensor_type = base_scenario.sensor_type,
            sensor_range = base_scenario.sensor_range,
            epsilon = base_scenario.epsilon
        )
        
        println("\n" * "="^60)
        println("Testing with $n_obj objects")
        println("="^60)
        
        # Test with medium solver config
        solver = SolverConfig(
            name = "POMCP_Medium",
            tree_queries = 5000,
            exploration_const = 500.0,
            max_depth = 50,
            n_particles = 1000
        )
        
        result = run_benchmark(scenario, solver, n_trials, 300, 42, true)
        results_by_size[n_obj] = result
        
        # Stop if success rate drops below 20%
        if result.success_rate < 0.2
            println("\n⚠ Success rate too low (<20%), stopping scalability test")
            break
        end
    end
    
    # Print scalability summary
    println("\n" * "="^80)
    println("SCALABILITY SUMMARY")
    println("="^80)
    println(@sprintf("%-12s | %-15s | %-15s | %-15s", 
            "N Objects", "Success Rate", "Mean Reward", "Mean Steps"))
    println("-"^80)
    
    for n_obj in sort(collect(keys(results_by_size)))
        result = results_by_size[n_obj]
        println(@sprintf("%-12d | %14.1f%% | %15.1f | %15.1f",
                n_obj, result.success_rate * 100, 
                result.mean_reward, result.mean_steps))
    end
    
    return results_by_size
end

"""
Generate a summary report document.
"""
function generate_summary_report(results::Vector{AggregateResults}, 
                                 output_dir::String, timestamp::String)
    report_file = joinpath(output_dir, "summary_report_$timestamp.txt")
    
    open(report_file, "w") do io
        println(io, "="^80)
        println(io, "REARRANGEMENT DOMAIN BENCHMARK REPORT")
        println(io, "="^80)
        println(io, "Generated: $(Dates.now())")
        println(io, "Total Experiments: $(length(results))")
        println(io)
        
        # Group by scenario
        by_scenario = Dict{String, Vector{AggregateResults}}()
        for result in results
            scenario_name = result.scenario.name
            if !haskey(by_scenario, scenario_name)
                by_scenario[scenario_name] = AggregateResults[]
            end
            push!(by_scenario[scenario_name], result)
        end
        
        # Report each scenario
        for (scenario_name, scenario_results) in sort(collect(by_scenario))
            println(io, "\n" * "="^80)
            println(io, "SCENARIO: $scenario_name")
            println(io, "="^80)
            
            scenario = scenario_results[1].scenario
            println(io, scenario.description)
            println(io, "Map: $(scenario.map_size), Objects: $(scenario.n_objects), " *
                       "Obstacles: $(scenario.n_obstacles)")
            println(io)
            
            # Compare solvers
            println(io, @sprintf("%-20s | %-12s | %-15s | %-15s | %-12s",
                    "Solver", "Success %", "Mean Reward", "Mean Steps", "Planning (s)"))
            println(io, "-"^80)
            
            for result in scenario_results
                println(io, @sprintf("%-20s | %11.1f%% | %15.1f | %15.1f | %12.3f",
                        result.solver.name,
                        result.success_rate * 100,
                        result.mean_reward,
                        result.mean_steps,
                        result.mean_planning_time))
            end
        end
        
        # Overall statistics
        println(io, "\n" * "="^80)
        println(io, "OVERALL STATISTICS")
        println(io, "="^80)
        
        all_success = [r.success_rate for r in results]
        println(io, @sprintf("Mean Success Rate: %.1f%%", mean(all_success) * 100))
        println(io, @sprintf("Min Success Rate: %.1f%%", minimum(all_success) * 100))
        println(io, @sprintf("Max Success Rate: %.1f%%", maximum(all_success) * 100))
        
        all_rewards = [r.mean_reward for r in results]
        println(io, @sprintf("Mean Reward: %.1f", mean(all_rewards)))
        
        total_time = sum(r.total_compute_time for r in results)
        println(io, @sprintf("Total Compute Time: %.1f seconds (%.1f hours)", 
                total_time, total_time / 3600))
    end
    
    println("Summary report saved to: $report_file")
end

# ============================================================================
# QUICK START FUNCTIONS
# ============================================================================

"""
Quick test on small scenario.
"""
function quick_test()
    scenario = BenchmarkScenario(
        name = "quick_test",
        description = "Quick sanity check",
        map_size = (5, 5),
        n_objects = 2,
        n_obstacles = 1,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 3.0,
        epsilon = 1.0
    )
    
    solver = SolverConfig(
        name = "POMCP_Fast",
        tree_queries = 500,
        exploration_const = 100.0,
        max_depth = 20
    )
    
    #return run_benchmark(scenario, solver, 3, 50, 42, true)
    return run_benchmark(scenario, solver, 50, 100, 42, true)
end

"""
Compare POMCP vs OO-POMCP on a medium scenario.
"""
function compare_pomcp_oo_pomcp()
    scenarios = get_benchmark_suite()
    medium_scenario = scenarios[findfirst(s -> s.name == "medium_4obj", scenarios)]
    
    pomcp = SolverConfig(
        name = "POMCP_Medium",
        tree_queries = 5000,
        exploration_const = 500.0,
        max_depth = 50
    )
    
    oo_pomcp = SolverConfig(
        name = "OO_POMCP",
        tree_queries = 5000,
        exploration_const = 500.0,
        max_depth = 50
    )
    
    return compare_solvers(medium_scenario, pomcp, oo_pomcp, 10)
end

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

println("""
Comprehensive Rearrangement Benchmark Framework Loaded!

Quick Start:
    quick_test()                      # Fast sanity check
    compare_pomcp_oo_pomcp()          # Compare algorithms
    run_scalability_study()           # Test limits
    run_comprehensive_benchmark()     # Full suite (takes time!)

Custom Benchmark:
    scenarios = get_benchmark_suite()
    solvers = get_solver_configs()
    run_benchmark(scenarios[1], solvers[1], 10)
""")