# Comparison tests: POMCP vs OO-POMCP with CENTRALIZED CONFIG
# Easy parameter tuning for experiments

using MultiObjectSearch
using POMDPs
using POMDPSimulators
using Random
using Statistics
using BasicPOMCP
using POMCPOW
using Printf
using DataFrames
using ParticleFilters

include("src/factored_belief_updater.jl")
include("src/oo_pomcp_solver.jl")
include("test_all_components.jl")

# ============================================================================
# CENTRALIZED CONFIGURATION
# ============================================================================

"""
    ExperimentConfig
    
Centralized configuration for all experiments.
Modify these values to test different settings!
"""
Base.@kwdef struct ExperimentConfig
    # Environment parameters
    map_size::Tuple{Int,Int} = (30, 30)
    n_objects::Int = 2
    n_obstacles::Int = 2
    
    # Sensor parameters
    sensor_range::Float64 = 6.0        # ← KEY: Try 3.0, 6.0, 10.0, 15.0
    epsilon::Float64 = 0.95            # ← Detection accuracy (0.95 = 95%)
    sigma::Float64 = 0.01              # ← Position noise
    
    # Solver parameters
    tree_queries::Int = 10000          # ← Number of POMCP simulations
    exploration_const::Float64 = 1000.0 # ← UCB exploration (C parameter)
    max_depth::Int = 50                # ← Planning horizon
    discount_factor::Float64 = 0.95    # ← Discount γ
    
    # Simulation parameters
    max_steps::Int = 200               # ← Max episode length
    n_trials::Int = 10                 # ← Trials per experiment
    n_particles::Int = 1000            # ← Particles for POMCP
    
    # Other
    seed::Int = 42
    verbose::Bool = false              # ← Print debug info
end

# Quick presets for common scenarios
const QUICK_TEST = ExperimentConfig(
    map_size = (5, 5),
    n_objects = 2,
    n_obstacles = 1,
    sensor_range = 3.0,
    tree_queries = 500,
    max_steps = 50,
    n_trials = 5
)

const PAPER_SMALL = ExperimentConfig(
    map_size = (30, 30),
    n_objects = 2,
    n_obstacles = 2,
    sensor_range = 7.0,
    epsilon = 1.0,
    tree_queries = 20000,
    max_steps = 200,
    n_trials = 1,
    max_depth = 50,
    exploration_const = 1000.0,
)

const PAPER_LARGE = ExperimentConfig(
    map_size = (30, 30),
    n_objects = 8,
    n_obstacles = 8,
    sensor_range = 10.0,
    epsilon = 0.95,
    tree_queries = 10000,
    max_steps = 300,
    n_trials = 10
)

const FAST_DEBUG = ExperimentConfig(
    map_size = (10, 10),
    n_objects = 2,
    n_obstacles = 1,
    sensor_range = 5.0,
    tree_queries = 100,
    max_steps = 50,
    n_trials = 3,
    verbose = true
)

# ============================================================================
# MAIN COMPARISON FUNCTION (uses config)
# ============================================================================

"""
Run comparison with unified configuration.
"""
function compare_pomcp_vs_oo_pomcp(config::ExperimentConfig = ExperimentConfig())
    println("\n" * "="^70)
    println("POMCP vs OO-POMCP COMPARISON")
    println("="^70)
    print_config(config)
    
    # Create POMDP from config
    pomdp = create_pomdp_from_config(config)
    
    println("\nTarget objects at:")
    for obj in pomdp.target_objects
        println("  Object $(obj.objid): $(obj.pose)")
    end
    println()
    
    # Test POMCP
    println("\n--- Testing POMCP (Joint Beliefs with Particles) ---")
    pomcp_solver = POMCPSolver(
        tree_queries = config.tree_queries,
        c = config.exploration_const,
        max_depth = config.max_depth,
        rng = MersenneTwister(config.seed)
    )
    pomcp_results = run_solver_trials(
        pomdp, pomcp_solver, "POMCP-Joint", config,
        use_particle_filter=true
    )
    
    # Test OO-POMCP
    println("\n--- Testing OO-POMCP (Factored Beliefs) ---")
    oo_pomcp_solver = OO_POMCP_Solver(
        tree_queries = config.tree_queries,
        c = config.exploration_const,
        max_depth = config.max_depth,
        rng = MersenneTwister(config.seed)
    )
    oo_pomcp_results = run_solver_trials(
        pomdp, oo_pomcp_solver, "OO-POMCP-Factored", config,
        use_particle_filter=false
    )
    
    # Print comparison
    print_comparison(pomcp_results, oo_pomcp_results, config.n_objects)
    
    return Dict(
        "pomcp" => pomcp_results,
        "oo_pomcp" => oo_pomcp_results,
        "pomdp" => pomdp,
        "config" => config
    )
end

"""
Create POMDP from config.
"""
function create_pomdp_from_config(config::ExperimentConfig)
    rng = MersenneTwister(config.seed)
    pomdp = MOSPOMDP(config.map_size, config.n_objects, config.n_obstacles, rng)
    
    # Recreate with specified sensor parameters
    return MOSPOMDP(
        map_size = config.map_size,
        robot_init_pos = MOSPos2D(pomdp.robot_init_state.pose[1], pomdp.robot_init_state.pose[2]),
        target_positions = collect([obj.pose for obj in pomdp.target_objects]),
        obstacle_positions = collect([obs.pose for obs in pomdp.obstacles]),
        sensor_range = config.sensor_range,
        epsilon = config.epsilon,
        sigma = config.sigma,
        discount_factor = config.discount_factor
    )
end

"""
Print configuration.
"""
function print_config(config::ExperimentConfig)
    println("Environment:")
    println("  Map: $(config.map_size), Objects: $(config.n_objects), Obstacles: $(config.n_obstacles)")
    println("Sensor:")
    println("  Range: $(config.sensor_range), Accuracy: $(config.epsilon), Sigma: $(config.sigma)")
    println("Solver:")
    println("  Tree queries: $(config.tree_queries), C: $(config.exploration_const), Max depth: $(config.max_depth)")
    println("Simulation:")
    println("  Max steps: $(config.max_steps), Trials: $(config.n_trials)")
end

"""
Run trials for a solver (uses config).
"""
function run_solver_trials(pomdp, solver, solver_name, config::ExperimentConfig; 
                           use_particle_filter=true)
    # Solve
    policy = solve(solver, pomdp)
    
    # Create updater
    if use_particle_filter
        updater = MOSParticleFilter(pomdp, config.n_particles, rng=MersenneTwister(config.seed))
    else
        updater = POMDPs.updater(policy)
    end
    
    # Run trials
    results = Dict(
        "rewards" => Float64[],
        "steps" => Int[],
        "found" => Int[],
        "success" => Bool[],
        "particle_counts" => Int[],
        "wasted_looks" => Int[],
        "redundant_searches" => Int[]
    )
    
    for trial in 1:config.n_trials
        sim = HistoryRecorder(
            max_steps=config.max_steps, 
            rng=MersenneTwister(config.seed + trial)
        )
        hist = simulate(sim, pomdp, policy, updater)
        
        # Analyze episode
        metrics = analyze_episode(hist, pomdp)
        
        push!(results["rewards"], metrics.discounted_reward)
        push!(results["steps"], metrics.num_steps)
        push!(results["found"], metrics.objects_found)
        push!(results["success"], metrics.objects_found == length(pomdp.target_objects))
        push!(results["wasted_looks"], metrics.wasted_looks)
        push!(results["redundant_searches"], metrics.redundant_searches)
        
        # Track particle count
        if use_particle_filter
            final_belief = hist[end][:b]
            if isa(final_belief, ParticleCollection)
                push!(results["particle_counts"], length(unique(particles(final_belief))))
            else
                push!(results["particle_counts"], config.n_particles)
            end
        else
            push!(results["particle_counts"], 0)
        end
        
        if trial <= 3 || config.verbose
            println("Trial $trial: reward=$(round(metrics.discounted_reward, digits=1)), " *
                   "found=$(metrics.objects_found)/$(length(pomdp.target_objects)), " *
                   "steps=$(metrics.num_steps)")
        end
    end
    
    # Summary statistics
    println("\n$solver_name Summary:")
    println("  Mean reward: $(round(mean(results["rewards"]), digits=1)) ± $(round(std(results["rewards"]), digits=1))")
    println("  Success rate: $(sum(results["success"])/config.n_trials * 100)%")
    println("  Mean steps: $(round(mean(results["steps"]), digits=1))")
    println("  Mean found: $(round(mean(results["found"]), digits=2))")
    println("  Wasted LOOKs: $(round(mean(results["wasted_looks"]), digits=1))")
    println("  Redundant searches: $(round(mean(results["redundant_searches"]), digits=1))")
    
    if use_particle_filter
        println("  Final particles: $(round(mean(results["particle_counts"]), digits=1)) (avg)")
    end
    
    return results
end

"""
Print comparison table.
"""
function print_comparison(pomcp_results, oo_pomcp_results, n_objects)
    println("\n" * "="^70)
    println("COMPARISON SUMMARY")
    println("="^70)
    
    println(@sprintf("%-25s | %-20s | %-20s", "Metric", "POMCP (Joint)", "OO-POMCP (Factored)"))
    println("-"^70)
    
    # Mean reward
    println(@sprintf("%-25s | %10.1f ± %6.1f | %10.1f ± %6.1f",
        "Mean Reward",
        mean(pomcp_results["rewards"]), std(pomcp_results["rewards"]),
        mean(oo_pomcp_results["rewards"]), std(oo_pomcp_results["rewards"])
    ))
    
    # Success rate
    println(@sprintf("%-25s | %18.1f%% | %18.1f%%",
        "Success Rate",
        sum(pomcp_results["success"])/length(pomcp_results["success"]) * 100,
        sum(oo_pomcp_results["success"])/length(oo_pomcp_results["success"]) * 100
    ))
    
    # Mean steps
    println(@sprintf("%-25s | %20.1f | %20.1f",
        "Mean Steps",
        mean(pomcp_results["steps"]),
        mean(oo_pomcp_results["steps"])
    ))
    
    # Objects found
    println(@sprintf("%-25s | %17.2f/%d | %17.2f/%d",
        "Objects Found (avg)",
        mean(pomcp_results["found"]), n_objects,
        mean(oo_pomcp_results["found"]), n_objects
    ))
    
    # Efficiency metrics
    println(@sprintf("%-25s | %20.1f | %20.1f",
        "Wasted LOOKs",
        mean(pomcp_results["wasted_looks"]),
        mean(oo_pomcp_results["wasted_looks"])
    ))
    
    println(@sprintf("%-25s | %20.1f | %20.1f",
        "Redundant Searches",
        mean(pomcp_results["redundant_searches"]),
        mean(oo_pomcp_results["redundant_searches"])
    ))
    
    # Particle counts
    if mean(pomcp_results["particle_counts"]) > 0
        println(@sprintf("%-25s | %20.1f | %20s",
            "Final Particles (avg)",
            mean(pomcp_results["particle_counts"]),
            "N/A (exact belief)"
        ))
    end
    
    println("="^70)
    
    # Performance improvement
    pomcp_mean = mean(pomcp_results["rewards"])
    oo_mean = mean(oo_pomcp_results["rewards"])
    
    if pomcp_mean != 0
        reward_improvement = ((oo_mean - pomcp_mean) / abs(pomcp_mean)) * 100
        println("\nOO-POMCP vs POMCP:")
        println("  Reward difference: $(round(reward_improvement, digits=1))%")
    end
    
    success_diff = (sum(oo_pomcp_results["success"]) - sum(pomcp_results["success"]))
    println("  Success difference: $(success_diff > 0 ? "+" : "")$success_diff trials")
    
    # Declare winner
    if oo_mean > pomcp_mean && sum(oo_pomcp_results["success"]) >= sum(pomcp_results["success"])
        println("\n✓ OO-POMCP outperforms POMCP")
    elseif oo_mean < pomcp_mean
        println("\n✗ POMCP outperforms OO-POMCP (debugging needed)")
    else
        println("\n≈ Performance similar")
    end
end

# ============================================================================
# PARAMETER SWEEP EXPERIMENTS
# ============================================================================

"""
Test different sensor ranges.
"""
function experiment_sensor_range(;
    ranges = [3.0, 6.0, 10.0, 15.0],
    base_config = PAPER_SMALL
)
    println("\n" * "="^70)
    println("EXPERIMENT: Sensor Range Sensitivity")
    println("="^70)
    
    results = Dict()
    
    for range in ranges
        println("\n### Testing sensor range = $range ###")
        
        config = ExperimentConfig(
            map_size = base_config.map_size,
            n_objects = base_config.n_objects,
            n_obstacles = base_config.n_obstacles,
            sensor_range = range,  # ← Vary this
            epsilon = base_config.epsilon,
            tree_queries = base_config.tree_queries,
            max_steps = base_config.max_steps,
            n_trials = base_config.n_trials,
            seed = base_config.seed
        )
        
        results[range] = compare_pomcp_vs_oo_pomcp(config)
    end
    
    # Print summary
    println("\n" * "="^70)
    println("SENSOR RANGE SUMMARY")
    println("="^70)
    println(@sprintf("%-12s | %-20s | %-20s", "Range", "POMCP Success", "OO-POMCP Success"))
    println("-"^70)
    
    for range in ranges
        res = results[range]
        pomcp_success = sum(res["pomcp"]["success"]) / base_config.n_trials * 100
        oo_success = sum(res["oo_pomcp"]["success"]) / base_config.n_trials * 100
        
        println(@sprintf("%-12.1f | %18.1f%% | %18.1f%%", 
            range, pomcp_success, oo_success))
    end
    
    return results
end

"""
Test different tree query counts.
"""
function experiment_tree_queries(;
    queries = [100, 1000, 5000, 10000],
    base_config = PAPER_SMALL
)
    println("\n" * "="^70)
    println("EXPERIMENT: Tree Queries Sensitivity")
    println("="^70)
    
    results = Dict()
    
    for query_count in queries
        println("\n### Testing tree queries = $query_count ###")
        
        config = ExperimentConfig(
            map_size = base_config.map_size,
            n_objects = base_config.n_objects,
            n_obstacles = base_config.n_obstacles,
            sensor_range = base_config.sensor_range,
            epsilon = base_config.epsilon,
            tree_queries = query_count,  # ← Vary this
            max_steps = base_config.max_steps,
            n_trials = base_config.n_trials,
            seed = base_config.seed
        )
        
        results[query_count] = compare_pomcp_vs_oo_pomcp(config)
    end
    
    # Print summary
    println("\n" * "="^70)
    println("TREE QUERIES SUMMARY")
    println("="^70)
    println(@sprintf("%-12s | %-20s | %-20s", "Queries", "POMCP Reward", "OO-POMCP Reward"))
    println("-"^70)
    
    for query_count in queries
        res = results[query_count]
        pomcp_reward = mean(res["pomcp"]["rewards"])
        oo_reward = mean(res["oo_pomcp"]["rewards"])
        
        println(@sprintf("%-12d | %20.1f | %20.1f", 
            query_count, pomcp_reward, oo_reward))
    end
    
    return results
end

"""
Test different max depths.
"""
function experiment_max_depth(;
    depths = [10, 20, 50, 100],
    base_config = PAPER_SMALL
)
    println("\n" * "="^70)
    println("EXPERIMENT: Max Depth Sensitivity")
    println("="^70)
    
    results = Dict()
    
    for depth in depths
        println("\n### Testing max depth = $depth ###")
        
        config = ExperimentConfig(
            map_size = base_config.map_size,
            n_objects = base_config.n_objects,
            sensor_range = base_config.sensor_range,
            tree_queries = base_config.tree_queries,
            max_depth = depth,  # ← Vary this
            max_steps = base_config.max_steps,
            n_trials = base_config.n_trials,
            seed = base_config.seed
        )
        
        results[depth] = compare_pomcp_vs_oo_pomcp(config)
    end
    
    return results
end

"""
Test different exploration constants (C).
"""
function experiment_exploration_const(;
    constants = [10.0, 100.0, 1000.0, 5000.0],
    base_config = PAPER_SMALL
)
    println("\n" * "="^70)
    println("EXPERIMENT: Exploration Constant (C) Sensitivity")
    println("="^70)
    
    results = Dict()
    
    for c_val in constants
        println("\n### Testing C = $c_val ###")
        
        config = ExperimentConfig(
            map_size = base_config.map_size,
            n_objects = base_config.n_objects,
            sensor_range = base_config.sensor_range,
            tree_queries = base_config.tree_queries,
            exploration_const = c_val,  # ← Vary this
            max_steps = base_config.max_steps,
            n_trials = base_config.n_trials,
            seed = base_config.seed
        )
        
        results[c_val] = compare_pomcp_vs_oo_pomcp(config)
    end
    
    return results
end

# ============================================================================
# SINGLE TRIAL DEBUG (uses config)
# ============================================================================

"""
Debug single trial with full trace.
"""
function debug_single_trial(config::ExperimentConfig = FAST_DEBUG)
    println("\n" * "="^70)
    println("DEBUG SINGLE TRIAL")
    println("="^70)
    print_config(config)
    
    # Create POMDP
    pomdp = create_pomdp_from_config(config)
    
    println("\nObjects at:")
    for obj in pomdp.target_objects
        println("  $(obj.objid): $(obj.pose)")
    end
    
    # Create solver
    solver = OO_POMCP_Solver(
        tree_queries=config.tree_queries,
        c=config.exploration_const,
        max_depth=config.max_depth
    )
    policy = solve(solver, pomdp)
    updater = POMDPs.updater(policy)
    
    # Run trial
    rng = MersenneTwister(config.seed)
    s = rand(rng, initialstate(pomdp))
    b = ParticleFilters.initialize_belief(updater, initialstate(pomdp))
    
    total_reward = 0.0
    actions_taken = []
    
    for step in 1:config.max_steps
        a = action(policy, b)
        push!(actions_taken, a)
        
        sp = rand(rng, transition(pomdp, s, a))
        o = rand(rng, observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        total_reward += r
        
        if step <= 10 || step % 10 == 0 || config.verbose
            println("Step $step: $(action_name(a)), Robot: $(sp.robot_state.pose[1:2]), " *
                   "Found: $(length(sp.robot_state.objects_found))/$(config.n_objects), " *
                   "Reward: $(round(total_reward, digits=1))")
            
            if a == LOOK && config.verbose
                println("  Observation: $(o.objposes)")
                for objid in 1:config.n_objects
                    entropy = compute_entropy(b.object_beliefs[objid])
                    println("  Belief entropy obj $objid: $(round(entropy, digits=3))")
                end
            end
        end
        
        b = POMDPs.update(updater, b, a, o)
        s = sp
        
        if isterminal(pomdp, s)
            println("\nTerminal at step $step!")
            break
        end
    end
    
    println("\n--- Final Stats ---")
    println("Total reward: $(round(total_reward, digits=1))")
    println("Objects found: $(length(s.robot_state.objects_found))/$(config.n_objects)")
    println("Final position: $(s.robot_state.pose[1:2])")
    
    # Action breakdown
    println("\nAction breakdown:")
    for act in unique(actions_taken)
        count = sum(a == act for a in actions_taken)
        println("  $(action_name(act)): $count times")
    end
end

function compute_entropy(dist::Dict{MOSPos2D, Float64})
    probs = collect(values(dist))
    probs = probs[probs .> 0]
    return -sum(p * log(p) for p in probs)
end

# ============================================================================
# EASY RUN FUNCTIONS
# ============================================================================

"""Quick test with preset."""
quick_test() = compare_pomcp_vs_oo_pomcp(QUICK_TEST)

"""Paper replication (small)."""
paper_small() = compare_pomcp_vs_oo_pomcp(PAPER_SMALL)

"""Paper replication (large)."""
paper_large() = compare_pomcp_vs_oo_pomcp(PAPER_LARGE)

"""Fast debug."""
fast_debug() = debug_single_trial(FAST_DEBUG)

"""
Run all parameter sensitivity experiments.
"""
function run_all_experiments()
    # Sensor range
    experiment_sensor_range()
    
    # Tree queries
    experiment_tree_queries()
    
    # Max depth
    experiment_max_depth()
    
    # Exploration constant
    experiment_exploration_const()
end

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

# Uncomment what you want to run:

# quick_test()
paper_small()
# fast_debug()

# Or customize:
custom_config = ExperimentConfig(
    map_size = (30, 30),
    n_objects = 2,
    sensor_range = 7.0,      # ← Change this!
    tree_queries = 5000,     # ← Change this!
    max_depth = 10,          # ← Change this!
    exploration_const = 1000.0, # ← Change this!
    max_steps = 200,
    epsilon = 1.0,
    n_trials = 5
)

#compare_pomcp_vs_oo_pomcp(custom_config)
# debug_single_trial(custom_config)

# Or sweep parameters:
# experiment_sensor_range()
# experiment_tree_queries()