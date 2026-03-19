# run_benchmark_example.jl
# Complete example of running the rearrangement benchmark
# This shows you exactly how to use the framework

using Pkg
using Random
using Statistics

println("="^80)
println("REARRANGEMENT DOMAIN BENCHMARK - EXAMPLE RUN")
println("="^80)
println()

# ============================================================================
# STEP 1: Load the benchmark framework
# ============================================================================

println("Step 1: Loading benchmark framework...")
include("comprehensive_rearrangement_benchmark.jl")
include("paper_results_generator.jl")
println("✓ Framework loaded")
println()

# ============================================================================
# STEP 2: Quick sanity check
# ============================================================================

println("="^80)
println("Step 2: Running quick sanity check...")
println("="^80)
println("This tests a tiny 5x5 problem with 2 objects")
println()

try
    result = quick_test()
    println("\n✓ Sanity check PASSED")
    println("  Success rate: $(round(result.success_rate * 100, digits=1))%")
    println("  Mean reward: $(round(result.mean_reward, digits=1))")
catch e
    println("\n✗ Sanity check FAILED")
    println("  Error: $e")
    println("\n  Please fix this before continuing!")
    exit(1)
end

#println()
#println("Press ENTER to continue to main benchmarks...")
#readline()

# ============================================================================
# STEP 3: Scalability study - How far can POMCP go?
# ============================================================================

println("\n" * "="^80)
println("Step 3: Scalability Study")
println("="^80)
println("Testing POMCP performance as problem size increases")
println("This will test problems with 2, 3, 4, 5, 6, 8 objects")
println("Estimated time: 1-2 hours")
println()

RUN_SCALABILITY = true  # Set to false to skip

if RUN_SCALABILITY
    scalability_results = run_scalability_study(
        base_scenario = BenchmarkScenario(
            name = "scalability",
            description = "Testing POMCP limits",
            map_size = (15, 15),
            n_objects = 2,  # Will be varied
            n_obstacles = 3,
            max_capacity = 1,
            sensor_type = :laser,
            sensor_range = 6.0,
            epsilon = 0.9
        ),
        object_counts = [2, 3, 4, 5, 6, 8],
        n_trials = 10
    )
    
    # Save and visualize
    mkpath("results")
    plot_scalability_results(scalability_results,
        save_path = "results/scalability_plot.pdf")
    
    println("\n✓ Scalability study complete")
    println("  Results plotted to: results/scalability_plot.pdf")
    
    # Find the breaking point
    sizes = sort(collect(keys(scalability_results)))
    for size in sizes
        success_rate = scalability_results[size].success_rate
        if success_rate < 0.5
            println("\n  ⚠ POMCP struggles with $size+ objects ($(round(success_rate*100, digits=1))% success)")
            println("    This is a good target size for neural network learning!")
            break
        end
    end
else
    println("Skipped (set RUN_SCALABILITY = true to run)")
end

#println()
#println("Press ENTER to continue to solver comparison...")
#readline()

# ============================================================================
# STEP 4: POMCP vs OO-POMCP comparison
# ============================================================================

println("\n" * "="^80)
println("Step 4: POMCP vs OO-POMCP Comparison")
println("="^80)
println("Comparing standard POMCP with OO-POMCP on medium difficulty")
println("Estimated time: 30 minutes")
println()

RUN_COMPARISON = true  # Set to false to skip

if RUN_COMPARISON
    # Create a medium difficulty scenario
    medium_scenario = BenchmarkScenario(
        name = "medium_comparison",
        description = "Medium difficulty for comparison",
        map_size = (12, 12),
        n_objects = 4,
        n_obstacles = 4,
        max_capacity = 1,
        sensor_type = :laser,
        sensor_range = 6.0,
        epsilon = 0.9
    )
    
    # POMCP configuration
    pomcp_config = SolverConfig(
        name = "POMCP",
        tree_queries = 5000,
        exploration_const = 500.0,
        max_depth = 50,
        n_particles = 1000
    )
    
    # OO-POMCP configuration (same parameters)
    oo_pomcp_config = SolverConfig(
        name = "OO_POMCP",
        tree_queries = 5000,
        exploration_const = 500.0,
        max_depth = 50,
        n_particles = 1000
    )
    
    # Run both
    println("Testing POMCP...")
    pomcp_result = run_benchmark(medium_scenario, pomcp_config, 
                                 10, 200, 42, true)
    
    println("\nTesting OO-POMCP...")
    println("NOTE: If you don't have OO-POMCP implemented yet,")
    println("this will just run POMCP again as a placeholder")
    oo_pomcp_result = run_benchmark(medium_scenario, oo_pomcp_config,
                                   10, 200, 43, true)
    
    # Statistical comparison
    println("\n" * "-"^80)
    statistical_comparison(pomcp_result, oo_pomcp_result)
    
    # Plot comparison
    plot_solver_comparison([pomcp_result], [oo_pomcp_result],
        solver1_name = "POMCP",
        solver2_name = "OO-POMCP",
        save_path = "results/pomcp_vs_oo_pomcp.pdf")
    
    println("\n✓ Comparison complete")
    println("  Plot saved to: results/pomcp_vs_oo_pomcp.pdf")
else
    println("Skipped (set RUN_COMPARISON = true to run)")
end

#println()
#println("Press ENTER to continue to comprehensive benchmark...")
#readline()

# ============================================================================
# STEP 5: Comprehensive benchmark suite
# ============================================================================

println("\n" * "="^80)
println("Step 5: Comprehensive Benchmark Suite")
println("="^80)
println("This runs the full benchmark across multiple scenarios")
println("WARNING: This takes several hours!")
println()

RUN_COMPREHENSIVE = false  # Set to true for full benchmark

if RUN_COMPREHENSIVE
    println("Starting comprehensive benchmark...")
    println("Get a coffee (or several)...")
    println()
    
    all_results = run_comprehensive_benchmark(
        n_trials = 15,  # Reduced from 20 for faster initial run
        max_steps = 300,
        output_dir = "comprehensive_results"
    )
    
    # Generate complete paper package
    println("\nGenerating paper package...")
    package_dir = generate_paper_package(all_results,
        output_dir = "paper_package")
    
    println("\n" * "="^80)
    println("✓ COMPREHENSIVE BENCHMARK COMPLETE!")
    println("="^80)
    println("Results location: $package_dir")
    println()
    println("Package contents:")
    println("  • raw_results.csv - All numerical data")
    println("  • figures/ - All plots for your paper")
    println("  • statistical_tests.txt - Statistical analysis")
    println("  • learning_baseline_analysis.txt - NN targets")
    println("  • SUMMARY.md - Overview of findings")
    println()
else
    println("Skipped (set RUN_COMPREHENSIVE = true to run)")
    println("This is recommended only after verifying earlier steps work")
end

# ============================================================================
# STEP 6: Baseline analysis for your learning paper
# ============================================================================

println("\n" * "="^80)
println("Step 6: Baseline Analysis for Neural Network Learning")
println("="^80)
println()

# If we have results, analyze them for learning
if @isdefined(all_results) && !isempty(all_results)
    println("Analyzing baseline performance for learning targets...")
    analyze_baseline_for_learning(all_results)
else
    println("No comprehensive results yet. Here's what to look for:")
    println()
    println("KEY METRICS FOR YOUR LEARNING PAPER:")
    println()
    println("1. Small Domain Performance (2-3 objects):")
    println("   - This is your TRAINING domain")
    println("   - POMCP should achieve ~90-100% success")
    println("   - Your neural network should match this")
    println()
    println("2. Medium Domain Performance (4-6 objects):")
    println("   - This is NEAR TRANSFER")
    println("   - POMCP achieves ~50-80% success")
    println("   - Target: NN achieves 70% of POMCP")
    println()
    println("3. Large Domain Performance (7+ objects):")
    println("   - This is FAR TRANSFER")
    println("   - POMCP achieves ~20-50% success")
    println("   - Target: NN achieves 50% of POMCP")
    println("   - BEATING POMCP here would be significant!")
    println()
    println("4. The Transfer Gap:")
    println("   - Difference between small and large domain performance")
    println("   - Your contribution: Showing neural networks close this gap")
    println()
end

# ============================================================================
# SUMMARY AND NEXT STEPS
# ============================================================================

println("\n" * "="^80)
println("BENCHMARK RUN COMPLETE!")
println("="^80)
println()

println("RESULTS SAVED TO:")
println("  • results/ - Scalability and comparison plots")
if @isdefined(package_dir)
    println("  • $package_dir - Complete paper package")
end
println()

println("NEXT STEPS:")
println()
println("1. EXAMINE RESULTS:")
println("   - Look at scalability plot to see where POMCP fails")
println("   - Check solver comparison to see if OO-POMCP helps")
println("   - Read learning baseline analysis for NN targets")
println()

println("2. FOR YOUR PAPER:")
println("   - Use these results as the baseline to beat")
println("   - Train neural networks on 2-3 object domains")
println("   - Test on 6-10 object domains")
println("   - Report: '% of POMCP baseline achieved'")
println()

println("3. KEY CONTRIBUTIONS TO CLAIM:")
println("   - 'Neural networks match POMCP on training domains'")
println("   - 'Neural networks close the transfer gap'")
println("   - 'Neural networks are X times faster than POMCP'")
println("   - If you beat POMCP on large domains: BIG contribution!")
println()

println("4. ADDITIONAL EXPERIMENTS:")
println("   - Parameter sensitivity (tree queries, depth, etc.)")
println("   - Different sensor configurations")
println("   - Obstacle density variations")
println()

println("="^80)
println("HAPPY RESEARCHING!")
println("="^80)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

"""
Quick function to test a specific configuration.
"""
function test_custom_config()
    config = ExperimentConfig(
        map_size = (10, 10),
        n_objects = 3,
        n_obstacles = 2,
        sensor_range = 5.0,
        tree_queries = 2000,
        max_depth = 30,
        n_trials = 5,
        max_steps = 150
    )
    
    return compare_pomcp_vs_oo_pomcp(config)
end

"""
Run just the small scenarios (fast test).
"""
function run_small_scenarios_only()
    scenarios = get_benchmark_suite()
    small_scenarios = filter(s -> s.n_objects <= 3, scenarios)
    
    solver = SolverConfig(
        name = "POMCP_Medium",
        tree_queries = 5000,
        exploration_const = 500.0,
        max_depth = 50
    )
    
    results = []
    for scenario in small_scenarios
        println("\nTesting: $(scenario.name)")
        result = run_benchmark(scenario, solver, 10, 200, 42, true)
        push!(results, result)
    end
    
    return results
end

println("\nADDITIONAL FUNCTIONS AVAILABLE:")
println("  test_custom_config() - Test your own configuration")
println("  run_small_scenarios_only() - Quick test of easy problems")
println()
println("To run these, execute them in the REPL after this script completes.")