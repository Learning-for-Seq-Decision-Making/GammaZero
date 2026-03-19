# paper_results_generator.jl
# Generate paper-quality results, figures, and statistical analysis

using Plots
using StatsPlots
using DataFrames
using CSV
using Statistics
using HypothesisTests
using Printf
using LaTeXStrings

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

"""
Create a performance comparison plot (success rate vs problem size).
"""
function plot_scalability_results(results_by_size::Dict; 
                                   save_path::String = "")
    sizes = sort(collect(keys(results_by_size)))
    
    # Extract metrics
    success_rates = [results_by_size[s].success_rate * 100 for s in sizes]
    mean_rewards = [results_by_size[s].mean_reward for s in sizes]
    mean_steps = [results_by_size[s].mean_steps for s in sizes]
    
    # Create multi-panel plot
    p1 = plot(sizes, success_rates,
        xlabel = "Number of Objects",
        ylabel = "Success Rate (%)",
        title = "Success Rate vs Problem Size",
        marker = :circle,
        markersize = 6,
        linewidth = 2,
        legend = false,
        grid = true,
        ylim = (0, 105)
    )
    hline!([100], linestyle = :dash, color = :gray, label = "")
    
    p2 = plot(sizes, mean_rewards,
        xlabel = "Number of Objects",
        ylabel = "Mean Discounted Reward",
        title = "Reward vs Problem Size",
        marker = :square,
        markersize = 6,
        linewidth = 2,
        legend = false,
        grid = true
    )
    
    p3 = plot(sizes, mean_steps,
        xlabel = "Number of Objects",
        ylabel = "Mean Steps to Completion",
        title = "Efficiency vs Problem Size",
        marker = :diamond,
        markersize = 6,
        linewidth = 2,
        legend = false,
        grid = true
    )
    
    # Combine plots
    p = plot(p1, p2, p3,
        layout = (1, 3),
        size = (1200, 400),
        margin = 5Plots.mm
    )
    
    if !isempty(save_path)
        savefig(p, save_path)
        println("Saved scalability plot to: $save_path")
    end
    
    return p
end

"""
Compare two solvers across multiple scenarios.
"""
function plot_solver_comparison(
    results1::Vector{AggregateResults},
    results2::Vector{AggregateResults};
    solver1_name::String = "POMCP",
    solver2_name::String = "OO-POMCP",
    save_path::String = ""
)
    @assert length(results1) == length(results2) "Must have same number of results"
    
    scenario_names = [r.scenario.name for r in results1]
    
    # Success rates
    success1 = [r.success_rate * 100 for r in results1]
    success2 = [r.success_rate * 100 for r in results2]
    
    # Rewards
    reward1 = [r.mean_reward for r in results1]
    reward2 = [r.mean_reward for r in results2]
    
    # Planning time
    time1 = [r.mean_planning_time for r in results1]
    time2 = [r.mean_planning_time for r in results2]
    
    # Create grouped bar plots
    p1 = groupedbar([success1 success2],
        xlabel = "Scenario",
        ylabel = "Success Rate (%)",
        title = "Success Rate Comparison",
        label = [solver1_name solver2_name],
        xticks = (1:length(scenario_names), scenario_names),
        xrotation = 45,
        ylim = (0, 105),
        legend = :topright,
        bar_width = 0.7
    )
    hline!([100], linestyle = :dash, color = :gray, label = "")
    
    p2 = groupedbar([reward1 reward2],
        xlabel = "Scenario",
        ylabel = "Mean Reward",
        title = "Reward Comparison",
        label = [solver1_name solver2_name],
        xticks = (1:length(scenario_names), scenario_names),
        xrotation = 45,
        legend = :topright,
        bar_width = 0.7
    )
    
    p3 = groupedbar([time1 time2],
        xlabel = "Scenario",
        ylabel = "Planning Time (s)",
        title = "Computational Cost Comparison",
        label = [solver1_name solver2_name],
        xticks = (1:length(scenario_names), scenario_names),
        xrotation = 45,
        legend = :topright,
        bar_width = 0.7,
        yscale = :log10
    )
    
    p = plot(p1, p2, p3,
        layout = (3, 1),
        size = (1000, 1200),
        margin = 10Plots.mm
    )
    
    if !isempty(save_path)
        savefig(p, save_path)
        println("Saved comparison plot to: $save_path")
    end
    
    return p
end

"""
Plot distribution of results across trials.
"""
function plot_trial_distributions(results::AggregateResults; save_path::String = "")
    rewards = [t.discounted_reward for t in results.trials]
    steps = [t.n_steps for t in results.trials]
    planning_times = [t.avg_planning_time for t in results.trials]
    
    p1 = histogram(rewards,
        xlabel = "Discounted Reward",
        ylabel = "Frequency",
        title = "Reward Distribution",
        bins = 10,
        legend = false,
        color = :steelblue
    )
    vline!([mean(rewards)], linewidth = 2, linestyle = :dash, color = :red)
    
    p2 = histogram(steps,
        xlabel = "Number of Steps",
        ylabel = "Frequency",
        title = "Episode Length Distribution",
        bins = 10,
        legend = false,
        color = :forestgreen
    )
    vline!([mean(steps)], linewidth = 2, linestyle = :dash, color = :red)
    
    p3 = histogram(planning_times,
        xlabel = "Avg Planning Time (s)",
        ylabel = "Frequency",
        title = "Planning Time Distribution",
        bins = 10,
        legend = false,
        color = :coral
    )
    vline!([mean(planning_times)], linewidth = 2, linestyle = :dash, color = :red)
    
    p = plot(p1, p2, p3,
        layout = (1, 3),
        size = (1200, 400),
        margin = 5Plots.mm
    )
    
    if !isempty(save_path)
        savefig(p, save_path)
        println("Saved distribution plot to: $save_path")
    end
    
    return p
end

"""
Create a heatmap showing success rates across parameter combinations.
"""
function plot_parameter_heatmap(
    param1_values::Vector,
    param2_values::Vector,
    success_matrix::Matrix;
    param1_name::String = "Parameter 1",
    param2_name::String = "Parameter 2",
    save_path::String = ""
)
    p = heatmap(param1_values, param2_values, success_matrix',
        xlabel = param1_name,
        ylabel = param2_name,
        title = "Success Rate Heatmap",
        color = :viridis,
        clim = (0, 100),
        colorbar_title = "Success Rate (%)"
    )
    
    if !isempty(save_path)
        savefig(p, save_path)
        println("Saved heatmap to: $save_path")
    end
    
    return p
end

"""
Plot learning curve baseline (for your neural network paper).
"""
function plot_learning_baseline(
    training_sizes::Vector{Int},
    baseline_performance::Vector{Float64};
    neural_net_performance::Union{Vector{Float64}, Nothing} = nothing,
    save_path::String = ""
)
    p = plot(training_sizes, baseline_performance,
        xlabel = "Training Domain Size (# objects)",
        ylabel = "Success Rate on Large Domain (%)",
        title = "Transfer Learning Baseline",
        label = "POMCP Baseline",
        marker = :circle,
        markersize = 6,
        linewidth = 2,
        legend = :bottomright,
        ylim = (0, 105)
    )
    
    if neural_net_performance !== nothing
        plot!(p, training_sizes, neural_net_performance,
            label = "Neural Policy",
            marker = :star,
            markersize = 8,
            linewidth = 2
        )
    end
    
    hline!([100], linestyle = :dash, color = :gray, label = "Optimal")
    
    if !isempty(save_path)
        savefig(p, save_path)
        println("Saved learning baseline plot to: $save_path")
    end
    
    return p
end

# ============================================================================
# STATISTICAL ANALYSIS
# ============================================================================

"""
Perform statistical comparison between two solvers.
"""
function statistical_comparison(
    results1::AggregateResults,
    results2::AggregateResults
)
    println("\n" * "="^80)
    println("STATISTICAL COMPARISON")
    println("="^80)
    println("$(results1.solver.name) vs $(results2.solver.name)")
    println("Scenario: $(results1.scenario.name)")
    println()
    
    # Extract trial data
    rewards1 = [t.discounted_reward for t in results1.trials]
    rewards2 = [t.discounted_reward for t in results2.trials]
    
    steps1 = [t.n_steps for t in results1.trials]
    steps2 = [t.n_steps for t in results2.trials]
    
    success1 = [t.success for t in results1.trials]
    success2 = [t.success for t in results2.trials]
    
    # Reward comparison (t-test)
    println("REWARD COMPARISON:")
    println(@sprintf("  %s: %.2f ± %.2f", results1.solver.name, 
            mean(rewards1), std(rewards1)))
    println(@sprintf("  %s: %.2f ± %.2f", results2.solver.name,
            mean(rewards2), std(rewards2)))
    
    if length(rewards1) >= 2 && length(rewards2) >= 2
        if std(rewards1) > 1e-10 || std(rewards2) > 1e-10
            ttest_result = UnequalVarianceTTest(rewards1, rewards2)
            println(@sprintf("  t-statistic: %.3f", ttest_result.t))
            println(@sprintf("  p-value: %.4f", pvalue(ttest_result)))
            
            if pvalue(ttest_result) < 0.05
                winner = mean(rewards2) > mean(rewards1) ? 
                         results2.solver.name : results1.solver.name
                println("  ✓ Statistically significant difference (p < 0.05)")
                println("  Winner: $winner")
            else
                println("  ✗ No significant difference (p ≥ 0.05)")
            end
        else
            println("  ⚠ Cannot perform t-test: zero variance")
        end
    end
    
    # Steps comparison
    println("\nSTEPS COMPARISON:")
    println(@sprintf("  %s: %.2f ± %.2f", results1.solver.name,
            mean(steps1), std(steps1)))
    println(@sprintf("  %s: %.2f ± %.2f", results2.solver.name,
            mean(steps2), std(steps2)))
    
    if length(steps1) >= 2 && length(steps2) >= 2
        if std(steps1) > 1e-10 || std(steps2) > 1e-10
            ttest_steps = UnequalVarianceTTest(steps1, steps2)
            println(@sprintf("  p-value: %.4f", pvalue(ttest_steps)))
        else
            println("  ⚠ Cannot perform t-test: zero variance")
        end
    end
    
    # Success rate comparison (proportion test)
    println("\nSUCCESS RATE COMPARISON:")
    n_success1 = sum(success1)
    n_success2 = sum(success2)
    println(@sprintf("  %s: %d/%d (%.1f%%)", results1.solver.name,
            n_success1, length(success1), 100 * n_success1 / length(success1)))
    println(@sprintf("  %s: %d/%d (%.1f%%)", results2.solver.name,
            n_success2, length(success2), 100 * n_success2 / length(success2)))
    
    # Effect size (Cohen's d)
    pooled_std = sqrt((std(rewards1)^2 + std(rewards2)^2) / 2)
    cohens_d = (mean(rewards2) - mean(rewards1)) / pooled_std
    println("\nEFFECT SIZE:")
    println(@sprintf("  Cohen's d: %.3f", cohens_d))
    
    if abs(cohens_d) < 0.2
        println("  Negligible effect")
    elseif abs(cohens_d) < 0.5
        println("  Small effect")
    elseif abs(cohens_d) < 0.8
        println("  Medium effect")
    else
        println("  Large effect")
    end
    
    println("="^80)
end

"""
Generate LaTeX table for paper.
"""
function generate_latex_table(results::Vector{AggregateResults}; 
                              caption::String = "Benchmark Results",
                              label::String = "tab:results")
    println("\n% LaTeX Table")
    println("\\begin{table}[htbp]")
    println("\\centering")
    println("\\caption{$caption}")
    println("\\label{$label}")
    println("\\begin{tabular}{llrrrrr}")
    println("\\toprule")
    println("Scenario & Solver & Success (\\%) & Reward & Steps & Picks & Looks \\\\")
    println("\\midrule")
    
    # Group by scenario
    by_scenario = Dict{String, Vector{AggregateResults}}()
    for result in results
        scenario_name = result.scenario.name
        if !haskey(by_scenario, scenario_name)
            by_scenario[scenario_name] = AggregateResults[]
        end
        push!(by_scenario[scenario_name], result)
    end
    
    for (scenario_name, scenario_results) in sort(collect(by_scenario))
        # Clean scenario name for LaTeX
        clean_name = replace(scenario_name, "_" => "\\_")
        
        for (i, result) in enumerate(scenario_results)
            if i == 1
                print("$clean_name & ")
            else
                print(" & ")
            end
            
            println(@sprintf("%s & %.1f & %.1f & %.1f & %.1f & %.1f \\\\",
                    result.solver.name,
                    result.success_rate * 100,
                    result.mean_reward,
                    result.mean_steps,
                    result.mean_picks,
                    result.mean_looks))
        end
        
        if scenario_results !== last(values(by_scenario))
            println("\\midrule")
        end
    end
    
    println("\\bottomrule")
    println("\\end{tabular}")
    println("\\end{table}")
end

"""
Generate all paper figures from benchmark results.
"""
function generate_paper_figures(
    all_results::Vector{AggregateResults};
    output_dir::String = "paper_figures"
)
    mkpath(output_dir)
    
    println("\n" * "="^80)
    println("GENERATING PAPER FIGURES")
    println("="^80)
    
    # Find POMCP and OO-POMCP results
    pomcp_results = filter(r -> contains(r.solver.name, "POMCP") && 
                                 !contains(r.solver.name, "OO"), all_results)
    oo_pomcp_results = filter(r -> contains(r.solver.name, "OO"), all_results)
    
    if !isempty(pomcp_results) && !isempty(oo_pomcp_results)
        # Match scenarios
        matched_scenarios = String[]
        for r1 in pomcp_results
            for r2 in oo_pomcp_results
                if r1.scenario.name == r2.scenario.name
                    push!(matched_scenarios, r1.scenario.name)
                end
            end
        end
        matched_scenarios = unique(matched_scenarios)
        
        if !isempty(matched_scenarios)
            pomcp_matched = filter(r -> r.scenario.name in matched_scenarios, 
                                   pomcp_results)
            oo_matched = filter(r -> r.scenario.name in matched_scenarios,
                               oo_pomcp_results)
            
            # Sort by scenario name
            sort!(pomcp_matched, by = r -> r.scenario.name)
            sort!(oo_matched, by = r -> r.scenario.name)
            
            # Generate comparison plot
            fig_path = joinpath(output_dir, "solver_comparison.pdf")
            plot_solver_comparison(pomcp_matched, oo_matched,
                solver1_name = "POMCP",
                solver2_name = "OO-POMCP",
                save_path = fig_path
            )
            
            # Statistical comparison for each scenario
            stats_file = joinpath(output_dir, "statistical_analysis.txt")
            open(stats_file, "w") do io
                redirect_stdout(io) do
                    for (r1, r2) in zip(pomcp_matched, oo_matched)
                        statistical_comparison(r1, r2)
                    end
                end
            end
            println("Statistical analysis saved to: $stats_file")
        end
    end
    
    # Generate distribution plots for interesting scenarios
    for result in all_results[1:min(3, length(all_results))]
        scenario_name = replace(result.scenario.name, " " => "_")
        fig_path = joinpath(output_dir, "distribution_$(scenario_name).pdf")
        plot_trial_distributions(result, save_path = fig_path)
    end
    
    # Generate LaTeX table
    latex_file = joinpath(output_dir, "results_table.tex")
    open(latex_file, "w") do io
        redirect_stdout(io) do
            generate_latex_table(all_results,
                caption = "Comprehensive benchmark results for rearrangement domain",
                label = "tab:rearrangement_results")
        end
    end
    println("LaTeX table saved to: $latex_file")
    
    println("\n✓ All figures generated in: $output_dir")
end

# ============================================================================
# NEURAL NETWORK BASELINE ANALYSIS
# ============================================================================

"""
Analyze what performance neural networks should achieve.
This helps set realistic goals for your learning paper.
"""
function analyze_baseline_for_learning(all_results::Vector{AggregateResults})
    println("\n" * "="^80)
    println("BASELINE ANALYSIS FOR NEURAL NETWORK LEARNING")
    println("="^80)
    println("This analysis helps determine what performance neural networks")
    println("should achieve when learning from small domains to transfer to large ones.")
    println()
    
    # Group by problem size (number of objects)
    by_size = Dict{Int, Vector{AggregateResults}}()
    for result in all_results
        n_obj = result.scenario.n_objects
        if !haskey(by_size, n_obj)
            by_size[n_obj] = AggregateResults[]
        end
        push!(by_size[n_obj], result)
    end
    
    sizes = sort(collect(keys(by_size)))
    
    println("PERFORMANCE BY PROBLEM SIZE:")
    println(@sprintf("%-12s | %-15s | %-15s | %-15s", 
            "# Objects", "Mean Success %", "Mean Reward", "Complexity"))
    println("-"^80)
    
    for size in sizes
        results = by_size[size]
        mean_success = mean(r.success_rate for r in results) * 100
        mean_reward = mean(r.mean_reward for r in results)
        
        complexity = if size <= 3
            "SMALL (training)"
        elseif size <= 6
            "MEDIUM (transfer)"
        else
            "LARGE (generalization)"
        end
        
        println(@sprintf("%-12d | %14.1f%% | %15.1f | %-15s",
                size, mean_success, mean_reward, complexity))
    end
    
    println("\nRECOMMENDATIONS FOR LEARNING EXPERIMENTS:")
    println()
    
    # Small domain performance (training target)
    small_results = filter(r -> r.scenario.n_objects <= 3, all_results)
    if !isempty(small_results)
        small_success = mean(r.success_rate for r in small_results) * 100
        println("1. TRAINING DOMAINS (2-3 objects):")
        println("   - Baseline success rate: $(round(small_success, digits=1))%")
        println("   - Neural network should achieve: ≥ $(round(small_success - 5, digits=1))%")
        println("   - This validates that learning is working")
    end
    
    # Medium domain performance (near-transfer target)
    medium_results = filter(r -> 4 <= r.scenario.n_objects <= 6, all_results)
    if !isempty(medium_results)
        medium_success = mean(r.success_rate for r in medium_results) * 100
        println("\n2. MEDIUM DOMAINS (4-6 objects):")
        println("   - Baseline success rate: $(round(medium_success, digits=1))%")
        println("   - Neural network target: ≥ $(round(medium_success * 0.7, digits=1))%")
        println("   - This shows near-transfer capability")
    end
    
    # Large domain performance (far-transfer target)
    large_results = filter(r -> r.scenario.n_objects >= 7, all_results)
    if !isempty(large_results)
        large_success = mean(r.success_rate for r in large_results) * 100
        println("\n3. LARGE DOMAINS (7+ objects):")
        println("   - Baseline success rate: $(round(large_success, digits=1))%")
        println("   - Neural network target: ≥ $(round(large_success * 0.5, digits=1))%")
        println("   - Even 50% of baseline would be significant!")
        println("   - Beating baseline here would be a major contribution")
    end
    
    println("\nKEY INSIGHTS:")
    if !isempty(small_results) && !isempty(large_results)
        small_success = mean(r.success_rate for r in small_results) * 100
        large_success = mean(r.success_rate for r in large_results) * 100
        gap = small_success - large_success
        
        println("  • Performance gap: $(round(gap, digits=1))% (small → large)")
        println("  • Your neural network's value: Reducing this gap")
        println("  • Paper contribution: Show learning on small domains helps large ones")
    end
    
    println("\nSUGGESTED EXPERIMENTS:")
    println("  1. Train policy network on 2-3 object domains")
    println("  2. Test zero-shot transfer to 6-8 object domains")
    println("  3. Compare to POMCP baseline (these results)")
    println("  4. Fine-tune on medium domains if needed")
    println("  5. Report percentage of baseline achieved")
    
    println("="^80)
end

"""
Generate a complete paper results package.
"""
function generate_paper_package(
    all_results::Vector{AggregateResults};
    output_dir::String = "paper_package"
)
    timestamp = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
    package_dir = joinpath(output_dir, "package_$timestamp")
    mkpath(package_dir)
    
    println("\n" * "="^80)
    println("GENERATING COMPLETE PAPER PACKAGE")
    println("="^80)
    println("Output directory: $package_dir")
    println()
    
    # 1. Save raw data
    csv_file = joinpath(package_dir, "raw_results.csv")
    save_results_to_csv(all_results, csv_file)
    
    # 2. Generate figures
    fig_dir = joinpath(package_dir, "figures")
    generate_paper_figures(all_results, output_dir = fig_dir)
    
    # 3. Statistical analysis
    stats_file = joinpath(package_dir, "statistical_tests.txt")
    open(stats_file, "w") do io
        redirect_stdout(io) do
            # Compare all POMCP vs OO-POMCP pairs
            pomcp = filter(r -> contains(r.solver.name, "POMCP") && 
                                !contains(r.solver.name, "OO"), all_results)
            oo_pomcp = filter(r -> contains(r.solver.name, "OO"), all_results)
            
            for r1 in pomcp
                for r2 in oo_pomcp
                    if r1.scenario.name == r2.scenario.name
                        statistical_comparison(r1, r2)
                    end
                end
            end
        end
    end
    
    # 4. Learning baseline analysis
    learning_file = joinpath(package_dir, "learning_baseline_analysis.txt")
    open(learning_file, "w") do io
        redirect_stdout(io) do
            analyze_baseline_for_learning(all_results)
        end
    end
    
    # 5. Generate summary document
    summary_file = joinpath(package_dir, "SUMMARY.md")
    generate_summary_markdown(all_results, summary_file)
    
    println("\n✓ Complete paper package generated!")
    println("  Location: $package_dir")
    println("  Contents:")
    println("    • raw_results.csv - All numerical results")
    println("    • figures/ - All plots and visualizations")
    println("    • statistical_tests.txt - Statistical comparisons")
    println("    • learning_baseline_analysis.txt - NN baseline targets")
    println("    • SUMMARY.md - Human-readable summary")
    
    return package_dir
end

"""
Generate markdown summary document.
"""
function generate_summary_markdown(results::Vector{AggregateResults}, filepath::String)
    open(filepath, "w") do io
        println(io, "# Rearrangement Domain Benchmark Results")
        println(io)
        println(io, "Generated: $(Dates.now())")
        println(io)
        
        println(io, "## Overview")
        println(io)
        println(io, "- Total experiments: $(length(results))")
        println(io, "- Scenarios tested: $(length(unique(r.scenario.name for r in results)))")
        println(io, "- Solvers compared: $(length(unique(r.solver.name for r in results)))")
        println(io)
        
        println(io, "## Key Findings")
        println(io)
        
        # Best performance
        best_result = results[argmax(r -> r.success_rate, results)]
        println(io, "### Best Performance")
        println(io, "- Scenario: $(best_result.scenario.name)")
        println(io, "- Solver: $(best_result.solver.name)")
        println(io, "- Success Rate: $(round(best_result.success_rate * 100, digits=1))%")
        println(io, "- Mean Reward: $(round(best_result.mean_reward, digits=1))")
        println(io)
        
        # Hardest scenario
        by_scenario = Dict{String, Vector{AggregateResults}}()
        for r in results
            if !haskey(by_scenario, r.scenario.name)
                by_scenario[r.scenario.name] = AggregateResults[]
            end
            push!(by_scenario[r.scenario.name], r)
        end
        
        scenario_difficulties = [(name, mean(r.success_rate for r in rs)) 
                                for (name, rs) in by_scenario]
        sort!(scenario_difficulties, by = x -> x[2])
        
        println(io, "### Most Challenging Scenario")
        println(io, "- Scenario: $(scenario_difficulties[1][1])")
        println(io, "- Average Success Rate: $(round(scenario_difficulties[1][2] * 100, digits=1))%")
        println(io)
        
        println(io, "## Solver Comparison")
        println(io)
        
        # Compare solvers across all scenarios
        by_solver = Dict{String, Vector{AggregateResults}}()
        for r in results
            if !haskey(by_solver, r.solver.name)
                by_solver[r.solver.name] = AggregateResults[]
            end
            push!(by_solver[r.solver.name], r)
        end
        
        println(io, "| Solver | Avg Success Rate | Avg Reward | Avg Planning Time |")
        println(io, "|--------|------------------|------------|-------------------|")
        
        for (solver_name, solver_results) in sort(collect(by_solver))
            avg_success = mean(r.success_rate for r in solver_results) * 100
            avg_reward = mean(r.mean_reward for r in solver_results)
            avg_time = mean(r.mean_planning_time for r in solver_results)
            
            println(io, @sprintf("| %s | %.1f%% | %.1f | %.3f s |",
                    solver_name, avg_success, avg_reward, avg_time))
        end
        
        println(io)
        println(io, "## For Your Paper")
        println(io)
        println(io, "These baseline results establish:")
        println(io)
        println(io, "1. **What is possible**: POMCP/OO-POMCP can solve small-medium problems well")
        println(io, "2. **Where they fail**: Large problems (8+ objects) are very challenging")
        println(io, "3. **The transfer gap**: Performance drops significantly with scale")
        println(io, "4. **Your opportunity**: Neural networks that learn from small domains")
        println(io, "   and generalize to large ones could beat these baselines")
        println(io)
        println(io, "See `learning_baseline_analysis.txt` for specific target numbers.")
    end
    
    println("Summary saved to: $filepath")
end

# ============================================================================
# HELPER FUNCTION
# ============================================================================

function save_results_to_csv(results::Vector{AggregateResults}, filepath::String)
    rows = []
    
    for result in results
        row = (
            scenario = result.scenario.name,
            solver = result.solver.name,
            map_size = "$(result.scenario.map_size[1])x$(result.scenario.map_size[2])",
            n_objects = result.scenario.n_objects,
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
    CSV.write(filepath, df)
    println("Results saved to: $filepath")
end

println("""
Paper Results Generator Loaded!

Functions:
    plot_scalability_results(results_dict)
    plot_solver_comparison(pomcp_results, oo_results)
    statistical_comparison(result1, result2)
    generate_latex_table(results)
    analyze_baseline_for_learning(results)
    generate_paper_package(results)  # Creates everything you need!

Quick Start:
    results = run_comprehensive_benchmark()
    generate_paper_package(results)  # One-stop shop!
""")