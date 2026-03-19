# scripts/run_evaluation_examples.jl
# Example usage scripts for the evaluation framework with TrainingConfig integration

#using Distributed
#if nworkers() == 1
#    addprocs(4)  # or however many cores you want to use
#end

# Ensure we get the project root directory regardless of where script is run from
const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = dirname(SCRIPT_DIR)  # Goes up from scripts/ to BetaZero.jl/

# Add paths for local modules
push!(LOAD_PATH, joinpath(PROJECT_ROOT, "src"))

#using EvaluationFramework
using BetaZero
using POMDPs
using ParticleFilters
using Plots

# Load configuration
include(joinpath(PROJECT_ROOT, "src", "training_config.jl"))
using .TrainingConfig

# Load GammaZero with management modules
include(joinpath(PROJECT_ROOT, "src", "GammaZero.jl"))
using .GammaZero

# Load evaluation module
include(joinpath(PROJECT_ROOT, "src", "gammazero_evaluation.jl"))
using .GammaZeroEvaluation


include(joinpath(dirname(@__DIR__), "src", "evaluation_framework.jl"))
using .EvaluationFramework

# ============================================
# Example 1: Use TrainingConfig directly
# ============================================

"""
    example_use_training_config()

Run evaluation using the centralized TrainingConfig settings.
This is the recommended way to run evaluations.
"""
function example_use_training_config()
    println("="^60)
    println("Example 1: Using TrainingConfig Settings")
    println("="^60)
    
    # Run with training config - test only mode
    runner = EvaluationFramework.run_with_training_config(
        mode = :test_only,
        baselines = [:gammazero, :pomcpow, :adaops],
        project_root = dirname(@__DIR__)  # Adjust based on script location
    )
    
    return runner
end

# ============================================
# Example 2: Train and test with TrainingConfig
# ============================================

"""
    example_train_test_with_config()

Train GammaZero and then evaluate against baselines.
Uses all settings from TrainingConfig.
"""
function example_train_test_with_config()
    println("="^60)
    println("Example 2: Train and Test with TrainingConfig")
    println("="^60)
    
    # Train GammaZero then test against baselines
    runner = EvaluationFramework.run_with_training_config(
        mode = :train_test,
        #mode = :test_only,
        #baselines = [:gammazero, :betazero, :pomcpow, :adaops],
        #baselines = [:gammazero, :pomcpow, :adaops],
        #baselines = [:gammazero, :pomcpow, :adaops, :despot, :mcts, :random],
        #baselines = [:gammazero, :adaops, :despot, :mcts, :random],
        #baselines = [:gammazero, :despot, :mcts, :random],
        baselines = [ :gammazero],
        additional_baseline_configs = Dict(
            :pomcpow => Dict{Symbol, Any}(:override => true, :n_iterations => 10)
        )
    )
    
    # Access results
    println("\nDetailed Results Summary:")
    for (baseline, results) in runner.evaluation_results
        println("\n$baseline:")
        for (mode, metrics) in results
            println("  $mode:")
            println("    Return: $(round(metrics[:mean_return], digits=2)) ± $(round(metrics[:stderr_return], digits=2))")
            println("    Accuracy: $(round(metrics[:mean_accuracy]*100, digits=1))%")
        end
    end
    
    return runner
end

# ============================================
# Example 3: Train only with dataset reuse
# ============================================

"""
    example_train_only_with_dataset_reuse()

Train models, automatically reusing existing datasets if available.
"""
function example_train_only_with_dataset_reuse()
    println("="^60)
    println("Example 3: Train Only with Dataset Reuse")
    println("="^60)
    
    runner = EvaluationFramework.run_with_training_config(
        mode = :train_only,
        baselines = [:gammazero, :betazero]
    )
    
    println("\nTraining complete. Models saved for later evaluation.")
    return runner
end

# ============================================
# Example 4: Custom evaluation with TrainingConfig base
# ============================================

"""
    example_custom_with_training_config()

Customize evaluation while still using TrainingConfig as base.
"""
function example_custom_with_training_config()
    println("="^60)
    println("Example 4: Custom Evaluation with TrainingConfig Base")
    println("="^60)
    
    # Extract configurations
    domain_config = TrainingConfig.DOMAIN_CONFIG
    collection_config = TrainingConfig.COLLECTION_CONFIG
    gnn_config = TrainingConfig.GNN_CONFIG
    training_config = TrainingConfig.TRAINING_CONFIG
    
    # Setup problem
    pomdp, updater = EvaluationFramework.setup_domain_from_config(domain_config)
    
    # Create GNN parameters
    gnn_params = GammaZero.GNNParameters(
        node_feature_dim = gnn_config[:node_feature_dim],
        edge_feature_dim = gnn_config[:edge_feature_dim],
        global_feature_dim = gnn_config[:global_feature_dim],
        hidden_dim = gnn_config[:hidden_dim],
        dropout = gnn_config[:dropout],
        gnn_rounds = gnn_config[:gnn_rounds],
        attn_dropout = gnn_config[:attn_dropout],
        n_heads = gnn_config[:n_heads],
        num_mlp_layers = gnn_config[:num_mlp_layers],
        lr = training_config[:learning_rate],
        wd = training_config[:weight_decay],
        use_global_node = gnn_config[:use_global_node]
    )
    
    # Get graph converter
    graph_converter = EvaluationFramework.get_domain_graph_converter(
        domain_config[:domain_name], pomdp, updater
    )
    
    # Create custom configuration with overrides
    config = EvaluationConfig(
        mode = :test_only,
        domain_name = domain_config[:domain_name],
        pomdp = pomdp,
        updater = updater,
        baselines = [:gammazero, :pomcpow, :random],  # Custom baseline selection
        collection_params = collection_config,
        training_params = training_config,
        gnn_params = gnn_params,
        graph_converter = graph_converter,
        n_eval_episodes = 50,  # Override number of episodes
        #eval_modes = [:VALUE_AND_POLICY :RAW_VALUE],  # Custom eval modes
        eval_modes = [:VALUE_AND_POLICY, :RAW_VALUE, :RAW_POLICY ],  # Custom eval modes
        data_dir = joinpath(project_root, "data"),
        model_dir = joinpath(project_root, "models"),
        results_dir = joinpath(project_root, "results", "custom"),
        ignore_defaults = TrainingConfig.IGNORE_DEFAULTS,
        verbose = true
    )
    
    runner = run_evaluation(config)
    
    return runner
end

# ============================================
# Example 5: Quick baseline comparison
# ============================================

"""
    example_quick_baseline_comparison()

Quick comparison of specific baselines.
"""
function example_quick_baseline_comparison()
    println("="^60)
    println("Example 5: Quick Baseline Comparison")
    println("="^60)
    
    # Just compare POMCPOW and AdaOPS
    runner = EvaluationFramework.run_with_training_config(
        mode = :test_only,
        baselines = [:pomcpow, :adaops],
        additional_baseline_configs = Dict(
            :pomcpow => Dict(:n_iterations => 500),
            :adaops => Dict(:use_fixed_bounds => false)
        )
    )
    
    # Create custom comparison plot
    if !isempty(runner.comparison_results)
        df = runner.comparison_results
        
        p = groupedbar(
            df.baseline,
            df.mean_return,
            group = df.eval_mode,
            yerror = df.stderr_return,
            title = "POMCPOW vs AdaOPS",
            ylabel = "Mean Return",
            xlabel = "Algorithm",
            legend = :topright
        )
        
        savefig(p, "pomcpow_vs_adaops.png")
        println("Saved comparison plot to pomcpow_vs_adaops.png")
    end
    
    return runner
end

# ============================================
# Example 6: Evaluate all modes for GammaZero
# ============================================

"""
    example_evaluate_all_gammazero_modes()

Evaluate GammaZero with all possible evaluation modes.
"""
function example_evaluate_all_gammazero_modes()
    println("="^60)
    println("Example 6: Evaluate All GammaZero Modes")
    println("="^60)
    
    # Temporarily modify TrainingConfig to test all modes
    #project_root = dirname(@__DIR__)
    #include(joinpath(project_root, "src", "training_config.jl"))
    
    original_modes = TrainingConfig.EVAL_CONFIG[:eval_modes]
    TrainingConfig.EVAL_CONFIG[:eval_modes] = [
        "VALUE_ONLY",
        "POLICY_ONLY", 
        "VALUE_AND_POLICY",
        "RAW_POLICY",
        "RAW_VALUE"
    ]
    
    try
        runner = EvaluationFramework.run_with_training_config(
            mode = :test_only,
            baselines = [:gammazero]
        )
        
        # Print mode comparison
        println("\n" * "="^60)
        println("GAMMAZERO MODE COMPARISON")
        println("="^60)
        
        if haskey(runner.evaluation_results, :gammazero)
            results = runner.evaluation_results[:gammazero]
            
            println("Mode              | Return (±SE)    | Accuracy")
            println("-"^60)
            
            for (mode, metrics) in results
                mode_str = rpad(string(mode), 17)
                return_str = rpad("$(round(metrics[:mean_return], digits=2)) ± $(round(metrics[:stderr_return], digits=2))", 15)
                acc_str = "$(round(metrics[:mean_accuracy]*100, digits=1))%"
                println("$mode_str | $return_str | $acc_str")
            end
        end
        
        return runner
        
    finally
        # Restore original modes
        TrainingConfig.EVAL_CONFIG[:eval_modes] = original_modes
    end
end

# ============================================
# Example 7: Batch domain evaluation
# ============================================

"""
    example_batch_domain_evaluation()

Evaluate across multiple domains using their respective configs.
"""
function example_batch_domain_evaluation()
    println("="^60)
    println("Example 7: Batch Domain Evaluation")
    println("="^60)
    
    domains = ["lightdark", "rocksample", "minex"]
    all_results = Dict()
    
    project_root = dirname(@__DIR__)
    
    for domain in domains
        println("\n" * "="^40)
        println("Evaluating $domain")
        println("="^40)
        
        # Modify TrainingConfig for each domain
        #include(joinpath(project_root, "src", "training_config.jl"))
        TrainingConfig.DOMAIN_CONFIG[:domain_name] = domain
        
        try
            runner = EvaluationFramework.run_with_training_config(
                mode = :test_only,
                baselines = [:gammazero, :pomcpow]
            )
            
            all_results[domain] = runner.comparison_results
            
        catch e
            println("Error evaluating $domain: $e")
            continue
        end
    end
    
    # Print summary
    println("\n" * "="^60)
    println("BATCH EVALUATION SUMMARY")
    println("="^60)
    
    for (domain, results) in all_results
        println("\n$domain:")
        if !isempty(results)
            best_return = maximum(results.mean_return)
            best_baseline = results[results.mean_return .== best_return, :baseline][1]
            println("  Best performer: $best_baseline (return: $best_return)")
        end
    end
    
    return all_results
end

# ============================================
# Example 8: Progressive training and evaluation
# ============================================

"""
    example_progressive_training()

Train with increasing data and evaluate performance progression.
"""
function example_progressive_training()
    println("="^60)
    println("Example 8: Progressive Training and Evaluation")
    println("="^60)
    
    project_root = dirname(@__DIR__)
    include(joinpath(project_root, "src", "training_config.jl"))
    
    # Save original values
    original_n_collect = TrainingConfig.COLLECTION_CONFIG[:n_collect]
    original_n_epochs = TrainingConfig.TRAINING_CONFIG[:n_epochs]
    
    episode_counts = [50, 100, 200, 500]
    results_progression = Dict()
    
    for n_episodes in episode_counts
        println("\n" * "-"^40)
        println("Training with $n_episodes episodes")
        println("-"^40)
        
        # Update config
        TrainingConfig.COLLECTION_CONFIG[:n_collect] = n_episodes
        TrainingConfig.TRAINING_CONFIG[:n_epochs] = min(n_episodes ÷ 2, 100)
        
        try
            runner = EvaluationFramework.run_with_training_config(
                mode = :train_test,
                baselines = [:gammazero],
                additional_baseline_configs = Dict()
            )
            
            if haskey(runner.evaluation_results, :gammazero)
                gz_results = runner.evaluation_results[:gammazero]
                if haskey(gz_results, :VALUE_AND_POLICY)
                    metrics = gz_results[:VALUE_AND_POLICY]
                    results_progression[n_episodes] = (
                        mean_return = metrics[:mean_return],
                        stderr = metrics[:stderr_return],
                        accuracy = metrics[:mean_accuracy]
                    )
                end
            end
            
        catch e
            println("Error at $n_episodes episodes: $e")
        end
    end
    
    # Plot progression
    if !isempty(results_progression)
        
        episodes = sort(collect(keys(results_progression)))
        returns = [results_progression[e].mean_return for e in episodes]
        errors = [results_progression[e].stderr for e in episodes]
        accuracies = [results_progression[e].accuracy * 100 for e in episodes]
        
        p1 = plot(episodes, returns, yerror=errors,
                  xlabel="Training Episodes", ylabel="Mean Return",
                  title="Performance vs Training Data",
                  marker=:circle, legend=false)
        
        p2 = plot(episodes, accuracies,
                  xlabel="Training Episodes", ylabel="Accuracy (%)",
                  title="Accuracy vs Training Data",
                  marker=:square, legend=false)
        
        p = plot(p1, p2, layout=(1,2), size=(800, 400))
        savefig(p, "training_progression.png")
        println("\nSaved progression plot to training_progression.png")
    end
    
    # Restore original values
    TrainingConfig.COLLECTION_CONFIG[:n_collect] = original_n_collect
    TrainingConfig.TRAINING_CONFIG[:n_epochs] = original_n_epochs
    
    return results_progression
end

# ============================================
# Main execution function
# ============================================

function main(example::Int = 1)
    if example == 1
        return example_use_training_config()
    elseif example == 2
        return example_train_test_with_config()
    elseif example == 3
        return example_train_only_with_dataset_reuse()
    elseif example == 4
        return example_custom_with_training_config()
    elseif example == 5
        return example_quick_baseline_comparison()
    elseif example == 6
        return example_evaluate_all_gammazero_modes()
    elseif example == 7
        return example_batch_domain_evaluation()
    elseif example == 8
        return example_progressive_training()
    else
        println("Available examples:")
        println("1: Use TrainingConfig directly (recommended)")
        println("2: Train and test with TrainingConfig")
        println("3: Train only with dataset reuse")
        println("4: Custom evaluation with TrainingConfig base")
        println("5: Quick baseline comparison")
        println("6: Evaluate all GammaZero modes")
        println("7: Batch domain evaluation")
        println("8: Progressive training and evaluation")
    end
end

# ============================================
# Quick access functions
# ============================================

"""
    quick_test()

Quick test using TrainingConfig with minimal episodes.
"""
function quick_test()
    #project_root = dirname(@__DIR__)
    #include(joinpath(project_root, "src", "training_config.jl"))
    
    # Temporarily reduce episodes for quick testing
    original_n_eval = TrainingConfig.EVAL_CONFIG[:n_eval_episodes]
    TrainingConfig.EVAL_CONFIG[:n_eval_episodes] = 10
    
    try
        return EvaluationFramework.run_with_training_config(
            mode = :test_only,
            baselines = [:gammazero, :pomcpow]
        )
    finally
        TrainingConfig.EVAL_CONFIG[:n_eval_episodes] = original_n_eval
    end
end

"""
    full_evaluation()

Run full evaluation with all baselines using TrainingConfig.
"""
function full_evaluation()
    return EvaluationFramework.run_with_training_config(
        mode = :test_only,
        baselines = [:gammazero, :betazero, :pomcpow, :adaops, :despot, :mcts, :random]
    )
end

"""
    train_and_compare()

Train GammaZero and compare with all baselines.
"""
function train_and_compare()
    return EvaluationFramework.run_with_training_config(
        mode = :train_test,
        baselines = [:gammazero, :pomcpow, :adaops, :despot]
    )
end

println("="^60)
println("Evaluation Framework with TrainingConfig Integration")
println("="^60)
println("Run main(n) where n is 1-8 for different examples.")
println("\nQuick functions:")
println("  quick_test()        - Quick test with minimal episodes")
println("  full_evaluation()   - Full evaluation with all baselines")
println("  train_and_compare() - Train GammaZero and compare")
println("\nRecommended: main(1) to use TrainingConfig directly")

# If running as script
#if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) > 0
        example_num = parse(Int, ARGS[1])
        main(example_num)
    else
        println("\nUsage: julia run_evaluation_examples.jl [example_number]")
        main()
    end
#end