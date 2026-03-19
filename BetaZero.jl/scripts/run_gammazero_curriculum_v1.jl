# scripts/run_gammazero_training_comparison.jl

using ArgParse
using Random
using Statistics
using DataFrames
using CSV

# Setup paths
const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = dirname(SCRIPT_DIR)
push!(LOAD_PATH, joinpath(PROJECT_ROOT, "src"))

# Load modules
include(joinpath(PROJECT_ROOT, "src", "training_config.jl"))
using .TrainingConfig

include(joinpath(PROJECT_ROOT, "src", "GammaZero.jl"))
using .GammaZero

include(joinpath(PROJECT_ROOT, "src", "gammazero_evaluation.jl"))
using .GammaZeroEvaluation

# Load shared utilities
include(joinpath(PROJECT_ROOT, "src", "gammazero_utils.jl"))
using .GammaZeroUtils

include(joinpath(PROJECT_ROOT, "src", "self_play.jl"))
using .SelfPlay

include(joinpath(PROJECT_ROOT, "src", "curriculum_manager.jl"))
using .CurriculumManager

include(joinpath(PROJECT_ROOT, "src", "evaluation_framework.jl"))
using .EvaluationFramework

#=
# scripts/run_gammazero_training_comparison.jl

using ArgParse
using Random
using Statistics
using DataFrames
using CSV
using Distributed

# Setup distributed computing BEFORE loading modules
if nworkers() == 1
    num_cores = min(Sys.CPU_THREADS, 8)  # Use up to 8 cores
    addprocs(num_cores - 1)
    println("Initialized $(nworkers()) worker processes")
end

const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = dirname(SCRIPT_DIR)
push!(LOAD_PATH, joinpath(PROJECT_ROOT, "src"))

# Load modules on all workers - must include ALL dependencies in order
@everywhere begin
    # Setup paths
    #const SCRIPT_DIR = @__DIR__
    #const PROJECT_ROOT = dirname(SCRIPT_DIR)
    #push!(LOAD_PATH, joinpath(PROJECT_ROOT, "src"))
    
    # Core Julia packages
    using Random
    using Statistics
    using ProgressMeter
    using DataStructures
    using Flux
    using CUDA
    
    # POMDPs ecosystem
    using POMDPs
    using POMDPTools
    using ParticleFilters
    using ParticleBeliefs
    
    # Load BetaZero and MCTS
    #include(joinpath(PROJECT_ROOT, "src", "BetaZero.jl"))
    #using .BetaZero
    #using .BetaZero.MCTS
    using BetaZero
    
    # Domain-specific packages
    using LightDark
    using LaserTag
    using StaticArrays
    
    # NOW load the GammaZero modules in the correct order
    # 1. First TrainingConfig (has no dependencies)
    include(joinpath(PROJECT_ROOT, "src", "training_config.jl"))
    using .TrainingConfig
    
    # 2. Then GammaZero (depends on nothing)
    include(joinpath(PROJECT_ROOT, "src", "GammaZero.jl"))
    using .GammaZero
    
    # 3. Then GammaZeroEvaluation (depends on GammaZero)
    include(joinpath(PROJECT_ROOT, "src", "gammazero_evaluation.jl"))
    using .GammaZeroEvaluation
    
    # 4. Finally GammaZeroUtils (depends on all above)
    include(joinpath(PROJECT_ROOT, "src", "gammazero_utils.jl"))
    using .GammaZeroUtils
end

# Load remaining orchestration modules only on main process
include(joinpath(PROJECT_ROOT, "src", "self_play.jl"))
using .SelfPlay

include(joinpath(PROJECT_ROOT, "src", "curriculum_manager.jl"))
using .CurriculumManager

include(joinpath(PROJECT_ROOT, "src", "evaluation_framework.jl"))
using .EvaluationFramework
=#


function parse_commandline()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--domain", "-d"
            help = "Domain to evaluate (lightdark, rocksample)"
            arg_type = String
            default = "rocksample"
        
        "--training-mode"
            help = "Training mode: supervised, selfplay, curriculum, compare_all"
            arg_type = String
            default = "compare_all"
        
        "--eval-mode"
            help = "Evaluation mode: train_test, train_only, test_only"
            arg_type = String
            default = "train_test"
        
        "--n-train-episodes"
            help = "Number of training episodes"
            arg_type = Int
            default = 500
        
        "--n-eval-episodes"
            help = "Number of evaluation episodes"
            arg_type = Int
            default = 30
        
        "--enable-curriculum"
            help = "Enable curriculum learning"
            action = :store_true
        
        "--curriculum-mode"
            help = "Curriculum mode: sequential or mixed"
            arg_type = String
            default = "sequential"
        
        "--output-dir"
            help = "Directory for results"
            arg_type = String
            default = "comparison_results"
        
        "--seed"
            help = "Random seed"
            arg_type = Int
            default = 42
    end
    
    return parse_args(s)
end

function setup_training_config(args)
    # Configure domain
    TrainingConfig.configure_domain!(args["domain"])
    
    # Set training episodes
    #TrainingConfig.COLLECTION_CONFIG[:n_collect] = args["n-train-episodes"]
    
    # Set evaluation episodes  
    #TrainingConfig.EVAL_CONFIG[:n_eval_episodes] = args["n-eval-episodes"]
    
    # Configure curriculum if requested
    if args["enable-curriculum"]
        TrainingConfig.CURRICULUM_CONFIG[:use_curriculum] = true
        TrainingConfig.CURRICULUM_CONFIG[:curriculum_mode] = Symbol(args["curriculum-mode"])
    end
end

function run_single_training_mode(domain::String, mode::Symbol, training_type::String)
    """
    Run a single training configuration and return the results.
    """
    
    println("\n" * "="^60)
    println("Training: $training_type")
    println("="^60)
    
    # Determine baseline based on training type
    baseline = if training_type == "supervised"
        :gammazero_supervised
    elseif training_type == "selfplay"
        :gammazero_selfplay
    elseif training_type == "curriculum"
        :gammazero_curriculum
    else
        :gammazero
    end
    
    # Run training and evaluation
    runner = EvaluationFramework.run_with_training_config(
        mode = mode,
        baselines = [baseline]
    )
    
    return runner
end

function compare_all_training_modes(args)
    """
    Train models with all three approaches and compare them.
    """
    
    domain = args["domain"]
    eval_mode = Symbol(args["eval-mode"])
    output_dir = args["output-dir"]
    
    println("\n" * "="^80)
    println("COMPARING ALL TRAINING MODES")
    println("="^80)
    println("Domain: $domain")
    println("Training episodes: $(args["n-train-episodes"])")
    println("Evaluation episodes: $(args["n-eval-episodes"])")
    
    results = Dict{String, Any}()
    
    # 1. Train supervised model
    println("\n[1/3] SUPERVISED LEARNING")
    TrainingConfig.CURRICULUM_CONFIG[:use_curriculum] = false
    runner_supervised = run_single_training_mode(domain, eval_mode, "supervised")
    results["supervised"] = runner_supervised
    
    # 2. Train self-play model
    println("\n[2/3] SELF-PLAY")
    TrainingConfig.CURRICULUM_CONFIG[:use_curriculum] = false
    runner_selfplay = run_single_training_mode(domain, eval_mode, "selfplay")
    results["selfplay"] = runner_selfplay
    
    # 3. Train curriculum model (if domain supports it)
    if TrainingConfig.domain_supports_multi_config(domain)
        println("\n[3/3] CURRICULUM LEARNING")
        TrainingConfig.CURRICULUM_CONFIG[:use_curriculum] = true
        runner_curriculum = run_single_training_mode(domain, eval_mode, "curriculum")
        results["curriculum"] = runner_curriculum
    else
        println("\n[3/3] CURRICULUM LEARNING - Skipped (domain doesn't support multi-config)")
    end
    
    # Create comparison table
    comparison_data = create_comparison_table(results, domain)
    
    # Save results
    mkpath(output_dir)
    save_comparison_results(comparison_data, output_dir)
    
    # Display summary
    display_comparison_summary(comparison_data)
    
    return results, comparison_data
end

function create_comparison_table(results::Dict, domain::String)
    """
    Create a comparison table from the results.
    """
    
    rows = []
    
    for (training_type, runner) in results
        if haskey(runner.evaluation_results, first(runner.config.baselines))
            baseline_results = runner.evaluation_results[first(runner.config.baselines)]
            
            for (eval_mode, metrics) in baseline_results
                push!(rows, (
                    training = training_type,
                    eval_mode = eval_mode,
                    mean_return = metrics[:mean_return],
                    std_return = metrics[:std_return],
                    stderr_return = metrics[:stderr_return],
                    mean_accuracy = metrics[:mean_accuracy],
                    mean_actions = metrics[:mean_actions]
                ))
            end
        end
    end
    
    return DataFrame(rows)
end

function save_comparison_results(data::DataFrame, output_dir::String)
    """
    Save comparison results to CSV and summary files.
    """
    
    # Save detailed results
    csv_path = joinpath(output_dir, "training_comparison.csv")
    CSV.write(csv_path, data)
    println("\nResults saved to: $csv_path")
    
    # Create summary statistics
    summary = combine(
        groupby(data, :training),
        :mean_return => mean => :avg_return,
        :mean_return => maximum => :max_return,
        :mean_accuracy => mean => :avg_accuracy
    )
    
    summary_path = joinpath(output_dir, "summary_stats.csv")
    CSV.write(summary_path, summary)
end

function display_comparison_summary(data::DataFrame)
    """
    Display a formatted summary of the comparison results.
    """
    
    println("\n" * "="^80)
    println("TRAINING COMPARISON SUMMARY")
    println("="^80)
    
    # Group by training type and eval mode
    grouped = groupby(data, [:training, :eval_mode])
    
    for group in grouped
        training = group.training[1]
        eval_mode = group.eval_mode[1]
        
        println("\n$training ($eval_mode):")
        println("  Return: $(round(group.mean_return[1], digits=3)) ± $(round(group.stderr_return[1], digits=3))")
        println("  Accuracy: $(round(group.mean_accuracy[1] * 100, digits=1))%")
        println("  Actions: $(round(group.mean_actions[1], digits=1))")
    end
    
    println("\n" * "="^80)
end

function main()
    args = parse_commandline()
    
    # Set seed
    Random.seed!(args["seed"])
    
    # Setup configuration
    setup_training_config(args)
    
    # Run based on training mode
    training_mode = args["training-mode"]
    
    if training_mode == "compare_all"
        results, comparison = compare_all_training_modes(args)
        
    else
        # Run single training mode
        domain = args["domain"]
        eval_mode = Symbol(args["eval-mode"])
        
        # Set appropriate baseline
        baseline = if training_mode == "supervised"
            [:gammazero_supervised]
        elseif training_mode == "selfplay"
            [:gammazero_selfplay]
        elseif training_mode == "curriculum"
            TrainingConfig.CURRICULUM_CONFIG[:use_curriculum] = true
            [:gammazero_curriculum]
        else
            [:gammazero]  # Default
        end
        
        # Run training and evaluation
        runner = EvaluationFramework.run_with_training_config(
            mode = eval_mode,
            baselines = baseline
        )
    end
    
    println("\n✅ Complete!")
end

# Run the script
main()