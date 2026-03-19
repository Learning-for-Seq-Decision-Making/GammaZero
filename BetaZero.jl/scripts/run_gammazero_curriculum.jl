# scripts/run_gammazero_curriculum.jl

#ENV["JULIA_CUDA_IGNORE_SYSTEM_PATHS"] = "1"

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

include(joinpath(PROJECT_ROOT, "src", "gammazero_utils.jl"))
using .GammaZeroUtils

include(joinpath(PROJECT_ROOT, "src", "self_play.jl"))
using .SelfPlay


include(joinpath(PROJECT_ROOT, "src", "curriculum_manager.jl"))
using .CurriculumManager

include(joinpath(PROJECT_ROOT, "src", "evaluation_framework.jl"))
using .EvaluationFramework

function parse_commandline()
    s = ArgParseSettings()
    
    # Basic configuration
    @add_arg_table! s begin
        "--domain", "-d"
            help = "Domain to evaluate (lightdark, rocksample, lasertag)"
            arg_type = String
            default = "rocksample"
        
        "--seed"
            help = "Random seed"
            arg_type = Int
            default = 42
        
        "--output-dir"
            help = "Directory for results"
            arg_type = String
            default = "comparison_results"
    end
    
    # Training configuration
    @add_arg_table! s begin
        "--mode"
            help = "Execution mode: train_test, train_only, test_only"
            arg_type = String
            default = "train_test"

        "--n-epochs"
            help = "Number of training epochs"
            arg_type = Int
            default = -1  # -1 means use config default
        
        "--batch-size"
            help = "Batch size for training"
            arg_type = Int
            default = -1
        
        "--learning-rate", "--lr"
            help = "Learning rate"
            arg_type = Float64
            default = -1.0
        
        "--weight-decay", "--wd"
            help = "Weight decay"
            arg_type = Float64
            default = -1.0
        
        "--training-split"
            help = "Train/validation split ratio"
            arg_type = Float64
            default = -1.0
        
        "--device"
            help = "Device to use (cpu/gpu)"
            arg_type = String
            default = ""
    end
    
    # Collection configuration
    @add_arg_table! s begin
        "--n-collect"
            help = "Number of episodes to collect"
            arg_type = Int
            default = -1
        
        "--n-mcts-iterations"
            help = "MCTS iterations for data collection"
            arg_type = Int
            default = -1
        
        "--max-steps"
            help = "Max steps per episode (training)"
            arg_type = Int
            default = -1
        
        "--max-steps-eval"
            help = "Max steps per episode (evaluation)"
            arg_type = Int
            default = -1
        
        "--exploration-constant"
            help = "Exploration constant for MCTS"
            arg_type = Float64
            default = -1.0
    end
    
    # GNN configuration
    @add_arg_table! s begin
        "--hidden-dim"
            help = "Hidden dimension size"
            arg_type = Int
            default = -1
        
        "--gnn-rounds"
            help = "Number of GNN rounds"
            arg_type = Int
            default = -1
        
        "--n-heads"
            help = "Number of attention heads"
            arg_type = Int
            default = -1
        
        "--dropout"
            help = "Dropout rate"
            arg_type = Float32
            default = -1.0f0
        
        "--attn-dropout", "--ad"
            help = "Attention dropout rate"
            arg_type = Float32
            default = -1.0f0
        
        "--num-mlp-layers"
            help = "Number of MLP layers"
            arg_type = Int
            default = -1
        
        "--use-global-node"
            help = "Use global node"
            arg_type = Bool
            default = nothing
        
        "--train-mode"
            help = "Training mode (main/policy_only/value_only)"
            arg_type = String
            default = ""
    end
    
    # Evaluation configuration
    @add_arg_table! s begin
        "--n-eval-episodes"
            help = "Number of evaluation episodes"
            arg_type = Int
            default = -1
        
        "--n-mcts-iterations-eval"
            help = "MCTS iterations for evaluation"
            arg_type = Int
            default = -1
        
        "--eval-exploration-constant"
            help = "Exploration constant for evaluation"
            arg_type = Float64
            default = -1.0
        
        "--eval-modes"
            help = "Evaluation modes (comma-separated: RAW_POLICY,RAW_VALUE,VALUE_AND_POLICY)"
            arg_type = String
            default = ""
        
        "--run-raw-value-n-obs"
            help = "Number of observations for raw value evaluation"
            arg_type = Int
            default = -1
    end
    
    # Training type configuration
    @add_arg_table! s begin
        "--training-type"
            help = "Training type: supervised, selfplay, curriculum, compare_all"
            arg_type = String
            default = "supervised"
        
        "--enable-curriculum"
            help = "Enable curriculum learning"
            action = :store_true
        
        "--curriculum-mode"
            help = "Curriculum mode: sequential or mixed"
            arg_type = String
            default = ""
        
        "--use-multi-config"
            help = "Use multi-config training/eval"
            arg_type = Bool
            default = nothing
    end
    
    return parse_args(s)
end

function apply_config_overrides!(args)
    """
    Apply command-line arguments to override configuration values.
    """
    
    # Training overrides
    if args["n-epochs"] > 0
        TrainingConfig.override_config!(n_epochs = args["n-epochs"])
    end
    
    if args["batch-size"] > 0
        TrainingConfig.override_config!(batch_size = args["batch-size"])
    end
    
    if args["learning-rate"] > 0
        TrainingConfig.override_config!(learning_rate = args["learning-rate"])
    end
    
    if args["weight-decay"] >= 0
        TrainingConfig.override_config!(weight_decay = args["weight-decay"])
    end
    
    if args["training-split"] > 0
        TrainingConfig.override_config!(training_split = args["training-split"])
    end
    
    if !isempty(args["device"])
        device = args["device"] == "gpu" ? :gpu : :cpu
        TrainingConfig.override_config!(device = device)
    end
    
    # Collection overrides
    if args["n-collect"] > 0
        TrainingConfig.override_config!(n_collect = args["n-collect"])
    end
    
    if args["n-mcts-iterations"] > 0
        TrainingConfig.override_config!(n_mcts_iterations = args["n-mcts-iterations"])
    end
    
    if args["max-steps"] > 0
        TrainingConfig.override_config!(max_steps = args["max-steps"])
    end
    
    if args["max-steps-eval"] > 0
        TrainingConfig.override_config!(max_steps_eval = args["max-steps-eval"])
    end
    
    if args["exploration-constant"] > 0
        TrainingConfig.override_config!(exploration_constant = args["exploration-constant"])
    end
    
    # GNN overrides
    if args["hidden-dim"] > 0
        TrainingConfig.override_config!(hidden_dim = args["hidden-dim"])
    end
    
    if args["gnn-rounds"] > 0
        TrainingConfig.override_config!(gnn_rounds = args["gnn-rounds"])
    end
    
    if args["n-heads"] > 0
        TrainingConfig.override_config!(n_heads = args["n-heads"])
    end
    
    if args["dropout"] >= 0
        TrainingConfig.override_config!(dropout = args["dropout"])
    end
    
    if args["attn-dropout"] >= 0
        TrainingConfig.override_config!(attn_dropout = args["attn-dropout"])
    end
    
    if args["num-mlp-layers"] > 0
        TrainingConfig.override_config!(num_mlp_layers = args["num-mlp-layers"])
    end
    
    if !isnothing(args["use-global-node"])
        TrainingConfig.override_config!(use_global_node = args["use-global-node"])
    end
    
    if !isempty(args["train-mode"])
        TrainingConfig.override_config!(train_mode = args["train-mode"])
    end
    
    # Evaluation overrides
    if args["n-eval-episodes"] > 0
        TrainingConfig.override_config!(n_eval_episodes = args["n-eval-episodes"])
    end
    
    if args["n-mcts-iterations-eval"] > 0
        TrainingConfig.override_config!(n_mcts_iterations_eval = args["n-mcts-iterations-eval"])
    end
    
    if args["eval-exploration-constant"] > 0
        TrainingConfig.override_config!(eval_exploration_constant = args["eval-exploration-constant"])
    end
    
    if !isempty(args["eval-modes"])
        modes = split(args["eval-modes"], ",")
        TrainingConfig.override_config!(eval_modes = modes)
    end
    
    if args["run-raw-value-n-obs"] > 0
        TrainingConfig.override_config!(run_raw_value_n_obs = args["run-raw-value-n-obs"])
    end
    
    # Curriculum overrides
    if args["enable-curriculum"]
        TrainingConfig.override_config!(use_curriculum = true)
    end
    
    if !isempty(args["curriculum-mode"])
        mode = Symbol(args["curriculum-mode"])
        TrainingConfig.override_config!(curriculum_mode = mode)
    end
    
    if !isnothing(args["use-multi-config"])
        TrainingConfig.override_config!(use_multi_config_training = args["use-multi-config"])
        TrainingConfig.override_config!(use_multi_config_eval = args["use-multi-config"])
    end
end

function run_single_training_mode(domain::String, mode::Symbol, training_type::String)
    """
    Run a single training configuration and return the results.
    """
    
    println("\n" * "="^60)
    println("Training: $training_type")
    println("="^60)
    
    # Print current configuration
    println("\nActive Configuration:")
    println("  Learning Rate: $(TrainingConfig.TRAINING_CONFIG[:learning_rate])")
    println("  GNN Rounds: $(TrainingConfig.GNN_CONFIG[:gnn_rounds])")
    println("  Attention Dropout: $(TrainingConfig.GNN_CONFIG[:attn_dropout])")
    println("  N Heads: $(TrainingConfig.GNN_CONFIG[:n_heads])")
    println("  Eval Episodes: $(TrainingConfig.EVAL_CONFIG[:n_eval_episodes])")
    println("  Eval Modes: $(TrainingConfig.EVAL_CONFIG[:eval_modes])")
    println("  Raw Value N Obs: $(TrainingConfig.EVAL_CONFIG[:run_raw_value_n_obs])")
    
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
    output_dir = args["output-dir"]
    
    println("\n" * "="^80)
    println("COMPARING ALL TRAINING MODES")
    println("="^80)
    println("Domain: $domain")
    println("N Training Episodes: $(TrainingConfig.COLLECTION_CONFIG[:n_collect])")
    println("N Evaluation Episodes: $(TrainingConfig.EVAL_CONFIG[:n_eval_episodes])")
    
    results = Dict{String, Any}()
    
    # 1. Train supervised model
    println("\n[1/3] SUPERVISED LEARNING")
    TrainingConfig.override_config!(use_curriculum = false)
    runner_supervised = run_single_training_mode(domain, :train_test, "supervised")
    results["supervised"] = runner_supervised
    
    # 2. Train self-play model
    println("\n[2/3] SELF-PLAY")
    TrainingConfig.override_config!(use_curriculum = false)
    runner_selfplay = run_single_training_mode(domain, :train_test, "selfplay")
    results["selfplay"] = runner_selfplay
    
    # 3. Train curriculum model (if domain supports it)
    if TrainingConfig.domain_supports_multi_config(domain)
        println("\n[3/3] CURRICULUM LEARNING")
        TrainingConfig.override_config!(use_curriculum = true)
        runner_curriculum = run_single_training_mode(domain, :train_test, "curriculum")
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
    
    # Configure domain first
    TrainingConfig.configure_domain!(args["domain"])
    
    # Apply command-line overrides
    apply_config_overrides!(args)
    
    # Determine execution mode
    exec_mode = Symbol(replace(args["mode"], "_" => "_"))  # Convert to symbol


    if args["mode"] == "train_test"
        exec_mode = :train_test
    elseif args["mode"] == "train_only"
        exec_mode = :train_only
    elseif args["mode"] == "test_only"
        exec_mode = :test_only
    else
        error("Invalid mode: $(args["mode"]). Must be train_test, train_only, or test_only")
    end
    
    # Run based on training type
    training_type = args["training-type"]
    
    if training_type == "compare_all"
        # For compare_all, use the specified mode for all comparisons
        results = Dict{String, Any}()
        
        println("\n[1/3] SUPERVISED LEARNING")
        TrainingConfig.override_config!(use_curriculum = false)
        runner_supervised = run_single_training_mode(args["domain"], exec_mode, "supervised")
        results["supervised"] = runner_supervised
        
        println("\n[2/3] SELF-PLAY")
        TrainingConfig.override_config!(use_curriculum = false)
        runner_selfplay = run_single_training_mode(args["domain"], exec_mode, "selfplay")
        results["selfplay"] = runner_selfplay
        
        if TrainingConfig.domain_supports_multi_config(args["domain"])
            println("\n[3/3] CURRICULUM LEARNING")
            TrainingConfig.override_config!(use_curriculum = true)
            runner_curriculum = run_single_training_mode(args["domain"], exec_mode, "curriculum")
            results["curriculum"] = runner_curriculum
        end
        
        comparison_data = create_comparison_table(results, args["domain"])
        mkpath(args["output-dir"])
        save_comparison_results(comparison_data, args["output-dir"])
        display_comparison_summary(comparison_data)
        
    else
        # Run single training mode with specified execution mode
        baseline = if training_type == "supervised"
            [:gammazero_supervised]
        elseif training_type == "selfplay"
            [:gammazero_selfplay]
        elseif training_type == "curriculum"
            TrainingConfig.override_config!(use_curriculum = true)
            [:gammazero_curriculum]
        else
            [:gammazero]
        end

        #println("\nExecution Mode: $exec_mode" )
        #println("Eval modes set to: $(TrainingConfig.EVAL_CONFIG[:eval_modes])")
        #exit()
        
        # Run with specified mode
        runner = EvaluationFramework.run_with_training_config(
            mode = exec_mode,
            baselines = baseline
        )
    end
    
    println("\n✅ Complete!")
end

main()