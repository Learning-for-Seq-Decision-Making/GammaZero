# scripts/run_multi_config_evaluation.jl

using ArgParse
using Random

# Ensure we get the project root directory regardless of where script is run from
const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = dirname(SCRIPT_DIR)  # Goes up from scripts/ to BetaZero.jl/

# Add paths for local modules
push!(LOAD_PATH, joinpath(PROJECT_ROOT, "src"))

include(joinpath(dirname(@__DIR__), "src", "training_config.jl"))
using .TrainingConfig

# Load GammaZero with management modules
include(joinpath(PROJECT_ROOT, "src", "GammaZero.jl"))
using .GammaZero

# Load evaluation module
include(joinpath(PROJECT_ROOT, "src", "gammazero_evaluation.jl"))
using .GammaZeroEvaluation

# Load shared utilities
include(joinpath(PROJECT_ROOT, "src", "gammazero_utils.jl"))
using .GammaZeroUtils

include(joinpath(PROJECT_ROOT, "src", "self_play.jl"))
using .SelfPlay

include(joinpath(PROJECT_ROOT, "src", "curriculum_manager.jl"))
using .CurriculumManager

include(joinpath(dirname(@__DIR__), "src", "evaluation_framework.jl"))
using .EvaluationFramework

function parse_commandline()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--domain", "-d"
            help = "Domain to evaluate"
            arg_type = String
            default = "rocksample"
        "--mode", "-m"
            help = "Evaluation mode (train_test, train_only, test_only)"
            arg_type = String
            default = "train_test"
        "--multi-config-train"
            help = "Enable multi-config training"
            action = :store_true
        "--multi-config-eval"
            help = "Enable multi-config evaluation"
            action = :store_true
        "--multi-config"
            help = "Enable both multi-config training and evaluation"
            action = :store_true
        "--train-configs"
            help = "Training configurations (e.g., '10,10,5;15,15,8' for RockSample)"
            arg_type = String
            default = ""
        "--test-configs"
            help = "Test configurations (e.g., '20,20,10;25,25,12' for RockSample)"
            arg_type = String
            default = ""
        "--baselines"
            help = "Baselines to evaluate"
            arg_type = String
            #default = "gammazero,pomcpow"
            default = "gammazero"
        "--episodes"
            help = "Total training episodes"
            arg_type = Int
        #    #default = 100
        "--seed"
            help = "Random seed"
            arg_type = Int
            default = 42
    end
    
    return parse_args(s)
end

function parse_rocksample_configs(config_str::String)
    configs = []
    if !isempty(config_str)
        for config in split(config_str, ";")
            parts = split(config, ",")
            if length(parts) == 3
                grid_x = parse(Int, parts[1])
                grid_y = parse(Int, parts[2])
                n_rocks = parse(Int, parts[3])
                push!(configs, Dict(:grid_size => (grid_x, grid_y), :n_rocks => n_rocks))
            end
        end
    end
    return configs
end

function main()
    args = parse_commandline()
    
    # Set random seed
    Random.seed!(args["seed"])
    
    domain = args["domain"]
    mode = Symbol(args["mode"])
    
    # Configure domain
    TrainingConfig.configure_domain!(domain)
    
    # Check if domain supports multi-config
    if !TrainingConfig.domain_supports_multi_config(domain)
        if args["multi-config"] || args["multi-config-train"] || args["multi-config-eval"]
            @warn "Domain $domain does not support multi-config. Using single-config mode."
        end
    else
        # Set multi-config flags based on arguments
        if args["multi-config"]
            # Enable both training and evaluation multi-config
            TrainingConfig.TRAINING_CONFIG[:use_multi_config_training] = true
            TrainingConfig.EVAL_CONFIG[:use_multi_config_eval] = true
        else
            # Set individually
            if args["multi-config-train"] && mode in [:train_test, :train_only]
                TrainingConfig.TRAINING_CONFIG[:use_multi_config_training] = true
            end
            if args["multi-config-eval"] && mode in [:train_test, :test_only]
                TrainingConfig.EVAL_CONFIG[:use_multi_config_eval] = true
            end
        end
        
        # Override configurations if provided
        if !isempty(args["train-configs"])
            if domain == "rocksample"
                train_configs = parse_rocksample_configs(args["train-configs"])
                if !isempty(train_configs)
                    TrainingConfig.DOMAIN_EXTENSIONS[domain][:train_configs] = train_configs
                end
            end
        end
        
        if !isempty(args["test-configs"])
            if domain == "rocksample"
                test_configs = parse_rocksample_configs(args["test-configs"])
                if !isempty(test_configs)
                    TrainingConfig.DOMAIN_EXTENSIONS[domain][:test_configs] = test_configs
                end
            end
        end
    end
    
    # Parse baselines
    baseline_list = Symbol.(split(args["baselines"], ","))
    
    # Show configuration
    println("\n" * "="^60)
    println("CONFIGURATION")
    println("="^60)
    println("Domain: $domain")
    println("Mode: $mode")
    println("Domain supports multi-config: $(TrainingConfig.domain_supports_multi_config(domain))")
    println("Multi-Config Training: $(TrainingConfig.should_use_multi_config_training())")
    println("Multi-Config Evaluation: $(TrainingConfig.should_use_multi_config_eval())")
    
    if TrainingConfig.should_use_multi_config_training()
        println("\nTraining Configurations:")
        for cfg in TrainingConfig.get_domain_train_configs(domain)
            println("  $cfg")
        end
    end
    
    if TrainingConfig.should_use_multi_config_eval()
        println("\nTest Configurations:")
        for cfg in TrainingConfig.get_domain_test_configs(domain)
            println("  $cfg")
        end
    end
    
    println("\nBaselines: $baseline_list")
    println("Total Episodes: $(args["episodes"])")
    println("="^60 * "\n")
    
    # Run evaluation
    
    runner = EvaluationFramework.run_with_training_config(
        mode = mode,
        baselines = baseline_list
    )
    
    return runner
end

    main()