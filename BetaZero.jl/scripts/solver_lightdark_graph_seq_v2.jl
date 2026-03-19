# scripts/solver_lightdark_graph_seq.jl
# Minimal runner script for GammaZero training on LightDark

# Add paths for local modules
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

# Load required packages
using BetaZero
using POMDPs
using LightDark

# Load GammaZero and evaluation modules
include(joinpath(@__DIR__, "..", "src", "GammaZero.jl"))
using .GammaZero

include(joinpath(@__DIR__, "..", "src", "gammazero_evaluation.jl"))
using .GammaZeroEvaluation

# Include domain-specific conversion functions
include("lightdark_graph_conversion.jl")

# Include main training functions
include("train_lightdark_graph_seq.jl")

# Import evaluation modes for configuration
using .GammaZeroEvaluation: EvalMode, VALUE_ONLY, POLICY_ONLY, VALUE_AND_POLICY, RAW_POLICY, RAW_VALUE

# ====================================================================
# CONFIGURATION SECTION
# ====================================================================

# Configuration struct for organized hyperparameters
struct TrainingConfig
    use_lightdark_5::Bool
    n_collect::Int
    n_epochs::Int
    batch_size::Int
    learning_rate::Float64
    n_mcts_iterations_train::Int
    n_mcts_iterations_eval::Int
    save_dir::String
    n_eval_episodes::Int
    eval_modes::Vector{EvalMode}
end

# Predefined configurations
const QUICK_TEST = TrainingConfig(
    false,  # use_lightdark_5
    10,     # n_collect
    5,      # n_epochs
    4,      # batch_size
    1e-3,   # learning_rate
    30,     # n_mcts_iterations_train
    30,     # n_mcts_iterations_eval
    "lightdark_test_results/",
    20,     # n_eval_episodes
    [VALUE_ONLY]  # Just test one mode for speed
)

const STANDARD = TrainingConfig(
    false,  # use_lightdark_5
    500,    # n_collect
    100,    # n_epochs
    32,     # batch_size
    1e-3,   # learning_rate
    100,    # n_mcts_iterations_train
    100,    # n_mcts_iterations_eval
    "lightdark_standard_results/",
    100,    # n_eval_episodes
    [VALUE_ONLY, VALUE_AND_POLICY]
)

const FULL = TrainingConfig(
    false,  # use_lightdark_5
    1000,   # n_collect
    200,    # n_epochs
    32,     # batch_size
    1e-3,   # learning_rate
    200,    # n_mcts_iterations_train
    200,    # n_mcts_iterations_eval
    "lightdark_full_results/",
    200,    # n_eval_episodes
    [RAW_POLICY, RAW_VALUE, VALUE_ONLY, POLICY_ONLY, VALUE_AND_POLICY]
)

# ====================================================================
# RUNNER FUNCTIONS
# ====================================================================

"""
    run_training(config; verbose)

Main runner function that uses the configuration to train GammaZero.
"""
function run_training(config::TrainingConfig=STANDARD; verbose::Bool=true)
    if verbose
        println("="^60)
        println("Starting GammaZero Training for LightDark")
        println("="^60)
        println("Configuration:")
        println("  Problem: LightDark($(config.use_lightdark_5 ? 5 : 10))")
        println("  Episodes: $(config.n_collect)")
        println("  Epochs: $(config.n_epochs)")
        println("  Batch size: $(config.batch_size)")
        println("  Learning rate: $(config.learning_rate)")
        println("  MCTS iterations (train): $(config.n_mcts_iterations_train)")
        println("  MCTS iterations (eval): $(config.n_mcts_iterations_eval)")
        println("  Evaluation modes: $(config.eval_modes)")
        println("  Save directory: $(config.save_dir)")
        println("="^60)
    end
    
    # Call the main training function from train_lightdark_graph_seq.jl
    policy, solver, results = train_lightdark_gnn_sequential(
        use_lightdark_5=config.use_lightdark_5,
        n_collect=config.n_collect,
        n_epochs=config.n_epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        n_mcts_iterations_train=config.n_mcts_iterations_train,
        n_mcts_iterations_eval=config.n_mcts_iterations_eval,
        n_eval_episodes=config.n_eval_episodes,
        eval_modes=config.eval_modes,
        save_dir=config.save_dir,
        verbose=verbose
    )
    
    if verbose
        println("\n" * "="^60)
        println("Training Complete!")
        println("Results saved to: $(config.save_dir)")
        println("="^60)
    end
    
    return policy, solver, results
end

# Convenience functions for common use cases
quick_test() = run_training(QUICK_TEST)
standard_training() = run_training(STANDARD)
full_training() = run_training(FULL)

"""
    custom_training(; kwargs...)

Create a custom training configuration.
"""
function custom_training(;
    n_collect::Int=500,
    n_epochs::Int=100,
    n_mcts_iterations_train::Int=100,
    n_mcts_iterations_eval::Int=100,
    batch_size::Int=32,
    learning_rate::Float64=1e-3,
    eval_modes::Vector{EvalMode}=[VALUE_AND_POLICY],
    save_dir::String="lightdark_custom_results/",
    use_lightdark_5::Bool=false,
    n_eval_episodes::Int=100,
    verbose::Bool=true)
    
    config = TrainingConfig(
        use_lightdark_5,
        n_collect,
        n_epochs,
        batch_size,
        learning_rate,
        n_mcts_iterations_train,
        n_mcts_iterations_eval,
        save_dir,
        n_eval_episodes,
        eval_modes
    )
    return run_training(config; verbose=verbose)
end

"""
    evaluate_policy(policy_path; kwargs...)

Evaluate an existing policy file.
"""
function evaluate_policy(policy_path::String;
                        n_episodes::Int=100,
                        n_mcts_iterations::Int=100,
                        use_lightdark_5::Bool=false)
    return evaluate_existing_policy(
        policy_path;
        n_episodes=n_episodes,
        n_mcts_iterations=n_mcts_iterations,
        use_lightdark_5=use_lightdark_5
    )
end

# ====================================================================
# MAIN EXECUTION
# ====================================================================

#if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) > 0
        mode = ARGS[1]
        
        if mode == "test"
            println("Running quick test configuration...")
            policy, solver, results = quick_test()
            
        elseif mode == "standard"
            println("Running standard configuration...")
            policy, solver, results = standard_training()
            
        elseif mode == "full"
            println("Running full configuration...")
            policy, solver, results = full_training()
            
        elseif mode == "evaluate" && length(ARGS) > 1
            policy_path = ARGS[2]
            println("Evaluating policy: $policy_path")
            results = evaluate_policy(policy_path)
            
        elseif mode == "custom"
            # Parse custom parameters from command line
            println("Running custom configuration...")
            
            # Default custom values
            n_collect = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 500
            n_epochs = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 100
            n_mcts = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 100
            
            policy, solver, results = custom_training(
                n_collect=n_collect,
                n_epochs=n_epochs,
                n_mcts_iterations_train=n_mcts,
                n_mcts_iterations_eval=n_mcts
            )
            
        else
            println("Unknown mode: $mode")
            println("\nUsage:")
            println("  julia solver_lightdark_graph_seq.jl test              # Quick test run")
            println("  julia solver_lightdark_graph_seq.jl standard          # Standard training")
            println("  julia solver_lightdark_graph_seq.jl full              # Full training with all eval modes")
            println("  julia solver_lightdark_graph_seq.jl evaluate <path>   # Evaluate existing policy")
            println("  julia solver_lightdark_graph_seq.jl custom [n_collect] [n_epochs] [n_mcts]")
            exit(1)
        end
    else
        println("No mode specified. Running quick test.")
        println("See usage: julia solver_lightdark_graph_seq.jl --help")
        policy, solver, results = quick_test()
    end
#end