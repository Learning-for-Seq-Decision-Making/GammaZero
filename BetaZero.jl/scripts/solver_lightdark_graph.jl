# solver_lightdark_graph.jl - Main script to run LightDark GNN training

using Distributed

# Add workers BEFORE loading any modules
function setup_workers(n_workers::Int=4)
    if nworkers() < n_workers
        #addprocs(n_workers - nworkers() + 1)
        addprocs(n_workers - nworkers() + 1; 
                exeflags="--project=$(Base.active_project())")
    end
end

# Setup workers first
setup_workers(4)

# Load modules on all workers
@everywhere begin
    push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
    using BetaZero
    using LightDark
    using ParticleFilters
    using ParticleBeliefs
    using POMDPs
    using MCTS
end

# Load GammaZero on all workers
@everywhere include(joinpath(@__DIR__, "..", "src", "GammaZero.jl"))
@everywhere using .GammaZero

# Include the domain-specific files on all workers
@everywhere include(joinpath(@__DIR__, "lightdark_graph_conversion.jl"))
@everywhere include(joinpath(@__DIR__, "lightdark_graph.jl"))

# Include the training script on the main process only
include(joinpath(@__DIR__, "train_lightdark_graph.jl"))

# Configuration struct for cleaner parameter passing
struct TrainingConfig
    use_lightdark_5::Bool
    n_collect::Int
    n_epochs::Int
    batch_size::Int
    learning_rate::Float64
    n_mcts_iterations::Int
    use_parallel::Bool
    save_dir::String
    n_eval_episodes::Int
end

# Default configurations
const QUICK_TEST = TrainingConfig(
    false,  # use_lightdark_5
    50,     # n_collect
    20,     # n_epochs
    32,     # batch_size
    1e-3,   # learning_rate
    30,     # n_mcts_iterations
    true,   # use_parallel
    #false,   # use_parallel
    "lightdark_test_results/",
    50      # n_eval_episodes
)

const STANDARD = TrainingConfig(
    false,  # use_lightdark_5
    500,    # n_collect
    100,    # n_epochs
    32,     # batch_size
    1e-3,   # learning_rate
    100,    # n_mcts_iterations
    true,   # use_parallel
    "lightdark_standard_results/",
    100     # n_eval_episodes
)

const FULL = TrainingConfig(
    false,  # use_lightdark_5
    1000,   # n_collect
    200,    # n_epochs
    32,     # batch_size
    1e-3,   # learning_rate
    200,    # n_mcts_iterations
    true,   # use_parallel
    "lightdark_full_results/",
    200     # n_eval_episodes
)

# Main training function with configuration
function run_training(config::TrainingConfig=STANDARD; verbose::Bool=true)
    if verbose
        println("="^60)
        println("Starting GammaZero Training for LightDark")
        println("="^60)
        println("Configuration:")
        println("  Problem: LightDark($(config.use_lightdark_5 ? 5 : 10))")
        println("  Episodes: $(config.n_collect)")
        println("  Epochs: $(config.n_epochs)")
        println("  MCTS iterations: $(config.n_mcts_iterations)")
        println("  Parallel: $(config.use_parallel)")
        println("  Workers: $(nworkers())")
        println("="^60)
    end
    
    # Setup problem
    pomdp = config.use_lightdark_5 ? 
        LightDarkPOMDP(
            light_loc=5,
            sigma = y->abs(y - 5)/sqrt(2) + 1e-2,
            correct_r=10,
            incorrect_r=-10
        ) : LightDarkPOMDP()
    
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Train with automatic fallback
    local policy, solver, results
    
    if config.use_parallel
        policy, solver, results = train_lightdark_gnn_enhanced(
            use_lightdark_5=config.use_lightdark_5,
            n_collect=config.n_collect,
            n_epochs=config.n_epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            n_mcts_iterations=config.n_mcts_iterations,
            use_parallel=true,
            save_dir=config.save_dir
        )
        #=
        catch e
            @warn "Parallel execution failed: $e\nFalling back to sequential mode..."
            policy, solver, results = train_lightdark_gnn_enhanced(
                use_lightdark_5=config.use_lightdark_5,
                n_collect=config.n_collect,
                n_epochs=config.n_epochs,
                batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                n_mcts_iterations=config.n_mcts_iterations,
                use_parallel=false,
                save_dir=config.save_dir
            )
        =#
    else
        policy, solver, results = train_lightdark_gnn_enhanced(
            use_lightdark_5=config.use_lightdark_5,
            n_collect=config.n_collect,
            n_epochs=config.n_epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            n_mcts_iterations=config.n_mcts_iterations,
            use_parallel=false,
            save_dir=config.save_dir
        )
    end
    
    # Evaluate
    if verbose
        println("\n" * "="^60)
        println("Evaluating trained policy...")
    end
    
    eval_results = evaluate_gnn_policy(pomdp, policy, updater; 
                                       n_episodes=config.n_eval_episodes)
    
    if verbose
        println("="^60)
        println("Training Complete!")
        println("="^60)
        println("Results:")
        println("  Mean Return: $(round(eval_results.mean_return, digits=2))")
        println("  Std Return: $(round(eval_results.std_return, digits=2))")
        println("  Accuracy: $(round(eval_results.mean_accuracy * 100, digits=1))%")
        println("  Results saved to: $(config.save_dir)")
        println("="^60)
    end
    
    return policy, solver, eval_results
end

# Convenience functions for common use cases
quick_test() = run_training(QUICK_TEST)
standard_training() = run_training(STANDARD)
full_training() = run_training(FULL)

# Custom configuration helper
function custom_training(;
    n_collect::Int=500,
    n_epochs::Int=100,
    n_mcts_iterations::Int=100,
    use_parallel::Bool=true,
    kwargs...)
    
    config = TrainingConfig(
        false,  # use_lightdark_5
        n_collect,
        n_epochs,
        32,     # batch_size
        1e-3,   # learning_rate
        n_mcts_iterations,
        use_parallel,
        "lightdark_custom_results/",
        100     # n_eval_episodes
    )
    run_training(config; kwargs...)
end

# Run if called directly
if abspath(PROGRAM_FILE) == @__FILE__
    # Parse command line arguments if provided
    if length(ARGS) > 0
        mode = ARGS[1]
        if mode == "test"
            policy, solver, results = quick_test()
        elseif mode == "standard"
            policy, solver, results = standard_training()
        elseif mode == "full"
            policy, solver, results = full_training()
        else
            println("Unknown mode: $mode")
            println("Usage: julia solver_lightdark_graph.jl [test|standard|full]")
            exit(1)
        end
    else
        # Default to standard training
        println("No mode specified. Running standard training.")
        println("Usage: julia solver_lightdark_graph.jl [test|standard|full]")
        policy, solver, results = standard_training()
    end
end