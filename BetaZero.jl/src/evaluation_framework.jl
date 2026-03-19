# src/evaluation_framework.jl
# Comprehensive evaluation framework for comparing GammaZero with baselines
module EvaluationFramework

using ..TrainingConfig
using ..GammaZero
using ..GammaZeroEvaluation
using ..GammaZeroUtils
using ..CurriculumManager
using ..SelfPlay

using BetaZero
using POMDPs
using POMDPTools
using ParticleFilters
using ParticleBeliefs
using ProgressMeter
using Statistics
using Random
using JLD2
using BSON
using Plots
using DataFrames
using CSV
using Dates
using LightDark
using JSON
using JSON3
using InteractiveUtils
using Distributed
using LaserTag
using StaticArrays
#using RockSample
#using MinEx

# Import baseline solvers
using POMCPOW
using AdaOPS
using ARDESPOT

export EvaluationConfig, EvaluationRunner
export run_evaluation, run_comparison, run_mode
export run_with_training_config

const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = dirname(SCRIPT_DIR)  # Goes up from scripts/ to BetaZero.jl/
include(joinpath(PROJECT_ROOT, "scripts", "baselines_gammazero.jl"))
include(joinpath(PROJECT_ROOT, "src", "compare_beta_gamma.jl"))
using .BaselinesGammaZero


function lightdark_belief_reward(pomdp, b, a, bp)
    return mean(reward(pomdp, s, a) for s in ParticleFilters.particles(b))
end

function create_betazero_solver_policy(pomdp, up)
    # Create the POMDP and updater first
    #pomdp = LightDarkPOMDP()
    #up = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    policy = BetaZero.load_policy("policy_lightdark.bson")

    solver = BetaZeroSolver(pomdp=pomdp,
                            updater=up,
                            belief_reward=lightdark_belief_reward,
                            params=BetaZeroParameters(
                                n_iterations=50,
                                n_data_gen=500,
                                n_holdout=100,
                            ),
                            collect_metrics=true,
                            verbose=true,
                            save_plots=true,
                            plot_incremental_data_gen=true,
                            plot_incremental_holdout=true)

    # Neural network
    solver.nn_params.training_epochs = 10
    solver.nn_params.n_samples = 100_000
    solver.nn_params.verbose_update_frequency = 100
    solver.nn_params.batchsize = 1024
    solver.nn_params.learning_rate = 1e-3
    solver.nn_params.λ_regularization = 1e-5
    solver.nn_params.use_dropout = true
    return solver,policy.surrogate
end

# ============================================
# Configuration Structure
# ============================================

mutable struct EvaluationConfig
    # Mode settings
    mode::Symbol  # :train_test, :train_only, :test_only
    
    # Domain settings
    domain_name::String
    pomdp::POMDP
    updater::POMDPs.Updater
    
    # Baseline settings
    baselines::Vector{Symbol}  # [:gammazero, :betazero, :pomcpow, :adaops, :despot, :mcts, :random]
    baseline_configs::Dict{Symbol, Dict{Symbol, Any}}
    
    # Training settings (for GammaZero/BetaZero)
    collection_params::Dict{Symbol, Any}
    training_params::Dict{Symbol, Any}
    gnn_params::Union{Nothing, Any}  # GammaZero.GNNParameters
    
    # Graph converter for GammaZero
    graph_converter::Union{Nothing, Function}
    
    # Evaluation settings
    n_eval_episodes::Int
    n_mcts_iterations_eval::Int
    eval_exploration_constant::Float64
    max_steps::Int
    eval_modes::Vector{Symbol}  # [:value_only, :policy_only, :value_and_policy, :raw_policy, :raw_value]
    run_raw_value_n_obs::Int  # Number of observations to sample when using raw value network
    compare_with_betazero::Bool  # Whether to run comparison with BetaZero
    max_steps_eval::Int  # Maximum steps during evaluation episodes
    
    # Data management settings
    use_existing_dataset::Bool
    use_existing_model::Bool
    data_dir::String
    model_dir::String
    results_dir::String
    ignore_defaults::Dict{String, Any}
    
    # Plotting and saving
    save_results::Bool
    plot_results::Bool
    verbose::Bool
    seed::Int
end

# Default configuration constructor
function EvaluationConfig(;
    mode::Symbol = :train_test,
    domain_name::String = "lightdark",
    pomdp::POMDP = nothing,
    updater::POMDPs.Updater = nothing,
    baselines::Vector{Symbol} = [:gammazero, :pomcpow, :adaops],
    baseline_configs::Dict{Symbol, Dict{Symbol, Any}} = Dict(),
    collection_params::Dict{Symbol, Any} = Dict(:n_episodes => 100, :n_mcts_iterations => 100),
    #collection_params::Dict{Symbol, Real} = Dict(:n_episodes => 100, :n_mcts_iterations => 100),
    training_params::Dict{Symbol, Any} = Dict(:n_epochs => 50, :batch_size => 32),
    gnn_params::Any = nothing,
    graph_converter::Union{Nothing, Function} = nothing,
    n_eval_episodes::Int = 100,
    n_mcts_iterations_eval::Int = 10,
    eval_exploration_constant::Float64 = 1.0,
    max_steps::Int = 100,
    eval_modes::Vector{Symbol} = [:value_and_policy],
    run_raw_value_n_obs::Int = 5,
    compare_with_betazero::Bool = false ,
    max_steps_eval::Int = 50,
    use_existing_dataset::Bool = true,
    use_existing_model::Bool = true,
    data_dir::String = "data",
    model_dir::String = "models",
    results_dir::String = "results",
    ignore_defaults::Dict{String, Any} = Dict{String, Any}(),
    save_results::Bool = true,
    plot_results::Bool = true,
    verbose::Bool = false,
    seed::Int = 42,
)
    # Create default POMDP and updater if not provided
    if isnothing(pomdp)
        pomdp, updater = create_domain(domain_name)
    elseif isnothing(updater)
        updater = create_default_updater(pomdp)
    end
    
    return EvaluationConfig(
        mode, domain_name, pomdp, updater,
        baselines, baseline_configs,
        collection_params, training_params, gnn_params,
        graph_converter,
        n_eval_episodes, n_mcts_iterations_eval,eval_exploration_constant,
        max_steps, eval_modes,run_raw_value_n_obs,
        compare_with_betazero,max_steps_eval,
        use_existing_dataset, use_existing_model,
        data_dir, model_dir, results_dir, ignore_defaults,
        save_results, plot_results, verbose, seed,
    )
end

"""
Configuration for model selection during evaluation.
Add this to your config or as a parameter.
"""
struct ModelSelectionConfig
    metrics::Vector{String}  # e.g., ["training", "validation", "combined"]
    model_indices::Dict{String, Vector{Int}}  # Which ranked models to use for each metric
end

# Default: use best model from each metric
function default_model_selection()
    return ModelSelectionConfig(
        ["training", "validation", "combined"],
        Dict(
            "training" => [1],      # Best training model
            "validation" => [1],    # Best validation model
            "combined" => [1]       # Best combined model
        )
    )
end

# Alternative: evaluate top 2 from each metric
function top_two_model_selection()
    return ModelSelectionConfig(
        ["training", "validation", "combined"],
        Dict(
            "training" => [1, 2],
            "validation" => [1, 2],
            "combined" => [1, 2]
        )
    )
end

# Alternative: only validation models
function validation_only_selection(;position=1)
    return ModelSelectionConfig(
        ["validation"],
        Dict("validation" => [position])
    )
end


"""
Track evaluated models to avoid re-evaluation within a single run.
Stores mapping from save_path to result key.
"""
mutable struct EvaluationTracker
    evaluated_paths::Dict{String, Symbol}  # save_path -> result_key
    evaluation_cache::Dict{Symbol, Dict}    # result_key -> results
end

EvaluationTracker() = EvaluationTracker(Dict{String, Symbol}(), Dict{Symbol, Dict}())


"""
Check if a model has already been evaluated in this run.
Returns (already_evaluated, result_key, cached_results)
"""
function check_if_evaluated(tracker::EvaluationTracker, save_path::String)
    if haskey(tracker.evaluated_paths, save_path)
        result_key = tracker.evaluated_paths[save_path]
        cached_results = get(tracker.evaluation_cache, result_key, nothing)
        return (true, result_key, cached_results)
    end
    return (false, nothing, nothing)
end


"""
Register a model as evaluated in this run.
"""
function register_evaluation!(tracker::EvaluationTracker, save_path::String, 
                              result_key::Symbol, results::Dict)
    tracker.evaluated_paths[save_path] = result_key
    tracker.evaluation_cache[result_key] = results
end

# ============================================
# Integration with TrainingConfig
# ============================================

"""
    run_with_training_config(; mode=:test_only, baselines=[:gammazero, :pomcpow, :adaops])

Run evaluation using the existing TrainingConfig module settings.
This is the main entry point when using the centralized configuration.
"""
function run_with_training_config(;
    mode::Symbol = :test_only,
    baselines::Vector{Symbol} = [:gammazero, :pomcpow, :adaops],
    #additional_baseline_configs::Dict{Symbol, Dict{Symbol, Any}} = Dict(),
    additional_baseline_configs::Dict{Symbol, Dict{Symbol, Any}} = Dict{Symbol, Dict{Symbol, Any}}(), # Specify the type
    project_root::String = dirname(@__DIR__)  # Assumes this file is in src/
)
    
    # Extract configurations
    domain_config = TrainingConfig.DOMAIN_CONFIG
    collection_config = TrainingConfig.COLLECTION_CONFIG
    gnn_config = TrainingConfig.GNN_CONFIG
    training_config = TrainingConfig.TRAINING_CONFIG
    eval_config = TrainingConfig.EVAL_CONFIG

    # Setup problem
    pomdp, updater = GammaZeroUtils.setup_domain_from_config(domain_config)
    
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
        use_global_node = gnn_config[:use_global_node],
        ablation = get(gnn_config, :ablation, ""),
        train_mode = get(gnn_config, :train_mode, "main")
    )
    
    # Get graph converter for the domain
    graph_converter = GammaZeroUtils.get_domain_graph_converter(domain_config[:domain_name], pomdp, updater)
    
    # Set up baseline configurations
    baseline_configs = Dict{Symbol, Dict{Symbol, Any}}()
    
    # Default configurations for baselines
    baseline_configs[:pomcpow] = Dict(
        :n_iterations => collection_config[:n_mcts_iterations],
        :use_heuristics => true,
        :override => false
    )
    
    baseline_configs[:adaops] = Dict(
        :use_fixed_bounds => true,
        :use_rocksample_mdp_solution => false
    )
    
    baseline_configs[:despot] = Dict(
        :use_fixed_bounds => false,
        :use_rocksample_mdp_solution => false
    )
    
    # Merge with additional configs
    for (k, v) in additional_baseline_configs
        if haskey(baseline_configs, k)
            merge!(baseline_configs[k], v)
        else
            baseline_configs[k] = v
        end
    end

    
    # Convert eval modes from strings to symbols
    eval_modes = Symbol[]
    for mode_str in eval_config[:eval_modes]
        push!(eval_modes, Symbol(uppercase(mode_str)))
    end

    config = EvaluationConfig(
        mode = mode,
        domain_name = domain_config[:domain_name],
        pomdp = pomdp,
        updater = updater,
        baselines = baselines,
        baseline_configs = baseline_configs,
        collection_params = collection_config,
        training_params = training_config,
        gnn_params = gnn_params,
        graph_converter = graph_converter,
        n_eval_episodes = eval_config[:n_eval_episodes],
        n_mcts_iterations_eval = eval_config[:n_mcts_iterations_eval],
        eval_exploration_constant = eval_config[:eval_exploration_constant],
        max_steps = collection_config[:max_steps],
        eval_modes = eval_modes,
        run_raw_value_n_obs= eval_config[:run_raw_value_n_obs],
        max_steps_eval = eval_config[:max_steps_eval],
        use_existing_dataset = true,
        use_existing_model = (mode == :test_only),
        data_dir = joinpath(project_root, "data"),
        model_dir = joinpath(project_root, "models"),
        results_dir = joinpath(project_root, "results"),
        ignore_defaults = TrainingConfig.IGNORE_DEFAULTS,
        save_results = true,
        plot_results = true,
        verbose = training_config[:verbose],
        seed = domain_config[:seed],
        compare_with_betazero = eval_config[:compare_with_betazero]
    )
    
    # Run evaluation
    runner = EvaluationRunner(config)
    return run_mode(runner)
end

"""
    collect_graph_data_multi_config(solver::GammaZeroSolver, configs::Vector{<:Dict}; kwargs...)
    
Collect training data from multiple domain configurations.
"""

# ============================================
# Evaluation Runner
# ============================================

mutable struct EvaluationRunner
    config::EvaluationConfig
    trained_models::Dict{Symbol, Any}
    evaluation_results::Dict{Symbol, Any}
    comparison_results::DataFrame
    multi_config_results::Dict{String, Dict}  # NEW: Add this field
    tracker ::EvaluationTracker
end

function EvaluationRunner(config::EvaluationConfig)
    return EvaluationRunner(
        config,
        Dict{Symbol, Any}(),
        Dict{Symbol, Any}(),
        DataFrame(),
        Dict{String, Dict}(),  # NEW: Initialize multi_config_results
        EvaluationTracker(),
    )
end

# ============================================
# Main Execution Functions
# ============================================

"""
    run_mode(runner::EvaluationRunner)

Execute the evaluation based on the configured mode.
"""
function run_mode(runner::EvaluationRunner)
    config = runner.config

    evaluation_model_config = top_two_model_selection()
    #evaluation_model_config = default_model_selection()
    #evaluation_model_config = validation_only_selection(position=2)

    if config.mode == :train_test
        config.verbose && println("Running TRAIN + TEST mode...")
        train_models!(runner)
        load_models!(runner, model_selection_config = evaluation_model_config)
        evaluate_models!(runner)
    elseif config.mode == :train_only
        config.verbose && println("Running TRAIN ONLY mode...")
        train_models!(runner)
    elseif config.mode == :test_only
        config.verbose && println("Running TEST ONLY mode...")
        #load_models!(runner)
        load_models!(runner, model_selection_config = evaluation_model_config)
        evaluate_models!(runner)
    else
        error("Unknown mode: $(config.mode). Use :train_test, :train_only, or :test_only")
    end
    
    # Generate comparison results if evaluation was performed
    if config.mode in [:train_test, :test_only]
        generate_comparison!(runner)
        config.plot_results && plot_comparison!(runner)
        config.save_results && save_all_results!(runner)
    end
    
    return runner
end

# ============================================
# Training Functions
# ============================================

function train_models!(runner::EvaluationRunner)
    config = runner.config
    
    for baseline in config.baselines
        if baseline == :gammazero
            # Use the new helper function
            if TrainingConfig.should_use_multi_config_training()
                println("Using multi-config training for $(config.domain_name)")
                runner.trained_models[:gammazero] = train_gammazero_multi_config(config)
            else
                println("Using single-config training for $(config.domain_name)")
                runner.trained_models[:gammazero] = train_gammazero(config)
            end

        elseif baseline == :gammazero_supervised
            # Explicitly supervised version
            if TrainingConfig.should_use_multi_config_training()
                runner.trained_models[:gammazero_supervised] = train_gammazero_multi_config(config)
            else
                runner.trained_models[:gammazero_supervised] = train_gammazero(config)
            end
            
        elseif baseline == :gammazero_selfplay
            # Self-play training
            runner.trained_models[:gammazero_selfplay] = train_gammazero_selfplay(config)
            
        elseif baseline == :gammazero_curriculum
            # Curriculum learning
            if TrainingConfig.is_curriculum_enabled()
                runner.trained_models[:gammazero_curriculum] = train_gammazero_curriculum(config)
            else
                println("Curriculum not enabled, falling back to supervised learning")
                runner.trained_models[:gammazero_curriculum] = train_gammazero(config)
            end
    
        elseif baseline == :betazero
            runner.trained_models[:betazero] = train_betazero(config)
        end
    end
end

function create_gammazero_solver(config::EvaluationConfig)
    
    # Create MCTS collector
    collector = create_mcts_collector_dpw(config)

    # Create GammaZero parameters
    params = GammaZero.GammaZeroParameters(
        n_collect = config.collection_params[:n_collect],
        n_buffer = get(config.training_params, :n_buffer, 50000),
        max_steps = config.max_steps,
        n_mcts_iterations = config.collection_params[:n_mcts_iterations],
        n_epochs = config.training_params[:n_epochs],
        batch_size = config.training_params[:batch_size],
        learning_rate = get(config.training_params, :learning_rate, 1e-3),
        weight_decay = get(config.training_params, :weight_decay, 1e-4),
        training_split = get(config.training_params, :training_split, 0.8),
        verbose = config.verbose,
        save_frequency = get(config.training_params, :save_frequency, 10),
        device = Symbol(config.training_params[:device]),
        discount_factor = get(config.training_params, :discount_factor, 0.99),
        domain_name = config.domain_name,
        seed = config.seed
    )

    # Create solver
    solver = GammaZero.GammaZeroSolver(
        pomdp = config.pomdp,
        base_solver = collector,
        params = params,
        gnn_params = config.gnn_params,
        graph_converter = config.graph_converter,
        belief_updater = config.updater
    )

    # Initialize GNN model
    #solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(config.gnn_params)
    
    # Build domain config
    domain_config = Dict{Symbol, Any}()
    
    # Add current domain configuration
    if config.domain_name == "rocksample"
        if hasproperty(config.pomdp, :grid_size)
            domain_config[:grid_size] = config.pomdp.grid_size
        end
        if hasproperty(config.pomdp, :n_rocks)
            domain_config[:n_rocks] = config.pomdp.n_rocks
        end
    elseif config.domain_name == "lightdark"
        if hasproperty(config.pomdp, :light_loc)
            domain_config[:light_loc] = config.pomdp.light_loc
        else
            domain_config[:light_loc] = 5  # default
        end
    end
    
    # Determine training mode
    training_mode = if :gammazero_supervised in config.baselines
        "supervised"
    elseif :gammazero_selfplay in config.baselines
        "selfplay"
    elseif :gammazero_curriculum in config.baselines
        "curriculum"
    else
        "supervised"  # default
    end
    
    # Initialize managers with domain info
    GammaZero.initialize_managers!(solver;
        model_base_dir = config.model_dir,
        data_base_dir = config.data_dir,
        results_base_dir = config.results_dir,
        ignore_defaults = config.ignore_defaults,
        training_mode = training_mode,
        domain_config = domain_config
    )
    
    return solver, params
end


function get_or_create_gammazero_policy(config::EvaluationConfig, solver::GammaZero.GammaZeroSolver)
    metric = "training"
    #metric = "combined"
    #metric = "validation"
    # Try to load existing model via ModelManager
    best_models = GammaZero.load_best_models(
        solver.model_manager,
        config.domain_name,
        config.seed,
        solver.model_manager.hyperparameters;
        metric = metric,
        ignore_defaults = config.ignore_defaults,
        #additional_epochs = [10],
    )

    if !isempty(best_models)
        #for model in best_models
        #    println("best model path : ", model["save_path"])
        #end
        # Get the best model (first in the sorted list)
        best_model_data = best_models[3]
        #best_model_data = best_models[1]
        #best_model_data = best_models[1]
        #println("best models \n", best_models)
        #exit()
        println("Loading model from: $(best_model_data["save_path"])")
        println("  Epoch: $(best_model_data["epoch"]), Val Loss: $(round(best_model_data["validation_loss"], digits=4))")
        
        # MOVE MODEL TO CPU AFTER LOADING
        model = best_model_data["model"]
        Flux.testmode!(model) 
        model = model |> cpu

        # Create policy with the loaded model
        return GammaZero.GammaZeroPolicy(
            model,  # Use the CPU model
            solver.params,
            solver.gnn_params,
            config.graph_converter
        )
    end
    
    return nothing
end



"""
    train_gammazero(config::EvaluationConfig)

Train GammaZero model with dataset reuse capability.
"""
function train_gammazero(config::EvaluationConfig)
    println("\n" * "="^60)
    println("Training GammaZero")
    println("="^60)
    # Check for existing model with matching hyperparameters
    #model_path = get_model_path(config, "gammazero")
    
    #if config.use_existing_model && isfile(model_path)
    #    println("Loading existing GammaZero model from: $model_path")
    #    return GammaZero.load_gnn_policy(model_path)
    #end
    
    # Create MCTS collector
    
    solver,params = create_gammazero_solver(config)

    # Check for existing model
    if config.use_existing_model
        existing_policy = get_or_create_gammazero_policy(config, solver)
        if !isnothing(existing_policy)
            println("Using existing trained model")
            return existing_policy
        end
    end
    
    # Check for existing dataset
    dataset_exists = check_existing_dataset(solver, config)
    
    if dataset_exists && config.use_existing_dataset
        println("Using existing dataset")
        dataset, metadata = GammaZero.load_dataset(solver.data_manager)
        solver.dataset = dataset
        if !isnothing(metadata)
            println("Dataset info: $(metadata["dataset_stats"])")
        end
    else
        println("Collecting new training data...")
        collect_training_data!(solver, config)
        GammaZero.create_dataset!(solver, batch_size=config.training_params[:batch_size])
        
        # Save dataset
        if !isnothing(solver.data_manager)
            GammaZero.save_dataset(solver.data_manager, solver.dataset, solver.graph_buffer)
        end
    end
    
    # Train model
    println("Training GNN model...")
    #solver.gnn_model = GammaZero.create_hetero_gnn_val(config.gnn_params)
    solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(config.gnn_params)
    
    model = GammaZero.train_gnn(solver) 
    Flux.testmode!(model) 

    # MOVE MODEL TO CPU AFTER TRAINING
    if CUDA.functional()
        try
            model = model |> cpu
            println("Moved trained model to CPU for evaluation")
        catch e
            @debug "Error moving model to CPU: $e"
        end
    end
    
    # Create and save policy
    policy = GammaZero.GammaZeroPolicy(
        model,
        params,
        config.gnn_params,
        config.graph_converter
    )
    
    #mkpath(dirname(model_path))
    #GammaZero.save_gnn_policy(policy, model_path)
    #println("Saved GammaZero model to: $model_path")
    
    return policy
end


"""
    train_gammazero_multi_config(config::EvaluationConfig)
    
Train GammaZero using multiple domain configurations.
"""
function train_gammazero_multi_config(config::EvaluationConfig)
    println("\n" * "="^60)
    println("Training GammaZero with Multi-Config")
    println("="^60)
    
    solver, params = create_gammazero_solver(config)
    
    # Get training configurations
    train_configs = TrainingConfig.get_domain_train_configs(config.domain_name)
    
    println("Training configurations: $(length(train_configs))")
    for (i, cfg) in enumerate(train_configs)
        println("  Config $i: $cfg")
    end
    
    # Check for existing model
    if config.use_existing_model
        existing_policy = get_or_create_gammazero_policy(config, solver)
        if !isnothing(existing_policy)
            println("Using existing trained model")
            return existing_policy
        end
    end
    
    # Check for existing dataset
    #dataset_exists = GammaZeroUtils.check_existing_dataset(solver, config)
    dataset_exists = GammaZeroUtils.check_existing_dataset(solver )
    
    if dataset_exists && config.use_existing_dataset
        println("Using existing dataset")
        dataset, metadata = GammaZero.load_dataset(solver.data_manager)
        solver.dataset = dataset
    else
        println("Collecting new training data from $(length(train_configs)) configurations...")
        
        # Collect data from multiple configurations
        GammaZeroUtils.collect_graph_data_multi_config(
            solver,
            train_configs;
            episodes_per_config = config.collection_params[:n_collect] ÷ length(train_configs)
        )
        
        # Save dataset
        if !isnothing(solver.data_manager)
            GammaZero.save_dataset(solver.data_manager, solver.dataset, solver.graph_buffer)
        end
    end
    
    # Train model
    println("Training GNN model...")
    solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(config.gnn_params)

    println("Training params : ", config.training_params)
    
    model = GammaZero.train_gnn(solver, 
                                n_epochs=config.training_params[:n_epochs], 
                                batch_size=config.training_params[:batch_size])
    

    # MOVE MODEL TO CPU AFTER TRAINING
    if CUDA.functional()
        try
            model = model |> cpu
            println("Moved trained model to CPU for evaluation")
        catch e
            @debug "Error moving model to CPU: $e"
        end
    end

    # Create policy
    policy = GammaZero.GammaZeroPolicy(
        model,
        params,
        config.gnn_params,
        config.graph_converter
    )
    
    return policy
end


"""
    train_betazero(config::EvaluationConfig)

Train BetaZero model with dataset reuse capability.
"""
function train_betazero(config::EvaluationConfig)
    println("\n" * "="^60)
    println("Training BetaZero")
    println("="^60)
    
    # Check for existing model
    model_path = joinpath(config.model_dir, config.domain_name, "betazero_policy.bson")
    if config.use_existing_model && isfile(model_path)
        println("Loading existing BetaZero model from: $model_path")
        return BetaZero.load_policy(model_path)
    end
    
    # Setup BetaZero solver
    params = BetaZero.BetaZeroParameters(
        n_iterations = get(config.training_params, :n_iterations, 10),
        n_data_gen = get(config.collection_params, :n_episodes, 100),
        n_evaluate = get(config.training_params, :n_evaluate, 20),
        n_holdout = get(config.training_params, :n_holdout, 0)
    )
    
    nn_params = BetaZero.BetaZeroNetworkParameters(
        n_samples = get(config.training_params, :n_samples, 10000),
        batch_size = get(config.training_params, :batch_size, 32),
        n_epochs = get(config.training_params, :n_epochs, 50),
        learning_rate = get(config.training_params, :learning_rate, 1e-3)
    )
    
    solver = BetaZero.BetaZeroSolver(
        pomdp = config.pomdp,
        updater = config.updater,
        params = params,
        nn_params = nn_params,
        verbose = config.verbose
    )
    
    # Train
    policy = solve(solver, config.pomdp)
    
    # Save
    mkpath(dirname(model_path))
    BetaZero.save_policy(policy, model_path)
    println("Saved BetaZero model to: $model_path")
    
    return policy
end

# ============================================
# Model Loading Functions
# ============================================

"""
Modified load_models! that supports multiple model selection with deduplication.
Tracker is created automatically.
"""
function load_models!(runner::EvaluationRunner; 
                     model_selection_config = nothing)
    config = runner.config
    
    # Use default if not specified
    if isnothing(model_selection_config)
        model_selection_config = default_model_selection()
    end
    
    # Create tracker for this evaluation run
    if !hasfield(typeof(runner), :tracker) || !isdefined(runner, :tracker)
        runner.tracker = EvaluationTracker()
    end
    
    for baseline in config.baselines
        if baseline in [:gammazero, :gammazero_supervised, :gammazero_curriculum]
            # Create solver instance
            solver, params = create_gammazero_solver(config)
            
            # Load multiple policies with deduplication
            policies = load_gammazero_policies(config, solver, model_selection_config, 
                                              runner.tracker)
            
            if isempty(policies)
                println("No new GammaZero models to evaluate for $baseline (all already evaluated or none found)")
                runner.trained_models[baseline] = []
                continue
            end
            
            # Store all policies
            runner.trained_models[baseline] = policies

        elseif baseline == :gammazero_selfplay
            solver, params = create_gammazero_solver(config)
            policy = GammaZeroUtils.load_selfplay_model(config, solver)
            # Wrap in same format for consistency
            metadata = Dict(:metric => "selfplay", :rank => 1, :save_path => "selfplay_model")
            runner.trained_models[baseline] = [(policy, metadata)]
            
        elseif baseline == :betazero
            model_path = joinpath(config.model_dir, config.domain_name, "betazero_policy.bson")
            if isfile(model_path)
                println("Loading BetaZero model from: $model_path")
                policy = BetaZero.load_policy(model_path)
                metadata = Dict(:metric => "betazero", :rank => 1, :save_path => model_path)
                runner.trained_models[baseline] = [(policy, metadata)]
            else
                error("BetaZero model not found at: $model_path")
            end
        end
    end
end


"""
Load multiple GammaZero policies based on selection config.
Returns a vector of (policy, metadata) tuples, deduplicating by save_path.
"""
function load_gammazero_policies(
    config::EvaluationConfig, 
    solver::GammaZero.GammaZeroSolver,
    selection_config::ModelSelectionConfig = default_model_selection(),
    tracker::EvaluationTracker = EvaluationTracker()
)
    policies = []
    seen_paths = Set{String}()  # Track paths in this load call

    
    for metric in selection_config.metrics
        # Load best models for this metric
        best_models = GammaZero.load_best_models(
            solver.model_manager,
            config.domain_name,
            config.seed,
            solver.model_manager.hyperparameters;
            metric = metric,
            ignore_defaults = config.ignore_defaults,
        )
        
        if isempty(best_models)
            println("Warning: No models found for metric: $metric")
            continue
        end

        
        # Get the requested model indices for this metric
        indices = get(selection_config.model_indices, metric, [1])
        
        for idx in indices
            if idx > length(best_models)
                println("Warning: Model index $idx not available for $metric (only $(length(best_models)) models)")
                continue
            end
            
            model_data = best_models[idx]
            save_path = model_data["save_path"]

            # Check if this exact model path was already loaded in this call
            if save_path in seen_paths
                println("Skipping duplicate model ($metric, rank $idx): same as previously loaded model")
                continue
            end
            
            # Check if this model was already evaluated in this run
            already_evaluated, prev_key, _ = check_if_evaluated(tracker, save_path)
            if already_evaluated
                println("Model ($metric, rank $idx) already evaluated as: $prev_key")
                println("  Path: $save_path")
                continue
            end
            
            println("Loading model ($metric, rank $idx): $save_path")
            println("  Epoch: $(model_data["epoch"]), Val Loss: $(round(model_data["validation_loss"], digits=4))")
            
            # Move model to CPU
            model = model_data["model"]
            Flux.testmode!(model)
            model = model |> cpu
            
            # Create policy
            policy = GammaZero.GammaZeroPolicy(
                model,
                solver.params,
                solver.gnn_params,
                config.graph_converter
            )
            
            # Store with metadata
            metadata = Dict(
                :metric => metric,
                :rank => idx,
                :epoch => model_data["epoch"],
                :validation_loss => model_data["validation_loss"],
                :save_path => save_path
            )
            
            push!(policies, (policy, metadata))
            push!(seen_paths, save_path)
        end
    end
    
    return policies
end

"""
    get_model_path(config, model_type)

Get the model path based on hyperparameters for versioning.
"""
function get_model_path(config::EvaluationConfig, model_type::String)
    if model_type == "gammazero" && !isnothing(config.gnn_params)
        # Build path based on hyperparameters
        gnn_p = config.gnn_params
        param_str = "lr$(gnn_p.lr)_rounds$(gnn_p.gnn_rounds)_hidden$(gnn_p.hidden_dim)_heads$(gnn_p.n_heads)"
        
        # Clean up the string
        param_str = replace(param_str, "." => "p")
        
        return joinpath(config.model_dir, config.domain_name, param_str, "gammazero_model.bson")
    else
        return joinpath(config.model_dir, config.domain_name, "$(model_type)_policy.bson")
    end
end

# ============================================
# Evaluation Functions
# ============================================



"""
    evaluate_multi_config(runner::EvaluationRunner)
    
Evaluate trained models on multiple test configurations.
"""
function evaluate_multi_config(runner::EvaluationRunner)
    config = runner.config
    domain_name = config.domain_name
    
    # Create tracker if not exists
    if !hasfield(typeof(runner), :tracker) || !isdefined(runner, :tracker)
        runner.tracker = EvaluationTracker()
    end
    
    # Get test configurations
    test_configs = TrainingConfig.get_domain_test_configs(domain_name)
    
    println("\n" * "="^60)
    println("MULTI-CONFIG EVALUATION")
    println("="^60)
    println("Test configurations: $(length(test_configs))")
    if config.verbose
        for (i, cfg) in enumerate(test_configs)
            println("  Config $i: $cfg")
        end
    end
    
    all_results = Dict{String, Dict}()

    for test_config in test_configs
        # Create configuration key
        config_key = if domain_name == "rocksample"
            "grid$(test_config[:grid_size])_rocks$(test_config[:n_rocks])"
        elseif domain_name == "lightdark"
            "light$(test_config[:light_loc])"
        else
            string(test_config)
        end
        
        if config.verbose
            println("\n" * "-"^40)
            println("Evaluating on: $config_key")
            println("-"^40)
        else
            println("\n📍 Config: $config_key")
        end
        
        # Create POMDP for this test configuration
        pomdp_test, updater_test = GammaZeroUtils.create_pomdp_and_updater(domain_name, test_config)
        graph_converter = GammaZeroUtils.get_domain_graph_converter(domain_name, pomdp_test, updater_test)
        
        # Run evaluation for each baseline
        config_results = Dict{Symbol, Any}()
        
        for baseline in config.baselines
            if config.verbose
                println("  Evaluating $baseline...")
            end
            
            # Get planners for this baseline
            if baseline in [:gammazero, :gammazero_supervised, :gammazero_selfplay, :gammazero_curriculum]
                # GammaZero uses trained models - may have multiple variants
                planners = get_planners(runner, baseline)
                
                if isempty(planners)
                    if config.verbose
                        println("    Skipping $baseline - no planners available")
                    end
                    continue
                end
                
                # Evaluate each planner variant
                for (planner, metadata) in planners
                    save_path = get(metadata, :save_path, "unknown")
                    
                    # Create unique key for this variant + config combination
                    variant_name = "$(metadata[:metric])_rank$(metadata[:rank])"
                    cache_key = "$save_path|$config_key"  # Unique per model + test config
                    
                    # Check if already evaluated
                    already_evaluated, prev_key, cached_results = check_if_evaluated(runner.tracker, cache_key)
                    
                    if already_evaluated
                        if config.verbose
                            println("    Skipping already evaluated: $variant_name on $config_key")
                        else
                            println("  ⏭️  $(baseline)_$(variant_name) [cached]")
                        end
                        result_key = Symbol("$(baseline)_$(variant_name)")
                        if !isnothing(cached_results) && haskey(cached_results, config_key)
                            if !haskey(config_results, result_key)
                                config_results[result_key] = Dict()
                            end
                            config_results[result_key] = cached_results[config_key]
                        end
                        continue
                    end
                    
                    if config.verbose
                        println("    Variant: $variant_name")
                        println("      Model: $(basename(save_path))")
                        println("      Epoch: $(metadata[:epoch]), Val Loss: $(round(metadata[:validation_loss], digits=4))")
                    end
                    
                    variant_results = Dict{Symbol, Any}()
                    
                    for eval_mode in config.eval_modes
                        if config.verbose
                            println("      Mode: $eval_mode")
                        end
                        
                        # Run evaluation
                        results = evaluate_baseline(
                            pomdp_test,
                            planner,  # Single planner from the variant
                            updater_test,
                            baseline,
                            config;
                            eval_mode = eval_mode,
                            graph_converter = graph_converter,
                            variant_name = variant_name,
                            model_metadata = metadata,
                            config_name = config_key
                        )
                        
                        variant_results[eval_mode] = results
                        
                        if config.verbose
                            println("        Return: $(round(results[:mean_return], digits=2)) ± $(round(results[:stderr_return], digits=2))")
                            println("        Accuracy: $(round(results[:mean_accuracy]*100, digits=1))%")
                        else
                            # Compact output
                            mode_str = string(eval_mode)[1:min(3, length(string(eval_mode)))]
                            println("  ✓ $(baseline)_$(variant_name) [$mode_str]: R=$(round(results[:mean_return], digits=2))±$(round(results[:stderr_return], digits=2)) | Acc=$(round(results[:mean_accuracy]*100, digits=1))% | Ep$(metadata[:epoch])")
                        end
                    end
                    
                    # Store results with variant identifier
                    result_key = Symbol("$(baseline)_$(variant_name)")
                    config_results[result_key] = variant_results
                    
                    # Register in tracker with unique cache key
                    cache_data = Dict(config_key => variant_results)
                    register_evaluation!(runner.tracker, cache_key, result_key, cache_data)
                end
                
            else
                # Other baselines - single planner per baseline
                planner = create_baseline_for_config(baseline, pomdp_test, config)
                
                if isnothing(planner)
                    if config.verbose
                        println("    Skipping $baseline - planner not available")
                    end
                    continue
                end
                
                results = evaluate_baseline(
                    pomdp_test,
                    planner,
                    updater_test,
                    baseline,
                    config;
                    eval_mode = config.eval_modes[1],  # Just run one mode for non-GammaZero
                    graph_converter = graph_converter,
                    config_name = config_key
                )
                
                config_results[baseline] = results
                
                if config.verbose
                    println("    Return: $(round(results[:mean_return], digits=2)) ± $(round(results[:stderr_return], digits=2))")
                    println("    Accuracy: $(round(results[:mean_accuracy]*100, digits=1))%")
                else
                    println("  ✓ $baseline: R=$(round(results[:mean_return], digits=2))±$(round(results[:stderr_return], digits=2)) | Acc=$(round(results[:mean_accuracy]*100, digits=1))%")
                end
            end
        end
        
        all_results[config_key] = config_results
    end
    
    # Store results
    runner.multi_config_results = all_results

    #EXIT IN HERE - FOR AVOIDING CRASH LATER
    exit()
    
    # Display summary
    display_multi_config_summary(all_results, config.baselines)
    
    return all_results
end

function evaluate_baseline(pomdp::POMDP, planner, updater, baseline_name::Symbol, config::EvaluationConfig;
                          eval_mode::Symbol = :value_and_policy, 
                          debug::Bool = false,
                          graph_converter = (b, pomdp_ref) -> nothing,
                          variant_name::String = "",
                          model_metadata::Dict = Dict(),
                          config_name::String = "")
    
    n_episodes = config.n_eval_episodes
    max_steps = config.max_steps_eval

    verbose = config.verbose

    if graph_converter === nothing
        graph_converter = planner.graph_converter 
    end

    # Create descriptive string for progress bar
    desc_parts = String[string(baseline_name)]  # Convert to String array
    if !isempty(variant_name)
        push!(desc_parts, variant_name)
    end
    if !isempty(config_name)
        push!(desc_parts, config_name)
    end
    push!(desc_parts, string(eval_mode))
    desc = join(desc_parts, " | ")

    # Setup progress tracking for parallel execution
    progress = Progress(n_episodes, desc="Eval $desc: ", enabled=verbose)
    channel = RemoteChannel(()->Channel{Bool}(), 1)
    
    @async while take!(channel)
        next!(progress)
    end
    
    # Check model capabilities if it's a GammaZero policy
    if baseline_name in [:gammazero, :gammazero_supervised, :gammazero_selfplay, :gammazero_curriculum] && isa(planner, GammaZero.GammaZeroPolicy)
        model_caps = GammaZeroUtils.check_model_capabilities(planner.gnn_model)
        if verbose && debug
            println("\n  Model capabilities:")
            println("    Train mode: $(model_caps.train_mode)")
            println("    Can compute value: $(model_caps.can_compute_value)")
            println("    Can compute policy: $(model_caps.can_compute_policy)")
            if haskey(model_metadata, :epoch)
                println("    Epoch: $(model_metadata[:epoch])")
                println("    Val Loss: $(round(model_metadata[:validation_loss], digits=4))")
            end
        end
    end
    
    # Prepare planner based on evaluation type
    execution_planner = if baseline_name in [:gammazero, :gammazero_supervised, :gammazero_selfplay, :gammazero_curriculum] && isa(planner, GammaZero.GammaZeroPolicy)
        if eval_mode in [:VALUE_ONLY, :POLICY_ONLY, :VALUE_AND_POLICY]
            # Create MCTS planner with GNN guidance
            eval_mode_map = Dict(
                :VALUE_ONLY => GammaZeroEvaluation.VALUE_ONLY,
                :POLICY_ONLY => GammaZeroEvaluation.POLICY_ONLY,
                :VALUE_AND_POLICY => GammaZeroEvaluation.VALUE_AND_POLICY
            )

            # Create MCTS planner with updated value/policy lookup functions
            gammazero_mcts_planner = create_gammazero_planner(
                pomdp, planner.gnn_model, graph_converter, updater;
                eval_mode = get(eval_mode_map, eval_mode, GammaZeroEvaluation.VALUE_AND_POLICY),
                override_model_train_mode = config.gnn_params.eval_mode,
                n_iterations = config.n_mcts_iterations_eval,
                exploration_constant = config.eval_exploration_constant,
            )

            if verbose && debug
                println("  Eval configs:")
                println("    GNN eval mode: ", config.gnn_params.eval_mode)
                println("    MCTS iterations: ", config.n_mcts_iterations_eval)
            end
            
            # Solve to get MCTS policy
            mcts_policy = POMDPs.solve(gammazero_mcts_planner.solver, gammazero_mcts_planner.bmdp)
            
            if debug && n_episodes > 0
                dummy_b = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
                println("  Debug: MCTS mode will call: ", @which action(mcts_policy, dummy_b))
            end
            
            mcts_policy
        else
            # For RAW modes, we'll handle them directly in the parallel loop
            planner
        end
    else
        planner  # For non-GammaZero baselines
    end

    #eval_debug = true 
    eval_debug = false 
 
    # Run episodes in parallel
    parallel_results = pmap(1:n_episodes) do ep
        Random.seed!(ep + 1000)
        
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        # Execute appropriate evaluation based on mode
        result = if baseline_name in [:gammazero, :gammazero_supervised, :gammazero_selfplay, :gammazero_curriculum] && isa(planner, GammaZero.GammaZeroPolicy)
            if eval_mode == :RAW_VALUE
                # Use greedy value-based action selection
                GammaZeroUtils.run_raw_value_episode_gnn(pomdp, planner.gnn_model, graph_converter, 
                                        updater, b0, s0, max_steps, 
                                        config.gnn_params.eval_mode, config.run_raw_value_n_obs,
                                        debug=eval_debug)
            elseif eval_mode == :RAW_POLICY
                # Use policy network directly
                GammaZeroUtils.run_raw_policy_episode(pomdp, planner.gnn_model, graph_converter,
                                     updater, b0, s0, max_steps,debug=eval_debug)
            else  # MCTS modes
                GammaZeroUtils.run_episode_with_mcts(pomdp, execution_planner, updater, b0, s0, max_steps,debug=eval_debug)
            end
        else
            # Standard simulation for other baselines
            history = simulate(HistoryRecorder(max_steps=max_steps), 
                              pomdp, execution_planner, updater, b0, s0)
            (discounted_reward(history), compute_accuracy(pomdp, history), length(history))
        end
        
        put!(channel, true)  # Update progress
        result
    end
    
    put!(channel, false)  # Stop progress tracking
    
    # Extract results from parallel execution
    returns = [r[1] for r in parallel_results]
    accuracies = [r[2] for r in parallel_results]
    action_counts = [r[3] for r in parallel_results]
    
    # Compute statistics
    return Dict(
        :returns => returns,
        :accuracies => accuracies,
        :action_counts => action_counts,
        :mean_return => mean(returns),
        :std_return => std(returns),
        :stderr_return => std(returns) / sqrt(n_episodes),
        :mean_accuracy => mean(accuracies),
        :mean_actions => mean(action_counts),
        :eval_mode => eval_mode,
        :variant_name => variant_name,
        :config_name => config_name,
        :model_metadata => model_metadata,
        :model_train_mode => baseline_name in [:gammazero, :gammazero_supervised, :gammazero_self_play, :gammazero_curriculum] ? 
            (hasproperty(planner.gnn_model, :train_mode) ? planner.gnn_model.train_mode : "unknown") : 
            "N/A"
    )
end

"""
Modified get_planners that handles multiple models per baseline.
Returns vector of (planner, metadata) tuples for baselines with multiple models.
"""
function get_planners(runner::EvaluationRunner, baseline::Symbol)
    config = runner.config
    baseline_config = get(config.baseline_configs, baseline, Dict())
    
    if baseline in [:gammazero, :gammazero_supervised, :gammazero_curriculum]
        # Return all loaded policies
        policies = get(runner.trained_models, baseline, nothing)
        if isnothing(policies) || isempty(policies)
            println("Warning: GammaZero models not loaded for $baseline")
            return []
        end
        return policies
        
    elseif baseline == :betazero
        policies = get(runner.trained_models, baseline, nothing)
        return (isnothing(policies) || isempty(policies)) ? [] : policies
        
    elseif baseline == :gammazero_selfplay
        policies = get(runner.trained_models, baseline, nothing)
        return (isnothing(policies) || isempty(policies)) ? [] : policies
        
    else
        # Non-learning baselines return single planner wrapped in format
        planner = get_single_planner(runner, baseline, baseline_config)
        metadata = Dict(:metric => string(baseline), :rank => 1, :save_path => "baseline_$(baseline)")
        return isnothing(planner) ? [] : [(planner, metadata)]
    end
end


"""
Helper for non-learning baselines (keeps original logic).
"""
function get_single_planner(runner::EvaluationRunner, baseline::Symbol, baseline_config::Dict)
    config = runner.config
    
    if baseline == :pomcpow
        n_iterations = get(baseline_config, :n_iterations, config.collection_params[:n_mcts_iterations])
        return BaselinesGammaZero.solve_pomcpow(config.pomdp, n_iterations;
                            tree_in_info = false,
                            override = get(baseline_config, :override, false),
                            use_heuristics = get(baseline_config, :use_heuristics, true))
        
    elseif baseline == :adaops
        return BaselinesGammaZero.solve_adaops(config.pomdp;
                           use_rocksample_mdp_solution = get(baseline_config, :use_mdp_solution, false),
                           use_fixed_bounds = get(baseline_config, :use_fixed_bounds, false))
        
    elseif baseline == :despot
        return BaselinesGammaZero.solve_despot(config.pomdp;
                           use_rocksample_mdp_solution = get(baseline_config, :use_mdp_solution, false),
                           use_fixed_bounds = get(baseline_config, :use_fixed_bounds, false))
        
    elseif baseline == :mcts
        if haskey(runner.trained_models, :betazero) && !isempty(runner.trained_models[:betazero])
            solver = runner.trained_models[:betazero][1][1]  # Get first policy
            return BaselinesGammaZero.extract_mcts(solver, config.pomdp)
        else
            println("Warning: MCTS baseline requires BetaZero to be trained first")
            return nothing
        end
        
    elseif baseline == :random
        return RandomPolicy(Random.GLOBAL_RNG, config.pomdp, config.updater)
        
    else
        error("Unknown baseline: $baseline")
    end
end


"""
Modified evaluate_models! that evaluates all model variants and tracks evaluations within the run.
"""
function evaluate_models!(runner::EvaluationRunner)
    config = runner.config
    
    # Create tracker if not exists
    if !hasfield(typeof(runner), :tracker) || !isdefined(runner, :tracker)
        runner.tracker = EvaluationTracker()
    end
    
    println("\n" * "="^60)
    println("EVALUATION PHASE")
    println("="^60)
    
    if TrainingConfig.should_use_multi_config_eval()
        println("Using multi-config evaluation for $(config.domain_name)")
        evaluate_multi_config(runner)
    else
        println("Using single-config evaluation for $(config.domain_name)")
        
        for baseline in config.baselines
            println("\nEvaluating: $baseline")
            
            # Get all planners for this baseline
            planners = get_planners(runner, baseline)
            
            if isempty(planners)
                println("  Skipping $baseline - no planners available")
                continue
            end
            
            # Evaluate each planner variant
            for (planner, metadata) in planners
                save_path = get(metadata, :save_path, "unknown")
                
                # Check if already evaluated in this run
                already_evaluated, prev_key, cached_results = check_if_evaluated(runner.tracker, save_path)
                
                if already_evaluated
                    println("\n  Skipping already evaluated model: $save_path")
                    println("    Previously evaluated as: $prev_key")
                    
                    # Copy cached results to current runner
                    if !isnothing(cached_results)
                        variant_name = "$(metadata[:metric])_rank$(metadata[:rank])"
                        result_key = Symbol("$(baseline)_$(variant_name)")
                        runner.evaluation_results[result_key] = cached_results
                        
                        # Update tracker with new key if different
                        if result_key != prev_key
                            runner.tracker.evaluated_paths[save_path] = result_key
                        end
                    end
                    continue
                end
                
                # Evaluate new model
                variant_name = "$(metadata[:metric])_rank$(metadata[:rank])"
                println("\n  Variant: $variant_name")
                println("    Path: $save_path")
                
                variant_results = Dict{Symbol, Any}()
                
                for eval_mode in config.eval_modes
                    println("    Mode: $eval_mode")
                    
                    results = evaluate_baseline(
                        config.pomdp,
                        planner,
                        config.updater,
                        baseline,
                        config;
                        eval_mode = eval_mode
                    )
                    
                    variant_results[eval_mode] = results
                    
                    println("      Return: $(round(results[:mean_return], digits=2)) ± $(round(results[:stderr_return], digits=2))")
                    println("      Accuracy: $(round(results[:mean_accuracy]*100, digits=1))%")
                end
                
                # Store results with variant identifier
                result_key = Symbol("$(baseline)_$(variant_name)")
                full_results = merge(variant_results, Dict(:metadata => metadata))
                runner.evaluation_results[result_key] = full_results
                
                # Register in tracker
                register_evaluation!(runner.tracker, save_path, result_key, full_results)
            end
        end
    end
end


"""
Optional: Aggregate results across model variants for summary statistics.
"""
function aggregate_variant_results(runner::EvaluationRunner, baseline::Symbol)
    results = Dict()
    
    # Find all variants for this baseline
    for (key, value) in runner.evaluation_results
        key_str = string(key)
        baseline_str = string(baseline)
        
        if startswith(key_str, baseline_str * "_")
            for (eval_mode, mode_results) in value
                if eval_mode == :metadata
                    continue
                end
                
                if !haskey(results, eval_mode)
                    results[eval_mode] = Dict(:returns => [], :accuracies => [])
                end
                
                push!(results[eval_mode][:returns], mode_results[:mean_return])
                push!(results[eval_mode][:accuracies], mode_results[:mean_accuracy])
            end
        end
    end
    
    # Compute aggregated statistics
    aggregated = Dict()
    for (eval_mode, data) in results
        aggregated[eval_mode] = Dict(
            :mean_return => mean(data[:returns]),
            :std_return => std(data[:returns]),
            :best_return => maximum(data[:returns]),
            :mean_accuracy => mean(data[:accuracies]),
            :std_accuracy => std(data[:accuracies]),
            :best_accuracy => maximum(data[:accuracies])
        )
    end
    
    return aggregated
end

####===========================================
# Curriculum and Self-Play Functions
####===========================================

"""
    train_gammazero_curriculum(config::EvaluationConfig)
    
Train GammaZero using curriculum learning.
"""
function train_gammazero_curriculum(config::EvaluationConfig)
    println("\n" * "="^60)
    println("Training GammaZero with Curriculum Learning")
    println("="^60)
    
    solver, params = create_gammazero_solver(config)


    # Initialize managers if not already done
    if isnothing(solver.model_manager)
        initialize_managers!(solver;
            model_base_dir = config.model_dir,
            data_base_dir = config.data_dir,
            results_base_dir = config.results_dir,
            ignore_defaults = config.ignore_defaults
        )
    end
    
    trainer = CurriculumManager.CurriculumTrainer(config.domain_name, solver)
    final_model, stage_models = CurriculumManager.run_curriculum_training(trainer)
    
    policy = GammaZero.GammaZeroPolicy(
        final_model,
        params,
        config.gnn_params,
        config.graph_converter
    )
    
    return policy
end

"""
    train_gammazero_selfplay(config::EvaluationConfig)
    
Train GammaZero using pure self-play (single stage curriculum).
"""
function train_gammazero_selfplay(config::EvaluationConfig)
    println("\n" * "="^60)
    println("Training GammaZero with Self-Play (Multi-Config)")
    println("="^60)
    
    # Create solver
    solver, params = create_gammazero_solver(config)
    
    # Initialize GNN model
    if isnothing(solver.gnn_model)
        solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(solver.gnn_params)
    end
    
    # Get configurations (always use multi-config)
    domain_name = config.domain_name
    train_configs = TrainingConfig.get_domain_train_configs(domain_name)
    test_configs = TrainingConfig.get_domain_test_configs(domain_name)
    
    # Ensure we have at least one config
    if isempty(train_configs)
        error("No training configurations defined for domain: $domain_name")
    end
    
    println("Multi-config self-play setup:")
    println("  Training configs: $(length(train_configs))")
    for (i, cfg) in enumerate(train_configs)
        println("    $i: $cfg")
    end
    println("  Test configs: $(length(test_configs))")
    
    # Get total episodes from curriculum config if available
    curriculum_config = TrainingConfig.get_curriculum_config(domain_name)
    total_episodes = if !isempty(curriculum_config) && haskey(curriculum_config, :stage_episodes)
        sum(curriculum_config[:stage_episodes])
    else
        config.collection_params[:n_collect]
    end

    println("\nEpisode allocation:")
    println("  Total episodes: $total_episodes")
    
    # Calculate self-play parameters
    solver.params.n_collect = total_episodes
    n_iterations = max(1, min(20, total_episodes ÷ 50))
    episodes_per_iter = total_episodes ÷ n_iterations
    episodes_per_config_per_iter = episodes_per_iter ÷ length(train_configs)
    
    println("  Iterations: $n_iterations")
    println("  Episodes per iteration: $episodes_per_iter")
    println("  Episodes per config per iteration: $episodes_per_config_per_iter")
    
    # Determine if we should use initial policy
    use_data_collection_policy = get(config.collection_params, :use_initial_policy, false)
    if use_data_collection_policy && !isnothing(solver.base_solver)
        solver.data_collection_policy = solver.base_solver
    end
    
    # Buffer parameters
    buffer_size = min(10000, total_episodes * 100)
    sample_recent = min(buffer_size, 2000)
    n_samples_per_training = min(5000, episodes_per_iter * 5)
    
    # Create self-play manager
    sp_manager = SelfPlay.SelfPlayManager(
        solver;
        n_iterations = n_iterations,
        n_episodes_per_iter = episodes_per_iter,
        buffer_size = buffer_size,
        sample_recent = sample_recent,
        use_data_collection_policy = use_data_collection_policy,
        training_split = 0.8,
        n_samples_per_training = n_samples_per_training,
        train_configs = train_configs,
        test_configs = test_configs
    )
    
    println("\nBuffer configuration:")
    println("  Buffer size: $buffer_size")
    println("  Sample recent: $sample_recent")
    println("  Samples per training: $n_samples_per_training")
    
    # Run self-play iterations
    println("\nStarting self-play iterations...")
    for iter in 1:sp_manager.n_iterations
        SelfPlay.run_self_play_iteration(sp_manager)
    end
    
    GammaZeroUtils.save_selfplay_best_model(sp_manager)
    
    # Create final policy using best model
    # Note: graph_converter will be for the base POMDP config
    policy = GammaZero.GammaZeroPolicy(
        sp_manager.best_model,
        params,
        config.gnn_params,
        config.graph_converter
    )
    
    # Save results with multi-config information
    if !isnothing(solver.results_manager)
        final_results = Dict(
            "training_mode" => "self_play_multi_config",
            "domain" => domain_name,
            "num_train_configs" => length(train_configs),
            "num_test_configs" => length(test_configs),
            "train_configs" => train_configs,
            "test_configs" => test_configs,
            "n_iterations" => n_iterations,
            "total_episodes" => total_episodes,
            "episodes_per_config_total" => total_episodes ÷ length(train_configs),
            "performance_history" => sp_manager.performance_history,
            "holdout_scores" => sp_manager.holdout_scores,
            "best_performance" => sp_manager.best_performance,
            "buffer_size" => buffer_size,
            "samples_per_training" => n_samples_per_training
        )
        
        GammaZero.save_results(solver.results_manager, final_results;
                              experiment_name = "selfplay_multiconfig_final",
                              eval_mode = "final")
    end
    
    println("\n" * "="^60)
    println("Self-play training complete!")
    println("Final performance: $(round(sp_manager.best_performance, digits=3))")
    println("="^60)
    
    return policy
end

"""
    evaluate_curriculum_models!(runner::EvaluationRunner)
    
Evaluate models trained with different approaches.
"""
function evaluate_curriculum_models!(runner::EvaluationRunner)
    config = runner.config
    
    println("\n" * "="^60)
    println("COMPARATIVE EVALUATION")
    println("="^60)
    
    test_configs = TrainingConfig.should_use_multi_config_eval() ?
        TrainingConfig.get_domain_test_configs(config.domain_name) :
        [Dict()]  # Single config
    
    for (idx, test_config) in enumerate(test_configs)
        if !isempty(test_config)
            println("\nTest Configuration $idx: $test_config")
            pomdp, updater = GammaZeroUtils.create_pomdp_and_updater(config.domain_name, test_config)
        else
            println("\nTest Configuration: Default")
            pomdp = config.pomdp
            updater = config.updater
        end
        
        graph_converter = GammaZeroUtils.get_domain_graph_converter(config.domain_name, pomdp, updater)
        
        # Evaluate each trained model
        for (baseline_name, policy) in runner.trained_models
            if isnothing(policy)
                continue
            end
            
            for eval_mode in config.eval_modes
                results = evaluate_baseline(
                    pomdp, policy, updater, baseline_name, config;
                    eval_mode = eval_mode,
                    graph_converter = graph_converter
                )
                
                println("  $baseline_name ($eval_mode): Return = $(round(results[:mean_return], digits=2)) ± $(round(results[:stderr_return], digits=2))")
            end
        end
    end
end

"""
    get_planner(runner::EvaluationRunner, baseline::Symbol)

Get the appropriate planner for a baseline.
"""
function get_planner(runner::EvaluationRunner, baseline::Symbol)
    config = runner.config
    baseline_config = get(config.baseline_configs, baseline, Dict())
    
    if baseline == :gammazero 
        policy = get(runner.trained_models, :gammazero, nothing)
        if isnothing(policy)
            println("Warning: GammaZero model not loaded")
            return nothing
        end
        return policy
        
    elseif baseline == :betazero
        return get(runner.trained_models, :betazero, nothing)
        
    elseif baseline == :pomcpow
        n_iterations = get(baseline_config, :n_iterations, config.collection_params[:n_mcts_iterations])
        return BaselinesGammaZero.solve_pomcpow(config.pomdp, n_iterations;
                            tree_in_info = false,
                            override = get(baseline_config, :override, false),
                            use_heuristics = get(baseline_config, :use_heuristics, true))
        
    elseif baseline == :adaops
        return BaselinesGammaZero.solve_adaops(config.pomdp;
                           use_rocksample_mdp_solution = get(baseline_config, :use_mdp_solution, false),
                           use_fixed_bounds = get(baseline_config, :use_fixed_bounds, false))
        
    elseif baseline == :despot
        return BaselinesGammaZero.solve_despot(config.pomdp;
                           use_rocksample_mdp_solution = get(baseline_config, :use_mdp_solution, false),
                           use_fixed_bounds = get(baseline_config, :use_fixed_bounds, false))
        
    elseif baseline == :mcts
        # Pure MCTS without value function
        if haskey(runner.trained_models, :betazero)
            solver = runner.trained_models[:betazero]
            return BaselinesGammaZero.extract_mcts(solver, config.pomdp)
        else
            println("Warning: MCTS baseline requires BetaZero to be trained first")
            return nothing
        end
        
    elseif baseline == :random
        return RandomPolicy(Random.GLOBAL_RNG, config.pomdp, config.updater)
        
    else
        error("Unknown baseline: $baseline")
    end
end

"""
    create_baseline_for_config(baseline::Symbol, pomdp::POMDP, config::EvaluationConfig)
    
Create a baseline planner for a specific POMDP configuration.
"""
function create_baseline_for_config(baseline::Symbol, pomdp::POMDP, config::EvaluationConfig)
    baseline_config = get(config.baseline_configs, baseline, Dict())
    
    if baseline == :pomcpow
        n_iterations = get(baseline_config, :n_iterations, config.collection_params[:n_mcts_iterations])
        return BaselinesGammaZero.solve_pomcpow(pomdp, n_iterations;
                            tree_in_info = false,
                            override = get(baseline_config, :override, false),
                            use_heuristics = get(baseline_config, :use_heuristics, true))
        
    elseif baseline == :adaops
        return BaselinesGammaZero.solve_adaops(pomdp;
                           use_rocksample_mdp_solution = get(baseline_config, :use_mdp_solution, false),
                           use_fixed_bounds = get(baseline_config, :use_fixed_bounds, false))
        
    elseif baseline == :despot
        return BaselinesGammaZero.solve_despot(pomdp;
                           use_rocksample_mdp_solution = get(baseline_config, :use_mdp_solution, false),
                           use_fixed_bounds = get(baseline_config, :use_fixed_bounds, false))
        
    elseif baseline == :random
        return RandomPolicy(Random.GLOBAL_RNG, pomdp, config.updater)
        
    else
        error("Unknown baseline: $baseline")
    end
end


"""
    display_multi_config_summary(results::Dict, baselines::Vector{Symbol})
    
Display a summary table of multi-config evaluation results.
"""
function display_multi_config_summary(results::Dict, baselines::Vector{Symbol})
    println("\n" * "="^80)
    println("MULTI-CONFIG RESULTS SUMMARY")
    println("="^80)
    
    # Create table header
    header = "Configuration"
    for baseline in baselines
        header *= " | $(string(baseline))"
    end
    println(header)
    println("-"^length(header))

    println(results)
    println("type of results", typeof(results))
    
    # Display results for each configuration
    for (config_key, config_results) in sort(collect(results))
        row = rpad(config_key, 20)
        for baseline in baselines
            if haskey(config_results, baseline)
                metrics = config_results[baseline]
                value = "$(round(metrics[:mean_return], digits=1))±$(round(metrics[:stderr_return], digits=1))"
                row *= " | " * rpad(value, length(string(baseline)))
            else
                row *= " | " * rpad("N/A", length(string(baseline)))
            end
        end
        println(row)
    end
    
    println("="^80)
end

# Helper to compute accuracy from reward (for domains like LightDark)
function compute_accuracy_from_reward(pomdp::POMDP, reward::Float64)
    if hasproperty(pomdp, :correct_r)
        return reward == pomdp.correct_r
    else
        return reward > 0
    end
end

# ============================================
# Comparison and Plotting Functions
# ============================================

"""
    generate_comparison!(runner::EvaluationRunner)

Generate comparison table of all results.
"""
function generate_comparison!(runner::EvaluationRunner)
    config = runner.config
    
    # Build comparison DataFrame
    rows = []
    
    for baseline in config.baselines
        if haskey(runner.evaluation_results, baseline)
            baseline_results = runner.evaluation_results[baseline]
            
            for eval_mode in keys(baseline_results)
                results = baseline_results[eval_mode]
                
                push!(rows, (
                    baseline = baseline,
                    eval_mode = eval_mode,
                    mean_return = results[:mean_return],
                    stderr_return = results[:stderr_return],
                    mean_accuracy = results[:mean_accuracy],
                    mean_actions = results[:mean_actions]
                ))
            end
        end
    end
    
    runner.comparison_results = DataFrame(rows)
    
    # Print comparison table
    println("\n" * "="^80)
    println("COMPARISON RESULTS")
    println("="^80)
    println(runner.comparison_results)
    println("="^80)
end

"""
    plot_comparison!(runner::EvaluationRunner)

Create comparison plots.
"""
function plot_comparison!(runner::EvaluationRunner)
    df = runner.comparison_results
    
    if isempty(df)
        return
    end
    
    # Create subplots
    p1 = plot_metric(df, :mean_return, :stderr_return, "Mean Return", "Return")
    p2 = plot_metric(df, :mean_accuracy, nothing, "Accuracy", "Accuracy (%)", scale=100.0)
    p3 = plot_metric(df, :mean_actions, nothing, "Number of Actions", "Actions")
    
    # Combine plots
    p = plot(p1, p2, p3, layout=(1,3), size=(1200, 400))
    
    # Determine save path based on model path structure
    # If using GammaZero, save in the hyperparameter-specific folder
    if :gammazero in runner.config.baselines && !isnothing(runner.config.gnn_params)
        # Build path based on hyperparameters (same as model path)
        gnn_p = runner.config.gnn_params
        param_str = "lr$(gnn_p.lr)_rounds$(gnn_p.gnn_rounds)_hidden$(gnn_p.hidden_dim)_heads$(gnn_p.n_heads)"
        param_str = replace(param_str, "." => "p")
        
        # Create plots folder with timestamp
        timestamp = Dates.format(Dates.now(), "yyyy-mm-dd_HH-MM-SS")
        plots_dir = joinpath(runner.config.results_dir, runner.config.domain_name, 
                            param_str, "plots", timestamp)
    else
        # Fallback to results directory with timestamp
        timestamp = Dates.format(Dates.now(), "yyyy-mm-dd_HH-MM-SS")
        plots_dir = joinpath(runner.config.results_dir, runner.config.domain_name, 
                            "plots", timestamp)
    end
    
    mkpath(plots_dir)
    
    # Save main comparison plot
    plot_path = joinpath(plots_dir, "comparison_plots.png")
    savefig(p, plot_path)
    println("Saved comparison plots to: $plot_path")
    
    # Also save individual plots for better visibility
    savefig(p1, joinpath(plots_dir, "mean_return.png"))
    savefig(p2, joinpath(plots_dir, "accuracy.png"))
    savefig(p3, joinpath(plots_dir, "num_actions.png"))
    
    return p
end

function plot_metric(df::DataFrame, metric::Symbol, error_metric::Union{Symbol,Nothing}, 
                    title::String, ylabel::String; scale::Float64=1.0)
    
    baselines = unique(df.baseline)
    eval_modes = unique(df.eval_mode)
    
    # Convert symbols to strings for plotting
    baseline_strings = string.(baselines)
    
    p = plot(title=title, ylabel=ylabel, xlabel="Baseline", legend=:outertopright)
    
    for (i, mode) in enumerate(eval_modes)
        mode_df = filter(row -> row.eval_mode == mode, df)
        
        values = [mode_df[mode_df.baseline .== b, metric][1] * scale for b in baselines]
        
        if !isnothing(error_metric)
            errors = [mode_df[mode_df.baseline .== b, error_metric][1] * scale for b in baselines]
            bar!(baseline_strings, values, yerror=errors, label=string(mode), alpha=0.7)
        else
            bar!(baseline_strings, values, label=string(mode), alpha=0.7)
        end
    end
    
    return p
end

# ============================================
# Utility Functions
# ============================================

"""
    collect_training_data!(solver, config)

Collect training data for GammaZero.
"""
function collect_training_data!(solver, config::EvaluationConfig)
    n_episodes = config.collection_params[:n_collect]
    max_steps = config.max_steps
    
    println("Collecting $n_episodes episodes of training data...")
    
    # Load domain-specific data collection
    if config.domain_name == "lightdark"
        
        #=
        graph_data = collect_lightdark_graph_data_sequential(
            solver.pomdp,
            solver.base_solver,
            solver.belief_updater;
            n_episodes = n_episodes,
            max_steps = max_steps,
            graph_converter = config.graph_converter
        )
        =#
        graph_data = collect_data(
            solver.pomdp,
            solver.base_solver,
            solver.belief_updater;
            n_episodes = n_episodes,
            max_steps = max_steps,
            graph_converter = config.graph_converter
        )
    else
        # Fallback for other domains
        graph_data = collect_domain_data(
            solver.pomdp,
            solver.base_solver,
            solver.belief_updater;
            n_episodes = n_episodes,
            max_steps = max_steps
        )
    end
    
    for data in graph_data
        push!(solver.graph_buffer, data)
    end
end

"""
    collect_domain_data(pomdp, collector, updater; kwargs...)

Collect domain-specific training data (fallback).
"""
function collect_domain_data(pomdp::POMDP, collector, updater;
                            n_episodes::Int = 100,
                            max_steps::Int = 100)
    # This should be implemented per domain
    # Placeholder implementation
    data = []
    
    for ep in 1:n_episodes
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        # Collect episode data
        # ... domain-specific implementation ...
    end
    
    return data
end

"""
    collect_lightdark_graph_data_sequential(pomdp, collector, updater; kwargs...)

Domain-specific data collection for LightDark.
This is kept for backward compatibility but now uses GammaZero's collect_graph_data internally.
"""
function collect_data(pomdp::POMDP, 
                            collector::GammaZeroUtils.GeneralMCTSCollector,
                            updater;
                            n_episodes::Int=1000,
                            max_steps::Int=100,
                            graph_converter=nothing)
    
    all_graph_data = GammaZero.GraphData[]
    
    progress = Progress(n_episodes, desc="Collecting data (sequential): ")
    
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        
        s0 = rand(POMDPs.initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, POMDPs.initialstate(pomdp))
        
        s = s0
        b = b0
        
        for t in 1:max_steps
            # Convert belief to graph
            gnn_graph = graph_converter(b)
           
            # Get optimal action and value from MCTS
            a, v = GammaZero.solve_for_action_value(collector, b)
            π = GammaZero.compute_policy_vector(collector, b, pomdp)
            
            # Store graph data with the GNNHeteroGraph
            graph_data = GammaZero.GraphData(
                gnn_graph,  # Use the GNNHeteroGraph
                Float32(v), 
                Float32.(π),
                Dict(:timestep => t, :action => a, :episode => ep)
            )
            push!(all_graph_data, graph_data)
            
            # Step environment
            sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
            bp = POMDPs.update(updater, b, a, o)
            
            # Check terminal
            if POMDPs.isterminal(pomdp, sp)
                break
            end
            
            s = sp
            b = bp
        end
        
        ProgressMeter.next!(progress)
    end
    
    return all_graph_data
end

"""
    create_mcts_collector(config)

Create MCTS collector for data generation.
"""
function create_mcts_collector_puct(config::EvaluationConfig)
    n_iterations = config.collection_params[:n_mcts_iterations]
    
    return PUCTSolver(
        n_iterations = n_iterations,
        exploration_constant = 1.0,
        k_action = 2.0,
        alpha_action = 0.25,
        k_state = 2.0,
        alpha_state = 0.1,
        estimate_value = (bmdp, b, d) -> 0.0
    )
end

"""
    create_mcts_collector(pomdp, updater; kwargs...)

Create an MCTS collector for generating training data.
"""
function create_mcts_collector_dpw(config::EvaluationConfig)
    pomdp = config.pomdp
    updater = config.updater
    
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)

    estimate_data_collection_value = GammaZeroUtils.get_domain_data_collection_estimate_value(config.domain_name)
    estimate_default_action = GammaZeroUtils.get_domain_data_collection_default_action(config.domain_name, config.pomdp)

    println("Creating DPW MCTS collector for data collection...")
    println(" value function estimator: $(typeof(estimate_data_collection_value))")
    println(" default action estimator: $(typeof(estimate_default_action))")
    exit()
    
    mcts_solver = BetaZero.DPWSolver(
        n_iterations=config.collection_params[:n_mcts_iterations],
        depth=50,
        exploration_constant=config.collection_params[:exploration_constant],
        k_action=config.collection_params[:k_action],
        alpha_action=config.collection_params[:alpha_action],
        k_state=config.collection_params[:k_state],
        alpha_state=config.collection_params[:alpha_state],
        tree_in_info=true,
        show_progress=false,
        #estimate_value=(bmdp, b, d) -> 0.0,
        default_action = estimate_default_action, 
        estimate_value = estimate_data_collection_value,
        counts_in_info = true
    )
    
    return GammaZeroUtils.GeneralMCTSCollector(mcts_solver, bmdp, pomdp, updater)
end


"""
    compute_accuracy(pomdp, history)

Compute accuracy metric for the episode.
"""
function compute_accuracy(pomdp::POMDP, history)
    # Domain-specific accuracy computation
    if hasproperty(pomdp, :correct_r) && length(history) > 0
        # For LightDark
        final_reward = history[end].r
        return final_reward == pomdp.correct_r
    elseif typeof(pomdp) <: LaserTag.LaserTagPOMDP && length(history) > 0
        # For LaserTag - check if we got a large positive reward (indicating a tag)
        final_reward = history[end].r
        # LaserTag typically gives 100 for successful tag, -1 for steps
        return final_reward > 50  # Threshold to indicate successful tag
    elseif length(history) > 0
        # Default: check if final reward is positive
        final_reward = history[end].r
        return final_reward > 0
    end
    return false
end

"""
    create_default_updater(pomdp)

Create a default updater for the POMDP.
"""
function create_default_updater(pomdp::POMDP)
    return ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
end

"""
    create_domain(domain_name::String)

Create POMDP and updater for specified domain.
"""
function create_domain(domain_name::String)
    if domain_name == "lightdark"
        pomdp = LightDarkPOMDP()
        updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    elseif domain_name == "rocksample"
        pomdp = RockSamplePOMDP()
        updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    elseif domain_name == "minex"
        pomdp = MinExPOMDP()
        updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    elseif domain_name == "lasertag"
        config = TrainingConfig.DOMAIN_EXTENSIONS["lasertag"]
        grid_size = get(config, :size, (7, 11))
        n_obstacles = get(config, :n_obstacles, 8)
        robot_position_known = get(config, :robot_position_known, false)
        seed_value = get(config, :seed, 42)
        
        rng = MersenneTwister(seed_value)
        
        pomdp = gen_lasertag(
            grid_size[1],  # n_rows
            grid_size[2],  # n_cols
            n_obstacles;    # n_obstacles
            rng = rng,
            robot_position_known = robot_position_known
        )
        
        updater = SIRParticleFilter(pomdp, get(config, :n_particles, 10000), rng=rng)
    else
        error("Unknown domain: $domain_name")
end

return pomdp, updater
end

"""
save_all_results!(runner)

Save all evaluation results to disk.
"""
function save_all_results!(runner::EvaluationRunner)
config = runner.config

# Determine save path based on model path structure
if :gammazero in config.baselines && !isnothing(config.gnn_params)
    # Build path based on hyperparameters (same as model path)
    gnn_p = config.gnn_params
    param_str = "lr$(gnn_p.lr)_rounds$(gnn_p.gnn_rounds)_hidden$(gnn_p.hidden_dim)_heads$(gnn_p.n_heads)"
    param_str = replace(param_str, "." => "p")
    
    # Create results folder with timestamp
    timestamp = Dates.format(Dates.now(), "yyyy-mm-dd_HH-MM-SS")
    results_dir = joinpath(config.results_dir, config.domain_name, 
                            param_str, "evaluation", timestamp)
else
    # Fallback to results directory with timestamp
    timestamp = Dates.format(Dates.now(), "yyyy-mm-dd_HH-MM-SS")
    results_dir = joinpath(config.results_dir, config.domain_name, 
                            "evaluation", timestamp)
end

mkpath(results_dir)

# Save comparison table
csv_path = joinpath(results_dir, "comparison_results.csv")
CSV.write(csv_path, runner.comparison_results)
println("Saved comparison results to: $csv_path")

# Save detailed results
jld2_path = joinpath(results_dir, "detailed_results.jld2")
JLD2.save(jld2_path,
            "evaluation_results", runner.evaluation_results,
            "comparison_results", runner.comparison_results,
            "config", config)
println("Saved detailed results to: $jld2_path")

# Also save a summary JSON file with key results and timestamp
summary = Dict(
    "timestamp" => timestamp,
    "domain" => config.domain_name,
    "mode" => string(config.mode),
    "n_eval_episodes" => config.n_eval_episodes,
    "baselines" => string.(config.baselines),
    "eval_modes" => string.(config.eval_modes),
    "results_summary" => Dict()
)

# Add summary statistics for each baseline
for baseline in config.baselines
    if haskey(runner.evaluation_results, baseline)
        baseline_results = runner.evaluation_results[baseline]
        summary["results_summary"][string(baseline)] = Dict()
        
        for eval_mode in keys(baseline_results)
            results = baseline_results[eval_mode]
            summary["results_summary"][string(baseline)][string(eval_mode)] = Dict(
                "mean_return" => results[:mean_return],
                "stderr_return" => results[:stderr_return],
                "mean_accuracy" => results[:mean_accuracy],
                "mean_actions" => results[:mean_actions]
            )
        end
    end
end

# Save summary JSON
json_path = joinpath(results_dir, "evaluation_summary.json")
open(json_path, "w") do f
    JSON.print(f, summary, 4)
end
println("Saved evaluation summary to: $json_path")
end

# ============================================
# Convenience Functions
# ============================================

"""
run_evaluation(config::EvaluationConfig)

Main entry point for running evaluation with given configuration.
"""
function run_evaluation(config::EvaluationConfig)
runner = EvaluationRunner(config)
return run_mode(runner)
end


end # module