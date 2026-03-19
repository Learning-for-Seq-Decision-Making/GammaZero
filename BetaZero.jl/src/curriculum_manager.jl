# src/curriculum_manager.jl
module CurriculumManager

using ..GammaZero
using ..SelfPlay
using ..TrainingConfig
using ..GammaZeroUtils
using POMDPs
using POMDPTools
using ParticleFilters
using ParticleBeliefs
using Statistics
using ProgressMeter
using BetaZero: BeliefMDP, BootstrapFilter
using LaserTag
using StaticArrays  

const SCRIPT_DIR_2 = @__DIR__
const PROJECT_ROOT_2 = dirname(SCRIPT_DIR_2)
include(joinpath(PROJECT_ROOT_2, "src", "domain_diagnostics.jl"))

export CurriculumTrainer, run_curriculum_training

mutable struct CurriculumStage
    configs::Vector{Dict{Symbol, Any}}
    n_episodes::Int
    training_mode::Symbol
    completed_episodes::Int
    performance_history::Vector{Float64}
end

mutable struct CurriculumTrainer
    domain_name::String
    stages::Vector{CurriculumStage}
    current_stage::Int
    solver_template::GammaZero.GammaZeroSolver
    current_model::Any
    transition_criteria::Symbol
    performance_threshold::Float64
    curriculum_mode::Symbol
    stage_models::Vector{Any}
end

"""
    should_use_existing_dataset(trainer)
    
Determine if we should use an existing dataset for the current stage.
"""
function should_use_existing_dataset(trainer::CurriculumTrainer)
    # This could be made configurable per stage or globally
    # For now, default to true if dataset exists
    return true
end

function CurriculumTrainer(domain_name::String, solver_template::GammaZero.GammaZeroSolver)
    curriculum_config = TrainingConfig.get_curriculum_config(domain_name)
    
    if isempty(curriculum_config)
        error("No curriculum configuration found for domain: $domain_name")
    end
    
    # Create stages
    stages = CurriculumStage[]
    stage_configs = curriculum_config[:curriculum_stages]
    stage_episodes = curriculum_config[:stage_episodes]
    stage_modes = curriculum_config[:stage_training_modes]
    
    for i in 1:length(stage_configs)
        stage = CurriculumStage(
            stage_configs[i],
            stage_episodes[i],
            stage_modes[i],
            0,
            Float64[]
        )
        push!(stages, stage)
    end
    
    return CurriculumTrainer(
        domain_name, stages, 1, solver_template, nothing,
        TrainingConfig.CURRICULUM_CONFIG[:stage_transition_criteria],
        TrainingConfig.CURRICULUM_CONFIG[:performance_threshold],
        TrainingConfig.CURRICULUM_CONFIG[:curriculum_mode],
        []
    )
end

"""
    run_curriculum_training(trainer::CurriculumTrainer)
    
Run the full curriculum training process.
"""
function run_curriculum_training(trainer::CurriculumTrainer)
    println("\n" * "="^80)
    println("CURRICULUM LEARNING")
    println("="^80)
    println("Domain: $(trainer.domain_name)")
    println("Number of stages: $(length(trainer.stages))")
    println("Mode: $(trainer.curriculum_mode)")
    println("="^80)
    
    for (stage_idx, stage) in enumerate(trainer.stages)
        trainer.current_stage = stage_idx
        
        println("\n" * "-"^60)
        println("STAGE $stage_idx/$(length(trainer.stages))")
        println("-"^60)
        println("Configs: $(stage.configs)")
        println("Training mode: $(stage.training_mode)")
        println("Target episodes: $(stage.n_episodes)")
        
        # Train this stage
        if trainer.curriculum_mode == :sequential
            train_stage_sequential(trainer, stage)
        elseif trainer.curriculum_mode == :mixed
            train_stage_mixed(trainer, stage)
        else
            error("Unknown curriculum mode: $(trainer.curriculum_mode)")
        end
        
        push!(trainer.stage_models, deepcopy(trainer.current_model))
        
        if should_transition(trainer, stage)
            println("Stage $stage_idx completed successfully!")
        else
            println("Stage $stage_idx completed (max episodes reached)")
        end
    end
    
    println("\n" * "="^80)
    println("CURRICULUM TRAINING COMPLETE")
    println("="^80)
    
    return trainer.current_model, trainer.stage_models
end

"""
    train_stage_sequential(trainer, stage)
    
Train a curriculum stage in sequential mode.
"""
function train_stage_sequential(trainer::CurriculumTrainer, stage::CurriculumStage)
    stage_solver = create_stage_solver(trainer, stage)
    
    if stage.training_mode == :supervised
        println("Using supervised learning for this stage")
        train_supervised_stage(stage_solver, stage, trainer)
    elseif stage.training_mode == :self_play
        println("Using self-play for this stage")
        train_self_play_stage(stage_solver, stage, trainer)
    else
        error("Unknown training mode: $(stage.training_mode)")
    end
end

"""
    train_stage_mixed(trainer, stage)
    
Train a curriculum stage in mixed mode (combining configs).
"""
#=
function train_stage_mixed(trainer::CurriculumTrainer, stage::CurriculumStage)
    println("Training on $(length(stage.configs)) configurations simultaneously")
    
    stage_solver = create_stage_solver(trainer, stage)
    
    if stage.training_mode == :supervised
        # Use existing multi-config collection
        if length(stage.configs) > 1
            # Reuse existing multi-config collection from GammaZeroUtils
            GammaZeroUtils.collect_graph_data_multi_config(
                stage_solver,
                stage.configs,
                episodes_per_config = stage.n_episodes ÷ length(stage.configs)
            )
        else
            # Single config
            config = stage.configs[1]
            pomdp, updater = GammaZeroUtils.create_pomdp_and_updater(
                trainer.domain_name, config
            )
            stage_solver.pomdp = pomdp
            stage_solver.belief_updater = updater
            GammaZero.collect_graph_data(stage_solver; 
                                        use_expert=false, 
                                        force_recollect=true)
        end
        
        trainer.current_model = GammaZero.train_gnn(stage_solver)
        
    elseif stage.training_mode == :self_play
        train_self_play_mixed_configs(stage_solver, stage, trainer)
    end
    
    stage.completed_episodes = stage.n_episodes
end
=#
#=
function train_stage_mixed(trainer::CurriculumTrainer, stage::CurriculumStage)
    println("Training on $(length(stage.configs)) configurations simultaneously")
    
    stage_solver = create_stage_solver(trainer, stage)
    
    # Override solver's n_collect with stage episodes
    original_n_collect = stage_solver.params.n_collect
    stage_solver.params.n_collect = stage.n_episodes
    
    if stage.training_mode == :supervised
        # Use existing multi-config collection with correct episode count
        if length(stage.configs) > 1
            GammaZeroUtils.collect_graph_data_multi_config(
                stage_solver,
                stage.configs,
                episodes_per_config = stage.n_episodes ÷ length(stage.configs)
            )
        else
            # Single config
            config = stage.configs[1]
            pomdp, updater = GammaZeroUtils.create_pomdp_and_updater(
                trainer.domain_name, config
            )
            stage_solver.pomdp = pomdp
            stage_solver.belief_updater = updater
            GammaZero.collect_graph_data(stage_solver; 
                                        use_expert=false, 
                                        force_recollect=true)
        end
        
        trainer.current_model = GammaZero.train_gnn(stage_solver)
        
    elseif stage.training_mode == :self_play
        train_self_play_mixed_configs(stage_solver, stage, trainer)
    end
    
    # Restore original n_collect
    stage_solver.params.n_collect = original_n_collect
    
    stage.completed_episodes = stage.n_episodes
end
=#

function train_stage_mixed(trainer::CurriculumTrainer, stage::CurriculumStage)
    println("Training on $(length(stage.configs)) configurations simultaneously")
    
    stage_solver = create_stage_solver(trainer, stage)
    
    # Initialize GNN model if not already present
    if isnothing(stage_solver.gnn_model)
        stage_solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(stage_solver.gnn_params)
        println("Initialized GNN model for mixed training")
    end
    
    # Override solver's n_collect with stage episodes
    original_n_collect = stage_solver.params.n_collect
    stage_solver.params.n_collect = stage.n_episodes
    
    if stage.training_mode == :supervised
        # Check for existing dataset
        dataset_exists = GammaZeroUtils.check_existing_dataset(stage_solver)
        
        force_recollect = !should_use_existing_dataset(trainer) || !dataset_exists
        
        if dataset_exists && !force_recollect
            println("Using existing dataset for mixed stage")
            dataset, metadata = GammaZero.load_dataset(stage_solver.data_manager)
            stage_solver.dataset = dataset
        else
            # Use existing multi-config collection with correct episode count
            if length(stage.configs) > 1
                GammaZeroUtils.collect_graph_data_multi_config(
                    stage_solver,
                    stage.configs;
                    total_episodes = stage.n_episodes,
                    force_recollect = force_recollect
                )
            else
                # Single config
                config = stage.configs[1]
                pomdp, updater = GammaZeroUtils.create_pomdp_and_updater(
                    trainer.domain_name, config
                )
                stage_solver.pomdp = pomdp
                stage_solver.belief_updater = updater
                GammaZero.collect_graph_data(stage_solver; 
                                            use_expert=false, 
                                            force_recollect=force_recollect)
            end
            # Dataset is already saved within the collect functions
        end
        
        trainer.current_model = GammaZero.train_gnn(stage_solver,
                                    n_epochs=stage_solver.params.n_epochs,
                                    batch_size=stage_solver.params.batch_size)
        
    elseif stage.training_mode == :self_play
        train_self_play_mixed_configs(stage_solver, stage, trainer)
    end
    
    # Restore original n_collect
    stage_solver.params.n_collect = original_n_collect
    
    stage.completed_episodes = stage.n_episodes
end

"""
    create_stage_solver(trainer, stage)
    
Create a solver configured for the current stage.
"""
#=
function create_stage_solver(trainer::CurriculumTrainer, stage::CurriculumStage)
    solver = deepcopy(trainer.solver_template)
    
    if !isnothing(trainer.current_model)
        solver.gnn_model = trainer.current_model
    end
    
    if length(stage.configs) == 1
        config = stage.configs[1]
        pomdp, updater = GammaZeroUtils.create_pomdp_and_updater(
            trainer.domain_name, config
        )
        solver.pomdp = pomdp
        solver.belief_updater = updater
        solver.graph_converter = GammaZeroUtils.get_domain_graph_converter(
            trainer.domain_name, pomdp, updater
        )
    end
    
    return solver
end
=#
function create_stage_solver(trainer::CurriculumTrainer, stage::CurriculumStage)
    solver = deepcopy(trainer.solver_template)
    
    # Transfer or initialize GNN model
    if !isnothing(trainer.current_model)
        solver.gnn_model = trainer.current_model
    elseif isnothing(solver.gnn_model)
        # Initialize if not present
        solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(solver.gnn_params)
    end
    
    if length(stage.configs) == 1
        config = stage.configs[1]
        pomdp, updater = GammaZeroUtils.create_pomdp_and_updater(
            trainer.domain_name, config
        )
        solver.pomdp = pomdp
        solver.belief_updater = updater
        solver.graph_converter = GammaZeroUtils.get_domain_graph_converter(
            trainer.domain_name, pomdp, updater
        )
    end
    
    # Ensure managers are initialized
    if isnothing(solver.data_manager) || isnothing(solver.model_manager)
        GammaZero.initialize_managers!(solver;
            model_base_dir = "models",  # Use appropriate paths from config
            data_base_dir = "data",
            results_base_dir = "results",
            training_mode = string(stage.training_mode),
            domain_config = stage.configs[1]  # Use first config as reference
        )
    end
    
    return solver
end

"""
    train_supervised_stage(solver, stage, trainer)
    
Train a stage using supervised learning.
"""
#=
function train_supervised_stage(solver::GammaZero.GammaZeroSolver, 
                               stage::CurriculumStage,
                               trainer::CurriculumTrainer)
    
    if length(stage.configs) == 1
        println("Collecting supervised data...")
        solver.params.n_collect = stage.n_episodes
        GammaZero.collect_graph_data(solver; force_recollect=true)
    else
        println("Collecting data from $(length(stage.configs)) configurations...")
        GammaZeroUtils.collect_graph_data_multi_config(
            solver,
            stage.configs,
            episodes_per_config = stage.n_episodes ÷ length(stage.configs)
        )
    end
    
    println("Training model...")
    trainer.current_model = GammaZero.train_gnn(solver)
    
    stage.completed_episodes = stage.n_episodes
    
    # Evaluate using existing evaluation infrastructure
    performance = evaluate_stage_performance(solver, trainer.current_model)
    push!(stage.performance_history, performance)
end
=#

#=
function train_supervised_stage(solver::GammaZero.GammaZeroSolver, 
                               stage::CurriculumStage,
                               trainer::CurriculumTrainer)
    
    if length(stage.configs) == 1
        # For single config, override solver's n_collect
        original_n_collect = solver.params.n_collect
        solver.params.n_collect = stage.n_episodes
        
        println("Collecting supervised data...")
        GammaZero.collect_graph_data(solver; force_recollect=true)
        
        solver.params.n_collect = original_n_collect
    else
        println("Collecting data from $(length(stage.configs)) configurations...")
        #println("total episodes: $(stage.n_episodes)")
        #exit()
        GammaZeroUtils.collect_graph_data_multi_config(
            solver,
            stage.configs,
            total_episodes = stage.n_episodes  # Pass the stage episodes directly
        )
    end
    
    println("Training model...")
    trainer.current_model = GammaZero.train_gnn(solver,
                                n_epochs=config.training_params[:n_epochs], 
                                batch_size=config.training_params[:batch_size])

    
    stage.completed_episodes = stage.n_episodes
    
    # Evaluate performance
    performance = evaluate_stage_performance(solver, trainer.current_model)
    push!(stage.performance_history, performance)
end
=#

function analyze_policy_data(dataset::GraphDataset; num_samples::Int=100)
    println("\n" * "="^60)
    println("POLICY DATA ANALYSIS")
    println("="^60)
    
    # Collect statistics
    action_counts = zeros(Int, 9)  # Assuming 9 actions
    policy_entropies = Float32[]
    policy_max_probs = Float32[]
    
    for (i, data) in enumerate(dataset.data[1:min(num_samples, length(dataset.data))])
        policy = data.policy
        
        # Find the chosen action
        chosen_action = argmax(policy)
        action_counts[chosen_action] += 1
        
        # Calculate entropy
        entropy = -sum(p * log(p + 1e-10) for p in policy if p > 0)
        push!(policy_entropies, entropy)
        
        # Max probability
        push!(policy_max_probs, maximum(policy))
    end
    
    # Report findings
    println("\nAction Distribution in Training Data:")
    for (i, count) in enumerate(action_counts)
        percentage = count / num_samples * 100
        println("  Action $i: $count ($(round(percentage, digits=2))%)")
    end
    
    println("\nPolicy Statistics:")
    println("  Mean entropy: $(mean(policy_entropies))")
    println("  Std entropy: $(std(policy_entropies))")
    println("  Mean max probability: $(mean(policy_max_probs))")
    println("  Std max probability: $(std(policy_max_probs))")
    
    # Check for data imbalance
    max_action_freq = maximum(action_counts) / num_samples
    if max_action_freq > 0.5
        println("\n⚠️ WARNING: Severe class imbalance detected!")
        println("  Most common action appears $(round(max_action_freq*100, digits=2))% of the time")
    end
    
    # Check if policies are already near-uniform
    max_entropy = log(9)  # Maximum entropy for 9 actions
    mean_entropy_ratio = mean(policy_entropies) / max_entropy
    if mean_entropy_ratio > 0.9
        println("\n⚠️ WARNING: Target policies are near-uniform (entropy ratio: $(round(mean_entropy_ratio, digits=3)))")
        println("  This makes learning very difficult!")
    end
    
    return action_counts, policy_entropies, policy_max_probs
end



function train_supervised_stage(solver::GammaZero.GammaZeroSolver, 
                               stage::CurriculumStage,
                               trainer::CurriculumTrainer)
    
    # Initialize GNN model if not already present
    if isnothing(solver.gnn_model)
        solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(solver.gnn_params)
        println("Initialized GNN model for supervised training")
    end
    
    # Check for existing dataset
    dataset_exists = GammaZeroUtils.check_existing_dataset(solver)
    
    force_recollect = !should_use_existing_dataset(trainer) || !dataset_exists

    
    if dataset_exists && !force_recollect
        println("Using existing dataset for stage $(trainer.current_stage)")
        dataset, metadata = GammaZero.load_dataset(solver.data_manager)
        solver.dataset = dataset
        if !isnothing(metadata)
            println("Dataset info: $(get(metadata, "dataset_stats", "N/A"))")
        end
    else
        println("Collecting data from $(length(stage.configs)) configurations...")
        GammaZeroUtils.collect_graph_data_multi_config(
            solver,
            stage.configs;
            total_episodes = stage.n_episodes,
            force_recollect = force_recollect
        )
        # The dataset is already created inside collect functions
        # No need to call create_dataset! again
    end

    exit()
    #analyze_policy_data(solver.dataset)
    #diagnose_lasertag_training_data(solver)
    #check_lasertag_features(solver)
    #diagnose_mcts_collection(solver; n_episodes=3)

    #run_all_lasertag_diagnostics(solver)
    run_comprehensive_diagnostics(solver)

    #run_all_mos_diagnostics(solver)
    exit()
    
    println("Training model...")
    # Now solver.gnn_model is guaranteed to be initialized
    trainer.current_model = GammaZero.train_gnn(solver,
                                n_epochs=solver.params.n_epochs, 
                                batch_size=solver.params.batch_size)

    
    stage.completed_episodes = stage.n_episodes

    # MOVE MODEL TO CPU AFTER TRAINING
    if CUDA.functional()
        try
            trainer.current_model = trainer.current_model |> cpu
            println("Moved trained model to CPU for evaluation")

            #=
            for model in trainer.stage_models
                model .= model |> cpu
            end
            =#
        catch e
            @debug "Error moving model to CPU: $e"
        end
    end
    
    # Evaluate performance
    # REMOVED EVALUATION - WILL HAPPEN ONLY in the END. May mess up curriculum - but for now ignore_defaults
    # TODO  - Re-enable later for true curriculum learning
    #performance = evaluate_stage_performance(solver, trainer.current_model)
    #push!(stage.performance_history, performance)
end

"""
    train_self_play_stage(solver, stage, trainer)
    
Train a stage using self-play.
"""
#=
function train_self_play_stage(solver::GammaZero.GammaZeroSolver,
                              stage::CurriculumStage,
                              trainer::CurriculumTrainer)
    
    # Override solver's n_collect with stage episodes
    original_n_collect = solver.params.n_collect
    
    # Initialize model if needed
    if isnothing(trainer.current_model)
        println("Initializing model for self-play...")
        
        # Initialize GNN model if not present
        if isnothing(solver.gnn_model)
            solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(solver.gnn_params)
        end
        
        # Bootstrap with small amount
        bootstrap_episodes = min(50, stage.n_episodes ÷ 10)
        solver.params.n_collect = bootstrap_episodes
        GammaZero.collect_graph_data(solver)
        trainer.current_model = GammaZero.train_gnn(solver, n_epochs=50)
    end
    
    solver.gnn_model = trainer.current_model
    
    # Create self-play manager with correct episode count
    sp_manager = SelfPlay.SelfPlayManager(
        solver,
        n_iterations = min(10, stage.n_episodes ÷ 50),
        n_episodes_per_iter = stage.n_episodes ÷ min(10, stage.n_episodes ÷ 50)
    )
    
    # Run self-play iterations
    for iter in 1:sp_manager.n_iterations
        trainer.current_model = SelfPlay.run_self_play_iteration(sp_manager)
        stage.completed_episodes += sp_manager.n_episodes_per_iter
        
        if stage.completed_episodes >= stage.n_episodes
            break
        end
    end
    
    # Restore original n_collect
    solver.params.n_collect = original_n_collect
    
    performance = evaluate_stage_performance(solver, trainer.current_model)
    push!(stage.performance_history, performance)
end
=#
function train_self_play_stage(solver::GammaZero.GammaZeroSolver,
                              stage::CurriculumStage,
                              trainer::CurriculumTrainer)
    
    # Initialize model if needed  
    if isnothing(trainer.current_model)
        println("Initializing model for self-play...")
        
        # Initialize GNN model if not present
        if isnothing(solver.gnn_model)
            solver.gnn_model = GammaZero.create_hetero_gnn_val_policy(solver.gnn_params)
        end
        
        trainer.current_model = solver.gnn_model
    end
    
    solver.gnn_model = trainer.current_model
    
    # Override solver's n_collect with stage episodes
    original_n_collect = solver.params.n_collect
    solver.params.n_collect = stage.n_episodes
    
    # Create self-play manager 
    n_iterations = max(1, min(10, stage.n_episodes ÷ 50))
    episodes_per_iter = stage.n_episodes ÷ n_iterations
    
    sp_manager = SelfPlay.SelfPlayManager(
        solver,
        n_iterations = n_iterations,
        n_episodes_per_iter = episodes_per_iter
    )
    
    # Run self-play iterations (like BetaZero policy iteration)
    for iter in 1:sp_manager.n_iterations
        trainer.current_model = SelfPlay.run_self_play_iteration(sp_manager)
        stage.completed_episodes += sp_manager.n_episodes_per_iter
        
        if stage.completed_episodes >= stage.n_episodes
            break
        end
    end
    
    # Restore original n_collect
    solver.params.n_collect = original_n_collect
    
    performance = evaluate_stage_performance(solver, trainer.current_model)
    push!(stage.performance_history, performance)
end

"""
    train_self_play_mixed_configs(solver, stage, trainer)
    
Train using self-play with multiple configurations.
"""
function train_self_play_mixed_configs(solver::GammaZero.GammaZeroSolver,
                                      stage::CurriculumStage,
                                      trainer::CurriculumTrainer)
    
    episodes_per_config = stage.n_episodes ÷ length(stage.configs)
    all_data = GammaZero.GraphData[]
    
    for config in stage.configs
        println("Self-play for config: $config")
        
        # Create solver for this config
        config_pomdp, config_updater = GammaZeroUtils.create_pomdp_and_updater(
            trainer.domain_name, config
        )
        
        config_solver = deepcopy(solver)
        config_solver.pomdp = config_pomdp
        config_solver.belief_updater = config_updater
        config_solver.graph_converter = GammaZeroUtils.get_domain_graph_converter(
            trainer.domain_name, config_pomdp, config_updater
        )
        config_solver.gnn_model = trainer.current_model
        
        # Collect self-play data
        sp_data = SelfPlay.collect_self_play_data(
            config_solver,
            trainer.current_model,
            episodes_per_config
        )
        
        append!(all_data, sp_data)
    end
    
    # Update solver with combined data
    empty!(solver.graph_buffer)
    for d in all_data
        push!(solver.graph_buffer, d)
    end
    GammaZero.create_dataset!(solver, batch_size=solver.params.batch_size)
    
    trainer.current_model = GammaZero.train_gnn(solver)
    stage.completed_episodes = stage.n_episodes
end

"""
    should_transition(trainer, stage)
    
Check if we should transition to the next stage.
"""
function should_transition(trainer::CurriculumTrainer, stage::CurriculumStage)
    if trainer.transition_criteria == :episodes
        return stage.completed_episodes >= stage.n_episodes
    elseif trainer.transition_criteria == :performance
        if isempty(stage.performance_history)
            return false
        end
        
        recent_performance = length(stage.performance_history) >= 5 ?
            mean(stage.performance_history[end-4:end]) :
            mean(stage.performance_history)
        
        return recent_performance >= trainer.performance_threshold
    end
    
    return false
end

"""
    evaluate_stage_performance(solver, model)
    
Evaluate performance using existing evaluation infrastructure.
"""
function evaluate_stage_performance(solver::GammaZero.GammaZeroSolver, model)
    return evaluate_self_play_model(solver, model)
end

"""
    evaluate_self_play_model(solver, model)
    
Evaluate the current self-play model using existing evaluation functions.
"""
function evaluate_self_play_model(solver::GammaZero.GammaZeroSolver, model)
    # Reuse existing evaluation infrastructure
    n_eval = 10
    returns = Float64[]
    
    for ep in 1:n_eval
        Random.seed!(ep + 999999)
        s0 = rand(initialstate(solver.pomdp))
        b0 = ParticleFilters.initialize_belief(solver.belief_updater, initialstate(solver.pomdp))
        
        # Use existing raw policy evaluation
        total_reward, _, _ = GammaZeroUtils.run_raw_policy_episode(
            solver.pomdp, model, solver.graph_converter,
            solver.belief_updater, b0, s0, solver.params.max_steps
        )
        
        push!(returns, total_reward)
    end
    
    return mean(returns)
end

function diagnose_lasertag_training_data(solver)
    println("\n" * "="^60)
    println("LASERTAG TRAINING DATA DIAGNOSTICS")
    println("="^60)
    
    dataset = solver.dataset
    
    # Check action distribution in targets
    action_counts = zeros(Int, 5)  # 5 actions in LaserTag
    for data in dataset.data
        optimal_action = argmax(data.policy)
        action_counts[optimal_action] += 1
    end
    
    println("\nTarget Action Distribution:")
    action_names = ["North", "South", "East", "West", "Tag"]
    for (i, name) in enumerate(action_names)
        pct = action_counts[i] / length(dataset.data) * 100
        println("  $name: $(action_counts[i]) ($(round(pct, digits=1))%)")
    end
    
    # Check value distribution
    values = [data.value for data in dataset.data]
    println("\nTarget Value Statistics:")
    println("  Mean: $(round(mean(values), digits=2))")
    println("  Std: $(round(std(values), digits=2))")
    println("  Min: $(round(minimum(values), digits=2))")
    println("  Max: $(round(maximum(values), digits=2))")
    
    # Check if data is diverse
    unique_states = length(unique([hash(d.graph) for d in dataset.data]))
    println("\nState Diversity:")
    println("  Unique states: $unique_states / $(length(dataset.data))")
    println("  Diversity ratio: $(round(unique_states/length(dataset.data), digits=2))")
    
    # Sample a few examples
    println("\nSample Training Examples:")
    for i in 1:min(5, length(dataset.data))
        data = dataset.data[i]
        opt_action = argmax(data.policy)
        println("  Example $i: Value=$(round(data.value, digits=2)), " *
                "Action=$(action_names[opt_action])")
    end
    
    # Check graph structure consistency
    println("\nGraph Structure Check:")
    first_graph = dataset.data[1].graph
    n_nodes = first_graph.num_nodes[:regular]
    n_edges = length(first_graph.graph[(:regular, :connects, :regular)][1])
    println("  Nodes: $n_nodes, Edges: $n_edges")
    
    # Verify features aren't all zeros or constants
    node_features = first_graph.ndata[:regular].x
    println("  Node feature stats:")
    println("    Mean: $(round(mean(node_features), digits=4))")
    println("    Std: $(round(std(node_features), digits=4))")
    println("    Non-zero features: $(sum(abs.(node_features) .> 1e-6)) / $(length(node_features))")
    
    println("="^60 * "\n")
end

function check_lasertag_features(solver)
    println("\n" * "="^60)
    println("LASERTAG FEATURE ANALYSIS")
    println("="^60)
    
    # Get a sample graph
    dataset = solver.dataset
    if isempty(dataset.data)
        println("No data available!")
        return
    end
    
    sample_graph = dataset.data[1].graph
    node_features = sample_graph.ndata[:regular].x
    
    println("Node Features (120 dimensions):")
    println("  Shape: $(size(node_features))")
    
    # Check feature ranges
    #feature_ranges = LASERTAG_FEATURE_RANGES
    for (name, range) in [
        (:node_type, 1:5),
        (:action_type, 6:10),
        (:position, 13:14),
        (:belief, 15:16),
        (:action_validity, 21:25),
    ]
        features = node_features[range, :]
        non_zero = sum(abs.(features) .> 1e-6)
        println("  $name ($(first(range)):$(last(range))): " *
                "$(non_zero)/$(length(features)) non-zero")
        
        if non_zero == 0
            println("    ⚠️  WARNING: All zeros!")
        end
    end
    
    # Check action nodes specifically
    action_mask = node_features[1, :] .== 1.0  # action type indicator
    n_actions = sum(action_mask)
    println("\nAction Nodes: $n_actions")
    
    if n_actions > 0
        action_features = node_features[:, action_mask]
        println("  Action feature diversity:")
        println("    Mean std across actions: $(round(mean(std(action_features, dims=2)), digits=4))")
        
        if mean(std(action_features, dims=2)) < 0.01
            println("    ⚠️  WARNING: Actions have nearly identical features!")
        end
    end
    
    println("="^60 * "\n")
end

function diagnose_mcts_collection(solver; n_episodes::Int=5)
    println("\n" * "="^60)
    println("MCTS COLLECTION DIAGNOSTICS")
    println("="^60)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        println("\nEpisode $ep:")
        println("  Initial state: robot=$(s0.robot), opponent=$(s0.opponent)")
        
        # Run one episode and track
        s, b = s0, b0
        total_reward = 0.0
        actions_taken = []
        
        for t in 1:20
            # Get MCTS action
            a, v = GammaZero.solve_for_action_value(collector, b)
            push!(actions_taken, a)
            
            # Step
            sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
            total_reward += r
            
            if t <= 3
                println("    Step $t: action=$a, value=$(round(v, digits=2)), reward=$r")
            end
            
            if isterminal(pomdp, sp)
                println("  Terminal at step $t")
                println("  Total reward: $(round(total_reward, digits=2))")
                println("  Actions: $actions_taken")
                break
            end
            
            bp = update(updater, b, a, o)
            s, b = sp, bp
        end
        
        if total_reward < -10
            println("  ⚠️  WARNING: Poor MCTS performance!")
        end
    end
    
    println("="^60 * "\n")
end



function comprehensive_feature_analysis(solver; n_samples::Int=10)
    println("\n" * "="^80)
    println("COMPREHENSIVE LASERTAG FEATURE ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    if isempty(dataset.data)
        println("No data!")
        return
    end
    
    # Analyze multiple graphs
    println("\nAnalyzing $n_samples graphs...")
    
    all_node_features = []
    all_edge_features = []
    
    for i in 1:min(n_samples, length(dataset.data))
        graph = dataset.data[i].graph
        push!(all_node_features, graph.ndata[:regular].x)
        
        edge_type = (:regular, :connects, :regular)
        if haskey(graph.edata, edge_type) && haskey(graph.edata[edge_type], :features)
            push!(all_edge_features, graph.edata[edge_type].features)
        end
    end
    
    # Aggregate node features
    all_nodes = hcat(all_node_features...)
    
    println("\n" * "="^60)
    println("NODE FEATURES (120 dimensions)")
    println("="^60)
    
    # Detailed analysis by feature group
    feature_groups = [
        ("Base Type Indicators", 1:5, "One-hot: action/object/location/obstacle/goal"),
        ("Action Type", 6:10, "One-hot: north/south/east/west/tag"),
        ("Object Type", 11:12, "One-hot: agent/robot"),
        ("Position", 13:14, "Normalized x,y coordinates"),
        ("Belief", 15:16, "Belief probability and entropy"),
        ("Visibility", 17:17, "Is visible boolean"),
        ("Reserved", 18:20, "Reserved features"),
        ("Action Validity", 21:25, "is_valid, obstacle_free, in_bounds, precondition, risk"),
        ("Action Progress", 26:35, "Progress metrics toward goal"),
        ("Action Value", 36:45, "Value estimates for action"),
        ("Action Context", 46:55, "Contextual state information"),
        ("Action Comparison", 56:65, "Relative value comparisons"),
        ("Action Uncertainty", 66:75, "Belief-based uncertainty"),
        ("Action Risk", 76:80, "Risk assessments"),
        ("Predicate Instance", 81:85, "Predicate instantiation info"),
        ("Belief Discretization", 86:90, "Discretized belief levels"),
        ("Particle Support", 91:95, "Particle filter support"),
        ("State Phase", 96:100, "Phase of problem solving"),
        ("LaserTag Specific", 101:110, "Domain-specific features"),
        ("Temporal", 111:115, "Temporal features"),
        ("Reserved 2", 116:120, "Additional reserved")
    ]
    
    for (name, range, description) in feature_groups
        features = all_nodes[range, :]
        
        n_total = length(features)
        n_nonzero = sum(abs.(features) .> 1e-6)
        pct_nonzero = n_nonzero / n_total * 100
        
        mean_val = mean(abs.(features[abs.(features) .> 1e-6]))
        std_val = std(features)
        min_val = minimum(features)
        max_val = maximum(features)
        
        # Determine status
        status = if pct_nonzero < 1
            "❌ DEAD"
        elseif pct_nonzero < 10
            "⚠️  SPARSE"
        elseif std_val < 0.01
            "⚠️  CONSTANT"
        else
            "✓ ACTIVE"
        end
        
        println("\n$status $name [$(first(range)):$(last(range))]")
        println("  Description: $description")
        println("  Non-zero: $(round(pct_nonzero, digits=1))% ($n_nonzero/$n_total)")
        if n_nonzero > 0
            println("  Mean(|x|): $(round(mean_val, digits=4))")
            println("  Std: $(round(std_val, digits=4))")
            println("  Range: [$(round(min_val, digits=4)), $(round(max_val, digits=4))]")
        end
        
        # Special checks
        if name == "Action Validity" && pct_nonzero > 50
            # Check if actions are actually being marked as valid
            validity_features = all_nodes[21:25, :]
            action_mask = all_nodes[1, :] .== 1.0
            if any(action_mask)
                action_validity = validity_features[:, action_mask]
                n_valid = sum(action_validity[1, :] .> 0.5)  # is_valid flag
                n_actions = sum(action_mask)
                println("  → Valid actions: $n_valid / $n_actions ($(round(n_valid/n_actions*100, digits=1))%)")
            end
        end
        
        if name == "Action Progress" && pct_nonzero > 10
            # Analyze if progress features distinguish actions
            progress_features = all_nodes[26:35, :]
            action_mask = all_nodes[1, :] .== 1.0
            if any(action_mask)
                action_progress = progress_features[:, action_mask]
                progress_variance = mean(var(action_progress, dims=2))
                println("  → Variance across actions: $(round(progress_variance, digits=4))")
                if progress_variance < 0.001
                    println("    ⚠️  Actions have identical progress features!")
                end
            end
        end
    end
    
    # Check action node feature diversity
    println("\n" * "="^60)
    println("ACTION NODE FEATURE DIVERSITY")
    println("="^60)
    
    action_mask = all_nodes[1, :] .== 1.0
    if any(action_mask)
        action_features = all_nodes[:, action_mask]
        n_action_samples = sum(action_mask)
        
        println("Total action node samples: $n_action_samples")
        
        # For each action type, check feature diversity
        action_types = ["North" => 6, "South" => 7, "East" => 8, "West" => 9, "Tag" => 10]
        
        for (name, type_idx) in action_types
            type_mask = action_mask .& (all_nodes[type_idx, :] .== 1.0)
            if any(type_mask)
                type_features = all_nodes[:, type_mask]
                n_samples = sum(type_mask)
                
                # Compute variance across instances of this action type
                feature_variance = var(type_features, dims=2)
                mean_variance = mean(feature_variance)
                n_varying = sum(feature_variance .> 1e-4)
                
                println("\n$name action:")
                println("  Samples: $n_samples")
                println("  Mean feature variance: $(round(mean_variance, digits=6))")
                println("  Features with variance > 1e-4: $n_varying / 120")
                
                if mean_variance < 1e-5
                    println("  ❌ CRITICAL: All $name actions are IDENTICAL!")
                    println("     Model cannot distinguish different game states!")
                end
            end
        end
    end
    
    # Edge feature analysis
    if !isempty(all_edge_features)
        println("\n" * "="^60)
        println("EDGE FEATURES (50 dimensions)")
        println("="^60)
        
        all_edges = hcat(all_edge_features...)
        
        edge_groups = [
            ("Edge Type", 1:10, "Type of connection"),
            ("Edge Weight", 11:11, "Connection weight"),
            ("Argument Position", 12:13, "Argument 1 or 2"),
            ("Spatial Relation", 14:20, "Distance, LOS, adjacency, direction"),
            ("Semantic Relation", 21:30, "Semantic compatibility"),
            ("Particle Support", 31:35, "Support from particle filter"),
            ("Precondition", 36:40, "Precondition information"),
            ("Global Context", 41:45, "Global state summary"),
            ("Reserved", 46:50, "Reserved edge features")
        ]
        
        for (name, range, description) in edge_groups
            features = all_edges[range, :]
            
            n_total = length(features)
            n_nonzero = sum(abs.(features) .> 1e-6)
            pct_nonzero = n_nonzero / n_total * 100
            
            status = if pct_nonzero < 1
                "❌ DEAD"
            elseif pct_nonzero < 10
                "⚠️  SPARSE"
            else
                "✓ ACTIVE"
            end
            
            println("\n$status $name [$(first(range)):$(last(range))]")
            println("  Non-zero: $(round(pct_nonzero, digits=1))%")
            if n_nonzero > 0
                println("  Mean: $(round(mean(features[abs.(features) .> 1e-6]), digits=4))")
                println("  Std: $(round(std(features), digits=4))")
            end
        end
    else
        println("\n⚠️  No edge features found!")
    end
    
    println("\n" * "="^80)
end

function analyze_action_state_dependence(solver)
    println("\n" * "="^80)
    println("ACTION-STATE DEPENDENCE ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    
    # Group data by action type
    action_groups = Dict{Int, Vector{Int}}()
    for (idx, data) in enumerate(dataset.data)
        optimal_action = argmax(data.policy)
        if !haskey(action_groups, optimal_action)
            action_groups[optimal_action] = []
        end
        push!(action_groups[optimal_action], idx)
    end
    
    action_names = ["North", "South", "East", "West", "Tag"]
    
    for (action_idx, data_indices) in sort(collect(action_groups))
        if length(data_indices) < 2
            continue
        end
        
        println("\n" * "="^60)
        println("$(action_names[action_idx]) Action Analysis")
        println("="^60)
        println("Occurrences: $(length(data_indices))")
        
        # Extract all action node features for this action across different states
        action_node_features = []
        values = []
        
        for idx in data_indices[1:min(50, end)]  # Sample up to 50
            graph = dataset.data[idx].graph
            node_features = graph.ndata[:regular].x
            
            # Find the action node (node type = action AND specific action type)
            action_mask = node_features[1, :] .== 1.0  # Is action
            type_mask = node_features[action_idx + 5, :] .== 1.0  # Specific action type
            
            combined_mask = action_mask .& type_mask
            
            if any(combined_mask)
                action_node_idx = findfirst(combined_mask)
                push!(action_node_features, node_features[:, action_node_idx])
                push!(values, dataset.data[idx].value)
            end
        end
        
        if isempty(action_node_features)
            println("  ⚠️  Could not find action nodes!")
            continue
        end
        
        # Convert to matrix
        feature_matrix = hcat(action_node_features...)
        
        # Analyze variance
        feature_variance = var(feature_matrix, dims=2)
        high_variance_features = findall(feature_variance .> 1e-3)
        
        println("\nFeature Variance Analysis:")
        println("  Total features: 120")
        println("  Features with variance > 1e-3: $(length(high_variance_features))")
        println("  Mean variance: $(round(mean(feature_variance), digits=6))")
        println("  Max variance: $(round(maximum(feature_variance), digits=6))")
        
        if length(high_variance_features) < 10
            println("  ❌ CRITICAL: Less than 10 features vary across states!")
            println("     The model cannot learn state-dependent behavior!")
        end
        
        # Show which features vary most
        println("\n  Top 10 varying features:")
        sorted_indices = sortperm(vec(feature_variance), rev=true)[1:min(10, end)]
        for (rank, feat_idx) in enumerate(sorted_indices)
            variance = feature_variance[feat_idx]
            mean_val = mean(feature_matrix[feat_idx, :])
            feature_name = get_feature_name(feat_idx)
            println("    $rank. Feature $feat_idx ($feature_name): var=$(round(variance, digits=6)), mean=$(round(mean_val, digits=4))")
        end
        
        # Correlation with value
        println("\n  Correlation with target value:")
        value_corrs = [cor(feature_matrix[i, :], values) for i in 1:size(feature_matrix, 1)]
        value_corrs[isnan.(value_corrs)] .= 0.0
        strong_corrs = findall(abs.(value_corrs) .> 0.3)
        
        if isempty(strong_corrs)
            println("    ⚠️  No features strongly correlate with value!")
        else
            println("    Features with |correlation| > 0.3: $(length(strong_corrs))")
            sorted_corrs = sortperm(abs.(value_corrs), rev=true)[1:min(5, end)]
            for feat_idx in sorted_corrs
                if abs(value_corrs[feat_idx]) > 0.1
                    feature_name = get_feature_name(feat_idx)
                    println("      Feature $feat_idx ($feature_name): corr=$(round(value_corrs[feat_idx], digits=3))")
                end
            end
        end
    end
    
    println("\n" * "="^80)
end

function get_feature_name(idx::Int)
    if idx <= 5
        return "node_type"
    elseif idx <= 10
        return "action_type"
    elseif idx <= 12
        return "object_type"
    elseif idx <= 14
        return "position"
    elseif idx <= 16
        return "belief"
    elseif idx == 17
        return "visibility"
    elseif idx <= 25
        return "action_validity"
    elseif idx <= 35
        return "action_progress"
    elseif idx <= 45
        return "action_value"
    elseif idx <= 55
        return "action_context"
    elseif idx <= 65
        return "action_comparison"
    elseif idx <= 75
        return "action_uncertainty"
    elseif idx <= 80
        return "action_risk"
    else
        return "other[$(idx)]"
    end
end

function deep_mcts_diagnosis(solver::GammaZeroSolver; n_episodes::Int=3)
    println("\n" * "="^80)
    println("DEEP MCTS DIAGNOSIS")
    println("="^80)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    # Check MCTS configuration - access through the collector wrapper
    println("\nMCTS Configuration:")
    println("  Collector type: $(typeof(collector))")
    
    # Access the actual MCTS solver through the collector
    if hasproperty(collector, :mcts_solver)
        mcts_solver = collector.mcts_solver
        println("  MCTS Solver type: $(typeof(mcts_solver))")
        
        if hasproperty(mcts_solver, :n_iterations)
            println("  Iterations: $(mcts_solver.n_iterations)")
        end
        if hasproperty(mcts_solver, :exploration_constant)
            println("  Exploration: $(mcts_solver.exploration_constant)")
        end
        if hasproperty(mcts_solver, :depth)
            println("  Max depth: $(mcts_solver.depth)")
        end
        if hasproperty(mcts_solver, :k_action)
            println("  k_action (progressive widening): $(mcts_solver.k_action)")
        end
        if hasproperty(mcts_solver, :alpha_action)
            println("  alpha_action: $(mcts_solver.alpha_action)")
        end
        
        # Check estimate_value function
        println("\nValue Estimation Function:")
        if hasproperty(mcts_solver, :estimate_value)
            println("  Has estimate_value: Yes")
            println("  Function: $(mcts_solver.estimate_value)")
            
            # Test it
            s0 = rand(initialstate(pomdp))
            b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
            
            # Access bmdp from collector
            if hasproperty(collector, :bmdp)
                test_value = mcts_solver.estimate_value(collector.bmdp, b0, 0)
                println("  Sample belief value: $(round(test_value, digits=2))")
                
                if abs(test_value) < 0.01
                    println("  ⚠️  Value estimator returns ~0! MCTS has no guidance!")
                end
            end
        else
            println("  Has estimate_value: No (using default)")
        end
        
        # Check default_action
        if hasproperty(mcts_solver, :default_action)
            println("\nDefault Action Function:")
            println("  Has default_action: Yes")
        else
            println("\nDefault Action: Using random")
        end
    end
    
    # Run detailed episode tracking
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        println("\n" * "="^60)
        println("Episode $ep Detailed Trace")
        println("="^60)
        println("Initial: robot=$(s0.robot), opponent=$(s0.opponent)")
        println("Distance: $(manhattan_distance(s0.robot, s0.opponent))")
        
        s, b = s0, b0
        total_reward = 0.0
        
        for t in 1:50
            # Call MCTS
            a, v = GammaZero.solve_for_action_value(collector, b)
            π = GammaZero.compute_policy_vector(collector, b, pomdp)
            
            #action_names = ["North", "South", "East", "West", "Tag"]
            action_names = ["North", "East", "South", "West", "Tag"] 
            
            if t <= 5  # Detailed output for first 5 steps
                println("\nStep $t:")
                println("  Position: robot=$(s.robot), opponent=$(s.opponent), dist=$(manhattan_distance(s.robot, s.opponent))")
                println("  MCTS value: $(round(v, digits=2))")
                println("  Selected action: $a ($(action_names[a]))")
                println("  Policy distribution:")
                for (i, p) in enumerate(π)
                    if p > 0.01
                        println("    $(action_names[i]): $(round(p*100, digits=1))%")
                    end
                end
                
                # Check if tag is viable
                dist_to_opponent = manhattan_distance(s.robot, s.opponent)
                if dist_to_opponent <= 1
                    println("  ⚠️  Tag is viable (dist=$dist_to_opponent) but policy gives it $(round(π[5]*100, digits=1))%")
                    if π[5] < 0.1
                        println("      ❌ CRITICAL: MCTS not recognizing tag opportunity!")
                    end
                end
            end
            
            # Step environment
            sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
            total_reward += r
            
            if r > 0
                println("\n  ✓ SUCCESS! Tagged at step $t, reward=$r")
                println("  Total reward: $(round(total_reward, digits=2))")
                break
            elseif isterminal(pomdp, sp)
                println("\n  Terminal (no tag) at step $t")
                println("  Total reward: $(round(total_reward, digits=2))")
                break
            end
            
            bp = update(updater, b, a, o)
            s, b = sp, bp
        end
        
        if total_reward < -10
            #println("\n  ❌ MCTS FAILURE: Never successfully tags!")
            println("  Final distance: $(manhattan_distance(s.robot, s.opponent))")
            println("  This suggests:")
            println("    1. MCTS rollout/value estimate is poor")
            println("    2. Not enough iterations to explore tag action")
            println("    3. Exploration constant too low/high")
        end
    end
    
    println("\n" * "="^80)
end

function diagnose_mcts_rollout_quality(solver::GammaZeroSolver; n_tests::Int=10)
    println("\n" * "="^80)
    println("MCTS ROLLOUT QUALITY DIAGNOSIS")
    println("="^80)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    # Test the rollout/value estimate function directly
    println("\nTesting value estimation function...")
    
    mcts_values = []
    rollout_rewards = []
    heuristic_rewards = []
    
    # Access the MCTS solver
    mcts_solver = collector.mcts_solver
    bmdp = collector.bmdp
    
    for i in 1:n_tests
        Random.seed!(i + 5000)
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        initial_dist = manhattan_distance(s0.robot, s0.opponent)
        
        # Get MCTS value estimate
        if hasproperty(mcts_solver, :estimate_value)
            mcts_value = mcts_solver.estimate_value(bmdp, b0, 0)
            push!(mcts_values, mcts_value)
        else
            mcts_value = 0.0
        end
        
        # Try actual rollout
        rollout_value = run_random_rollout(pomdp, updater, b0, s0, 50)
        push!(rollout_rewards, rollout_value)
        
        # Try heuristic
        heuristic_value = run_heuristic_episode(pomdp, updater, b0, s0, 50)
        push!(heuristic_rewards, heuristic_value)
        
        if i <= 3
            println("\nTest $i:")
            println("  Initial distance: $initial_dist")
            println("  MCTS estimate: $(round(mcts_value, digits=2))")
            println("  Random rollout: $(round(rollout_value, digits=2))")
            println("  Heuristic: $(round(heuristic_value, digits=2))")
        end
    end
    
    if !isempty(mcts_values)
        println("\nMCTS Value Estimates:")
        println("  Mean: $(round(mean(mcts_values), digits=2))")
        println("  Std: $(round(std(mcts_values), digits=2))")
        println("  Range: [$(round(minimum(mcts_values), digits=2)), $(round(maximum(mcts_values), digits=2))]")
    end
    
    println("\nRandom Rollout Statistics:")
    println("  Mean: $(round(mean(rollout_rewards), digits=2))")
    println("  Std: $(round(std(rollout_rewards), digits=2))")
    println("  Best: $(round(maximum(rollout_rewards), digits=2))")
    println("  Success rate: $(round(sum(rollout_rewards .> 0) / n_tests * 100, digits=1))%")
    
    println("\nHeuristic Statistics:")
    println("  Mean: $(round(mean(heuristic_rewards), digits=2))")
    println("  Std: $(round(std(heuristic_rewards), digits=2))")
    println("  Best: $(round(maximum(heuristic_rewards), digits=2))")
    println("  Success rate: $(round(sum(heuristic_rewards .> 0) / n_tests * 100, digits=1))%")
    
    println("\n" * "="^40)
    println("DIAGNOSIS:")
    println("="^40)
    
    if !isempty(mcts_values) && mean(mcts_values) < -30
        println("❌ CRITICAL: MCTS value estimates are very negative!")
        println("   This means MCTS expects to fail, so it won't explore well.")
    end
    
    if mean(rollout_rewards) < -30
        println("❌ CRITICAL: Random rollout policy is very poor!")
        println("   MCTS will give terrible values to unexplored nodes.")
    end
    
    if mean(heuristic_rewards) > mean(rollout_rewards) + 10
        println("⚠️  Heuristic significantly outperforms random rollout!")
        println("   Recommendation: Use heuristic as default_action in MCTS.")
        println("   Add this to your DPWSolver:")
        println("     default_action = lasertag_default_action")
    end
    
    if sum(heuristic_rewards .> 0) / n_tests > 0.5
        println("✓ Heuristic succeeds >50% of the time - MCTS should work if configured correctly")
    else
        println("⚠️  Even heuristic struggles - problem might be too hard for current parameters")
    end
    
    println("\n" * "="^80)
end

function run_random_rollout(pomdp, updater, b0, s0, max_steps)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    
    for t in 1:max_steps
        a = rand(1:5)  # Random action
        
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = update(updater, b, a, o)
        s, b = sp, bp
    end
    
    return total_reward
end

function run_heuristic_episode(pomdp, updater, b0, s0, max_steps)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    
    for t in 1:max_steps
        # Simple heuristic: move toward opponent, tag if adjacent
        dist = manhattan_distance(s.robot, s.opponent)
        
        if dist <= 1
            a = 5  # Tag
        else
            # Move toward opponent
            dx = s.opponent[1] - s.robot[1]
            dy = s.opponent[2] - s.robot[2]
            
            if abs(dx) > abs(dy)
                a = dx > 0 ? 3 : 4  # East or West
            else
                a = dy > 0 ? 1 : 2  # North or South
            end
        end
        
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = update(updater, b, a, o)
        s, b = sp, bp
    end
    
    return total_reward
end

# Helper function that should already exist
function manhattan_distance(pos1, pos2)
    return abs(pos1[1] - pos2[1]) + abs(pos1[2] - pos2[2])
end


function run_heuristic_episode(pomdp, updater, b0, s0, max_steps)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    
    for t in 1:max_steps
        # Simple heuristic: move toward opponent, tag if close
        particles = ParticleFilters.particles(b)
        if isempty(particles)
            a = rand(1:5)
        else
            p = particles[1]
            dist = manhattan_distance(s.robot, s.opponent)
            
            if dist <= 1
                a = 5  # Tag
            else
                # Move toward opponent
                dx = s.opponent[1] - s.robot[1]
                dy = s.opponent[2] - s.robot[2]
                
                if abs(dx) > abs(dy)
                    a = dx > 0 ? 3 : 4  # East or West
                else
                    a = dy > 0 ? 1 : 2  # North or South
                end
            end
        end
        
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = update(updater, b, a, o)
        s, b = sp, bp
    end
    
    return total_reward
end


function lasertag_simple_heuristic_no_svector(s, pomdp)
    """
    Ultra-simple heuristic with no SVector dependency.
    """
    robot_pos = s.robot
    opp_pos = s.opponent
    
    # Calculate distance
    dist = abs(robot_pos[1] - opp_pos[1]) + abs(robot_pos[2] - opp_pos[2])
    
    # Tag if adjacent
    if dist <= 1
        return 5
    end
    
    # Calculate direction
    dx = opp_pos[1] - robot_pos[1]
    dy = opp_pos[2] - robot_pos[2]
    
    # Move in direction with larger distance
    if abs(dx) > abs(dy)
        return dx > 0 ? 2 : 4  # East or West
    elseif abs(dy) > 0
        return dy > 0 ? 1 : 3  # North or South
    else
        return 1  # Default
    end
end

function lasertag_predictive_no_svector(s, pomdp)
    """
    Predictive heuristic without SVector - checks obstacles differently.
    """
    robot_pos = s.robot
    opp_pos = s.opponent
    floor = pomdp.floor
    obstacles = pomdp.obstacles
    
    dist = abs(robot_pos[1] - opp_pos[1]) + abs(robot_pos[2] - opp_pos[2])
    
    if dist <= 1
        return 5
    end
    
    # Calculate escape direction
    dx_escape = opp_pos[1] - robot_pos[1]
    dy_escape = opp_pos[2] - robot_pos[2]
    
    # Predict opponent movement
    predicted_x = opp_pos[1]
    predicted_y = opp_pos[2]
    
    # Helper function to check if position is blocked
    function is_blocked(x, y)
        if x < 1 || x > floor.n_cols || y < 1 || y > floor.n_rows
            return true
        end
        # Check obstacles by creating coordinate on the fly
        for obs in obstacles
            if obs[1] == x && obs[2] == y
                return true
            end
        end
        return false
    end
    
    # Predict X direction
    if dx_escape > 0
        next_x = opp_pos[1] + 1
        if !is_blocked(next_x, opp_pos[2])
            predicted_x = next_x
        end
    elseif dx_escape < 0
        next_x = opp_pos[1] - 1
        if !is_blocked(next_x, opp_pos[2])
            predicted_x = next_x
        end
    end
    
    # Predict Y direction
    if dy_escape > 0
        next_y = opp_pos[2] + 1
        if !is_blocked(predicted_x, next_y)
            predicted_y = next_y
        end
    elseif dy_escape < 0
        next_y = opp_pos[2] - 1
        if !is_blocked(predicted_x, next_y)
            predicted_y = next_y
        end
    end
    
    # Move toward predicted position
    dx = predicted_x - robot_pos[1]
    dy = predicted_y - robot_pos[2]
    
    if abs(dx) > abs(dy)
        return dx > 0 ? 2 : 4
    elseif abs(dy) > 0
        return dy > 0 ? 1 : 3
    else
        # Fallback to simple heuristic
        dx = opp_pos[1] - robot_pos[1]
        dy = opp_pos[2] - robot_pos[2]
        if abs(dx) > abs(dy)
            return dx > 0 ? 2 : 4
        elseif abs(dy) > 0
            return dy > 0 ? 1 : 3
        else
            return 1
        end
    end
end

function lasertag_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    
    if isempty(particles)
        return 0.0
    end
    
    s = rand(particles)
    value = 0.0
    γ = pomdp.discount
    
    robot_position_known = !isnothing(pomdp.robot_init)
    max_steps = min(d, 100)
    
    for step in 1:max_steps
        a = if robot_position_known
            lasertag_simple_heuristic_no_svector(s, pomdp)  # ← Use this
        else
            rand(1:5)
        end
        
        sp, r = @gen(:sp, :r)(pomdp, s, a)
        value += (γ ^ (step - 1)) * r
        
        if POMDPs.isterminal(pomdp, sp)
            break
        end
        
        s = sp
    end
    
    return value
end

function lasertag_default_action(bmdp, b)
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    
    if isempty(particles)
        return rand(POMDPs.actions(bmdp))
    end
    
    s = particles[1]
    robot_position_known = !isnothing(pomdp.robot_init)
    
    if robot_position_known
        return lasertag_simple_heuristic_no_svector(s, pomdp)  # ← Use this
    else
        return rand(1:5)
    end
end

#function test_rollout_directly()
function test_rollout_directly(solver::GammaZeroSolver; n_tests::Int=10)
    println("\n=== TESTING ROLLOUT VALUE ===")
    
    # Create problem
    #pomdp_test3 = gen_lasertag(7, 11, 4; robot_position_known=true, rng=MersenneTwister(42))
    pomdp_test3 = solver.pomdp
    
    # Create a simple belief with one particle
    s0 = LaserTag.LTState(SVector(6, 6), SVector(5, 3), false)
    
    # Create dummy belief
    #belief_updater = ParticleHistoryBeliefUpdater(pomdp_test3, 100)
    belief_updater = solver.belief_updater
    #b0 = ParticleHistoryBelief([s0], [1.0], nothing, nothing, nothing)
    b0 = GammaZeroUtils.initialize_belief(belief_updater, initialstate(pomdp_test3))
    
    # Test rollout
    println("Testing rollout with state: robot=$(s0.robot), opponent=$(s0.opponent)")
    println("Distance: $(abs(s0.robot[1] - s0.opponent[1]) + abs(s0.robot[2] - s0.opponent[2]))")
    
    # Create belief MDP
    belief_reward = (pomdp_test3, b, a, bp) -> mean(pomdp_test3s.reward(pomdp_test3, s, a) for s in ParticleFilters.particles(b))
    bmdp = BeliefMDP(pomdp_test3, belief_updater, belief_reward)
    
    # Call rollout
    rollout_value = lasertag_rollout(bmdp, b0, 50)
    
    println("Rollout value: $(round(rollout_value, digits=2))")
    
    if abs(rollout_value) < 0.1
        println("❌ STILL RETURNING ZERO!")
        println("   Debugging needed...")
        
        # Try calling heuristic directly
        println("\nTesting heuristic directly:")
        a = lasertag_simple_heuristic(s0, pomdp_test3)
        println("  Heuristic returned action: $a")
        
        # Try one step manually
        sp, r = @gen(:sp, :r)(pomdp_test3, s0, a)
        println("  After action: robot=$(sp.robot), opponent=$(sp.opponent), reward=$r")
        
    elseif rollout_value < -40
        println("⚠️  Very negative ($rollout_value)")
        println("   Heuristic is struggling to catch opponent")
    else
        println("✓ Rollout working! Value is reasonable")
    end
end
    
function run_all_lasertag_diagnostics(solver)
    println("\n\n")
    println("█" ^ 80)
    println("█" ^ 80)
    println("  LASERTAG COMPLETE DIAGNOSTIC SUITE")
    println("█" ^ 80)
    println("█" ^ 80)


    test_rollout_directly(solver)
    
    # 1. Most Critical: MCTS Performance
    deep_mcts_diagnosis(solver; n_episodes=3)
    
    # 2. Rollout quality
    diagnose_mcts_rollout_quality(solver; n_tests=10)
    
    # 3. Feature engineering
    comprehensive_feature_analysis(solver; n_samples=20)
    
    # 4. State-action relationship
    analyze_action_state_dependence(solver)
    
    println("\n\n")
    println("█" ^ 80)
    println("  DIAGNOSIS COMPLETE - Check output above for issues")
    println("█" ^ 80)
end

end # module CurriculumManager