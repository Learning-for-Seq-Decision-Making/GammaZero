# scripts/solver_lightdark_graph_seq.jl
# Main runner script for GammaZero training on LightDark with management systems

# Ensure we get the project root directory regardless of where script is run from
const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = dirname(SCRIPT_DIR)  # Goes up from scripts/ to BetaZero.jl/

# Add paths for local modules
push!(LOAD_PATH, joinpath(PROJECT_ROOT, "src"))

# Load required packages
using BetaZero
using POMDPs
using LightDark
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

# Include domain-specific conversion functions
include(joinpath(SCRIPT_DIR, "lightdark_graph_conversion.jl"))

# Include main training functions
include(joinpath(SCRIPT_DIR, "train_lightdark_graph_seq.jl"))

# Import evaluation modes
using .GammaZeroEvaluation: VALUE_ONLY, POLICY_ONLY, VALUE_AND_POLICY, RAW_POLICY, RAW_VALUE

"""
    run_training_with_management()

Main training function using configuration from training_config.jl
"""
function run_training_with_management()
    # Extract configurations
    domain_config = TrainingConfig.DOMAIN_CONFIG
    collection_config = TrainingConfig.COLLECTION_CONFIG
    gnn_config = TrainingConfig.GNN_CONFIG
    training_config = TrainingConfig.TRAINING_CONFIG
    eval_config = TrainingConfig.EVAL_CONFIG
    
    println("="^60)
    println("GammaZero Training with Management Systems")
    println("="^60)
    println("Domain: $(domain_config[:domain_name])")
    println("Episodes: $(collection_config[:n_collect])")
    println("MCTS iterations: $(collection_config[:n_mcts_iterations])")
    println("GNN rounds: $(gnn_config[:gnn_rounds])")
    println("Hidden dim: $(gnn_config[:hidden_dim])")
    println("Training epochs: $(training_config[:n_epochs])")
    println("="^60)
    
    # Setup problem
    if domain_config[:use_lightdark_5]
        pomdp = LightDarkPOMDP(
            light_loc=5,
            sigma = y->abs(y - 5)/sqrt(2) + 1e-2,
            correct_r=10,
            incorrect_r=-10
        )
        println("Using LightDark(5)")
    else
        pomdp = LightDarkPOMDP()
        println("Using LightDark(10)")
    end
    
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Create MCTS collector
    collector = create_mcts_collector(pomdp, updater;
                                     n_iterations=collection_config[:n_mcts_iterations])
    
    # Setup GammaZero parameters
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
        ablation = gnn_config[:ablation]
    )
    
    params = GammaZero.GammaZeroParameters(
        n_collect = collection_config[:n_collect],
        n_buffer = training_config[:n_buffer],
        max_steps = collection_config[:max_steps],
        n_mcts_iterations = collection_config[:n_mcts_iterations],
        n_epochs = training_config[:n_epochs],
        batch_size = training_config[:batch_size],
        learning_rate = training_config[:learning_rate],
        weight_decay = training_config[:weight_decay],
        training_split = training_config[:training_split],
        verbose = training_config[:verbose],
        save_frequency = training_config[:save_frequency],
        discount_factor = training_config[:discount_factor],
        domain_name = domain_config[:domain_name],
        seed = domain_config[:seed]
    )
    
    # Graph converter function
    function graph_converter(b, pomdp_ref)
        particles = ParticleFilters.particles(b)
        weights = ones(length(particles)) / length(particles)
        
        ld_particles = [LightDarkBeliefParticle(p.y, w) 
                       for (p, w) in zip(particles, weights)]
        ld_belief = LightDarkBelief(ld_particles)
        
        graph = lightdark_belief_to_hetero_graph(ld_belief, 20)
        gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
        
        return gnn_graph
    end
    
    # Create solver
    solver = GammaZero.GammaZeroSolver(
        pomdp = pomdp,
        base_solver = collector,
        params = params,
        gnn_params = gnn_params,
        graph_converter = graph_converter,
        belief_updater = updater
    )
    
    # Initialize management systems with PROJECT_ROOT paths
    # This ensures folders are always created in BetaZero.jl/ directory
    gnn_hyperparams, collection_params, combined_params = TrainingConfig.get_combined_hyperparams()
    
    GammaZero.initialize_managers!(solver;
        model_base_dir = joinpath(PROJECT_ROOT, "models"),
        data_base_dir = joinpath(PROJECT_ROOT, "data"),
        results_base_dir = joinpath(PROJECT_ROOT, "results"),
        ignore_defaults = TrainingConfig.IGNORE_DEFAULTS
    )
    
    println("\nManagement directories:")
    println("  Models: $(solver.model_manager.model_dir)")
    println("  Data: $(solver.data_manager.dataset_dir)")
    println("  Results: $(solver.results_manager.results_dir)")
    println()
    
    # Create or load model
    solver.gnn_model = GammaZero.create_hetero_gnn_val(gnn_params)
    
    # Collect training data (will check for existing datasets automatically)
    println("Collecting graph data...")
    graph_data = collect_lightdark_graph_data_sequential(
        pomdp, collector, updater;
        n_episodes = collection_config[:n_collect],
        max_steps = collection_config[:max_steps]
    )
    
    println("Collected $(length(graph_data)) graph samples")
    
    # Add to buffer and create dataset
    for data in graph_data
        push!(solver.graph_buffer, data)
    end
    
    GammaZero.create_dataset!(solver, batch_size=training_config[:batch_size])
    
    # Save dataset with data manager
    if !isnothing(solver.data_manager)
        GammaZero.save_dataset(solver.data_manager, solver.dataset, solver.graph_buffer)
    end
    
    # Train GNN
    println("\nTraining GNN for $(training_config[:n_epochs]) epochs...")
    model = GammaZero.train_gnn(solver)
    
    # Create policy
    policy = GammaZero.GammaZeroPolicy(
        model,
        params,
        gnn_params,
        graph_converter
    )
    
    # Save policy
    policy_path = joinpath(solver.model_manager.model_dir, "final_policy.bson")
    GammaZero.save_gnn_policy(policy, policy_path)
    println("Saved final policy to: $(policy_path)")
    
    # Save training curves
    if !isempty(solver.training_losses)
        p_loss = plot(solver.training_losses, 
                      label="Training Loss",
                      xlabel="Epoch",
                      ylabel="Loss",
                      title="Training Progress")
        if !isempty(solver.validation_losses)
            plot!(p_loss, solver.validation_losses, 
                  label="Validation Loss")
        end
        plot_path = joinpath(solver.results_manager.results_dir, "training_curves.png")
        savefig(p_loss, plot_path)
        println("Saved training curves to: $(plot_path)")
    end
    
    # Run evaluation if configured
    if eval_config[:run_evaluation]
        println("\n" * "="^60)
        println("EVALUATION PHASE")
        println("="^60)
        
        accuracy_fn = (pomdp, r, sp) -> r == pomdp.correct_r
        
        # Convert string eval modes to actual enums
        eval_mode_map = Dict(
            "VALUE_ONLY" => VALUE_ONLY,
            "POLICY_ONLY" => POLICY_ONLY,
            "VALUE_AND_POLICY" => VALUE_AND_POLICY,
            "RAW_POLICY" => RAW_POLICY,
            "RAW_VALUE" => RAW_VALUE
        )
        
        eval_modes = [eval_mode_map[mode] for mode in eval_config[:eval_modes]]
        all_results = Dict{Any, Any}()
        
        for eval_mode in eval_modes
            println("\nEvaluating with mode: $eval_mode")
            results = GammaZeroEvaluation.evaluate_gammazero_policy(
                pomdp, policy, updater;
                n_episodes = eval_config[:n_eval_episodes],
                eval_mode = eval_mode,
                n_mcts_iterations = eval_config[:n_mcts_iterations_eval],
                exploration_constant = eval_config[:exploration_constant],
                use_mcts = (eval_mode ∉ [RAW_POLICY, RAW_VALUE]),
                max_steps = collection_config[:max_steps],
                verbose = training_config[:verbose],
                accuracy_fn = accuracy_fn
            )
            all_results[eval_mode] = results
            
            # Save results
            if !isnothing(solver.results_manager)
                GammaZero.save_results(solver.results_manager, results;
                                      experiment_name = "evaluation",
                                      eval_mode = string(eval_mode))
            end
        end
        
        # Print comparison
        if length(eval_modes) > 1
            println("\n" * "="^60)
            println("COMPARISON OF EVALUATION MODES")
            println("="^60)
            println("Mode              | Return (±SE)    | Accuracy | Actions")
            println("-"^60)
            
            for mode in eval_modes
                r = all_results[mode]
                mode_str = rpad(string(mode), 17)
                return_str = rpad("$(round(r.mean_return, digits=2)) ± $(round(r.stderr_return, digits=2))", 15)
                acc_str = rpad("$(round(r.mean_accuracy*100, digits=1))%", 8)
                action_str = "$(round(r.mean_actions, digits=1))"
                
                println("$mode_str | $return_str | $acc_str | $action_str")
            end
            println("="^60)
        end
        
        # Save final summary
        open(joinpath(solver.results_manager.results_dir, "final_summary.txt"), "w") do f
            println(f, "Training Configuration")
            println(f, "="^60)
            println(f, "Domain: $(domain_config[:domain_name])")
            println(f, "Seed: $(domain_config[:seed])")
            println(f, "Episodes collected: $(collection_config[:n_collect])")
            println(f, "MCTS iterations: $(collection_config[:n_mcts_iterations])")
            println(f, "GNN rounds: $(gnn_config[:gnn_rounds])")
            println(f, "Hidden dim: $(gnn_config[:hidden_dim])")
            println(f, "Heads: $(gnn_config[:n_heads])")
            println(f, "Training epochs: $(training_config[:n_epochs])")
            println(f, "Batch size: $(training_config[:batch_size])")
            println(f, "Learning rate: $(training_config[:learning_rate])")
            println(f, "\nEvaluation Results")
            println(f, "="^60)
            
            for (mode, results) in all_results
                println(f, "\nMode: $mode")
                println(f, "  Mean Return: $(results.mean_return) ± $(results.stderr_return)")
                println(f, "  Accuracy: $(results.mean_accuracy * 100)%")
                println(f, "  Mean Actions: $(results.mean_actions)")
            end
        end
        
        return policy, solver, all_results
    else
        return policy, solver, nothing
    end
end

# Quick test configuration - override specific values in training_config.jl
function quick_test()
    # Temporarily modify config for testing
    original_n_collect = TrainingConfig.COLLECTION_CONFIG[:n_collect]
    original_n_epochs = TrainingConfig.TRAINING_CONFIG[:n_epochs]
    original_n_eval = TrainingConfig.EVAL_CONFIG[:n_eval_episodes]
    
    TrainingConfig.COLLECTION_CONFIG[:n_collect] = 10
    TrainingConfig.TRAINING_CONFIG[:n_epochs] = 5
    TrainingConfig.EVAL_CONFIG[:n_eval_episodes] = 10
    
    try
        return run_training_with_management()
    finally
        # Restore original values
        TrainingConfig.COLLECTION_CONFIG[:n_collect] = original_n_collect
        TrainingConfig.TRAINING_CONFIG[:n_epochs] = original_n_epochs
        TrainingConfig.EVAL_CONFIG[:n_eval_episodes] = original_n_eval
    end
end

# Main execution
#if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) > 0
        mode = ARGS[1]
        
        if mode == "test"
            println("Running quick test configuration...")
            policy, solver, results = quick_test()
            
        elseif mode == "standard"
            println("Running standard training with config from training_config.jl...")
            policy, solver, results = run_training_with_management()
            
        else
            println("Unknown mode: $mode")
            println("\nUsage:")
            println("  julia solver_lightdark_graph_seq.jl test      # Quick test run")
            println("  julia solver_lightdark_graph_seq.jl standard  # Standard training")
            println("  julia solver_lightdark_graph_seq.jl           # Default (standard)")
            exit(1)
        end
    else
        # Default: run standard training
        println("Running standard training configuration...")
        policy, solver, results = run_training_with_management()
    end
#end