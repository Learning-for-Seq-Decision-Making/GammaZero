# src/training_config.jl
module TrainingConfig

export DOMAIN_CONFIG, GNN_CONFIG, TRAINING_CONFIG, COLLECTION_CONFIG
export EVAL_CONFIG, IGNORE_DEFAULTS, get_combined_hyperparams
export configure_domain!, get_domain_param, get_current_domain
export get_domain_train_configs, get_domain_test_configs
export domain_supports_multi_config, should_use_multi_config_training, should_use_multi_config_eval

# ============================================
# Domain Management
# ============================================

# Current active domain
const ACTIVE_DOMAIN = Ref("lightdark")

# Domain-specific parameter storage with multi-config support
const DOMAIN_EXTENSIONS = Dict{String, Dict{Symbol, Any}}(
    "lightdark" => Dict{Symbol, Any}(
        # Single config defaults
        :light_loc => 5,
        :use_lightdark_5 => false,
        :correct_r => 10,
        :incorrect_r => -10,
        # Multi-config support
        :supports_multi_config => true,
        :train_configs => [
            #Dict(:light_loc => 5),
            Dict(:light_loc => 10),
        ],
        :test_configs => [
            #Dict(:light_loc => 5),
            Dict(:light_loc => 10),
        ],
    ),
    "rocksample" => Dict{Symbol, Any}(
        # Single config defaults
        :grid_size => (15, 15),
        :n_rocks => 8,
        :sensor_accuracy => 0.8,
        :rock_positions => nothing,
        # Multi-config support
        :supports_multi_config => true,
        :train_configs => [
            #Dict(:grid_size => (3, 3), :n_rocks => 2),
            #Dict(:grid_size => (5, 5), :n_rocks => 3),
            #Dict(:grid_size => (7, 7), :n_rocks => 4),
            #Dict(:grid_size => (15, 15), :n_rocks => 8),
            Dict(:grid_size => (3, 3), :n_rocks => 2),
            Dict(:grid_size => (4, 4), :n_rocks => 3),
            Dict(:grid_size => (5, 5), :n_rocks => 4),
        ],
        :test_configs => [
            #Dict(:grid_size => (3, 3), :n_rocks => 2),
            #Dict(:grid_size => (5, 5), :n_rocks => 3),
            #Dict(:grid_size => (7, 7), :n_rocks => 4),
            #Dict(:grid_size => (10, 10), :n_rocks => 5),
            #Dict(:grid_size => (12, 12), :n_rocks => 6),
            Dict(:grid_size => (15, 15), :n_rocks => 8),
            Dict(:grid_size => (20, 20), :n_rocks => 10),
            #Dict(:grid_size => (25, 25), :n_rocks => 12),
        ],
        # Feature normalization settings
        :normalize_features => true,
        :max_rocks => 20,
    ),
    "minex" => Dict{Symbol, Any}(
        :mine_types => [:gold, :silver, :copper],
        :extraction_costs => [100, 50, 25],
        :resource_distributions => "uniform",
        :supports_multi_config => false,  # Not yet implemented
        :train_configs => [
            Dict(:mine_types => [:gold, :silver]),
        ],
        :test_configs => [
            Dict(:mine_types => [:gold, :silver, :copper]),
        ],
    ),
    "lasertag" => Dict{Symbol, Any}(
        # Single config defaults
        :size => (7, 11),
        :n_obstacles => 8,
        :robot_position_known => false,
        :n_particles => 10000,
        :seed => 42,
        
        # Multi-config support
        :supports_multi_config => true,
        
        # Training configurations (easy to hard)
        :train_configs => [
            Dict(:size => (4, 4), :n_obstacles => 2, :robot_position_known => true),
            # Stage 1: Very easy - small grid, known robot, few obstacles
            Dict(:size => (5, 5), :n_obstacles => 3, :robot_position_known => true),
            # Stage 2: Easy - slightly larger, known robot
            Dict(:size => (6, 6), :n_obstacles => 4, :robot_position_known => true),
            # Stage 3: Medium - unknown robot, small grid
            #Dict(:size => (5, 5), :n_obstacles => 3, :robot_position_known => false),
            # Stage 4: Hard - larger grid, unknown robot
            #Dict(:size => (7, 11), :n_obstacles => 8, :robot_position_known => false),
        ],
        
        # Test configurations
        :test_configs => [
            Dict(:size => (5, 5), :n_obstacles => 3, :robot_position_known => true),
            Dict(:size => (7, 7), :n_obstacles => 4, :robot_position_known => true),
            Dict(:size => (7, 11), :n_obstacles => 8, :robot_position_known => true ),
            Dict(:size => (10, 10), :n_obstacles => 9, :robot_position_known => true),
            Dict(:size => (15, 15), :n_obstacles => 12, :robot_position_known => true),
        ],
        
        # Feature normalization
        :normalize_features => true,
    ),

)

# Domain-specific GNN configurations
const DOMAIN_GNN_PARAMS = Dict{String, Dict{Symbol, Any}}(
    "lightdark" => Dict(
        :node_feature_dim => 16,
        :edge_feature_dim => 4,
        :global_feature_dim => 16,
        :hidden_dim => 128,
    ),
    "rocksample" => Dict(
        :node_feature_dim => 100,
        :edge_feature_dim => 40,
        :global_feature_dim => 100,
        :hidden_dim => 256,
        #:hidden_dim => 128,
        #:gnn_rounds => 5,
        :gnn_rounds => 5,
        #:n_heads => 8,
        :n_heads => 8,
        :dropout => 0.1f0,
        :attn_dropout => 0.2f0,
        :num_mlp_layers => 2,
        :use_global_node => true,
        :ablation => "",
        #:train_mode => "main",
        #:eval_mode => "main"
        :train_mode => "main",
        :eval_mode => "main"
        #:train_mode => "policy_only",
        #:eval_mode => "policy_only",
        #:train_mode => "value_only",
        #:eval_mode => "value_only",
    ),
    "minex" => Dict(
        :node_feature_dim => 32,
        :edge_feature_dim => 8,
        :global_feature_dim => 24,
        :hidden_dim => 256,
    ),
    "lasertag" => Dict(
        :node_feature_dim => 120,
        :edge_feature_dim => 50,
        :global_feature_dim => 120,
        :hidden_dim => 256,
        :gnn_rounds => 5,
        :n_heads => 8,
        :dropout => 0.1f0,
        :attn_dropout => 0.2f0,
        :num_mlp_layers => 2,
        :use_global_node => true,
        #:train_mode => "main",
        #:eval_mode => "main"
        :train_mode => "main",
        :eval_mode => "main",
    ),
)

# Domain-specific collection parameters
const DOMAIN_COLLECTION_PARAMS = Dict{String, Dict{Symbol, Any}}(
    "lightdark" => Dict(
        :n_collect => 10,
        :n_mcts_iterations => 10,
        :max_steps => 30,
    ),
    "rocksample" => Dict(
        :n_collect => 500,
        :n_mcts_iterations =>500,
        #:max_steps => 25,
        :max_steps => 30,
        :n_episodes_per_run => 10,
        :exploration_constant => 4.0,
        :k_action => 2.0,
        :alpha_action => 0.25,
        :k_state => 2.0,
        :alpha_state => 0.1,
    ),
    "minex" => Dict(
        :n_collect => 100,
        :n_mcts_iterations => 150,
        :max_steps => 50,
    ),
    "lasertag" => Dict(
        :n_collect => 200,
        :n_mcts_iterations => 500,
        :max_steps => 50,
        :exploration_constant => 5.0,
        :k_action => 2.0,
        :alpha_action => 0.25,
        :k_state => 2.0,
        :alpha_state => 0.1,
    ),
)

# ============================================
# Configuration Functions
# ============================================

"""
    configure_domain!(domain_name::String; kwargs...)

Configure all parameters for the specified domain.
"""
function configure_domain!(domain_name::String; kwargs...)
    if !haskey(DOMAIN_EXTENSIONS, domain_name)
        error("Unknown domain: $domain_name. Available: $(keys(DOMAIN_EXTENSIONS))")
    end
    
    # Set active domain
    ACTIVE_DOMAIN[] = domain_name
    
    # Update domain config
    DOMAIN_CONFIG[:domain_name] = domain_name
    
    # Update GNN parameters for this domain
    if haskey(DOMAIN_GNN_PARAMS, domain_name)
        for (key, value) in DOMAIN_GNN_PARAMS[domain_name]
            GNN_CONFIG[key] = value
        end
    end
    
    # Update collection parameters for this domain
    if haskey(DOMAIN_COLLECTION_PARAMS, domain_name)
        for (key, value) in DOMAIN_COLLECTION_PARAMS[domain_name]
            COLLECTION_CONFIG[key] = value
        end
    end
    
    # Update domain-specific extensions with any kwargs
    if !isempty(kwargs)
        merge!(DOMAIN_EXTENSIONS[domain_name], Dict(kwargs))
    end
    
    return nothing
end

"""
    get_domain_param(key::Symbol, default=nothing)

Get a domain-specific parameter for the currently active domain.
"""
function get_domain_param(key::Symbol, default=nothing)
    domain = ACTIVE_DOMAIN[]
    if haskey(DOMAIN_EXTENSIONS, domain)
        return get(DOMAIN_EXTENSIONS[domain], key, default)
    end
    return default
end

"""
    get_current_domain()

Get the currently configured domain name.
"""
function get_current_domain()
    return ACTIVE_DOMAIN[]
end

"""
    get_domain_train_configs(domain_name::String=ACTIVE_DOMAIN[])
    
Get list of training configurations for a domain.
"""
function get_domain_train_configs(domain_name::String=ACTIVE_DOMAIN[])
    if haskey(DOMAIN_EXTENSIONS, domain_name)
        return get(DOMAIN_EXTENSIONS[domain_name], :train_configs, [Dict()])
    end
    return [Dict()]
end

"""
    get_domain_test_configs(domain_name::String=ACTIVE_DOMAIN[])
    
Get list of test configurations for a domain.
"""
function get_domain_test_configs(domain_name::String=ACTIVE_DOMAIN[])
    if haskey(DOMAIN_EXTENSIONS, domain_name)
        return get(DOMAIN_EXTENSIONS[domain_name], :test_configs, [Dict()])
    end
    return [Dict()]
end

"""
    domain_supports_multi_config(domain_name::String)
    
Check if a domain supports multi-config training/testing.
"""
function domain_supports_multi_config(domain_name::String=ACTIVE_DOMAIN[])
    if haskey(DOMAIN_EXTENSIONS, domain_name)
        return get(DOMAIN_EXTENSIONS[domain_name], :supports_multi_config, false)
    end
    return false
end

"""
    should_use_multi_config_training()
    
Determine if multi-config training should be used.
"""
function should_use_multi_config_training()
    domain = ACTIVE_DOMAIN[]
    return TRAINING_CONFIG[:use_multi_config_training] && 
           domain_supports_multi_config(domain)
end

"""
    should_use_multi_config_eval()
    
Determine if multi-config evaluation should be used.
"""
function should_use_multi_config_eval()
    domain = ACTIVE_DOMAIN[]
    return EVAL_CONFIG[:use_multi_config_eval] && 
           domain_supports_multi_config(domain)
end

# ============================================
# Base Configurations (domain-agnostic)
# ============================================

# Domain configuration
const DOMAIN_CONFIG = Dict(
    :domain_name => "lightdark",
    :seed => 42
)

# Collection configuration
const COLLECTION_CONFIG = Dict{Symbol,Real}(
    :n_collect => 200,
    :n_mcts_iterations => 500,
    :max_steps => 30,
    :n_episodes_per_run => 10,
    :exploration_constant => 5.0,
    :k_action => 2.0,
    :alpha_action => 0.25,
    :k_state => 2.0,
    :alpha_state => 0.1,
)

# GNN architecture configuration
const GNN_CONFIG = Dict(
    :node_feature_dim => 16,
    :edge_feature_dim => 4,
    :global_feature_dim => 16,
    :hidden_dim => 128,
    :gnn_rounds => 5,
    :n_heads => 8,
    :dropout => 0.1f0,
    :attn_dropout => 0.2f0,
    :num_mlp_layers => 2,
    :use_global_node => true,
    :ablation => "",
    #:train_mode => "main",
    #:eval_mode => "main"
    :train_mode => "main",
    :eval_mode => "main"
)

# Training configuration
const TRAINING_CONFIG = Dict{Symbol,Any}(
    :n_epochs => 100,
    :batch_size => 32,
    #:learning_rate => 1e-5,
    #:learning_rate => 5e-5,
    :learning_rate => 1e-4,
    #:learning_rate => 5e-4,
    #:learning_rate => 1e-3,
    :weight_decay => 1e-4,
    :training_split => 0.8,
    :save_frequency => 10,
    :n_buffer => 50000,
    :discount_factor => 0.99,
    :verbose => true,
    #:device => :cpu,
    :device => :gpu,
    :use_multi_config_training => true,  
)

# Evaluation configuration
const EVAL_CONFIG = Dict(
    #:n_eval_episodes => 10,
    :n_eval_episodes => 10,
    :n_mcts_iterations_eval => 50,
    :eval_exploration_constant => 1.0,
    #:eval_modes => ["VALUE_AND_POLICY","RAW_VALUE","RAW_POLICY"],
    #:eval_modes => ["VALUE_AND_POLICY","RAW_POLICY"],
    #:eval_modes => ["RAW_POLICY", "RAW_VALUE"],
    :eval_modes => ["RAW_POLICY" ],
    #:eval_modes => ["RAW_VALUE"],
    #:eval_modes => ["VALUE_AND_POLICY"],
    :run_evaluation => true,
    :run_raw_value_n_obs => 5,
    :compare_with_betazero => false,
    :use_multi_config_eval => true, 
)

# Parameters to ignore when at default values
const IGNORE_DEFAULTS = Dict(
    "mlp_layers" => 2,
    "g_node" => true,
    "ablation" => "",
    "training_split" => 0.8,
    "discount_factor" => 0.99
)

"""
    get_combined_hyperparams()
    
Get combined hyperparameters for model and data management.
"""
function get_combined_hyperparams()
    gnn_hyperparams = Dict{String, Any}(
        "lr" => TRAINING_CONFIG[:learning_rate],
        "gnn_rounds" => GNN_CONFIG[:gnn_rounds],
        "hidden_dim" => GNN_CONFIG[:hidden_dim],
        "ad" => GNN_CONFIG[:attn_dropout],
        "wd" => TRAINING_CONFIG[:weight_decay],
        "heads" => GNN_CONFIG[:n_heads],
        "g_node" => GNN_CONFIG[:use_global_node],
        "mlp_layers" => GNN_CONFIG[:num_mlp_layers],
        "dropout" => GNN_CONFIG[:dropout],
        "train_mode" => GNN_CONFIG[:train_mode],
    )
    
    collection_params = Dict{String, Any}(
        "n_collect" => COLLECTION_CONFIG[:n_collect],
        "n_mcts_iterations" => COLLECTION_CONFIG[:n_mcts_iterations],
        "max_steps" => COLLECTION_CONFIG[:max_steps]
    )
    
    return gnn_hyperparams, collection_params, merge(gnn_hyperparams, collection_params)
end


# src/training_config.jl - Add curriculum configuration section

# Add after the existing configuration sections

# Curriculum Learning Configuration
const CURRICULUM_CONFIG = Dict{Symbol, Any}(
    :use_curriculum => false,
    :curriculum_mode => :sequential,  # :sequential, :mixed, :adaptive
    :curriculum_stages => [],  # Will be populated per domain
    :stage_episodes => [],  # Episodes per stage
    :stage_training_modes => [],  # :supervised, :self_play for each stage
    :stage_transition_criteria => :episodes,  # :episodes, :performance
    :performance_threshold => 0.8,  # For performance-based transitions
    :mixed_sampling_weights => [],  # For mixed curriculum mode
)

# Update DOMAIN_EXTENSIONS with curriculum information
const DOMAIN_CURRICULUM = Dict{String, Dict{Symbol, Any}}(
    "lightdark" => Dict{Symbol, Any}(
        :curriculum_stages => [
            # Each stage can have multiple configs (grouped)
            [Dict(:light_loc => 5)],  # Stage 1: Easy
            [Dict(:light_loc => 10)],  # Stage 2: Medium
        ],
        :stage_episodes => [200, 300],  # Episodes per stage
        :stage_training_modes => [:supervised, :self_play],
    ),
    "rocksample" => Dict{Symbol, Any}(
        :curriculum_stages => [
            [
            Dict(:grid_size => (3, 3), :n_rocks => 2),
            Dict(:grid_size => (4, 4), :n_rocks => 3),
            Dict(:grid_size => (5, 5), :n_rocks => 4),
            Dict(:grid_size => (6, 6), :n_rocks => 5),
            ],
            #=
            # Stage 1: Very easy (grouped configs)
            [Dict(:grid_size => (3, 3), :n_rocks => 2)],
            # Stage 2: Easy to medium (multiple configs in one stage)
            [
                Dict(:grid_size => (5, 5), :n_rocks => 3),
                Dict(:grid_size => (7, 7), :n_rocks => 4),
            ],
            # Stage 3: Medium
            [
                Dict(:grid_size => (10, 10), :n_rocks => 5),
                Dict(:grid_size => (12, 12), :n_rocks => 6),
            ],
            # Stage 4: Hard
            [
                Dict(:grid_size => (15, 15), :n_rocks => 8),
                Dict(:grid_size => (20, 20), :n_rocks => 10),
            ],
            =#
        ],
        #:stage_episodes => [100, 200, 300, 400],
        #:stage_episodes => [10000],#, 400],
        :stage_episodes => [500],#, 400],
        #:stage_training_modes => [:supervised, :supervised, :self_play, :self_play],
        :stage_training_modes => [:supervised],
    ),
    "lasertag" => Dict{Symbol, Any}(
    :curriculum_stages => [
            # Stage 1: Very easy - small grids with known robot position
            [
                Dict(:size => (3, 3), :n_obstacles => 2, :robot_position_known => true),
                Dict(:size => (4, 4), :n_obstacles => 2, :robot_position_known => true),
                Dict(:size => (5, 5), :n_obstacles => 3, :robot_position_known => true),
                Dict(:size => (6, 6), :n_obstacles => 4, :robot_position_known => true),
            ],
            # Stage 2: Medium - larger grids with known robot
            #[
            #    Dict(:size => (7, 7), :n_obstacles => 4, :robot_position_known => true),
            #    Dict(:size => (8, 8), :n_obstacles => 5, :robot_position_known => true),
            #],
        ],
        :stage_episodes => [200],#, 200, 250, 300],  # Episodes per stage
        :stage_training_modes => [:supervised],#, :supervised, :self_play, :self_play],  # Training mode per stage
    ),

)

# Helper functions for curriculum
"""
    get_curriculum_config(domain_name::String)
    
Get curriculum configuration for a domain.
"""
function get_curriculum_config(domain_name::String=ACTIVE_DOMAIN[])
    if haskey(DOMAIN_CURRICULUM, domain_name)
        return DOMAIN_CURRICULUM[domain_name]
    end
    return Dict{Symbol, Any}()
end

"""
    is_curriculum_enabled()
    
Check if curriculum learning is enabled.
"""
function is_curriculum_enabled()
    return CURRICULUM_CONFIG[:use_curriculum]
end

"""
    configure_curriculum!(; kwargs...)
    
Configure curriculum learning parameters.
"""
function configure_curriculum!(; kwargs...)
    for (key, value) in kwargs
        if haskey(CURRICULUM_CONFIG, key)
            CURRICULUM_CONFIG[key] = value
        end
    end
end

end # module