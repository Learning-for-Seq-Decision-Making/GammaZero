# src/training_config.jl
module TrainingConfig

export DOMAIN_CONFIG, GNN_CONFIG, TRAINING_CONFIG, COLLECTION_CONFIG
export EVAL_CONFIG, IGNORE_DEFAULTS, get_combined_hyperparams
export configure_domain!, get_domain_param, get_current_domain
export get_domain_train_configs, get_domain_test_configs
export domain_supports_multi_config, should_use_multi_config_training, should_use_multi_config_eval
export override_config!, get_curriculum_config, is_curriculum_enabled, configure_curriculum!

# ============================================
# Domain Management
# ============================================

# Current active domain
const ACTIVE_DOMAIN = Ref("lightdark")

# Domain-specific parameter storage with COMPLETE configuration per domain
const DOMAIN_EXTENSIONS = Dict{String, Dict{Symbol, Any}}(
    "lightdark" => Dict{Symbol, Any}(
        # Domain-specific params
        :light_loc => 5,
        :use_lightdark_5 => false,
        :correct_r => 10,
        :incorrect_r => -10,
        # Multi-config support
        :supports_multi_config => true,
        :train_configs => [
            Dict(:light_loc => 10),
        ],
        :test_configs => [
            Dict(:light_loc => 10),
        ],
        # Collection parameters (domain-specific)
        :n_collect => 10,
        :n_mcts_iterations => 10,
        :max_steps => 30,
        :max_steps_eval => 30,
        :n_episodes_per_run => 10,
        :exploration_constant => 4.0,
        :k_action => 2.0,
        :alpha_action => 0.25,
        :k_state => 2.0,
        :alpha_state => 0.1,
        # Training parameters (domain-specific)
        :n_epochs => 100,
        :batch_size => 32,
        :learning_rate => 1e-4,
        :weight_decay => 1e-4,
        :training_split => 0.8,
        :save_frequency => 10,
        :n_buffer => 50000,
        :discount_factor => 0.99,
        :device => :gpu,
        :use_multi_config_training => true,
        # Evaluation parameters (domain-specific)
        :n_eval_episodes => 10,
        :n_mcts_iterations_eval => 50,
        :eval_exploration_constant => 1.0,
        :eval_modes => ["RAW_POLICY"],
        :run_evaluation => true,
        :run_raw_value_n_obs => 5,
        :compare_with_betazero => false,
        :use_multi_config_eval => true,
        # Curriculum parameters (domain-specific)
        :use_curriculum => false,
        :curriculum_mode => :sequential,
        :curriculum_stages => [
            [Dict(:light_loc => 5)],
            [Dict(:light_loc => 10)],
        ],
        :stage_episodes => [200, 300],
        :stage_training_modes => [:supervised],
    ),
    "rocksample" => Dict{Symbol, Any}(
        # Domain-specific params
        :grid_size => (15, 15),
        :n_rocks => 8,
        :sensor_accuracy => 0.8,
        :rock_positions => nothing,
        :normalize_features => true,
        :max_rocks => 20,
        # Multi-config support
        :supports_multi_config => true,
        # Collection parameters
        :n_collect => 10,
        :n_mcts_iterations => 500,
        :max_steps => 30,
        :max_steps_eval => 100,
        :n_episodes_per_run => 10,
        :exploration_constant => 4.0,
        :k_action => 2.0,
        :alpha_action => 0.25,
        :k_state => 2.0,
        :alpha_state => 0.1,
        # GNN parameters
        :node_feature_dim => 100,
        :edge_feature_dim => 40,
        :global_feature_dim => 100,
        :hidden_dim => 256,
        :gnn_rounds => 5,
        :n_heads => 8,
        :dropout => 0.1f0,
        :attn_dropout => 0.2f0,
        :num_mlp_layers => 2,
        :use_global_node => true,
        :ablation => "",
        :train_mode => "main",
        :eval_mode => "main",
        # Training parameters
        :n_epochs => 100,
        :batch_size => 32,
        :learning_rate => 1e-4,
        :weight_decay => 1e-4,
        :training_split => 0.8,
        :save_frequency => 10,
        :n_buffer => 50000,
        :discount_factor => 0.99,
        :device => :gpu,
        :use_multi_config_training => true,
        # Evaluation parameters
        :n_eval_episodes => 10,
        :n_mcts_iterations_eval => 100,
        :eval_exploration_constant => 1.0,
        #:eval_modes => ["RAW_POLICY"],
        #:eval_modes => ["RAW_POLICY","RAW_VALUE"],
        :eval_modes => ["RAW_POLICY", "RAW_VALUE", "VALUE_AND_POLICY"],
        :run_evaluation => true,
        :run_raw_value_n_obs => 5,
        :compare_with_betazero => false,
        :use_multi_config_eval => true,
        # Curriculum parameters
        :use_curriculum => false,
        :curriculum_mode => :sequential,
        :curriculum_stages => [
            [
                Dict(:grid_size => (3, 3), :n_rocks => 2),
                Dict(:grid_size => (4, 4), :n_rocks => 3),
                Dict(:grid_size => (5, 5), :n_rocks => 4),
                Dict(:grid_size => (6, 6), :n_rocks => 5),
            ],
        ],
        :train_configs => [
            Dict(:grid_size => (3, 3), :n_rocks => 2),
            Dict(:grid_size => (4, 4), :n_rocks => 3),
            Dict(:grid_size => (5, 5), :n_rocks => 4),
        ],
        :test_configs => [
            Dict(:grid_size => (10, 10), :n_rocks => 8),
            Dict(:grid_size => (15, 15), :n_rocks => 8),
            Dict(:grid_size => (20, 20), :n_rocks => 10),
        ],
        :stage_episodes => [50],
        :stage_training_modes => [:supervised],
    ),
    "lasertag" => Dict{Symbol, Any}(
        # Domain-specific params
        :size => (7, 11),
        :n_obstacles => 8,
        :robot_position_known => false,
        :n_particles => 10000,
        :seed => 42,
        :normalize_features => true,
        # Multi-config support
        :supports_multi_config => true,
        :train_configs => [
            Dict(:size => (4, 4), :n_obstacles => 2, :robot_position_known => true),
            Dict(:size => (5, 5), :n_obstacles => 3, :robot_position_known => true),
            Dict(:size => (6, 6), :n_obstacles => 4, :robot_position_known => true),
        ],
        :curriculum_mode => :sequential,
        :curriculum_stages => [
            [
                Dict(:size => (3, 3), :n_obstacles => 2, :robot_position_known => true),
                Dict(:size => (4, 4), :n_obstacles => 2, :robot_position_known => true),
                Dict(:size => (5, 5), :n_obstacles => 3, :robot_position_known => true),
                Dict(:size => (6, 6), :n_obstacles => 4, :robot_position_known => true),
            ],
        ],
        :test_configs => [
            Dict(:size => (5, 5), :n_obstacles => 3, :robot_position_known => true),
            Dict(:size => (7, 7), :n_obstacles => 4, :robot_position_known => true),
            Dict(:size => (7, 11), :n_obstacles => 8, :robot_position_known => true),
            Dict(:size => (10, 10), :n_obstacles => 9, :robot_position_known => true),
            Dict(:size => (15, 15), :n_obstacles => 12, :robot_position_known => true),
        ],
        :stage_episodes => [10],
        # Collection parameters
        :n_collect => 50,
        :n_mcts_iterations => 500,
        :max_steps => 100,
        :max_steps_eval => 100,
        :n_episodes_per_run => 10,
        :exploration_constant => 10.0,
        :k_action => 20.0,
        :alpha_action => 0.25,
        :k_state => 20.0,
        :alpha_state => 0.1,
        # GNN parameters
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
        :train_mode => "main",
        :eval_mode => "main",
        # Training parameters
        :n_epochs => 100,
        :batch_size => 32,
        :learning_rate => 1e-4,
        :weight_decay => 1e-4,
        :training_split => 0.8,
        :save_frequency => 10,
        :n_buffer => 50000,
        :discount_factor => 0.99,
        :device => :gpu,
        :use_multi_config_training => true,
        # Evaluation parameters
        :n_eval_episodes => 10,
        :n_mcts_iterations_eval => 50,
        :eval_exploration_constant => 1.0,
        :eval_modes => ["RAW_POLICY"],
        :run_evaluation => true,
        :run_raw_value_n_obs => 5,
        :compare_with_betazero => false,
        :use_multi_config_eval => true,
        # Curriculum parameters
        :use_curriculum => false,
        :stage_training_modes => [:supervised],
    ),
    "mos_2d" => Dict{Symbol, Any}(
        # Domain-specific params (MultiObjectSearch)
        :grid_size => (7, 7),
        :n_objects => 3,              # Number of target objects to search for
        :n_obstacles => 4,             # Number of static obstacles
        :robot_init_pos => nothing,    # Will be randomly generated if nothing
        :robot_init_theta => 0,        # Initial robot orientation (0,1,2,3 for 0°,90°,180°,270°)
        :target_positions => nothing,  # Will be randomly generated if nothing
        :obstacle_positions => nothing, # Will be randomly generated if nothing
        
        # Sensor parameters
        :sensor_type => :proximity,    # :proximity or :laser
        :sensor_range => 4.0,         # Detection range in grid units
        :sensor_fov => π/2,            # Field of view for laser sensor (radians)
        :sigma => 0.01,                # Gaussian noise for observations
        :epsilon => 1.0,              # Detection accuracy/probability
        
        # Reward parameters
        :find_reward => 1000.0,        # Reward for finding an object
        :false_find_penalty => -1000.0, # Penalty for false positive
        :move_cost => -1.0,            # Cost per movement action
        :look_cost => -1.0,            # Cost per look/sense action
        :discount_factor => 0.95,
        
        # Normalization
        :normalize_features => true,
        :max_objects => 20,            # For normalization purposes
        
        # Multi-config support
        :supports_multi_config => true,
        :train_configs => [
            Dict(:grid_size => (10, 10), :n_objects => 2, :n_obstacles => 2, :sensor_range => 4.0),
            Dict(:grid_size => (15, 15), :n_objects => 4, :n_obstacles => 4, :sensor_range => 4.0),
            Dict(:grid_size => (20, 20), :n_objects => 6, :n_obstacles => 6, :sensor_range => 4.0),
        ],
        :curriculum_stages => [
            # Stage 1: Small map, few objects
            [
                Dict(:grid_size => (2, 2), :n_objects => 1, :n_obstacles => 0, :sensor_range => 3.0),
                #Dict(:grid_size => (4, 4), :n_objects => 2, :n_obstacles => 1, :sensor_range => 3.0),
                #Dict(:grid_size => (5, 5), :n_objects => 4, :n_obstacles => 2, :sensor_range => 3.0),
            ],
        ],
        :stage_episodes =>[3],
        :test_configs => [
            Dict(:grid_size => (5, 5), :n_objects => 2, :n_obstacles => 2, :sensor_range => 4.0),
            Dict(:grid_size => (8, 8), :n_objects => 3, :n_obstacles => 3, :sensor_range => 4.0),
            Dict(:grid_size => (10, 10), :n_objects => 3, :n_obstacles => 3, :sensor_range => 4.0),
            Dict(:grid_size => (12, 15), :n_objects => 5, :n_obstacles => 6, :sensor_range => 4.0),
            Dict(:grid_size => (15, 15), :n_objects => 8, :n_obstacles => 10, :sensor_range => 4.0),
        ],
        
        # Collection parameters
        :n_collect => 5,
        :n_mcts_iterations => 500,
        :max_steps => 50,
        :max_steps_eval => 100,
        :n_episodes_per_run => 10,
        :exploration_constant => 100.0,
        :k_action => 20.0,
        :alpha_action => 0.25,
        :k_state => 20.0,
        :alpha_state => 0.1,
        :n_particles => 1000,          # For particle filter belief
        
        # GNN parameters (for object-centric representation)
        :node_feature_dim => 150,      # Robot + object features
        :edge_feature_dim => 60,       # Spatial relationships
        :global_feature_dim => 150,    # Global context
        :hidden_dim => 512,            # Larger for complex search tasks
        :gnn_rounds => 6,              # More rounds for better info propagation
        :n_heads => 8,
        :dropout => 0.1f0,
        :attn_dropout => 0.2f0,
        :num_mlp_layers => 3,
        :use_global_node => true,
        :ablation => "",
        :train_mode => "main",
        :eval_mode => "main",
        
        # Training parameters
        :n_epochs => 150,
        :batch_size => 32,
        :learning_rate => 1e-4,
        :weight_decay => 1e-4,
        :training_split => 0.8,
        :save_frequency => 10,
        :n_buffer => 100000,           # Large buffer for diverse experiences
        :device => :gpu,
        :use_multi_config_training => true,
        
        # Evaluation parameters
        :n_eval_episodes => 20,
        :n_mcts_iterations_eval => 20000,
        :eval_exploration_constant => 1000.0,
        :eval_modes => ["RAW_POLICY", "RAW_VALUE", "VALUE_AND_POLICY"],
        :run_evaluation => true,
        :run_raw_value_n_obs => 10,
        :compare_with_betazero => false,
        :use_multi_config_eval => true,
        
        # Curriculum parameters
        :use_curriculum => true,
        :curriculum_mode => :sequential,
        :stage_training_modes => [:supervised, :supervised, :reinforcement],
        
        # Random seed
        :seed => 42,
    ),
    
    "rearrangement" => Dict{Symbol, Any}(
        # Domain-specific params (Rearrangement with pick-and-place)
        :grid_size => (20, 20),
        :n_objects => 6,               # Number of objects to rearrange
        :n_obstacles => 5,             # Number of static obstacles
        :n_goal_configurations => 1,   # Number of different goal configurations
        :robot_init_pos => nothing,    # Will be randomly generated if nothing
        :robot_init_theta => 0,        # Initial robot orientation
        :object_positions => nothing,  # Initial object positions (random if nothing)
        :goal_positions => nothing,    # Goal positions for objects (random if nothing)
        :obstacle_positions => nothing,
        
        # Object parameters
        :object_types => [:movable],   # Types of objects (all movable by default)
        :object_weights => nothing,    # Object weights (affects manipulation difficulty)
        :max_carry_capacity => 1,      # How many objects robot can carry at once
        
        # Sensor parameters
        :sensor_type => :proximity,
        :sensor_range => 8.0,
        :sensor_fov => π/2,
        :sigma => 0.01,
        :epsilon => 0.95,
        
        # Action parameters
        :enable_rotation => true,      # Whether robot can rotate
        :enable_pick_place => true,    # Whether robot can pick/place objects
        :pick_range => 1.0,            # Distance within which robot can pick objects
        :place_precision => 1.0,       # Required precision for placing at goal
        
        # Reward parameters
        :correct_placement_reward => 500.0,  # Reward for placing object at correct goal
        :pickup_reward => 10.0,              # Small reward for picking up object
        :wrong_placement_penalty => -100.0,  # Penalty for placing at wrong location
        :collision_penalty => -50.0,         # Penalty for collisions
        :move_cost => -1.0,
        :look_cost => -1.0,
        :pick_cost => -2.0,             # Cost for pick action
        :place_cost => -2.0,            # Cost for place action
        :rotate_cost => -0.5,           # Cost for rotation
        :discount_factor => 0.95,
        
        # Normalization
        :normalize_features => true,
        :max_objects => 15,
        
        # Multi-config support
        :supports_multi_config => true,
        :train_configs => [
            Dict(:grid_size => (8, 8), :n_objects => 2, :n_obstacles => 2, :sensor_range => 4.0),
            Dict(:grid_size => (12, 12), :n_objects => 3, :n_obstacles => 3, :sensor_range => 6.0),
            Dict(:grid_size => (15, 15), :n_objects => 4, :n_obstacles => 4, :sensor_range => 7.0),
        ],
        :test_configs => [
            Dict(:grid_size => (20, 20), :n_objects => 6, :n_obstacles => 5, :sensor_range => 8.0),
            Dict(:grid_size => (25, 25), :n_objects => 8, :n_obstacles => 7, :sensor_range => 10.0),
            Dict(:grid_size => (30, 30), :n_objects => 10, :n_obstacles => 10, :sensor_range => 12.0),
        ],
        
        # Collection parameters
        :n_collect => 50,
        :n_mcts_iterations => 15000,   # More iterations for complex rearrangement
        :max_steps => 300,             # Longer episodes for rearrangement
        :max_steps_eval => 400,
        :n_episodes_per_run => 10,
        :exploration_constant => 1500.0,
        :k_action => 30.0,
        :alpha_action => 0.25,
        :k_state => 30.0,
        :alpha_state => 0.1,
        :n_particles => 1500,
        
        # GNN parameters (critical for object relationships)
        :node_feature_dim => 180,      # Robot + objects + goals
        :edge_feature_dim => 80,       # Rich spatial relationships
        :global_feature_dim => 180,    # Global task context
        :hidden_dim => 512,
        :gnn_rounds => 7,              # More rounds for complex reasoning
        :n_heads => 8,
        :dropout => 0.1f0,
        :attn_dropout => 0.2f0,
        :num_mlp_layers => 3,
        :use_global_node => true,
        :ablation => "",
        :train_mode => "main",
        :eval_mode => "main",
        
        # Object relationship encoding
        :encode_object_goal_pairs => true,  # Encode which object goes to which goal
        :encode_carry_state => true,        # Encode what robot is carrying
        :encode_goal_distances => true,     # Encode distances to goals
        
        # Training parameters
        :n_epochs => 200,              # More epochs for complex task
        :batch_size => 32,
        :learning_rate => 5e-5,        # Lower LR for stability
        :weight_decay => 1e-4,
        :training_split => 0.8,
        :save_frequency => 10,
        :n_buffer => 150000,           # Very large buffer
        :device => :gpu,
        :use_multi_config_training => true,
        
        # Evaluation parameters
        :n_eval_episodes => 20,
        :n_mcts_iterations_eval => 25000,
        :eval_exploration_constant => 1500.0,
        #:eval_modes => ["RAW_POLICY", "RAW_VALUE", "VALUE_AND_POLICY"],
        :eval_modes => ["RAW_POLICY", "RAW_VALUE" ],
        :run_evaluation => true,
        :run_raw_value_n_obs => 10,
        :compare_with_betazero => false,
        :use_multi_config_eval => true,
        
        # Curriculum parameters
        :use_curriculum => true,
        :curriculum_mode => :sequential,
        :curriculum_stages => [
            # Stage 1: Simple - 2 objects, small map, nearby goals
            [
                Dict(:grid_size => (8, 8), :n_objects => 2, :n_obstacles => 1, 
                     :sensor_range => 5.0, :max_steps => 100),
            ],
            # Stage 2: Medium - more objects, medium map
            [
                Dict(:grid_size => (12, 12), :n_objects => 3, :n_obstacles => 2,
                     :sensor_range => 6.0, :max_steps => 150),
            ],
            # Stage 3: Intermediate - more complexity
            [
                Dict(:grid_size => (15, 15), :n_objects => 4, :n_obstacles => 3,
                     :sensor_range => 7.0, :max_steps => 200),
            ],
            # Stage 4: Advanced - full complexity
            [
                Dict(:grid_size => (20, 20), :n_objects => 6, :n_obstacles => 5,
                     :sensor_range => 8.0, :max_steps => 300),
            ],
        ],
        :stage_episodes => [150, 200, 250, 400],
        :stage_training_modes => [:supervised, :supervised, :mixed, :reinforcement],
        
        # Heuristic parameters (for data collection)
        :use_heuristic_sampling => true,
        :heuristic_types => [:nearest_object, :goal_directed, :exploration],
        :heuristic_weights => [0.4, 0.4, 0.2],
        
        # Random seed
        :seed => 42,
        
        # Special rearrangement features
        :check_goal_reachability => true,   # Verify goals are reachable
        :allow_object_stacking => false,    # Whether objects can stack
        :partial_observability_objects => true,  # Objects only observed when in sensor range
    ),
)

# Base configurations (global defaults - lowest priority)
const DOMAIN_CONFIG = Dict(
    :domain_name => "lightdark",
    :seed => 42
)

const COLLECTION_CONFIG = Dict{Symbol,Any}(
    :n_collect => 200,
    :n_mcts_iterations => 500,
    :max_steps => 30,
    :max_steps_eval => 30,
    :n_episodes_per_run => 10,
    :exploration_constant => 5.0,
    :k_action => 2.0,
    :alpha_action => 0.25,
    :k_state => 2.0,
    :alpha_state => 0.1,
)

const GNN_CONFIG = Dict{Symbol,Any}(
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
    :train_mode => "main",
    :eval_mode => "main"
)

const TRAINING_CONFIG = Dict{Symbol,Any}(
    :n_epochs => 100,
    :batch_size => 32,
    :learning_rate => 1e-4,
    :weight_decay => 1e-4,
    :training_split => 0.8,
    :save_frequency => 10,
    :n_buffer => 50000,
    :discount_factor => 0.99,
    #:verbose => true,
    :verbose => false,
    :device => :gpu,
    :use_multi_config_training => true,  
)

const EVAL_CONFIG = Dict{Symbol,Any}(
    :n_eval_episodes => 10,
    :n_mcts_iterations_eval => 50,
    :eval_exploration_constant => 1.0,
    :eval_modes => ["RAW_POLICY"],
    :run_evaluation => true,
    :run_raw_value_n_obs => 5,
    :compare_with_betazero => false,
    :use_multi_config_eval => true, 
)

const CURRICULUM_CONFIG = Dict{Symbol, Any}(
    :use_curriculum => false,
    :curriculum_mode => :sequential,
    :curriculum_stages => [],
    :stage_episodes => [],
    :stage_training_modes => [],
    :stage_transition_criteria => :episodes,
    :performance_threshold => 0.8,
    :mixed_sampling_weights => [],
)

const IGNORE_DEFAULTS = Dict(
    "mlp_layers" => 2,
    "g_node" => true,
    "ablation" => "",
    "training_split" => 0.8,
    "discount_factor" => 0.99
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
    DOMAIN_CONFIG[:domain_name] = domain_name
    
    # Load domain-specific configurations
    domain_config = DOMAIN_EXTENSIONS[domain_name]
    
    # Update all configuration dictionaries with domain-specific values
    for (key, value) in domain_config
        if key in [:node_feature_dim, :edge_feature_dim, :global_feature_dim, 
                   :hidden_dim, :gnn_rounds, :n_heads, :dropout, :attn_dropout,
                   :num_mlp_layers, :use_global_node, :ablation, :train_mode, :eval_mode]
            GNN_CONFIG[key] = value
        elseif key in [:n_collect, :n_mcts_iterations, :max_steps, 
                       :n_episodes_per_run, :exploration_constant, :k_action,
                       :alpha_action, :k_state, :alpha_state]
            COLLECTION_CONFIG[key] = value
        elseif key in [:n_epochs, :batch_size, :learning_rate, :weight_decay,
                       :training_split, :save_frequency, :n_buffer, :discount_factor,
                       :device, :use_multi_config_training]
            TRAINING_CONFIG[key] = value
        elseif key in [:n_eval_episodes, :n_mcts_iterations_eval, :eval_exploration_constant,
                       :eval_modes, :run_evaluation, :run_raw_value_n_obs,
                       :compare_with_betazero, :use_multi_config_eval, :max_steps_eval]
            EVAL_CONFIG[key] = value
        elseif key in [:use_curriculum, :curriculum_mode, :curriculum_stages,
                       :stage_episodes, :stage_training_modes]
            CURRICULUM_CONFIG[key] = value
        end
    end
    
    # Apply any additional kwargs overrides
    if !isempty(kwargs)
        override_config!(; kwargs...)
    end
    
    return nothing
end

"""
    override_config!(; kwargs...)

Override configuration parameters with provided keyword arguments.
"""
function override_config!(; kwargs...)
    for (key, value) in kwargs
        # Find which config dict this belongs to and update it
        if haskey(GNN_CONFIG, key)
            GNN_CONFIG[key] = value
        elseif haskey(COLLECTION_CONFIG, key)
            COLLECTION_CONFIG[key] = value
        elseif haskey(TRAINING_CONFIG, key)
            TRAINING_CONFIG[key] = value
        elseif haskey(EVAL_CONFIG, key)
            EVAL_CONFIG[key] = value
        elseif haskey(CURRICULUM_CONFIG, key)
            CURRICULUM_CONFIG[key] = value
        elseif haskey(DOMAIN_CONFIG, key)
            DOMAIN_CONFIG[key] = value
        else
            # Also update domain extensions if applicable
            domain = ACTIVE_DOMAIN[]
            if haskey(DOMAIN_EXTENSIONS, domain)
                DOMAIN_EXTENSIONS[domain][key] = value
            end
        end
    end
end

"""
    get_domain_param(key::Symbol, default=nothing)

Get a parameter value, checking domain-specific config first, then global configs.
"""
function get_domain_param(key::Symbol, default=nothing)
    domain = ACTIVE_DOMAIN[]
    
    # First check domain-specific extensions
    if haskey(DOMAIN_EXTENSIONS, domain) && haskey(DOMAIN_EXTENSIONS[domain], key)
        return DOMAIN_EXTENSIONS[domain][key]
    end
    
    # Then check global configs
    if haskey(GNN_CONFIG, key)
        return GNN_CONFIG[key]
    elseif haskey(COLLECTION_CONFIG, key)
        return COLLECTION_CONFIG[key]
    elseif haskey(TRAINING_CONFIG, key)
        return TRAINING_CONFIG[key]
    elseif haskey(EVAL_CONFIG, key)
        return EVAL_CONFIG[key]
    elseif haskey(CURRICULUM_CONFIG, key)
        return CURRICULUM_CONFIG[key]
    elseif haskey(DOMAIN_CONFIG, key)
        return DOMAIN_CONFIG[key]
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
    return TRAINING_CONFIG[:use_multi_config_training] && 
           domain_supports_multi_config(ACTIVE_DOMAIN[])
end

"""
    should_use_multi_config_eval()
    
Determine if multi-config evaluation should be used.
"""
function should_use_multi_config_eval()
    return EVAL_CONFIG[:use_multi_config_eval] && 
           domain_supports_multi_config(ACTIVE_DOMAIN[])
end

"""
    get_curriculum_config(domain_name::String)
    
Get curriculum configuration for a domain.
"""
function get_curriculum_config(domain_name::String=ACTIVE_DOMAIN[])
    return CURRICULUM_CONFIG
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
        "max_steps" => COLLECTION_CONFIG[:max_steps],
        #"max_steps_eval" => COLLECTION_CONFIG[:max_steps_eval],
    )
    
    return gnn_hyperparams, collection_params, merge(gnn_hyperparams, collection_params)
end

end # module