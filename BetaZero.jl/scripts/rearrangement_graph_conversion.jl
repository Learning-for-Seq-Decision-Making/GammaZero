# rearrangement_graph_conversion.jl
# Graph conversion for Rearrangement domain with COMPLETE feature population
# Based on MOS graph conversion pattern with manipulation-specific extensions

using Rearrangement
using MultiObjectSearch: MOSPos, MOSPos2D
using ParticleFilters
using Statistics
using LinearAlgebra
using POMDPTools
using StatsBase
using POMDPs

# ========================= CONFIGURATION =========================
# DEBUG FLAGS
const DEBUG_GRAPH_CONSTRUCTION = 0  # Set to 0 to disable, 1 for steps, 2 for detailed features
const DEBUG_FEATURE_NAMES = true    # Set to true to print feature names/indices

const BELIEF_SUPPORT_THRESHOLD = 0.1 # Minimum probability to create a predicate node

const REARRANGE_FEATURES = Dict(
    :node_features => 125,    # Total node features for Rearrangement domain
    :edge_features => 55,     # Total edge features
    :global_features => 50,   # Total global features (task-level stats belong here)
)

# NODE FEATURE RANGES (125 total)
# Each feature should DIFFER across nodes of that type
const REARRANGE_FEATURE_RANGES = Dict(
    # Node type identification (1-7) - one-hot, differs per node
    :node_type => 1:7,              # action/object/predicate/location/goal/obstacle/held
    
    # Action type (8-17) - one-hot, differs per action node
    :action_type => 8:17,           # north/south/east/west/look/pick/place/rotate_left/rotate_right/generic
    
    # Object type (18-22) - one-hot, differs per object node
    :object_type => 18:22,          # robot/target/obstacle/held/goal_marker
    
    # Predicate type (23-27) - one-hot, differs per predicate node
    :predicate_type => 23:27,       # at_location/at_robot/at_goal/is_held/is_placed
    
    # Location/goal indicators (28-30) - differs per location/goal node
    :location_indicator => 28:28,   # is_location_node
    :goal_type => 29:30,            # is_goal_location, is_non_goal_location
    
    # Position (31-32) - differs per node (normalized x,y)
    :position => 31:32,
    
    # Belief features (33-34) - differs per object/predicate
    :belief => 33:34,               # probability, entropy
    
    # Status flags (35-38) - differ based on node's state
    :visibility => 35:35,           # is this node visible from robot?
    :found_status => 36:36,         # has object been localized?
    :held_status => 37:37,          # is object currently held?
    :goal_status => 38:38,          # is object at its goal?
    
    # Sensor features (39-44) - differ based on node position relative to robot
    :sensor_coverage => 39:40,      # coverage, quality at this position
    :observation_quality => 41:44,  # detection_prob, false_pos, noise, reliability
    
    # Movement action features (45-54) - differ per movement action
    :movement_features => 45:54,    # validity, distances, progress, blocking, direction alignment
    
    # Look action features (55-64) - specific to look action
    :look_features => 55:64,        # can_look, info_gain, coverage, objects_nearby, etc.
    
    # Pick action features (65-74) - specific to pick action
    :pick_features => 65:74,        # can_pick, objects_in_range, capacity, in_fov, etc.
    
    # Place action features (75-84) - specific to place action
    :place_features => 75:84,       # can_place, at_goal_pos, facing_goal, etc.
    
    # Rotate action features (85-90) - specific to rotate actions
    :rotate_features => 85:90,      # will_face_object, will_face_goal, orientations
    
    # Action meta-features (91-110) - differ per action node
    :action_validity => 91:95,      # is_valid, obstacle_free, in_bounds, precondition, enabled
    :action_progress => 96:100,     # goal_progress, exploration, rearrangement, dist_reduction, uncertainty_reduction
    :action_value => 101:105,       # immediate_reward, future_value, total_value, risk, exploration_bonus
    :action_comparison => 106:110,  # is_best, relative_value, rank, above_mean, zscore
    
    # Predicate features (111-125) - differ per predicate node
    :predicate_instance => 111:115, # is_instance, confidence, support, truth, uncertainty
    :belief_discretization => 116:120, # low, medium, high, certain, unknown
    :particle_support => 121:125,   # count, weight_sum, variance, effective, resampling
)

# EDGE FEATURE RANGES (55 total)
# Each feature should DIFFER across edges
const REARRANGE_EDGE_FEATURE_RANGES = Dict(
    # Edge type (1-12) - one-hot, differs per edge
    :edge_type => 1:12,             # action_object, object_action, predicate_object, etc.
    
    # Edge structure (13-17) - differs per edge
    :argument_position => 13:14,    # is_arg1, is_arg2 (forward vs reverse)
    :edge_weight => 15:15,          # weight (often probability for predicate edges)
    :spatial_distance => 16:16,     # normalized distance between connected nodes
    :visibility_status => 17:17,    # can src see dst?
    
    # Action-object edge features (18-27) - differ per action-object edge
    :action_object_features => 18:27, # action validity, object status, manipulation flags
    
    # Pick-specific edge features (28-32) - for edges involving pick action
    :pick_edge_features => 28:32,   # is_pickable, in_range, in_fov, priority, goal_dist
    
    # Place-specific edge features (33-37) - for edges involving place action
    :place_edge_features => 33:37,  # is_goal_pos, valid_placement, priority, facing
    
    # Predicate edge features (38-45) - for predicate-object/location edges
    :predicate_features => 38:45,   # belief_prob, entropy, predicate indicators, truth
    
    # Particle support for predicate edges (46-50)
    :particle_support => 46:50,     # count, weight_sum, variance, support, effective
    
    # Precondition features for action edges (51-55)
    :precondition => 51:55,         # validity checks for action execution
)

# ========================= DATA STRUCTURES =========================

struct RearrangeUnifiedBelief{K}
    robot_state::RearrangeRobotState
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}}
    goal_positions::Dict{Int, MOSPos2D}
    grid_size::Tuple{Int, Int}
    sensor_range::Float64
    obstacles::Vector{RearrangeObjectState}
    num_objects::Int
end

# Graph structures
struct GraphNode
    node_type::Symbol
    name::String
    features::Vector{Float64}
    metadata::Dict{Symbol, Any}
end

struct GraphEdgeWithFeatures
    src::Int
    dst::Int
    edge_type::Symbol
    weight::Float64
    features::Vector{Float64}
end

struct HeteroBeliefGraph
    nodes::Vector{GraphNode}
    global_node::GraphNode
    edges::Vector{GraphEdgeWithFeatures}
    node_index::Dict{String, Int}
    metadata::Dict{Symbol, Any}
end

# ========================= NODE FEATURE BUILDER =========================

mutable struct RearrangeNodeFeatureBuilder
    features::Vector{Float64}
    
    function RearrangeNodeFeatureBuilder()
        new(zeros(REARRANGE_FEATURES[:node_features]))
    end
end

# Helper for debug logging
function _log_set_feature(idx, name, val)
    if DEBUG_GRAPH_CONSTRUCTION >= 2 && DEBUG_FEATURE_NAMES
        println("      > Set feature [$idx] ($name) = $val")
    end
end

function set_node_type!(builder::RearrangeNodeFeatureBuilder, node_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_node_type! = $node_type")
    end
    idx_range = REARRANGE_FEATURE_RANGES[:node_type]
    builder.features[idx_range] .= 0.0
    
    node_type_map = Dict(
        :action => 1,
        :object => 2,
        :predicate => 3,
        :location => 4,
        :goal => 5,
        :obstacle => 6,
        :held => 7,
    )
    
    if haskey(node_type_map, node_type)
        builder.features[node_type_map[node_type]] = 1.0
    end
    return builder
end

function set_action_type!(builder::RearrangeNodeFeatureBuilder, action_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_type! = $action_type")
    end
    idx_range = REARRANGE_FEATURE_RANGES[:action_type]
    builder.features[idx_range] .= 0.0
    
    action_type_map = Dict(
        :move_north => 8,
        :move_south => 9,
        :move_east => 10,
        :move_west => 11,
        :look => 12,
        :pick => 13,
        :place => 14,
        :rotate_left => 15,
        :rotate_right => 16,
        :generic => 17,
    )
    
    if haskey(action_type_map, action_type)
        builder.features[action_type_map[action_type]] = 1.0
    end
    return builder
end

function set_object_type!(builder::RearrangeNodeFeatureBuilder, object_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_object_type! = $object_type")
    end
    idx_range = REARRANGE_FEATURE_RANGES[:object_type]
    builder.features[idx_range] .= 0.0
    
    object_type_map = Dict(
        :robot => 18,
        :target => 19,
        :obstacle => 20,
        :held => 21,
        :goal_marker => 22,
    )
    
    if haskey(object_type_map, object_type)
        builder.features[object_type_map[object_type]] = 1.0
    end
    return builder
end

function set_predicate_type!(builder::RearrangeNodeFeatureBuilder, predicate_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_predicate_type! = $predicate_type")
    end
    idx_range = REARRANGE_FEATURE_RANGES[:predicate_type]
    builder.features[idx_range] .= 0.0
    
    predicate_type_map = Dict(
        :at_location => 23,
        :at_robot => 24,
        :at_goal => 25,
        :is_held => 26,
        :is_placed => 27,
    )
    
    if haskey(predicate_type_map, predicate_type)
        builder.features[predicate_type_map[predicate_type]] = 1.0
    end
    return builder
end

function set_position!(builder::RearrangeNodeFeatureBuilder, position::Tuple{Float64, Float64})
    builder.features[31] = position[1]
    builder.features[32] = position[2]
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(31, "position_x", position[1])
        _log_set_feature(32, "position_y", position[2])
    end
    return builder
end

function set_belief!(builder::RearrangeNodeFeatureBuilder, belief_prob::Float64, belief_entropy::Float64)
    builder.features[33] = clamp(belief_prob, 0.0, 1.0)
    builder.features[34] = clamp(belief_entropy, 0.0, 1.0)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(33, "belief_prob", builder.features[33])
        _log_set_feature(34, "belief_entropy", builder.features[34])
    end
    return builder
end

function set_visibility!(builder::RearrangeNodeFeatureBuilder, is_visible::Bool)
    builder.features[35] = is_visible ? 1.0 : 0.0
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(35, "is_visible", builder.features[35])
    end
    return builder
end

function set_found_status!(builder::RearrangeNodeFeatureBuilder, is_found::Bool)
    builder.features[36] = is_found ? 1.0 : 0.0
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(36, "is_found", builder.features[36])
    end
    return builder
end

function set_held_status!(builder::RearrangeNodeFeatureBuilder, is_held::Bool)
    builder.features[37] = is_held ? 1.0 : 0.0
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(37, "is_held", builder.features[37])
    end
    return builder
end

function set_goal_status!(builder::RearrangeNodeFeatureBuilder, at_goal::Bool)
    builder.features[38] = at_goal ? 1.0 : 0.0
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(38, "at_goal", builder.features[38])
    end
    return builder
end

function set_sensor_coverage!(builder::RearrangeNodeFeatureBuilder, coverage::Float64, quality::Float64)
    builder.features[39] = clamp(coverage, 0.0, 1.0)
    builder.features[40] = clamp(quality, 0.0, 1.0)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(39, "sensor_coverage", builder.features[39])
        _log_set_feature(40, "sensor_quality", builder.features[40])
    end
    return builder
end

function set_observation_quality!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_observation_quality! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(41, "detection_probability", get(features, :detection_probability, 0.0))
    set_and_log(42, "false_positive_rate", get(features, :false_positive_rate, 0.0))
    set_and_log(43, "observation_noise", get(features, :observation_noise, 0.0))
    set_and_log(44, "sensor_reliability", get(features, :sensor_reliability, 1.0))
    return builder
end

function set_movement_features!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_movement_features! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(45, "is_valid", get(features, :is_valid, 0.0))
    set_and_log(46, "distance_to_nearest_object", get(features, :distance_to_nearest_object, 0.0))
    set_and_log(47, "distance_to_nearest_goal", get(features, :distance_to_nearest_goal, 0.0))
    set_and_log(48, "progress_to_nearest", get(features, :progress_to_nearest, 0.0))
    set_and_log(49, "exploration_value", get(features, :exploration_value, 0.0))
    set_and_log(50, "is_blocked", get(features, :is_blocked, 0.0))
    set_and_log(51, "carrying_object", get(features, :carrying_object, 0.0))
    set_and_log(52, "goal_direction_aligned", get(features, :goal_direction_aligned, 0.0))
    set_and_log(53, "object_direction_aligned", get(features, :object_direction_aligned, 0.0))
    set_and_log(54, "reserved", 0.0)
    
    return builder
end

function set_look_features!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_look_features! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(55, "can_look", get(features, :can_look, 0.0))
    set_and_log(56, "expected_observations", get(features, :expected_observations, 0.0))
    set_and_log(57, "info_gain", get(features, :info_gain, 0.0))
    set_and_log(58, "coverage_area", get(features, :coverage_area, 0.0))
    set_and_log(59, "uncertainty_in_range", get(features, :uncertainty_in_range, 0.0))
    set_and_log(60, "objects_nearby", get(features, :objects_nearby, 0.0))
    set_and_log(61, "goals_nearby", get(features, :goals_nearby, 0.0))
    set_and_log(62, "pickable_objects", get(features, :pickable_objects, 0.0))
    set_and_log(63, "placeable_positions", get(features, :placeable_positions, 0.0))
    set_and_log(64, "reserved", 0.0)
    
    return builder
end

function set_pick_features!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_pick_features! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(65, "can_pick", get(features, :can_pick, 0.0))
    set_and_log(66, "objects_in_range", get(features, :objects_in_range, 0.0))
    set_and_log(67, "nearest_object_distance", get(features, :nearest_object_distance, 0.0))
    set_and_log(68, "nearest_object_goal_distance", get(features, :nearest_object_goal_distance, 0.0))
    set_and_log(69, "capacity_available", get(features, :capacity_available, 0.0))
    set_and_log(70, "pick_probability", get(features, :pick_probability, 0.0))
    set_and_log(71, "expected_reward", get(features, :expected_reward, 0.0))
    set_and_log(72, "in_fov", get(features, :in_fov, 0.0))
    set_and_log(73, "facing_object", get(features, :facing_object, 0.0))
    set_and_log(74, "reserved", 0.0)
    
    return builder
end

function set_place_features!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_place_features! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(75, "can_place", get(features, :can_place, 0.0))
    set_and_log(76, "holding_object", get(features, :holding_object, 0.0))
    set_and_log(77, "distance_to_goal", get(features, :distance_to_goal, 0.0))
    set_and_log(78, "at_goal_position", get(features, :at_goal_position, 0.0))
    set_and_log(79, "facing_goal", get(features, :facing_goal, 0.0))
    set_and_log(80, "place_probability", get(features, :place_probability, 0.0))
    set_and_log(81, "expected_reward", get(features, :expected_reward, 0.0))
    set_and_log(82, "goal_reachable", get(features, :goal_reachable, 0.0))
    set_and_log(83, "placement_valid", get(features, :placement_valid, 0.0))
    set_and_log(84, "reserved", 0.0)
    
    return builder
end

function set_rotate_features!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_rotate_features! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(85, "can_rotate", get(features, :can_rotate, 0.0))
    set_and_log(86, "will_face_object", get(features, :will_face_object, 0.0))
    set_and_log(87, "will_face_goal", get(features, :will_face_goal, 0.0))
    set_and_log(88, "current_orientation", get(features, :current_orientation, 0.0))
    set_and_log(89, "target_orientation", get(features, :target_orientation, 0.0))
    set_and_log(90, "rotation_value", get(features, :rotation_value, 0.0))
    
    return builder
end

function set_action_validity!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_validity! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(91, "is_valid", get(features, :is_valid, 0.0))
    set_and_log(92, "obstacle_free", get(features, :obstacle_free, 0.0))
    set_and_log(93, "in_bounds", get(features, :in_bounds, 0.0))
    set_and_log(94, "precondition_satisfied", get(features, :precondition_satisfied, 0.0))
    set_and_log(95, "action_enabled", get(features, :action_enabled, 1.0))
    return builder
end

function set_action_progress!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_progress! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(96, "goal_progress", get(features, :goal_progress, 0.0))
    set_and_log(97, "exploration_progress", get(features, :exploration_progress, 0.0))
    set_and_log(98, "rearrangement_progress", get(features, :rearrangement_progress, 0.0))
    set_and_log(99, "distance_reduction", get(features, :distance_reduction, 0.0))
    set_and_log(100, "uncertainty_reduction", get(features, :uncertainty_reduction, 0.0))
    return builder
end

function set_action_value!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_value! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(101, "immediate_reward", get(features, :immediate_reward, 0.0))
    set_and_log(102, "future_value", get(features, :future_value, 0.0))
    set_and_log(103, "total_value", get(features, :total_value, 0.0))
    set_and_log(104, "risk_penalty", get(features, :risk_penalty, 0.0))
    set_and_log(105, "exploration_bonus", get(features, :exploration_bonus, 0.0))
    return builder
end

function set_action_comparison!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_comparison! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(106, "is_best_action", get(features, :is_best_action, 0.0))
    set_and_log(107, "relative_value", get(features, :relative_value, 0.0))
    set_and_log(108, "value_rank", get(features, :value_rank, 0.0))
    set_and_log(109, "above_mean_value", get(features, :above_mean_value, 0.0))
    set_and_log(110, "value_zscore", get(features, :value_zscore, 0.0))
    return builder
end

function set_predicate_instance!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_predicate_instance! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(111, "is_instance", get(features, :is_instance, 0.0))
    set_and_log(112, "confidence", get(features, :confidence, 0.0))
    set_and_log(113, "support_level", get(features, :support_level, 0.0))
    set_and_log(114, "truth_value", get(features, :truth_value, 0.0))
    set_and_log(115, "uncertainty", get(features, :uncertainty, 0.0))
    return builder
end

function set_belief_discretization!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_belief_discretization! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(116, "belief_low", get(features, :belief_low, 0.0))
    set_and_log(117, "belief_medium", get(features, :belief_medium, 0.0))
    set_and_log(118, "belief_high", get(features, :belief_high, 0.0))
    set_and_log(119, "belief_certain", get(features, :belief_certain, 0.0))
    set_and_log(120, "belief_unknown", get(features, :belief_unknown, 0.0))
    return builder
end

function set_particle_support!(builder::RearrangeNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_particle_support! called")
    end
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(121, "particle_count", get(features, :particle_count, 0.0))
    set_and_log(122, "weight_sum", get(features, :weight_sum, 0.0))
    set_and_log(123, "weight_variance", get(features, :weight_variance, 0.0))
    set_and_log(124, "effective_particles", get(features, :effective_particles, 0.0))
    set_and_log(125, "resampling_needed", get(features, :resampling_needed, 0.0))
    return builder
end

function build(builder::RearrangeNodeFeatureBuilder)
    return copy(builder.features)
end

# ========================= EDGE FEATURE BUILDER =========================

mutable struct RearrangeEdgeFeatureBuilder
    features::Vector{Float64}
    
    function RearrangeEdgeFeatureBuilder()
        new(zeros(REARRANGE_FEATURES[:edge_features]))
    end
end

function _log_set_edge_feature(idx, name, val)
    if DEBUG_GRAPH_CONSTRUCTION >= 2 && DEBUG_FEATURE_NAMES
        println("      > Set *edge* feature [$idx] ($name) = $val")
    end
end

function set_edge_type!(builder::RearrangeEdgeFeatureBuilder, edge_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_edge_type! = $edge_type")
    end
    
    idx_range = REARRANGE_EDGE_FEATURE_RANGES[:edge_type]
    builder.features[idx_range] .= 0.0
    
    edge_type_map = Dict(
        :action_object => 1,
        :object_action => 2,
        :predicate_object => 3,
        :object_predicate => 4,
        :predicate_location => 5,
        :location_predicate => 6,
        :goal_object => 7,
        :object_goal => 8,
        :location_obstacle => 9,
        :obstacle_location => 10,
        :object_location => 11,
        :location_object => 12,
    )
    
    if haskey(edge_type_map, edge_type)
        builder.features[edge_type_map[edge_type]] = 1.0
    end
    return builder
end

function set_argument_position!(builder::RearrangeEdgeFeatureBuilder, position::Int)
    idx_range = REARRANGE_EDGE_FEATURE_RANGES[:argument_position]
    builder.features[idx_range] .= 0.0
    if position == 1
        builder.features[13] = 1.0
    elseif position == 2
        builder.features[14] = 1.0
    end
    return builder
end

function set_edge_weight!(builder::RearrangeEdgeFeatureBuilder, weight::Float64)
    builder.features[15] = weight
    return builder
end

function set_spatial_distance!(builder::RearrangeEdgeFeatureBuilder, distance::Float64)
    builder.features[16] = distance
    return builder
end

function set_visibility_status!(builder::RearrangeEdgeFeatureBuilder, is_visible::Bool)
    builder.features[17] = is_visible ? 1.0 : 0.0
    return builder
end

function set_action_object_features!(builder::RearrangeEdgeFeatureBuilder, features::Dict{Symbol, Any})
    for i in 1:10
        key = Symbol("action_obj_$i")
        val = get(features, key, 0.0)
        builder.features[17 + i] = val
    end
    return builder
end

function set_pick_edge_features!(builder::RearrangeEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[28] = get(features, :is_pickable, 0.0)
    builder.features[29] = get(features, :in_range, 0.0)
    builder.features[30] = get(features, :in_fov, 0.0)
    builder.features[31] = get(features, :pick_priority, 0.0)
    builder.features[32] = get(features, :goal_distance, 0.0)
    return builder
end

function set_place_edge_features!(builder::RearrangeEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[33] = get(features, :is_goal_pos, 0.0)
    builder.features[34] = get(features, :is_valid_placement, 0.0)
    builder.features[35] = get(features, :place_priority, 0.0)
    builder.features[36] = get(features, :facing_position, 0.0)
    builder.features[37] = get(features, :reserved, 0.0)
    return builder
end

function set_predicate_features!(builder::RearrangeEdgeFeatureBuilder, features::Dict{Symbol, Any})
    for i in 1:8
        key = Symbol("predicate_$i")
        val = get(features, key, 0.0)
        builder.features[37 + i] = val
    end
    return builder
end

function set_particle_support_edge!(builder::RearrangeEdgeFeatureBuilder, features::Dict{Symbol, Any})
    for i in 1:5
        key = Symbol("particle_$i")
        val = get(features, key, 0.0)
        builder.features[45 + i] = val
    end
    return builder
end

function set_precondition_features!(builder::RearrangeEdgeFeatureBuilder, features::Dict{Symbol, Any})
    for i in 1:5
        key = Symbol("precond_$i")
        val = get(features, key, 0.0)
        builder.features[50 + i] = val
    end
    return builder
end

function build(builder::RearrangeEdgeFeatureBuilder)
    return copy(builder.features)
end

# ========================= HELPER FUNCTIONS =========================

compute_entropy(p) = p > 0 && p < 1 ? -p*log(p) - (1-p)*log(1-p) : 0.0

function compute_distribution_entropy(dist::Dict{MOSPos2D, Float64})
    entropy = 0.0
    for p in values(dist)
        if p > 0
            entropy -= p * log(p)
        end
    end
    max_entropy = log(max(length(dist), 1))
    if max_entropy > 0
        return entropy / max_entropy
    else
        return 0.0
    end
end

compute_distance(pos1, pos2) = sqrt((pos1[1]-pos2[1])^2 + (pos1[2]-pos2[2])^2)
manhattan_distance(pos1, pos2) = abs(pos1[1]-pos2[1]) + abs(pos1[2]-pos2[2])

function is_position_visible(sensor_pos::MOSPos2D, target_pos::MOSPos2D, sensor_range::Float64)
    return compute_distance(sensor_pos, target_pos) <= sensor_range
end

function compute_new_position(pos::MOSPos2D, action::Symbol, grid_size::Tuple{Int, Int})
    x, y = pos[1], pos[2]
    if action == :move_north
        y = max(y - 1, 1)
    elseif action == :move_south
        y = min(y + 1, grid_size[2])
    elseif action == :move_east
        x = min(x + 1, grid_size[1])
    elseif action == :move_west
        x = max(x - 1, 1)
    end
    return MOSPos2D(x, y)
end

function is_position_valid(pos::MOSPos2D, grid_size::Tuple{Int, Int}, obstacles::Vector{RearrangeObjectState})
    if pos[1] < 1 || pos[1] > grid_size[1] || pos[2] < 1 || pos[2] > grid_size[2]
        return false
    end
    for obs in obstacles
        if obs.pose == pos
            return false
        end
    end
    return true
end

# ========================= BELIEF ABSTRACTION =========================

function extract_unified_belief(pomdp::RearrangePOMDP{K}, b) where K
    # Handle different belief types
    if isa(b, ParticleCollection)
        particles = ParticleFilters.particles(b)
        weights = ones(length(particles)) / length(particles)
    elseif isa(b, RearrangeBelief)
        # Factored belief
        goal_positions = Dict{Int, MOSPos2D}()
        for obj in pomdp.target_objects
            goal_positions[obj.objid] = obj.goal_pose
        end
        
        return RearrangeUnifiedBelief{K}(
            b.robot_state,
            Dict(i => b.object_beliefs[i] for i in keys(b.object_beliefs)),
            goal_positions,
            pomdp.map_size,
            pomdp.sensor_range,
            pomdp.obstacles,
            K
        )
    else
        # Try to extract particles
        particles = try
            ParticleFilters.particles(b)
        catch
            [rand(initialstate(pomdp))]
        end
        weights = ones(length(particles)) / length(particles)
    end
    
    if isempty(particles)
        goal_positions = Dict{Int, MOSPos2D}()
        for obj in pomdp.target_objects
            goal_positions[obj.objid] = obj.goal_pose
        end
        return RearrangeUnifiedBelief{K}(
            pomdp.robot_init_state,
            Dict{Int, Dict{MOSPos2D, Float64}}(),
            goal_positions,
            pomdp.map_size,
            pomdp.sensor_range,
            pomdp.obstacles,
            K
        )
    end
    
    # Robot state (deterministic across particles)
    robot_state = particles[1].robot_state
    
    # Aggregate object positions into distributions
    object_distributions = Dict{Int, Dict{MOSPos2D, Float64}}()
    goal_positions = Dict{Int, MOSPos2D}()
    
    for obj in pomdp.target_objects
        obj_dist = Dict{MOSPos2D, Float64}()
        goal_positions[obj.objid] = obj.goal_pose
        
        # Aggregate positions from particles
        for (p, w) in zip(particles, weights)
            for obj_state in p.object_states
                if obj_state.objid == obj.objid
                    if haskey(obj_dist, obj_state.pose)
                        obj_dist[obj_state.pose] += w
                    else
                        obj_dist[obj_state.pose] = w
                    end
                    break
                end
            end
        end
        
        object_distributions[obj.objid] = obj_dist
    end
    
    return RearrangeUnifiedBelief{K}(
        robot_state,
        object_distributions,
        goal_positions,
        pomdp.map_size,
        pomdp.sensor_range,
        pomdp.obstacles,
        K
    )
end

# ========================= ACTION FEATURE COMPUTATION =========================

function compute_comprehensive_movement_features(
    action_type::Symbol,
    robot_pos::MOSPos2D,
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}},
    goal_positions::Dict{Int, MOSPos2D},
    grid_size::Tuple{Int, Int},
    obstacles::Vector{RearrangeObjectState},
    held_objects::Vector{Int}
)
    new_pos = compute_new_position(robot_pos, action_type, grid_size)
    is_valid = is_position_valid(new_pos, grid_size, obstacles)
    
    # Distance to nearest non-held object
    min_obj_dist = Inf
    for (objid, dist) in object_distributions
        if objid ∉ held_objects && !isempty(dist)
            exp_pos = argmax(dist)
            d = compute_distance(new_pos, exp_pos)
            min_obj_dist = min(min_obj_dist, d)
        end
    end
    
    # Distance to nearest goal (for held objects)
    min_goal_dist = Inf
    for obj_id in held_objects
        if haskey(goal_positions, obj_id)
            d = compute_distance(new_pos, goal_positions[obj_id])
            min_goal_dist = min(min_goal_dist, d)
        end
    end
    
    # Normalize distances
    max_dist = sqrt(grid_size[1]^2 + grid_size[2]^2)
    norm_obj_dist = min_obj_dist < Inf ? min_obj_dist / max_dist : 1.0
    norm_goal_dist = min_goal_dist < Inf ? min_goal_dist / max_dist : 1.0
    
    # Progress metric
    progress = 0.0
    if !isempty(held_objects) && min_goal_dist < Inf
        old_dist = Inf
        for obj_id in held_objects
            if haskey(goal_positions, obj_id)
                d = compute_distance(robot_pos, goal_positions[obj_id])
                old_dist = min(old_dist, d)
            end
        end
        progress = (old_dist - min_goal_dist) / max_dist
    elseif min_obj_dist < Inf
        old_dist = Inf
        for (objid, dist) in object_distributions
            if objid ∉ held_objects && !isempty(dist)
                exp_pos = argmax(dist)
                d = compute_distance(robot_pos, exp_pos)
                old_dist = min(old_dist, d)
            end
        end
        progress = (old_dist - min_obj_dist) / max_dist
    end
    
    # Direction alignment
    goal_aligned = 0.0
    obj_aligned = 0.0
    
    if !isempty(held_objects)
        for obj_id in held_objects
            if haskey(goal_positions, obj_id)
                goal_pos = goal_positions[obj_id]
                dx = goal_pos[1] - robot_pos[1]
                dy = goal_pos[2] - robot_pos[2]
                
                if action_type == :move_north && dy < 0
                    goal_aligned = 1.0
                elseif action_type == :move_south && dy > 0
                    goal_aligned = 1.0
                elseif action_type == :move_east && dx > 0
                    goal_aligned = 1.0
                elseif action_type == :move_west && dx < 0
                    goal_aligned = 1.0
                end
                break
            end
        end
    else
        for (objid, dist) in object_distributions
            if objid ∉ held_objects && !isempty(dist)
                exp_pos = argmax(dist)
                dx = exp_pos[1] - robot_pos[1]
                dy = exp_pos[2] - robot_pos[2]
                
                if action_type == :move_north && dy < 0
                    obj_aligned = 1.0
                elseif action_type == :move_south && dy > 0
                    obj_aligned = 1.0
                elseif action_type == :move_east && dx > 0
                    obj_aligned = 1.0
                elseif action_type == :move_west && dx < 0
                    obj_aligned = 1.0
                end
                break
            end
        end
    end
    
    return Dict{Symbol, Any}(
        :is_valid => is_valid ? 1.0 : 0.0,
        :distance_to_nearest_object => 1.0 / (1.0 + norm_obj_dist),
        :distance_to_nearest_goal => 1.0 / (1.0 + norm_goal_dist),
        :progress_to_nearest => clamp(progress, -1.0, 1.0),
        :exploration_value => 0.0,
        :is_blocked => is_valid ? 0.0 : 1.0,
        :carrying_object => isempty(held_objects) ? 0.0 : 1.0,
        :goal_direction_aligned => goal_aligned,
        :object_direction_aligned => obj_aligned,
    )
end

function compute_comprehensive_look_features(
    robot_pos::MOSPos2D,
    camera_direction::Union{Nothing, Symbol},
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}},
    goal_positions::Dict{Int, MOSPos2D},
    sensor_range::Float64,
    held_objects::Vector{Int},
    grid_size::Tuple{Int, Int}
)
    can_look = camera_direction !== :look
    
    # Count expected observations
    expected_obs = 0.0
    info_gain = 0.0
    uncertainty_in_range = 0.0
    objects_nearby = 0
    goals_nearby = 0
    
    for (objid, dist) in object_distributions
        if objid ∈ held_objects
            continue
        end
        
        entropy = compute_distribution_entropy(dist)
        
        for (pos, prob) in dist
            d = compute_distance(robot_pos, pos)
            if d <= sensor_range && prob >= BELIEF_SUPPORT_THRESHOLD
                expected_obs += prob
                info_gain += prob * entropy
                uncertainty_in_range += entropy
                objects_nearby += 1
            end
        end
    end
    
    for (objid, goal_pos) in goal_positions
        d = compute_distance(robot_pos, goal_pos)
        if d <= sensor_range
            goals_nearby += 1
        end
    end
    
    coverage = min(pi * sensor_range^2 / (grid_size[1] * grid_size[2]), 1.0)
    
    return Dict{Symbol, Any}(
        :can_look => can_look ? 1.0 : 0.0,
        :expected_observations => clamp(expected_obs, 0.0, 1.0),
        :info_gain => clamp(info_gain, 0.0, 1.0),
        :coverage_area => coverage,
        :uncertainty_in_range => clamp(uncertainty_in_range, 0.0, 1.0),
        :objects_nearby => Float64(objects_nearby),
        :goals_nearby => Float64(goals_nearby),
        :pickable_objects => Float64(objects_nearby),
        :placeable_positions => 0.0,
    )
end

function compute_comprehensive_pick_features(
    robot_pos::MOSPos2D,
    robot_orientation::Int,
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}},
    goal_positions::Dict{Int, MOSPos2D},
    sensor_range::Float64,
    held_objects::Vector{Int},
    max_capacity::Int
)
    capacity_available = length(held_objects) < max_capacity
    can_pick = capacity_available
    
    objects_in_range = 0
    nearest_dist = Inf
    nearest_goal_dist = Inf
    in_fov = false
    facing_object = false
    
    for (objid, dist) in object_distributions
        if objid ∈ held_objects
            continue
        end
        
        for (pos, prob) in dist
            if prob < BELIEF_SUPPORT_THRESHOLD
                continue
            end
            
            d = manhattan_distance(robot_pos, pos)
            if d == 1  # Adjacent
                objects_in_range += 1
                
                if d < nearest_dist
                    nearest_dist = d
                    if haskey(goal_positions, objid)
                        nearest_goal_dist = compute_distance(pos, goal_positions[objid])
                    end
                end
                
                # Check FOV based on orientation
                dx = pos[1] - robot_pos[1]
                dy = pos[2] - robot_pos[2]
                
                if robot_orientation == 0 && dx == 1 && dy == 0  # East
                    facing_object = true
                    in_fov = true
                elseif robot_orientation == 1 && dx == 0 && dy == 1  # South
                    facing_object = true
                    in_fov = true
                elseif robot_orientation == 2 && dx == -1 && dy == 0  # West
                    facing_object = true
                    in_fov = true
                elseif robot_orientation == 3 && dx == 0 && dy == -1  # North
                    facing_object = true
                    in_fov = true
                end
            end
        end
    end
    
    can_pick = can_pick && objects_in_range > 0 && facing_object
    
    return Dict{Symbol, Any}(
        :can_pick => can_pick ? 1.0 : 0.0,
        :objects_in_range => Float64(objects_in_range),
        :nearest_object_distance => nearest_dist < Inf ? 1.0 / (1.0 + nearest_dist) : 0.0,
        :nearest_object_goal_distance => nearest_goal_dist < Inf ? 1.0 / (1.0 + nearest_goal_dist) : 0.0,
        :capacity_available => capacity_available ? 1.0 : 0.0,
        :pick_probability => can_pick ? 1.0 : 0.0,
        :expected_reward => can_pick ? 0.5 : 0.0,
        :in_fov => in_fov ? 1.0 : 0.0,
        :facing_object => facing_object ? 1.0 : 0.0,
    )
end

function compute_comprehensive_place_features(
    robot_pos::MOSPos2D,
    robot_orientation::Int,
    goal_positions::Dict{Int, MOSPos2D},
    held_objects::Vector{Int},
    obstacles::Vector{RearrangeObjectState},
    grid_size::Tuple{Int, Int}
)
    holding_object = !isempty(held_objects)
    can_place = holding_object
    
    distance_to_goal = Inf
    at_goal_position = false
    facing_goal = false
    goal_reachable = false
    placement_valid = false
    
    if holding_object
        held_id = held_objects[1]
        if haskey(goal_positions, held_id)
            goal_pos = goal_positions[held_id]
            distance_to_goal = compute_distance(robot_pos, goal_pos)
            
            # Check if adjacent to goal
            if manhattan_distance(robot_pos, goal_pos) == 1
                at_goal_position = true
                
                # Check if facing goal
                dx = goal_pos[1] - robot_pos[1]
                dy = goal_pos[2] - robot_pos[2]
                
                if robot_orientation == 0 && dx == 1 && dy == 0
                    facing_goal = true
                elseif robot_orientation == 1 && dx == 0 && dy == 1
                    facing_goal = true
                elseif robot_orientation == 2 && dx == -1 && dy == 0
                    facing_goal = true
                elseif robot_orientation == 3 && dx == 0 && dy == -1
                    facing_goal = true
                end
            end
            
            goal_reachable = is_position_valid(goal_pos, grid_size, obstacles)
        end
        
        # Check placement cell validity
        placement_pos = compute_placement_position(robot_pos, robot_orientation)
        placement_valid = is_position_valid(placement_pos, grid_size, obstacles)
    end
    
    can_place = can_place && at_goal_position && facing_goal && placement_valid
    
    max_dist = sqrt(grid_size[1]^2 + grid_size[2]^2)
    norm_dist = distance_to_goal < Inf ? distance_to_goal / max_dist : 1.0
    
    return Dict{Symbol, Any}(
        :can_place => can_place ? 1.0 : 0.0,
        :holding_object => holding_object ? 1.0 : 0.0,
        :distance_to_goal => 1.0 / (1.0 + norm_dist),
        :at_goal_position => at_goal_position ? 1.0 : 0.0,
        :facing_goal => facing_goal ? 1.0 : 0.0,
        :place_probability => can_place ? 1.0 : 0.0,
        :expected_reward => can_place ? 1.0 : 0.0,
        :goal_reachable => goal_reachable ? 1.0 : 0.0,
        :placement_valid => placement_valid ? 1.0 : 0.0,
    )
end

function compute_placement_position(robot_pos::MOSPos2D, orientation::Int)
    dx, dy = 0, 0
    if orientation == 0  # East
        dx = 1
    elseif orientation == 1  # South
        dy = 1
    elseif orientation == 2  # West
        dx = -1
    else  # North
        dy = -1
    end
    return MOSPos2D(robot_pos[1] + dx, robot_pos[2] + dy)
end

function compute_comprehensive_rotate_features(
    robot_pos::MOSPos2D,
    current_orientation::Int,
    rotation_direction::Symbol,
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}},
    goal_positions::Dict{Int, MOSPos2D},
    held_objects::Vector{Int},
    n_orientations::Int
)
    # Compute new orientation
    new_orientation = if rotation_direction == :rotate_left
        mod(current_orientation - 1, n_orientations)
    else
        mod(current_orientation + 1, n_orientations)
    end
    
    # Check if will face object or goal after rotation
    will_face_object = false
    will_face_goal = false
    
    for (objid, dist) in object_distributions
        if objid ∈ held_objects
            continue
        end
        
        for (pos, prob) in dist
            if prob < BELIEF_SUPPORT_THRESHOLD
                continue
            end
            
            dx = pos[1] - robot_pos[1]
            dy = pos[2] - robot_pos[2]
            
            if new_orientation == 0 && dx == 1 && dy == 0
                will_face_object = true
            elseif new_orientation == 1 && dx == 0 && dy == 1
                will_face_object = true
            elseif new_orientation == 2 && dx == -1 && dy == 0
                will_face_object = true
            elseif new_orientation == 3 && dx == 0 && dy == -1
                will_face_object = true
            end
        end
    end
    
    for held_id in held_objects
        if haskey(goal_positions, held_id)
            goal_pos = goal_positions[held_id]
            dx = goal_pos[1] - robot_pos[1]
            dy = goal_pos[2] - robot_pos[2]
            
            if new_orientation == 0 && dx == 1 && dy == 0
                will_face_goal = true
            elseif new_orientation == 1 && dx == 0 && dy == 1
                will_face_goal = true
            elseif new_orientation == 2 && dx == -1 && dy == 0
                will_face_goal = true
            elseif new_orientation == 3 && dx == 0 && dy == -1
                will_face_goal = true
            end
        end
    end
    
    rotation_value = 0.0
    if !isempty(held_objects) && will_face_goal
        rotation_value = 1.0
    elseif isempty(held_objects) && will_face_object
        rotation_value = 0.8
    end
    
    return Dict{Symbol, Any}(
        :can_rotate => 1.0,
        :will_face_object => will_face_object ? 1.0 : 0.0,
        :will_face_goal => will_face_goal ? 1.0 : 0.0,
        :current_orientation => Float64(current_orientation) / n_orientations,
        :target_orientation => Float64(new_orientation) / n_orientations,
        :rotation_value => rotation_value,
    )
end

# ========================= MAIN CONVERSION FUNCTION =========================

function create_rearrange_graph_converter(pomdp::RearrangePOMDP{K}) where K
    return function(b)
        return rearrange_graph_converter(b, pomdp)
    end
end

function rearrange_graph_converter(b, pomdp::RearrangePOMDP{K}) where K
    # Extract unified belief representation
    unified_belief = extract_unified_belief(pomdp, b)
    
    # Convert to graph
    graph = rearrange_belief_to_graph_comprehensive(unified_belief, pomdp)
    
    # Convert to GNN format
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)

    return gnn_graph
end

function rearrange_belief_to_graph_comprehensive(belief::RearrangeUnifiedBelief{K}, pomdp::RearrangePOMDP{K}) where K
    
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n" * "="^80)
        println("STARTING REARRANGEMENT GRAPH CONSTRUCTION")
        println("  Robot at: $(belief.robot_state.pose)")
        println("  Held objects: $(belief.robot_state.held_objects)")
        println("  Total objects: $(belief.num_objects)")
        println("="^80)
    end

    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()
   
    # Helper to add nodes
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end

    # Helper function to add bidirectional edges
    function add_bidirectional_edge_full!(src_idx::Int, dst_idx::Int, edge_type::Symbol, 
                                          weight::Float64 = 1.0, extra_features::Dict = Dict())
        
        if DEBUG_GRAPH_CONSTRUCTION >= 2
            src_name = regular_nodes[src_idx].name
            dst_name = regular_nodes[dst_idx].name
            println("  Adding edge: $src_name -> $dst_name (type: $edge_type)")
        end

        src_node = regular_nodes[src_idx]
        dst_node = regular_nodes[dst_idx]
        
        # Compute spatial features if positions available
        src_pos = (src_node.features[31], src_node.features[32])
        dst_pos = (dst_node.features[31], dst_node.features[32])
        spatial_dist = sqrt((src_pos[1] - dst_pos[1])^2 + (src_pos[2] - dst_pos[2])^2)
        
        # Compute visibility based on sensor range
        is_visible = spatial_dist <= (belief.sensor_range / max(grid_size[1], grid_size[2]))

        # Forward edge
        forward_builder = RearrangeEdgeFeatureBuilder()
        set_edge_type!(forward_builder, edge_type)
        set_edge_weight!(forward_builder, weight)
        
        # Always set spatial distance and visibility
        set_spatial_distance!(forward_builder, haskey(extra_features, :distance) ? extra_features[:distance] : spatial_dist)
        set_visibility_status!(forward_builder, haskey(extra_features, :visible) ? extra_features[:visible] : is_visible)
        
        # Set argument position (src is arg1, dst is arg2)
        set_argument_position!(forward_builder, 1)
        
        # Compute action-object features based on edge type
        action_obj_feats = Dict{Symbol, Any}()
        if edge_type == :action_object || edge_type == :object_action
            is_action_src = src_node.node_type == :action
            action_node = is_action_src ? src_node : dst_node
            obj_node = is_action_src ? dst_node : src_node
            
            # Action-object relationship features
            action_obj_feats[:action_obj_1] = action_node.features[91]  # is_valid
            action_obj_feats[:action_obj_2] = obj_node.features[37]     # is_held
            action_obj_feats[:action_obj_3] = obj_node.features[38]     # at_goal
            action_obj_feats[:action_obj_4] = spatial_dist
            action_obj_feats[:action_obj_5] = action_node.features[101] # immediate_reward
            action_obj_feats[:action_obj_6] = action_node.features[96]  # goal_progress
            action_obj_feats[:action_obj_7] = obj_node.features[33]     # belief_prob
            action_obj_feats[:action_obj_8] = is_visible ? 1.0 : 0.0
            action_obj_feats[:action_obj_9] = action_node.features[8] + action_node.features[9] + action_node.features[10] + action_node.features[11]  # is_movement
            action_obj_feats[:action_obj_10] = action_node.features[14] + action_node.features[15]  # is_manipulation (pick/place)
        end
        set_action_object_features!(forward_builder, merge(get(extra_features, :action_object, Dict{Symbol, Any}()), action_obj_feats))
        
        # Pick edge features
        pick_edge_feats = Dict{Symbol, Any}()
        if edge_type == :action_object && src_node.node_type == :action
            is_pick = src_node.features[14] > 0  # pick action type
            if is_pick || contains(src_node.name, "pick")
                pick_edge_feats[:is_pickable] = dst_node.features[37] < 0.5 ? 1.0 : 0.0  # not already held
                pick_edge_feats[:in_range] = spatial_dist < 0.2 ? 1.0 : 0.0
                pick_edge_feats[:in_fov] = src_node.features[72]  # in_fov from pick features
                pick_edge_feats[:pick_priority] = 1.0 - spatial_dist
                pick_edge_feats[:goal_distance] = dst_node.features[38] > 0 ? 0.0 : 1.0  # distance to goal
            end
        end
        set_pick_edge_features!(forward_builder, merge(get(extra_features, :pick_edge, Dict{Symbol, Any}()), pick_edge_feats))
        
        # Place edge features
        place_edge_feats = Dict{Symbol, Any}()
        if edge_type == :action_object && src_node.node_type == :action
            is_place = src_node.features[15] > 0  # place action type
            if is_place || contains(src_node.name, "place")
                place_edge_feats[:is_goal_pos] = src_node.features[78]  # at_goal_position
                place_edge_feats[:is_valid_placement] = src_node.features[83]  # placement_valid
                place_edge_feats[:place_priority] = src_node.features[81]  # expected_reward
                place_edge_feats[:facing_position] = src_node.features[79]  # facing_goal
                place_edge_feats[:reserved] = 0.0
            end
        end
        set_place_edge_features!(forward_builder, merge(get(extra_features, :place_edge, Dict{Symbol, Any}()), place_edge_feats))
        
        # Predicate features
        pred_feats = Dict{Symbol, Any}()
        if edge_type in [:predicate_object, :object_predicate, :predicate_location, :location_predicate]
            pred_node = src_node.node_type == :predicate ? src_node : dst_node
            other_node = src_node.node_type == :predicate ? dst_node : src_node
            
            pred_feats[:predicate_1] = pred_node.features[33]  # belief_prob
            pred_feats[:predicate_2] = pred_node.features[34]  # belief_entropy
            pred_feats[:predicate_3] = pred_node.features[23]  # at_location predicate
            pred_feats[:predicate_4] = pred_node.features[25]  # at_goal predicate
            pred_feats[:predicate_5] = pred_node.features[26]  # is_held predicate
            pred_feats[:predicate_6] = other_node.features[37] # held_status of connected node
            pred_feats[:predicate_7] = other_node.features[38] # goal_status of connected node
            pred_feats[:predicate_8] = weight  # edge weight (often probability)
        end
        set_predicate_features!(forward_builder, merge(get(extra_features, :predicate, Dict{Symbol, Any}()), pred_feats))
        
        # Particle support features for edges
        particle_feats = Dict{Symbol, Any}()
        if edge_type in [:predicate_object, :predicate_location]
            pred_node = src_node.node_type == :predicate ? src_node : dst_node
            particle_feats[:particle_1] = pred_node.features[121]  # particle_count
            particle_feats[:particle_2] = pred_node.features[122]  # weight_sum
            particle_feats[:particle_3] = pred_node.features[123]  # weight_variance
            particle_feats[:particle_4] = weight  # edge weight as particle support
            particle_feats[:particle_5] = pred_node.features[124]  # effective_particles
        end
        set_particle_support_edge!(forward_builder, merge(get(extra_features, :particle, Dict{Symbol, Any}()), particle_feats))
        
        # Precondition features
        precond_feats = Dict{Symbol, Any}()
        if edge_type == :action_object && src_node.node_type == :action
            precond_feats[:precond_1] = src_node.features[91]  # is_valid
            precond_feats[:precond_2] = src_node.features[94]  # precondition_satisfied
            precond_feats[:precond_3] = src_node.features[92]  # obstacle_free
            precond_feats[:precond_4] = src_node.features[93]  # in_bounds
            precond_feats[:precond_5] = src_node.features[95]  # action_enabled
        end
        set_precondition_features!(forward_builder, merge(get(extra_features, :precondition, Dict{Symbol, Any}()), precond_feats))

        forward_features = build(forward_builder)
        push!(edges, GraphEdgeWithFeatures(src_idx, dst_idx, edge_type, weight, forward_features))
        
        # Reverse edge
        reverse_type = get_reverse_edge_type(edge_type)
        reverse_builder = RearrangeEdgeFeatureBuilder()
        set_edge_type!(reverse_builder, reverse_type)
        set_edge_weight!(reverse_builder, weight)
        set_spatial_distance!(reverse_builder, haskey(extra_features, :distance) ? extra_features[:distance] : spatial_dist)
        set_visibility_status!(reverse_builder, haskey(extra_features, :visible) ? extra_features[:visible] : is_visible)
        set_argument_position!(reverse_builder, 2)  # Reverse direction
        
        # Copy relevant features to reverse edge
        set_action_object_features!(reverse_builder, action_obj_feats)
        set_pick_edge_features!(reverse_builder, pick_edge_feats)
        set_place_edge_features!(reverse_builder, place_edge_feats)
        set_predicate_features!(reverse_builder, pred_feats)
        set_particle_support_edge!(reverse_builder, particle_feats)
        set_precondition_features!(reverse_builder, precond_feats)
        
        reverse_features = build(reverse_builder)
        push!(edges, GraphEdgeWithFeatures(dst_idx, src_idx, reverse_type, weight, reverse_features))
    end
    
    function get_reverse_edge_type(edge_type::Symbol)
        reverse_map = Dict(
            :action_object => :object_action,
            :predicate_object => :object_predicate,
            :predicate_location => :location_predicate,
            :goal_object => :object_goal,
            :location_obstacle => :obstacle_location,
            :object_location => :location_object
        )
        return get(reverse_map, edge_type, edge_type) 
    end

    # Extract basic info
    robot_pos = MOSPos2D(belief.robot_state.pose[1], belief.robot_state.pose[2])
    robot_orientation = belief.robot_state.pose[3]
    grid_size = belief.grid_size
    normalize = true
    
    # ============= CREATE LOCATION NODES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [1] Creating Location Nodes ---")
    end
    location_indices = Dict{MOSPos2D, Int}()
    
    positions_needing_nodes = Set{MOSPos2D}()
    
    # Add robot location
    push!(positions_needing_nodes, robot_pos)
    
    # Add all plausible object locations
    for (objid, dist) in belief.object_distributions
        for (pos, prob) in dist
            if prob >= BELIEF_SUPPORT_THRESHOLD
                push!(positions_needing_nodes, pos)
            end
        end
    end
    
    # Add goal positions
    for (objid, goal_pos) in belief.goal_positions
        push!(positions_needing_nodes, goal_pos)
    end
    
    for pos in positions_needing_nodes
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :location node at $pos")
        end
        builder = RearrangeNodeFeatureBuilder()
        set_node_type!(builder, :location)
        builder.features[28] = 1.0  # Location indicator
        
        norm_pos = normalize ? (pos[1]/grid_size[1], pos[2]/grid_size[2]) : 
                              (Float64(pos[1]), Float64(pos[2]))
        set_position!(builder, norm_pos)
        
        # Check if this location is a goal position
        is_goal_location = false
        for (objid, goal_pos) in belief.goal_positions
            if goal_pos == pos
                is_goal_location = true
                break
            end
        end
        # Set goal_type features (29:30)
        builder.features[29] = is_goal_location ? 1.0 : 0.0
        builder.features[30] = is_goal_location ? 0.0 : 1.0  # is_non_goal
        
        # Visibility - is this location in sensor range of robot?
        loc_dist_to_robot = compute_distance(robot_pos, pos)
        is_visible = loc_dist_to_robot <= belief.sensor_range
        set_visibility!(builder, is_visible)
        
        # Sensor coverage at this location
        coverage_quality = is_visible ? max(0.0, 1.0 - loc_dist_to_robot / belief.sensor_range) : 0.0
        set_sensor_coverage!(builder, is_visible ? 1.0 : 0.0, coverage_quality)
        
        loc_name = "location_$(pos[1])_$(pos[2])"
        loc_node = GraphNode(:location, loc_name, build(builder), Dict())
        location_indices[pos] = add_regular_node!(loc_node)
    end
    
    # ============= CREATE OBJECT NODES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [2] Creating Object Nodes ---")
    end
    
    # Robot node
    robot_builder = RearrangeNodeFeatureBuilder()
    set_node_type!(robot_builder, :object)
    set_object_type!(robot_builder, :robot)
    
    norm_robot_pos = normalize ? (robot_pos[1]/grid_size[1], robot_pos[2]/grid_size[2]) : 
                                (Float64(robot_pos[1]), Float64(robot_pos[2]))
    set_position!(robot_builder, norm_robot_pos)
    
    coverage = min(pi * belief.sensor_range^2 / (grid_size[1] * grid_size[2]), 1.0)
    set_sensor_coverage!(robot_builder, coverage, 1.0)
    
    # Observation quality features for robot
    obs_quality = Dict{Symbol, Any}(
        :detection_probability => pomdp.epsilon,
        :false_positive_rate => 1.0 - pomdp.epsilon,
        :observation_noise => pomdp.sigma,
        :sensor_reliability => pomdp.epsilon
    )
    set_observation_quality!(robot_builder, obs_quality)
    
    robot_node = GraphNode(:object, "robot", build(robot_builder), Dict())
    robot_idx = add_regular_node!(robot_node)
    
    # Target object nodes
    object_indices = Dict{Int, Int}()
    for (objid, dist) in belief.object_distributions
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :object node for target $objid")
        end
        obj_builder = RearrangeNodeFeatureBuilder()
        set_node_type!(obj_builder, :object)
        
        is_held = objid in belief.robot_state.held_objects
        set_held_status!(obj_builder, is_held)
        
        if is_held
            set_object_type!(obj_builder, :held)
        else
            set_object_type!(obj_builder, :target)
        end
        
        # Check if at goal
        at_goal = false
        most_likely_pos = robot_pos  # Default
        if haskey(belief.goal_positions, objid) && !isempty(dist)
            most_likely_pos = argmax(dist)
            at_goal = most_likely_pos == belief.goal_positions[objid]
        end
        set_goal_status!(obj_builder, at_goal)
        
        # Set position (most likely position for the object)
        if !isempty(dist)
            norm_obj_pos = normalize ? (most_likely_pos[1]/grid_size[1], most_likely_pos[2]/grid_size[2]) : 
                                      (Float64(most_likely_pos[1]), Float64(most_likely_pos[2]))
            set_position!(obj_builder, norm_obj_pos)
        end
        
        # Visibility - is object in sensor range?
        obj_dist_to_robot = is_held ? 0.0 : compute_distance(robot_pos, most_likely_pos)
        is_visible = obj_dist_to_robot <= belief.sensor_range
        set_visibility!(obj_builder, is_visible)
        
        # Found status - for rearrangement, "found" means we have high confidence of location
        max_prob = !isempty(dist) ? maximum(values(dist)) : 0.0
        is_found = max_prob > 0.8 || is_held || at_goal
        set_found_status!(obj_builder, is_found)
        
        # Sensor coverage for object
        obj_coverage = is_visible ? 1.0 : 0.0
        obj_quality = is_visible ? max(0.0, 1.0 - obj_dist_to_robot / belief.sensor_range) : 0.0
        set_sensor_coverage!(obj_builder, obj_coverage, obj_quality)
        
        # Belief features
        if !isempty(dist)
            entropy = compute_distribution_entropy(dist)
            set_belief!(obj_builder, max_prob, entropy)
        end
        
        obj_name = "object_$objid"
        obj_node = GraphNode(:object, obj_name, build(obj_builder), Dict())
        object_indices[objid] = add_regular_node!(obj_node)
    end
    
    # Goal nodes
    goal_indices = Dict{Int, Int}()
    for (objid, goal_pos) in belief.goal_positions
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :goal node for object $objid at $goal_pos")
        end
        goal_builder = RearrangeNodeFeatureBuilder()
        set_node_type!(goal_builder, :goal)
        set_object_type!(goal_builder, :goal_marker)
        
        norm_goal_pos = normalize ? (goal_pos[1]/grid_size[1], goal_pos[2]/grid_size[2]) : 
                                   (Float64(goal_pos[1]), Float64(goal_pos[2]))
        set_position!(goal_builder, norm_goal_pos)
        
        # Goal type features (29:30)
        goal_builder.features[29] = 1.0  # is_goal
        goal_builder.features[30] = 0.0  # is_non_goal
        
        # Check if goal is achieved (object at this goal)
        goal_achieved = false
        if haskey(belief.object_distributions, objid)
            dist = belief.object_distributions[objid]
            goal_achieved = get(dist, goal_pos, 0.0) > 0.9
        end
        set_goal_status!(goal_builder, goal_achieved)
        
        # Visibility of goal from robot
        goal_dist_to_robot = compute_distance(robot_pos, goal_pos)
        is_goal_visible = goal_dist_to_robot <= belief.sensor_range
        set_visibility!(goal_builder, is_goal_visible)
        
        goal_name = "goal_$objid"
        goal_node = GraphNode(:goal, goal_name, build(goal_builder), Dict())
        goal_indices[objid] = add_regular_node!(goal_node)
    end
    
    # Obstacle nodes
    obstacle_indices = Dict{Int, Int}()
    for (i, obs) in enumerate(belief.obstacles)
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :obstacle node for obstacle $i at $(obs.pose)")
        end
        obs_builder = RearrangeNodeFeatureBuilder()
        set_node_type!(obs_builder, :obstacle)
        set_object_type!(obs_builder, :obstacle)
        
        norm_pos = normalize ? (obs.pose[1]/grid_size[1], obs.pose[2]/grid_size[2]) : 
                              (Float64(obs.pose[1]), Float64(obs.pose[2]))
        set_position!(obs_builder, norm_pos)
        
        obs_name = "obstacle_$i"
        obs_node = GraphNode(:obstacle, obs_name, build(obs_builder), Dict())
        obstacle_indices[i] = add_regular_node!(obs_node)
    end
    
    # ============= CREATE ACTION NODES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [3] Creating Action Nodes ---")
    end
    action_indices = Dict{String, Int}()
    action_values = Dict{String, Float64}()
    
    # Movement actions
    for (action_name, action_symbol) in [("move_north", :move_north), 
                                          ("move_south", :move_south),
                                          ("move_east", :move_east), 
                                          ("move_west", :move_west)]
        
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :action node '$action_name'")
        end
        action_builder = RearrangeNodeFeatureBuilder()
        set_node_type!(action_builder, :action)
        set_action_type!(action_builder, action_symbol)
        
        move_features = compute_comprehensive_movement_features(
            action_symbol,
            robot_pos,
            belief.object_distributions,
            belief.goal_positions,
            grid_size,
            belief.obstacles,
            belief.robot_state.held_objects
        )
        set_movement_features!(action_builder, move_features)
        
        validity_features = Dict{Symbol, Any}(
            :is_valid => move_features[:is_valid],
            :obstacle_free => move_features[:is_valid],
            :in_bounds => move_features[:is_valid],
            :precondition_satisfied => 1.0,
            :action_enabled => 1.0
        )
        set_action_validity!(action_builder, validity_features)
        
        # Action progress features
        progress_features = Dict{Symbol, Any}(
            :goal_progress => move_features[:progress_to_nearest],
            :exploration_progress => move_features[:exploration_value],
            :rearrangement_progress => move_features[:goal_direction_aligned],
            :distance_reduction => move_features[:progress_to_nearest],
            :uncertainty_reduction => 0.0
        )
        set_action_progress!(action_builder, progress_features)
        
        value = move_features[:is_valid] * (move_features[:progress_to_nearest] + 0.1)
        action_values[action_name] = value
        
        # Action value features
        value_features = Dict{Symbol, Any}(
            :immediate_reward => move_features[:is_valid] > 0 ? -1.0 : -10.0,  # Move cost
            :future_value => value,
            :total_value => value - 1.0,
            :risk_penalty => move_features[:is_blocked],
            :exploration_bonus => move_features[:exploration_value]
        )
        set_action_value!(action_builder, value_features)
        
        action_node = GraphNode(:action, action_name, build(action_builder), Dict())
        action_indices[action_name] = add_regular_node!(action_node)
    end
    
    # Look action
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("  Creating :action node 'look'")
    end
    look_builder = RearrangeNodeFeatureBuilder()
    set_node_type!(look_builder, :action)
    set_action_type!(look_builder, :look)
    
    look_features = compute_comprehensive_look_features(
        robot_pos,
        belief.robot_state.camera_direction,
        belief.object_distributions,
        belief.goal_positions,
        belief.sensor_range,
        belief.robot_state.held_objects,
        grid_size
    )
    set_look_features!(look_builder, look_features)
    
    # Action validity for look
    validity_features = Dict{Symbol, Any}(
        :is_valid => look_features[:can_look],
        :obstacle_free => 1.0,
        :in_bounds => 1.0,
        :precondition_satisfied => look_features[:can_look],
        :action_enabled => 1.0
    )
    set_action_validity!(look_builder, validity_features)
    
    # Action progress for look
    progress_features = Dict{Symbol, Any}(
        :goal_progress => 0.0,
        :exploration_progress => look_features[:info_gain],
        :rearrangement_progress => 0.0,
        :distance_reduction => 0.0,
        :uncertainty_reduction => look_features[:info_gain]
    )
    set_action_progress!(look_builder, progress_features)
    
    action_values["look"] = look_features[:info_gain]
    
    # Action value for look
    value_features = Dict{Symbol, Any}(
        :immediate_reward => -1.0,  # Look cost
        :future_value => look_features[:info_gain],
        :total_value => look_features[:info_gain] - 1.0,
        :risk_penalty => 0.0,
        :exploration_bonus => look_features[:info_gain]
    )
    set_action_value!(look_builder, value_features)
    
    look_node = GraphNode(:action, "look", build(look_builder), Dict())
    action_indices["look"] = add_regular_node!(look_node)
    
    # Pick action
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("  Creating :action node 'pick'")
    end
    pick_builder = RearrangeNodeFeatureBuilder()
    set_node_type!(pick_builder, :action)
    set_action_type!(pick_builder, :pick)
    
    pick_features = compute_comprehensive_pick_features(
        robot_pos,
        robot_orientation,
        belief.object_distributions,
        belief.goal_positions,
        belief.sensor_range,
        belief.robot_state.held_objects,
        pomdp.max_capacity
    )
    set_pick_features!(pick_builder, pick_features)
    
    validity_features = Dict{Symbol, Any}(
        :is_valid => pick_features[:can_pick],
        :obstacle_free => 1.0,
        :in_bounds => 1.0,
        :precondition_satisfied => pick_features[:can_pick],
        :action_enabled => 1.0
    )
    set_action_validity!(pick_builder, validity_features)
    
    # Action progress for pick
    progress_features = Dict{Symbol, Any}(
        :goal_progress => pick_features[:can_pick] * 0.3,  # Picking is progress toward goal
        :exploration_progress => 0.0,
        :rearrangement_progress => pick_features[:can_pick] * 0.5,
        :distance_reduction => 0.0,
        :uncertainty_reduction => pick_features[:can_pick] * 0.2
    )
    set_action_progress!(pick_builder, progress_features)
    
    action_values["pick"] = pick_features[:expected_reward]
    
    # Action value for pick
    value_features = Dict{Symbol, Any}(
        :immediate_reward => pick_features[:can_pick] > 0 ? 20.0 : -5.0,  # Pick reward/cost
        :future_value => pick_features[:expected_reward],
        :total_value => pick_features[:expected_reward],
        :risk_penalty => pick_features[:can_pick] > 0 ? 0.0 : 1.0,
        :exploration_bonus => 0.0
    )
    set_action_value!(pick_builder, value_features)
    
    pick_node = GraphNode(:action, "pick", build(pick_builder), Dict())
    action_indices["pick"] = add_regular_node!(pick_node)
    
    # Place action(s)
    for slot in 1:pomdp.max_capacity
        action_name = "place_$slot"
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :action node '$action_name'")
        end
        place_builder = RearrangeNodeFeatureBuilder()
        set_node_type!(place_builder, :action)
        set_action_type!(place_builder, :place)
        
        place_features = compute_comprehensive_place_features(
            robot_pos,
            robot_orientation,
            belief.goal_positions,
            belief.robot_state.held_objects,
            belief.obstacles,
            grid_size
        )
        set_place_features!(place_builder, place_features)
        
        validity_features = Dict{Symbol, Any}(
            :is_valid => place_features[:can_place],
            :obstacle_free => place_features[:placement_valid],
            :in_bounds => 1.0,
            :precondition_satisfied => place_features[:can_place],
            :action_enabled => 1.0
        )
        set_action_validity!(place_builder, validity_features)
        
        # Action progress for place
        progress_features = Dict{Symbol, Any}(
            :goal_progress => place_features[:can_place] * place_features[:at_goal_position],
            :exploration_progress => 0.0,
            :rearrangement_progress => place_features[:can_place] * 1.0,  # Placing is key progress
            :distance_reduction => 0.0,
            :uncertainty_reduction => place_features[:can_place] * 0.5
        )
        set_action_progress!(place_builder, progress_features)
        
        action_values[action_name] = place_features[:expected_reward]
        
        # Action value for place
        value_features = Dict{Symbol, Any}(
            :immediate_reward => place_features[:can_place] > 0 && place_features[:at_goal_position] > 0 ? 100.0 : -5.0,
            :future_value => place_features[:expected_reward],
            :total_value => place_features[:expected_reward],
            :risk_penalty => place_features[:can_place] > 0 ? 0.0 : 1.0,
            :exploration_bonus => 0.0
        )
        set_action_value!(place_builder, value_features)
        
        place_node = GraphNode(:action, action_name, build(place_builder), Dict())
        action_indices[action_name] = add_regular_node!(place_node)
    end
    
    # Rotation actions (if directional sensor)
    if pomdp.sensor_type != :proximity
        for (action_name, action_symbol) in [("rotate_left", :rotate_left), 
                                              ("rotate_right", :rotate_right)]
            if DEBUG_GRAPH_CONSTRUCTION >= 1
                println("  Creating :action node '$action_name'")
            end
            rotate_builder = RearrangeNodeFeatureBuilder()
            set_node_type!(rotate_builder, :action)
            set_action_type!(rotate_builder, action_symbol)
            
            rotate_features = compute_comprehensive_rotate_features(
                robot_pos,
                robot_orientation,
                action_symbol,
                belief.object_distributions,
                belief.goal_positions,
                belief.robot_state.held_objects,
                pomdp.n_orientations
            )
            set_rotate_features!(rotate_builder, rotate_features)
            
            validity_features = Dict{Symbol, Any}(
                :is_valid => 1.0,
                :obstacle_free => 1.0,
                :in_bounds => 1.0,
                :precondition_satisfied => 1.0,
                :action_enabled => 1.0
            )
            set_action_validity!(rotate_builder, validity_features)
            
            # Action progress for rotate
            progress_features = Dict{Symbol, Any}(
                :goal_progress => rotate_features[:will_face_goal] * 0.2,
                :exploration_progress => 0.0,
                :rearrangement_progress => rotate_features[:will_face_goal] * 0.1,
                :distance_reduction => 0.0,
                :uncertainty_reduction => rotate_features[:will_face_object] * 0.1
            )
            set_action_progress!(rotate_builder, progress_features)
            
            action_values[action_name] = rotate_features[:rotation_value]
            
            # Action value for rotate
            value_features = Dict{Symbol, Any}(
                :immediate_reward => -1.0,  # Rotate cost
                :future_value => rotate_features[:rotation_value],
                :total_value => rotate_features[:rotation_value] - 1.0,
                :risk_penalty => 0.0,
                :exploration_bonus => rotate_features[:will_face_object] * 0.1
            )
            set_action_value!(rotate_builder, value_features)
            
            rotate_node = GraphNode(:action, action_name, build(rotate_builder), Dict())
            action_indices[action_name] = add_regular_node!(rotate_node)
        end
    end
    
    # ============= CREATE PREDICATE NODES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [4] Creating Predicate Nodes ---")
    end
    
    # At-location predicates for objects
    for (objid, dist) in belief.object_distributions
        for (pos, prob) in dist
            if prob >= BELIEF_SUPPORT_THRESHOLD
                pred_builder = RearrangeNodeFeatureBuilder()
                set_node_type!(pred_builder, :predicate)
                set_predicate_type!(pred_builder, :at_location)
                set_belief!(pred_builder, prob, compute_entropy(prob))
                
                # Position for the predicate
                norm_pos = normalize ? (pos[1]/grid_size[1], pos[2]/grid_size[2]) : 
                                      (Float64(pos[1]), Float64(pos[2]))
                set_position!(pred_builder, norm_pos)
                
                # Predicate instance features
                pred_instance = Dict{Symbol, Any}(
                    :is_instance => 1.0,
                    :confidence => prob,
                    :support_level => prob > 0.5 ? 1.0 : prob * 2.0,
                    :truth_value => prob > 0.9 ? 1.0 : 0.0,
                    :uncertainty => 1.0 - prob
                )
                set_predicate_instance!(pred_builder, pred_instance)
                
                # Belief discretization
                belief_disc = Dict{Symbol, Any}(
                    :belief_low => prob < 0.3 ? 1.0 : 0.0,
                    :belief_medium => (prob >= 0.3 && prob < 0.7) ? 1.0 : 0.0,
                    :belief_high => (prob >= 0.7 && prob < 0.95) ? 1.0 : 0.0,
                    :belief_certain => prob >= 0.95 ? 1.0 : 0.0,
                    :belief_unknown => prob < 0.1 ? 1.0 : 0.0
                )
                set_belief_discretization!(pred_builder, belief_disc)
                
                # Particle support (simulated based on probability)
                particle_support = Dict{Symbol, Any}(
                    :particle_count => prob,  # Normalized
                    :weight_sum => prob,
                    :weight_variance => prob * (1.0 - prob),
                    :effective_particles => prob > 0.5 ? 1.0 : prob * 2.0,
                    :resampling_needed => prob < 0.3 ? 1.0 : 0.0
                )
                set_particle_support!(pred_builder, particle_support)
                
                pred_name = "at_location_obj$(objid)_$(pos[1])_$(pos[2])"
                pred_node = GraphNode(:predicate, pred_name, build(pred_builder), 
                                      Dict(:objid => objid, :pos => pos, :prob => prob))
                pred_idx = add_regular_node!(pred_node)
                
                # Connect predicate to object
                if haskey(object_indices, objid)
                    add_bidirectional_edge_full!(pred_idx, object_indices[objid], 
                                                :predicate_object, Float64(prob))
                end
                
                # Connect predicate to location
                if haskey(location_indices, pos)
                    add_bidirectional_edge_full!(pred_idx, location_indices[pos], 
                                                :predicate_location, Float64(prob))
                end
            end
        end
    end
    
    # Is-held predicates
    for obj_id in belief.robot_state.held_objects
        pred_builder = RearrangeNodeFeatureBuilder()
        set_node_type!(pred_builder, :predicate)
        set_predicate_type!(pred_builder, :is_held)
        set_belief!(pred_builder, 1.0, 0.0)
        
        # Position is robot position for held objects
        set_position!(pred_builder, norm_robot_pos)
        
        # Predicate instance (certain for held)
        pred_instance = Dict{Symbol, Any}(
            :is_instance => 1.0,
            :confidence => 1.0,
            :support_level => 1.0,
            :truth_value => 1.0,
            :uncertainty => 0.0
        )
        set_predicate_instance!(pred_builder, pred_instance)
        
        # Belief discretization (certain)
        belief_disc = Dict{Symbol, Any}(
            :belief_low => 0.0,
            :belief_medium => 0.0,
            :belief_high => 0.0,
            :belief_certain => 1.0,
            :belief_unknown => 0.0
        )
        set_belief_discretization!(pred_builder, belief_disc)
        
        # Particle support (full support)
        particle_support = Dict{Symbol, Any}(
            :particle_count => 1.0,
            :weight_sum => 1.0,
            :weight_variance => 0.0,
            :effective_particles => 1.0,
            :resampling_needed => 0.0
        )
        set_particle_support!(pred_builder, particle_support)
        
        pred_name = "is_held_obj$obj_id"
        pred_node = GraphNode(:predicate, pred_name, build(pred_builder), 
                              Dict(:objid => obj_id, :held => true))
        pred_idx = add_regular_node!(pred_node)
        
        if haskey(object_indices, obj_id)
            add_bidirectional_edge_full!(pred_idx, object_indices[obj_id], 
                                        :predicate_object, 1.0)
        end
        add_bidirectional_edge_full!(pred_idx, robot_idx, :predicate_object, 1.0)
    end
    
    # At-goal predicates
    for (objid, goal_pos) in belief.goal_positions
        if haskey(belief.object_distributions, objid)
            dist = belief.object_distributions[objid]
            at_goal_prob = get(dist, goal_pos, 0.0)
            
            if at_goal_prob >= BELIEF_SUPPORT_THRESHOLD
                pred_builder = RearrangeNodeFeatureBuilder()
                set_node_type!(pred_builder, :predicate)
                set_predicate_type!(pred_builder, :at_goal)
                set_belief!(pred_builder, at_goal_prob, compute_entropy(at_goal_prob))
                
                # Position is goal position
                norm_goal_pos = normalize ? (goal_pos[1]/grid_size[1], goal_pos[2]/grid_size[2]) : 
                                           (Float64(goal_pos[1]), Float64(goal_pos[2]))
                set_position!(pred_builder, norm_goal_pos)
                
                # Predicate instance
                pred_instance = Dict{Symbol, Any}(
                    :is_instance => 1.0,
                    :confidence => at_goal_prob,
                    :support_level => at_goal_prob,
                    :truth_value => at_goal_prob > 0.9 ? 1.0 : 0.0,
                    :uncertainty => 1.0 - at_goal_prob
                )
                set_predicate_instance!(pred_builder, pred_instance)
                
                # Belief discretization
                belief_disc = Dict{Symbol, Any}(
                    :belief_low => at_goal_prob < 0.3 ? 1.0 : 0.0,
                    :belief_medium => (at_goal_prob >= 0.3 && at_goal_prob < 0.7) ? 1.0 : 0.0,
                    :belief_high => (at_goal_prob >= 0.7 && at_goal_prob < 0.95) ? 1.0 : 0.0,
                    :belief_certain => at_goal_prob >= 0.95 ? 1.0 : 0.0,
                    :belief_unknown => 0.0
                )
                set_belief_discretization!(pred_builder, belief_disc)
                
                # Particle support
                particle_support = Dict{Symbol, Any}(
                    :particle_count => at_goal_prob,
                    :weight_sum => at_goal_prob,
                    :weight_variance => at_goal_prob * (1.0 - at_goal_prob),
                    :effective_particles => at_goal_prob,
                    :resampling_needed => 0.0
                )
                set_particle_support!(pred_builder, particle_support)
                
                pred_name = "at_goal_obj$objid"
                pred_node = GraphNode(:predicate, pred_name, build(pred_builder), 
                                      Dict(:objid => objid, :at_goal => true, :prob => at_goal_prob))
                pred_idx = add_regular_node!(pred_node)
                
                if haskey(object_indices, objid)
                    add_bidirectional_edge_full!(pred_idx, object_indices[objid], 
                                                :predicate_object, Float64(at_goal_prob))
                end
                if haskey(goal_indices, objid)
                    add_bidirectional_edge_full!(pred_idx, goal_indices[objid], 
                                                :goal_object, Float64(at_goal_prob))
                end
            end
        end
    end
    
    # ============= UPDATE ACTION COMPARISON FEATURES =============
    # Now that all action values are computed, update comparison features
    if !isempty(action_values)
        max_value = maximum(values(action_values))
        min_value = minimum(values(action_values))
        mean_value = mean(values(action_values))
        std_value = length(action_values) > 1 ? std(values(action_values)) : 1.0
        
        sorted_actions = sort(collect(action_values), by=x->x[2], rev=true)
        
        for (rank, (action_name, value)) in enumerate(sorted_actions)
            if haskey(action_indices, action_name)
                node_idx = action_indices[action_name]
                
                # Update action comparison features (106:110)
                regular_nodes[node_idx].features[106] = (value == max_value) ? 1.0 : 0.0  # is_best_action
                regular_nodes[node_idx].features[107] = max_value > min_value ? (value - min_value) / (max_value - min_value) : 0.5  # relative_value
                regular_nodes[node_idx].features[108] = 1.0 - (rank - 1) / length(action_values)  # value_rank (normalized)
                regular_nodes[node_idx].features[109] = value > mean_value ? 1.0 : 0.0  # above_mean_value
                regular_nodes[node_idx].features[110] = std_value > 0 ? (value - mean_value) / std_value : 0.0  # value_zscore
            end
        end
    end
    
    # ============= CREATE EDGES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [5] Creating Edges ---")
    end
    
    # Action-Robot edges
    for (action_name, action_idx) in action_indices
        add_bidirectional_edge_full!(action_idx, robot_idx, :action_object, 1.0)
    end
    
    # Object-Goal edges
    for (objid, goal_idx) in goal_indices
        if haskey(object_indices, objid)
            dist = compute_distance(robot_pos, belief.goal_positions[objid])
            max_dist = sqrt(grid_size[1]^2 + grid_size[2]^2)
            add_bidirectional_edge_full!(object_indices[objid], goal_idx, :object_goal, 
                                        1.0 / (1.0 + dist/max_dist))
        end
    end
    
    # Location-Obstacle edges
    for (i, obs) in enumerate(belief.obstacles)
        if haskey(location_indices, obs.pose)
            add_bidirectional_edge_full!(location_indices[obs.pose], obstacle_indices[i], 
                                        :location_obstacle, 1.0)
        end
    end
    
    # ============= CREATE GLOBAL NODE =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [6] Creating Global Node ---")
    end
    
    global_features = zeros(REARRANGE_FEATURES[:global_features])
    
    # Compute global statistics
    n_objects = K
    n_at_goal = sum(1 for (objid, dist) in belief.object_distributions 
                   if haskey(belief.goal_positions, objid) && 
                      get(dist, belief.goal_positions[objid], 0.0) > 0.9)
    n_held = length(belief.robot_state.held_objects)
    n_remaining = n_objects - n_at_goal
    completion_ratio = n_at_goal / n_objects
    
    avg_goal_dist = 0.0
    min_obj_dist = Inf
    for (objid, dist) in belief.object_distributions
        if objid ∉ belief.robot_state.held_objects && !isempty(dist)
            most_likely_pos = argmax(dist)
            d = compute_distance(robot_pos, most_likely_pos)
            min_obj_dist = min(min_obj_dist, d)
            
            if haskey(belief.goal_positions, objid)
                avg_goal_dist += compute_distance(most_likely_pos, belief.goal_positions[objid])
            end
        end
    end
    avg_goal_dist /= max(n_remaining, 1)
    
    # Set global features
    global_features[1] = Float64(n_objects)
    global_features[2] = Float64(n_at_goal)
    global_features[3] = Float64(n_held)
    global_features[4] = Float64(n_remaining)
    global_features[5] = completion_ratio
    global_features[6] = avg_goal_dist / sqrt(grid_size[1]^2 + grid_size[2]^2)
    global_features[7] = min_obj_dist < Inf ? min_obj_dist / sqrt(grid_size[1]^2 + grid_size[2]^2) : 1.0
    global_features[8] = Float64(n_held) / pomdp.max_capacity
    global_features[9] = isempty(belief.robot_state.held_objects) ? 1.0 : 0.0  # Phase picking
    global_features[10] = !isempty(belief.robot_state.held_objects) ? 1.0 : 0.0  # Phase placing
    
    # Robot position
    global_features[31] = robot_pos[1] / grid_size[1]
    global_features[32] = robot_pos[2] / grid_size[2]
    global_features[33] = Float64(robot_orientation) / pomdp.n_orientations
    
    global_node = GraphNode(
        :global,
        "global",
        global_features,
        Dict()
    )
    
    # Create metadata
    metadata = Dict{Symbol, Any}(
        :grid_size => grid_size,
        :num_objects => K,
        :num_at_goal => n_at_goal,
        :num_held => n_held,
        :robot_position => robot_pos,
        :robot_orientation => robot_orientation,
        :sensor_range => belief.sensor_range,
        :num_obstacles => length(belief.obstacles)
    )
    
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n" * "="^80)
        println("GRAPH CONSTRUCTION COMPLETE")
        println("  Total Nodes: $(length(regular_nodes))")
        println("  Total Edges: $(length(edges))")
        println("  Metadata: $metadata")
        println("="^80 * "\n")
    end

    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

# ========================= GNN CONVERSION =========================

function hetero_belief_graph_to_gnn_explicit(graph::HeteroBeliefGraph)
    # This function converts the graph to the format expected by the GNN
    # Implementation depends on your specific GNN framework
    
    n_nodes = length(graph.nodes)
    n_edges = length(graph.edges)
    
    # Node features matrix
    node_features = zeros(REARRANGE_FEATURES[:node_features], n_nodes)
    for (i, node) in enumerate(graph.nodes)
        node_features[:, i] = node.features
    end
    
    # Edge indices and features
    edge_src = zeros(Int, n_edges)
    edge_dst = zeros(Int, n_edges)
    edge_features = zeros(REARRANGE_FEATURES[:edge_features], n_edges)
    
    for (i, edge) in enumerate(graph.edges)
        edge_src[i] = edge.src
        edge_dst[i] = edge.dst
        edge_features[:, i] = edge.features
    end
    
    # Global features
    global_features = graph.global_node.features
    
    return Dict(
        :node_features => node_features,
        :edge_src => edge_src,
        :edge_dst => edge_dst,
        :edge_features => edge_features,
        :global_features => global_features,
        :n_nodes => n_nodes,
        :n_edges => n_edges,
        :metadata => graph.metadata
    )
end

# ========================= ROLLOUT AND HEURISTIC FUNCTIONS =========================

function rearrange_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    
    particles = try
        ParticleFilters.particles(b)
    catch
        [rand(initialstate(pomdp))]
    end
    
    if isempty(particles)
        return 0.0
    end
    
    s = rand(particles)
    value = 0.0
    discount = 1.0
    
    for step in 1:min(d, 50)
        robot_x = s.robot_state.pose[1]
        robot_y = s.robot_state.pose[2]
        robot_pos = MOSPos2D(robot_x, robot_y)
        held_objects = s.robot_state.held_objects
        grid_x, grid_y = pomdp.map_size
        
        # Determine action using greedy heuristic
        a = if !isempty(held_objects)
            # Holding object - move toward goal and place
            held_id = held_objects[1]
            goal_pos = nothing
            for obj in pomdp.target_objects
                if obj.objid == held_id
                    goal_pos = obj.goal_pose
                    break
                end
            end
            
            if goal_pos !== nothing
                dist = manhattan_distance(robot_pos, goal_pos)
                if dist == 1
                    PLACE_ACTION(1)  # Place at goal
                else
                    select_movement_toward(robot_pos, goal_pos, grid_x, grid_y)
                end
            else
                select_random_valid_move(robot_x, robot_y, grid_x, grid_y)
            end
        else
            # Not holding - find nearest object
            min_dist = Inf
            nearest_pos = nothing
            
            for obj in s.object_states
                if obj.pose != obj.goal_pose && obj.objid ∉ held_objects
                    dist = manhattan_distance(robot_pos, obj.pose)
                    if dist < min_dist
                        min_dist = dist
                        nearest_pos = obj.pose
                    end
                end
            end
            
            if nearest_pos !== nothing
                if min_dist == 1
                    PICK  # Pick the object
                else
                    select_movement_toward(robot_pos, nearest_pos, grid_x, grid_y)
                end
            else
                LOOK  # All done or exploring
            end
        end
        
        # Execute action
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        value += discount * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        discount *= pomdp.discount_factor
    end
    
    return value
end

function select_movement_toward(robot_pos::MOSPos2D, target_pos::MOSPos2D, 
                               grid_x::Int, grid_y::Int)
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    if abs(dx) >= abs(dy)
        if dx > 0 && robot_pos[1] < grid_x
            return MOVE_EAST
        elseif dx < 0 && robot_pos[1] > 1
            return MOVE_WEST
        elseif dy > 0 && robot_pos[2] < grid_y
            return MOVE_SOUTH
        elseif dy < 0 && robot_pos[2] > 1
            return MOVE_NORTH
        end
    else
        if dy > 0 && robot_pos[2] < grid_y
            return MOVE_SOUTH
        elseif dy < 0 && robot_pos[2] > 1
            return MOVE_NORTH
        elseif dx > 0 && robot_pos[1] < grid_x
            return MOVE_EAST
        elseif dx < 0 && robot_pos[1] > 1
            return MOVE_WEST
        end
    end
    
    return select_random_valid_move(Int(robot_pos[1]), Int(robot_pos[2]), grid_x, grid_y)
end

function select_random_valid_move(robot_x::Int, robot_y::Int, grid_x::Int, grid_y::Int)
    valid_moves = Int[]
    
    if robot_x < grid_x
        push!(valid_moves, MOVE_EAST)
    end
    if robot_x > 1
        push!(valid_moves, MOVE_WEST)
    end
    if robot_y < grid_y
        push!(valid_moves, MOVE_SOUTH)
    end
    if robot_y > 1
        push!(valid_moves, MOVE_NORTH)
    end
    
    if !isempty(valid_moves)
        return rand(valid_moves)
    else
        return LOOK
    end
end

function rearrange_default_action(bmdp, b)
    pomdp = bmdp.pomdp
    
    particles = try
        ParticleFilters.particles(b)
    catch
        []
    end
    
    if isempty(particles)
        return rand(1:4)  # Random movement
    end
    
    robot_state = particles[1].robot_state
    robot_x = robot_state.pose[1]
    robot_y = robot_state.pose[2]
    robot_pos = MOSPos2D(robot_x, robot_y)
    held_objects = robot_state.held_objects
    grid_x, grid_y = pomdp.map_size
    
    if !isempty(held_objects)
        # Holding object - move toward goal
        held_id = held_objects[1]
        for obj in pomdp.target_objects
            if obj.objid == held_id
                return select_movement_toward(robot_pos, obj.goal_pose, grid_x, grid_y)
            end
        end
    else
        # Not holding - look or move randomly
        if rand() < 0.3
            return LOOK
        else
            return select_random_valid_move(robot_x, robot_y, grid_x, grid_y)
        end
    end
    
    return rand(1:4)
end

# Export main functions
export create_rearrange_graph_converter, rearrange_graph_converter
export rearrange_rollout, rearrange_default_action
export RearrangeUnifiedBelief, RearrangeNodeFeatureBuilder, RearrangeEdgeFeatureBuilder
export REARRANGE_FEATURES, REARRANGE_FEATURE_RANGES, REARRANGE_EDGE_FEATURE_RANGES