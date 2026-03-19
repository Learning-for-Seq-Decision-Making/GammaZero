# mos_graph_conversion.jl
# Graph conversion for Multi-Object Search domain with COMPLETE feature population
# FIXES:
# 1. Location nodes now created for ALL plausible positions (including robot position if it has object probability)
# 2. Verified location nodes have NO probability features - only position

using MultiObjectSearch
using ParticleFilters
using ParticleBeliefs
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

const MOS_FEATURES = Dict(
    :node_features => 120,   # Total node features
    :edge_features => 50,    # Total edge features  
   :global_features => 120,  # Total global features
)

const MOS_FEATURE_RANGES = Dict(
    # Base features (1-25)
    :node_type => 1:6,
    :action_type => 7:13,
    :object_type => 14:17,
    :predicate_type => 18:20,
    :location_indicator => 21:21,
    :goal_type => 22:23,
    :position => 24:25,
    
    # Belief and observation features (26-35)
    :belief => 26:27,
    :visibility => 28:28,
    :found_status => 29:29,
    :sensor_coverage => 30:31,
    :observation_quality => 32:35,
    
   # Action-specific features (36-85)
    :movement_features => 36:45,
    :look_features => 46:55,
    :find_features => 56:65,
    :action_validity => 66:70,
    :action_progress => 71:75,
    :action_value => 76:80,
    :action_comparison => 81:85,
    
    # Predicate and belief discretization (86-100)
    :predicate_instance => 86:90,
    :belief_discretization => 91:95,
    :particle_support => 96:100,
    
    # Domain-specific features (101-120)
    :mos_specific => 101:110,
    :temporal_features => 111:115,
   :reserved => 116:120,
)

const MOS_EDGE_FEATURE_RANGES = Dict(
    # Base edge types (1-15)
    :edge_type => 1:10,
    :argument_position => 11:12,
    :edge_weight => 13:13,
    :spatial_distance => 14:14,
    :visibility_status => 15:15,
    
    # Action-object relationships (16-25)
    :action_object_features => 16:25,
    
    # Predicate relationships (26-35)
    :predicate_features => 26:35,
    
    # Particle support (36-40)
    :particle_support => 36:40,
    
   # Precondition features (41-45)
    :precondition => 41:45,
    
    # Global context (46-50)
    :global_context => 46:50,
)

# ========================= DATA STRUCTURES =========================

struct MOSUnifiedBelief{K}
    robot_state::RobotState
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}}
    grid_size::Tuple{Int, Int}
    sensor_range::Float64
    obstacles::Vector{ObjectState}
    num_objects::Int
end

# ========================= NODE FEATURE BUILDER =========================

mutable struct MOSNodeFeatureBuilder
    features::Vector{Float64}
    
    function MOSNodeFeatureBuilder()
        new(zeros(MOS_FEATURES[:node_features]))
    end
end

# Helper for debug logging
function _log_set_feature(idx, name, val)
    if DEBUG_GRAPH_CONSTRUCTION >= 2 && DEBUG_FEATURE_NAMES
        println("      > Set feature [$idx] ($name) = $val")
    end
end

function set_node_type!(builder::MOSNodeFeatureBuilder, node_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_node_type! = $node_type")
    end
    idx_range = MOS_FEATURE_RANGES[:node_type]
    builder.features[idx_range] .= 0.0
    
    if node_type == :action
        builder.features[1] = 1.0
    elseif node_type == :object
        builder.features[2] = 1.0
    elseif node_type == :predicate
        builder.features[3] = 1.0
    elseif node_type == :location
        builder.features[4] = 1.0
    elseif node_type == :goal
       builder.features[5] = 1.0
    elseif node_type == :obstacle
        builder.features[6] = 1.0
    end
    return builder
end

function set_action_type!(builder::MOSNodeFeatureBuilder, action_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_type! = $action_type")
    end
    idx_range = MOS_FEATURE_RANGES[:action_type]
    builder.features[idx_range] .= 0.0
    
    if action_type == :move_north
        builder.features[7] = 1.0
    elseif action_type == :move_south
        builder.features[8] = 1.0
    elseif action_type == :move_east
        builder.features[9] = 1.0
    elseif action_type == :move_west
        builder.features[10] = 1.0
    elseif action_type == :look
        builder.features[11] = 1.0
    elseif action_type == :find
        builder.features[12] = 1.0
    elseif action_type == :generic_move
        builder.features[13] = 1.0
    end
   return builder
end

function set_object_type!(builder::MOSNodeFeatureBuilder, object_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_object_type! = $object_type")
    end
    idx_range = MOS_FEATURE_RANGES[:object_type]
    builder.features[idx_range] .= 0.0
    
    if object_type == :robot
        builder.features[14] = 1.0
    elseif object_type == :target
        builder.features[15] = 1.0
    elseif object_type == :obstacle
        builder.features[16] = 1.0
    elseif object_type == :unknown
        builder.features[17] = 1.0
    end
    return builder
end

function set_predicate_type!(builder::MOSNodeFeatureBuilder, predicate_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_predicate_type! = $predicate_type")
    end
    idx_range = MOS_FEATURE_RANGES[:predicate_type]
    builder.features[idx_range] .= 0.0
    
    if predicate_type == :at_location
        builder.features[18] = 1.0
    elseif predicate_type == :at_robot
        builder.features[19] = 1.0
    elseif predicate_type == :other
        builder.features[20] = 1.0
    end
    return builder
end

function set_position!(builder::MOSNodeFeatureBuilder, position::Tuple{Float64, Float64})
    builder.features[24] = position[1]
    builder.features[25] = position[2]
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(24, "position_x", position[1])
        _log_set_feature(25, "position_y", position[2])
    end
    return builder
end

function set_belief!(builder::MOSNodeFeatureBuilder, belief_prob::Float64, belief_entropy::Float64)
    builder.features[26] = clamp(belief_prob, 0.0, 1.0)
    builder.features[27] = clamp(belief_entropy, 0.0, 1.0)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(26, "belief_prob", builder.features[26])
        _log_set_feature(27, "belief_entropy", builder.features[27])
    end
   return builder
end

function set_visibility!(builder::MOSNodeFeatureBuilder, is_visible::Bool)
    builder.features[28] = is_visible ? 1.0 : 0.0
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(28, "is_visible", builder.features[28])
    end
    return builder
end

function set_found_status!(builder::MOSNodeFeatureBuilder, is_found::Bool)
    builder.features[29] = is_found ? 1.0 : 0.0
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(29, "is_found", builder.features[29])
    end
    return builder
end

function set_sensor_coverage!(builder::MOSNodeFeatureBuilder, coverage::Float64, quality::Float64)
    builder.features[30] = clamp(coverage, 0.0, 1.0)
    builder.features[31] = clamp(quality, 0.0, 1.0)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_feature(30, "sensor_coverage", builder.features[30])
        _log_set_feature(31, "sensor_quality", builder.features[31])
    end
    return builder
end

function set_observation_quality!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
       println("    [DEBUG] set_observation_quality! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:observation_quality] # 32:35

    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(32, "detection_probability", get(features, :detection_probability, 0.0))
    set_and_log(33, "false_positive_rate", get(features, :false_positive_rate, 0.0))
    set_and_log(34, "observation_noise", get(features, :observation_noise, 0.0))
    set_and_log(35, "sensor_reliability", get(features, :sensor_reliability, 1.0))
    return builder
end

function set_movement_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
       println("    [DEBUG] set_movement_features! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:movement_features] # 36:45
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(36, "is_valid", get(features, :is_valid, 0.0))
    set_and_log(37, "distance_to_nearest_target", get(features, :distance_to_nearest_target, 0.0))
    set_and_log(38, "progress_to_nearest", get(features, :progress_to_nearest, 0.0))
    set_and_log(39, "exploration_value", get(features, :exploration_value, 0.0))
    set_and_log(40, "is_blocked", get(features, :is_blocked, 0.0))
    
    # Direction scores
    for i in 1:5
        key = Symbol("direction_score_$i")
        val = get(features, key, 0.0)
        set_and_log(40 + i, String(key), val)
    end
    return builder
end

function set_look_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_look_features! called with:")
        isempty(features) && println("      > (Empty features dict)")
       for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:look_features] # 46:55
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(46, "can_look", get(features, :can_look, 0.0))
    set_and_log(47, "expected_observations", get(features, :expected_observations, 0.0))
    set_and_log(48, "info_gain", get(features, :info_gain, 0.0))
    set_and_log(49, "coverage_area", get(features, :coverage_area, 0.0))
    set_and_log(50, "uncertainty_in_range", get(features, :uncertainty_in_range, 0.0))
    
    # Object visibility scores
    for i in 1:5
        key = Symbol("object_visibility_$i")
        val = get(features, key, 0.0)
        set_and_log(50 + i, String(key), val)
    end
    return builder
end

function set_find_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_find_features! called with:")
        isempty(features) && println("      > (Empty features dict)")
       for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:find_features] # 56:65
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(56, "can_find", get(features, :can_find, 0.0))
    set_and_log(57, "objects_in_range", get(features, :objects_in_range, 0.0))
    set_and_log(58, "find_probability", get(features, :find_probability, 0.0))
    set_and_log(59, "expected_reward", get(features, :expected_reward, 0.0))
    set_and_log(60, "precondition_met", get(features, :precondition_met, 0.0))
    
    #  Object probabilities
    for i in 1:5
        key = Symbol("object_probability_$i")
        val = get(features, key, 0.0)
        set_and_log(60 + i, String(key), val)
    end
    return builder
end

function set_action_validity!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_validity! called with:")
        isempty(features) && println("      > (Empty features dict)")
       for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:action_validity] # 66:70
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(66, "is_valid", get(features, :is_valid, 0.0))
    set_and_log(67, "obstacle_free", get(features, :obstacle_free, 0.0))
    set_and_log(68, "in_bounds", get(features, :in_bounds, 0.0))
    set_and_log(69, "precondition_satisfied", get(features, :precondition_satisfied, 0.0))
    set_and_log(70, "action_enabled", get(features, :action_enabled, 1.0))
    return builder
end

function set_action_progress!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
   if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_progress! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:action_progress] # 71:75
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(71, "goal_progress", get(features, :goal_progress, 0.0))
    set_and_log(72, "exploration_progress", get(features, :exploration_progress, 0.0))
    set_and_log(73, "collection_progress", get(features, :collection_progress, 0.0))
    set_and_log(74, "distance_reduction", get(features, :distance_reduction, 0.0))
    set_and_log(75, "uncertainty_reduction", get(features, :uncertainty_reduction, 0.0))
    return builder
end

function set_action_value!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
   if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_value! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:action_value] # 76:80
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(76, "immediate_reward", get(features, :immediate_reward, 0.0))
    set_and_log(77, "future_value", get(features, :future_value, 0.0))
    set_and_log(78, "total_value", get(features, :total_value, 0.0))
    set_and_log(79, "risk_penalty", get(features, :risk_penalty, 0.0))
    set_and_log(80, "exploration_bonus", get(features, :exploration_bonus, 0.0))
    return builder
end

function set_action_comparison!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
   if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_comparison! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:action_comparison] # 81:85
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(81, "is_best_action", get(features, :is_best_action, 0.0))
    set_and_log(82, "relative_value", get(features, :relative_value, 0.0))
    set_and_log(83, "value_rank", get(features, :value_rank, 0.0))
    set_and_log(84, "above_mean_value", get(features, :above_mean_value, 0.0))
    set_and_log(85, "value_zscore", get(features, :value_zscore, 0.0))
    return builder
end

function set_predicate_instance!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
   if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_predicate_instance! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:predicate_instance] # 86:90
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(86, "is_instance", get(features, :is_instance, 0.0))
    set_and_log(87, "confidence", get(features, :confidence, 0.0))
    set_and_log(88, "support_level", get(features, :support_level, 0.0))
    set_and_log(89, "truth_value", get(features, :truth_value, 0.0))
    set_and_log(90, "uncertainty", get(features, :uncertainty, 0.0))
    return builder
end

function set_belief_discretization!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
   if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_belief_discretization! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:belief_discretization] # 91:95
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(91, "belief_low", get(features, :belief_low, 0.0))
    set_and_log(92, "belief_medium", get(features, :belief_medium, 0.0))
    set_and_log(93, "belief_high", get(features, :belief_high, 0.0))
    set_and_log(94, "belief_certain", get(features, :belief_certain, 0.0))
    set_and_log(95, "belief_unknown", get(features, :belief_unknown, 0.0))
    return builder
end

function set_particle_support!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
   if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_particle_support! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:particle_support] # 96:100
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    set_and_log(96, "particle_count", get(features, :particle_count, 0.0))
    set_and_log(97, "weight_sum", get(features, :weight_sum, 0.0))
    set_and_log(98, "weight_variance", get(features, :weight_variance, 0.0))
    set_and_log(99, "effective_particles", get(features, :effective_particles, 0.0))
    set_and_log(100, "resampling_needed", get(features, :resampling_needed, 0.0))
    return builder
end

function set_mos_specific!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
   if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_mos_specific! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:mos_specific] # 101:110
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    for i in 1:10
        key = Symbol("mos_feature_$i")
        val = get(features, key, 0.0)
        set_and_log(100 + i, String(key), val)
    end
    
return builder
end

function set_temporal_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_temporal_features! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_FEATURE_RANGES[:temporal_features] # 111:115
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_feature(idx, name, val)
    end

    for i in 1:5
        key = Symbol("temporal_feature_$i")
        val = get(features, key, 0.0)
        set_and_log(110 + i, String(key), val)
    end
    

    return builder
end

function build(builder::MOSNodeFeatureBuilder)
    return copy(builder.features)
end

# ========================= EDGE FEATURE BUILDER =========================

mutable struct MOSEdgeFeatureBuilder
    features::Vector{Float64}
    
    function MOSEdgeFeatureBuilder()
        new(zeros(MOS_FEATURES[:edge_features]))
    end
end

# Helper for debug logging
function _log_set_edge_feature(idx, name, val)
    if DEBUG_GRAPH_CONSTRUCTION >= 2 && DEBUG_FEATURE_NAMES
        println("      > Set *edge* feature [$idx] ($name) = $val")
    end
end

function set_edge_type!(builder::MOSEdgeFeatureBuilder, edge_type::Symbol)
    if DEBUG_GRAPH_CONSTRUCTION >= 2
       println("    [DEBUG] set_edge_type! = $edge_type")
    end
    
    idx_range = MOS_EDGE_FEATURE_RANGES[:edge_type]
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
        # Custom type for object <-> location
        :object_location => 10, # Re-using 10
    )
    
    if haskey(edge_type_map, edge_type)
        builder.features[edge_type_map[edge_type]] = 1.0
    end
    return builder
end

function set_argument_position!(builder::MOSEdgeFeatureBuilder, position::Int)
    idx_range = MOS_EDGE_FEATURE_RANGES[:argument_position]
    builder.features[idx_range] .= 0.0
    if position == 1
        builder.features[11] = 1.0
    elseif position == 2
        builder.features[12] = 1.0
    end
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_edge_feature(11, "arg_pos_1", builder.features[11])
        _log_set_edge_feature(12, "arg_pos_2", builder.features[12])
    end
    return builder
end

function set_edge_weight!(builder::MOSEdgeFeatureBuilder, weight::Float64)
    builder.features[13] = weight
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_edge_feature(13, "edge_weight", weight)
    end
    return builder
end

function set_spatial_distance!(builder::MOSEdgeFeatureBuilder, distance::Float64)
    builder.features[14] = distance
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_edge_feature(14, "spatial_distance", distance)
    end
    return builder
end

function set_visibility_status!(builder::MOSEdgeFeatureBuilder, is_visible::Bool)
    builder.features[15] = is_visible ? 1.0 : 0.0
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        _log_set_edge_feature(15, "visibility_status", builder.features[15])
    end
    return builder
end

function set_action_object_features!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_action_object_features! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_EDGE_FEATURE_RANGES[:action_object_features] # 16:25

    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_edge_feature(idx, name, val)
    end

    for i in 1:10
        key = Symbol("action_obj_$i")
        val = get(features, key, 0.0)
        set_and_log(15 + i, String(key), val)
    end
    return builder
end

function set_predicate_features!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_predicate_features! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_EDGE_FEATURE_RANGES[:predicate_features] # 26:35
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_edge_feature(idx, name, val)
    end

    for i in 1:10
        key = Symbol("predicate_$i")
        val = get(features, key, 0.0)
        set_and_log(25 + i, String(key), val)
    end
    
return builder
end

function set_particle_support_edge!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_particle_support_edge! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_EDGE_FEATURE_RANGES[:particle_support] # 36:40
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_edge_feature(idx, name, val)
    end

    for i in 1:5
        key = Symbol("particle_$i")
        val = get(features, key, 0.0)
        set_and_log(35 + i, String(key), val)
    end
    
return builder
end

function set_precondition_features!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_precondition_features! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_EDGE_FEATURE_RANGES[:precondition] # 41:45
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_edge_feature(idx, name, val)
    end

    for i in 1:5
        key = Symbol("precond_$i")
        val = get(features, key, 0.0)
        set_and_log(40 + i, String(key), val)
    end
    
return builder
end

function set_global_context_edge!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    [DEBUG] set_global_context_edge! called with:")
        isempty(features) && println("      > (Empty features dict)")
        for (k, v) in features; println("      > $k = $v"); end
    end
    
    idx_range = MOS_EDGE_FEATURE_RANGES[:global_context] # 46:50
    
    function set_and_log(idx, name, val)
        builder.features[idx] = val
        _log_set_edge_feature(idx, name, val)
    end

    for i in 1:5
        key = Symbol("global_$i")
        val = get(features, key, 0.0)
        set_and_log(45 + i, String(key), val)
    end
    

    return builder
end

function build(builder::MOSEdgeFeatureBuilder)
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
    # Normalize by log(num_states) if possible, but log(2) is a simpler placeholder
    # A better normalization might be log(length(dist)) or log(grid_width * grid_height)
    max_entropy = log(length(dist))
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

function is_position_valid(pos::MOSPos2D, grid_size::Tuple{Int, Int}, obstacles::Vector{ObjectState})
    
    # Check bounds
    if pos[1] < 1 || pos[1] > grid_size[1] || pos[2] < 1 || pos[2] > grid_size[2]
        return false
    end
    
    # Check obstacles
    for obs in obstacles
        if obs.pose == pos
            return false
        end
    end
    
    return true
end

# ========================= BELIEF ABSTRACTION =========================

function extract_unified_belief(pomdp::MOSPOMDP{K}, b) where K
    # Handle different belief types
    if isa(b, ParticleCollection)
        particles = ParticleFilters.particles(b)
        #weights = ParticleFilters.weights(b)
        weights = ones(length(particles)) / length(particles)
    elseif isa(b, MOSBelief)
        # Factored belief
        return MOSUnifiedBelief{K}(
            b.robot_state,
            Dict(i => b.object_beliefs[i] for i in keys(b.object_beliefs)),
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
        # Return empty belief
        return MOSUnifiedBelief{K}(
            pomdp.robot_init_state,
            Dict{Int, Dict{MOSPos2D, Float64}}(),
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
    
    for obj in pomdp.target_objects
       obj_dist = Dict{MOSPos2D, Float64}()
        
        if obj.objid in robot_state.objects_found
            # Object found - deterministic position
            # Find the pose from the first particle (should be consistent)
            found_pose = particles[1].object_states[obj.objid].pose
            obj_dist[found_pose] = 1.0
   else
            # Aggregate positions from particles
            for (p, w) in zip(particles, weights)
                obj_state = p.object_states[obj.objid]
                if haskey(obj_dist, obj_state.pose)
                    obj_dist[obj_state.pose] += w
           else
                    obj_dist[obj_state.pose] = w
                end
            end
        end
        
        object_distributions[obj.objid] = obj_dist
    end
    
    return MOSUnifiedBelief{K}(
       robot_state,
        object_distributions,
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
    grid_size::Tuple{Int, Int},
    obstacles::Vector{ObjectState},
    found_objects::Set{Int}
)
    new_pos = compute_new_position(robot_pos, action_type, grid_size)
    is_valid = is_position_valid(new_pos, grid_size, obstacles)
    
    # Distance to nearest unfound target
    min_dist = Inf
    for (objid, dist) in object_distributions
        if objid ∉ found_objects && !isempty(dist)
            # Expected position
            exp_pos = argmax(dist)
            d = compute_distance(new_pos, exp_pos)
            min_dist = min(min_dist, d)
       end
    end
    
    # Normalize distance
    norm_dist = min_dist / sqrt(grid_size[1]^2 + grid_size[2]^2)
    
    # Progress metric
    progress = 0.0
    if min_dist < Inf
        old_dist = Inf
        for (objid, dist) in object_distributions
            if objid ∉ found_objects && !isempty(dist)
           exp_pos = argmax(dist)
                d = compute_distance(robot_pos, exp_pos)
                old_dist = min(old_dist, d)
            end
        end
        progress = (old_dist - min_dist) / max(grid_size...)
    end
    
    # Exploration value
   exploration_value = 0.0
    for (objid, dist) in object_distributions
        if objid ∉ found_objects && !isempty(dist)
            entropy = compute_distribution_entropy(dist)
            if haskey(dist, new_pos)
                exploration_value += entropy * dist[new_pos]
            end
        end
    end
    
   # Direction scores (for the 5 direction features)
    direction_scores = Dict{Symbol, Float64}()
    for i in 1:5
        direction_scores[Symbol("direction_score_$i")] = 0.0
    end
    
    # Set the appropriate direction score
    if action_type == :move_north
        direction_scores[:direction_score_1] = progress
    elseif action_type == :move_south
        direction_scores[:direction_score_2] = progress
    elseif action_type == :move_east
       direction_scores[:direction_score_3] = progress
    elseif action_type == :move_west
        direction_scores[:direction_score_4] = progress
    end
    direction_scores[:direction_score_5] = exploration_value
    
    return merge(Dict{Symbol, Any}(
        :is_valid => is_valid ? 1.0 : 0.0,
        :distance_to_nearest_target => 1.0 / (1.0 + norm_dist),
        :progress_to_nearest => clamp(progress, -1.0, 1.0),
        :exploration_value => clamp(exploration_value, 0.0, 1.0),
        :is_blocked => is_valid ? 0.0 : 1.0
    ), direction_scores)
end

function compute_comprehensive_look_features(
    robot_pos::MOSPos2D,
    camera_direction::Union{Nothing, Symbol},
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}},
    sensor_range::Float64,
    found_objects::Set{Int},
    grid_size::Tuple{Int, Int}
)
    can_look = camera_direction !== :look
    
    # Count expected observations
    expected_obs = 0.0
    info_gain = 0.0
    uncertainty_in_range = 0.0
    
    object_visibilities = Dict{Symbol, Float64}()
    for i in 1:5
        object_visibilities[Symbol("object_visibility_$i")]  = 0.0
    end
    
    obj_counter = 1
    for (objid, dist) in object_distributions
        if objid ∉ found_objects
            visibility = 0.0
            for (pos, prob) in dist
                if is_position_visible(robot_pos, pos, sensor_range)
               visibility += prob
                    expected_obs += prob
                    entropy = compute_entropy(prob) # This might be wrong, should be distribution entropy
                    # Let's use distribution entropy
               dist_entropy = compute_distribution_entropy(dist)
                    info_gain += prob * dist_entropy # Info gain is reduction in entropy
                    uncertainty_in_range += dist_entropy
                end
            end
            
           if obj_counter <= 5
                object_visibilities[Symbol("object_visibility_$obj_counter")] = visibility
                obj_counter += 1
            end
        end
    end
    
    # Normalize values
    max_objects = length(object_distributions) - length(found_objects)
    if max_objects > 0
       expected_obs /= max_objects
        info_gain /= max_objects
        uncertainty_in_range /= max_objects
    end
    
    # Coverage area (normalized)
    coverage_area = min(pi * sensor_range^2 / (grid_size[1] * grid_size[2]), 1.0)
    
    return merge(Dict{Symbol, Any}(
        :can_look => can_look ? 1.0 : 0.0,
        :expected_observations => clamp(expected_obs, 0.0, 1.0),
        :info_gain => clamp(info_gain, 0.0, 1.0),
        :coverage_area => coverage_area,
        :uncertainty_in_range => clamp(uncertainty_in_range, 0.0, 1.0)
    ), object_visibilities)
end

function compute_comprehensive_find_features(
    robot_pos::MOSPos2D,
    camera_direction::Union{Nothing, Symbol},
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}},
    sensor_range::Float64,
    found_objects::Set{Int},
    find_reward::Float64
)
    can_find = camera_direction == :look
    
    objects_in_range = 0.0
   find_probability = 0.0
    expected_reward = 0.0
    
    object_probabilities = Dict{Symbol, Float64}()
    for i in 1:5
        object_probabilities[Symbol("object_probability_$i")] = 0.0
    end
    
    obj_counter = 1
    for (objid, dist) in object_distributions
        if objid ∉ found_objects
            prob_in_range = 0.0
            for (pos, prob) in dist
                if is_position_visible(robot_pos, pos, sensor_range)
                    prob_in_range += prob
                end
            end
            
            objects_in_range += prob_in_range
           find_probability = max(find_probability, prob_in_range)
            expected_reward += prob_in_range * find_reward
            
            if obj_counter <= 5
                object_probabilities[Symbol("object_probability_$obj_counter")] = prob_in_range
                obj_counter += 1
       end
        end
    end
    
    # Normalize
    max_objects = length(object_distributions) - length(found_objects)
    if max_objects > 0
        objects_in_range /= max_objects
    end
    
    # Normalize expected reward
    max_reward = find_reward * max(1, max_objects) # Avoid div by zero
    if max_reward > 0
        expected_reward /= max_reward
    end
   
    return merge(Dict{Symbol, Any}(
        :can_find => can_find ? 1.0 : 0.0,
        :objects_in_range => clamp(objects_in_range, 0.0, 1.0),
        :find_probability => clamp(find_probability, 0.0, 1.0),
        :expected_reward => clamp(expected_reward, 0.0, 1.0),
        :precondition_met => can_find ? 1.0 : 0.0
    ), object_probabilities)
end

# ========================= MAIN CONVERSION FUNCTION =========================

function create_mos_graph_converter(pomdp::MOSPOMDP{K}) where K
    return function(b)
        return mos_graph_converter(b, pomdp)
    end
end

function mos_graph_converter(b, pomdp::MOSPOMDP{K}) where K
    # Extract unified belief representation
    unified_belief = extract_unified_belief(pomdp, b)
    
    # Convert to graph
    graph = mos_belief_to_graph_comprehensive(unified_belief, pomdp)
    
    # Convert to GNN format
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)

    return gnn_graph
end

function mos_belief_to_graph_comprehensive(belief::MOSUnifiedBelief{K}, pomdp::MOSPOMDP{K}) where K
   
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n" * "="^80)
        println("STARTING GRAPH CONSTRUCTION (mos_belief_to_graph_comprehensive)")
        println("  Robot at: $(belief.robot_state.pose)")
        println("  Objects found: $(belief.robot_state.objects_found)")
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

    # Helper function to add bidirectional edges with features
    function add_bidirectional_edge_full!(src_idx::Int, dst_idx::Int, edge_type::Symbol, 
                                          weight::Float64 = 1.0, extra_features::Dict = Dict())
        
        if DEBUG_GRAPH_CONSTRUCTION >= 2
           src_name = regular_nodes[src_idx].name
            dst_name = regular_nodes[dst_idx].name
            println("  Adding edge: $src_name -> $dst_name (type: $edge_type, weight: $weight)")
            if !isempty(extra_features)
                println("    Extra features: $extra_features")
            end
        end

       # Forward edge
        forward_builder = MOSEdgeFeatureBuilder()
        set_edge_type!(forward_builder, edge_type)
        set_edge_weight!(forward_builder, weight)
        
        # Add any extra features
        if haskey(extra_features, :distance)
            set_spatial_distance!(forward_builder, extra_features[:distance])
        end
        if haskey(extra_features, :visible)
           set_visibility_status!(forward_builder, extra_features[:visible])
        end
        if haskey(extra_features, :argument_position)
            set_argument_position!(forward_builder, extra_features[:argument_position])
        end
        
        # Call the dict-based setters
        set_action_object_features!(forward_builder, get(extra_features, :action_object, Dict{Symbol, Any}()))
       set_predicate_features!(forward_builder, get(extra_features, :predicate, Dict{Symbol, Any}()))
        set_particle_support_edge!(forward_builder, get(extra_features, :particle_support, Dict{Symbol, Any}()))

        forward_features = build(forward_builder)
        push!(edges, GraphEdgeWithFeatures(src_idx, dst_idx, edge_type, weight, forward_features))
        
        # Reverse edge
        reverse_type = get_reverse_edge_type(edge_type)
        if DEBUG_GRAPH_CONSTRUCTION >= 2
            println("  Adding edge: $dst_name -> $src_name (type: $reverse_type, weight: $weight)")
        end
        reverse_builder = MOSEdgeFeatureBuilder()
        set_edge_type!(reverse_builder, reverse_type)
        set_edge_weight!(reverse_builder, weight)
        
        if haskey(extra_features, :distance)
            set_spatial_distance!(reverse_builder, extra_features[:distance])
        end
        if haskey(extra_features, :visible)
           set_visibility_status!(reverse_builder, extra_features[:visible])
        end
        
        # Add reverse dict-based features if needed
        set_action_object_features!(reverse_builder, get(extra_features, :object_action, Dict{Symbol, Any}()))
        set_predicate_features!(reverse_builder, get(extra_features, :object_predicate, Dict{Symbol, Any}()))
        set_particle_support_edge!(reverse_builder, get(extra_features, :particle_support, Dict{Symbol, Any}()))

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
    grid_size = belief.grid_size
    normalize = true
    
    # ============= CREATE LOCATION NODES =============
    # FIX: Create location nodes for ALL relevant positions, including those with object probability
    if DEBUG_GRAPH_CONSTRUCTION >= 1
       println("\n--- [1] Creating Location Nodes ---")
    end
    location_indices = Dict{MOSPos2D, Int}()
    
    # STEP 1: Collect ALL positions that need location nodes
    positions_needing_nodes = Set{MOSPos2D}()
    
    # Add robot location
    push!(positions_needing_nodes, robot_pos)
    
    # Add all plausible object locations
    for (objid, dist) in belief.object_distributions
        if objid ∉ belief.robot_state.objects_found && !isempty(dist)
            for (pos, prob) in dist
                if prob >= BELIEF_SUPPORT_THRESHOLD
                    push!(positions_needing_nodes, pos)
                end
            end
        end
    end
    
    # STEP 2: Create location nodes for all collected positions
    for pos in positions_needing_nodes
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :location node at $pos")
        end
        builder = MOSNodeFeatureBuilder()
        set_node_type!(builder, :location)
        
        # Set location indicator
        builder.features[21] = 1.0  # This is a location node
        
        # VERIFICATION: Location nodes should ONLY have position features, no probability/belief
        norm_pos = normalize ? (pos[1]/grid_size[1], pos[2]/grid_size[2]) : 
                              (Float64(pos[1]), Float64(pos[2]))
        set_position!(builder, norm_pos)
        
        # DO NOT set belief, visibility, or other probability-related features here
        # Those belong on predicate nodes only!
        
        loc_name = "location_$(pos[1])_$(pos[2])"
        loc_node = GraphNode(:location, loc_name, build(builder), Dict())
        location_indices[pos] = add_regular_node!(loc_node)
    end
    
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("  Total location nodes created: $(length(location_indices))")
    end
    
    # ============= CREATE OBJECT NODES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [2] Creating Object Nodes ---")
    end
    
   # Robot node
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("  Creating :object node for robot")
    end
    robot_builder = MOSNodeFeatureBuilder()
    set_node_type!(robot_builder, :object)
    set_object_type!(robot_builder, :robot)
    set_found_status!(robot_builder, false)
    
    # Add sensor coverage for robot
    coverage = min(pi * belief.sensor_range^2 / (grid_size[1] * grid_size[2]), 1.0)
    set_sensor_coverage!(robot_builder, coverage, 1.0)
    
    robot_node = GraphNode(:object, "robot", build(robot_builder), Dict())
    robot_idx = add_regular_node!(robot_node)
    
    # Target object nodes
    object_indices = Dict{Int, Int}()
    for obj in pomdp.target_objects
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :object node for target $(obj.objid)")
        end
        obj_builder = MOSNodeFeatureBuilder()
        set_node_type!(obj_builder, :object)
        set_object_type!(obj_builder, :target)
        
       is_found = obj.objid in belief.robot_state.objects_found
        set_found_status!(obj_builder, is_found)
        
        # VERIFICATION: Object nodes should NOT have belief probability
        # Belief is stored on predicate nodes and edges
        if is_found
            # Found objects have deterministic belief = 1.0, which is OK to store
            set_belief!(obj_builder, 1.0, 0.0)
        end
        # For unfound objects, DO NOT set belief here - it lives on predicates
        
        obj_name = "object_$(obj.objid)"
        obj_node = GraphNode(:object, obj_name, build(obj_builder), Dict())
        object_indices[obj.objid] = add_regular_node!(obj_node)
    end
    
    # Obstacle nodes
    obstacle_indices = Dict{Int, Int}()
    for (i, obs) in enumerate(belief.obstacles)
        if DEBUG_GRAPH_CONSTRUCTION >= 1
           println("  Creating :obstacle node for obstacle $i at $(obs.pose)")
        end
        obs_builder = MOSNodeFeatureBuilder()
        set_node_type!(obs_builder, :obstacle)
        set_object_type!(obs_builder, :obstacle)
        norm_pos = normalize ? (obs.pose[1]/grid_size[1], obs.pose[2]/grid_size[2]) : 
                              (Float64(obs.pose[1]), Float64(obs.pose[2]))
        set_position!(obs_builder, norm_pos)
        
        obs_name = "obstacle_$(i)"
        obs_node = GraphNode(:obstacle, obs_name, build(obs_builder), Dict())
        obstacle_indices[i] = add_regular_node!(obs_node)
    end
    
    # ============= CREATE ACTION  NODES WITH FULL FEATURES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [3] Creating Action Nodes ---")
    end
    action_indices = Dict{String, Int}()
    
    # Compute action values for comparison features
    action_values = Dict{String, Float64}()
    
    # Movement actions
    for (action_name, action_symbol) in [("move_north", :move_north), 
                                          ("move_south", :move_south),
                                          ("move_east", :move_east), 
                                          ("move_west", :move_west)]
        
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Creating :action node '$action_name'")
        end
        action_builder = MOSNodeFeatureBuilder()
        set_node_type!(action_builder, :action)
        set_action_type!(action_builder, action_symbol)
        
        # Compute comprehensive movement features
       move_features = compute_comprehensive_movement_features(
            action_symbol,
            robot_pos,
            belief.object_distributions,
            grid_size,
            belief.obstacles,
            belief.robot_state.objects_found
        )
        if DEBUG_GRAPH_CONSTRUCTION >= 2
           println("    Computed move_features: $move_features")
        end
        set_movement_features!(action_builder, move_features)
        
        # Action validity features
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
            :collection_progress => 0.0,
            :distance_reduction => move_features[:progress_to_nearest],
            :uncertainty_reduction => 0.0
        )
        set_action_progress!(action_builder, progress_features)
        
        # Compute action value
        value = move_features[:is_valid] * (move_features[:progress_to_nearest] + 
                                            move_features[:exploration_value])
        action_values[action_name] = value
        
        # Action value features
        value_features = Dict{Symbol, Any}(
           :immediate_reward => 0.0,
            :future_value => value,
            :total_value => value,
            :risk_penalty => move_features[:is_valid] == 0 ? -1.0 : 0.0,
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
    look_builder = MOSNodeFeatureBuilder()
    set_node_type!(look_builder, :action)
    set_action_type!(look_builder, :look)
    
    look_features = compute_comprehensive_look_features(
        robot_pos,
        belief.robot_state.camera_direction,
        belief.object_distributions,
        belief.sensor_range,
        belief.robot_state.objects_found,
        grid_size
    )
    if DEBUG_GRAPH_CONSTRUCTION >= 2
        println("    Computed look_features: $look_features")
    end
    set_look_features!(look_builder, look_features)
    
    # Validity for look
    validity_features = Dict{Symbol, Any}(
        :is_valid => look_features[:can_look],
        :obstacle_free => 1.0,
        :in_bounds => 1.0,
        :precondition_satisfied => look_features[:can_look],
        :action_enabled => 1.0
    )
    set_action_validity!(look_builder, validity_features)
    
    # Progress for look
   progress_features = Dict{Symbol, Any}(
        :goal_progress => 0.0,
        :exploration_progress => look_features[:info_gain],
        :collection_progress => look_features[:expected_observations],
        :distance_reduction => 0.0,
        :uncertainty_reduction => look_features[:info_gain]
    )
    set_action_progress!(look_builder, progress_features)
    
    # Value for look
    look_value = look_features[:can_look] * look_features[:info_gain]
    action_values["look"] = look_value
    
    value_features = Dict{Symbol, Any}(
        :immediate_reward => 0.0,
        :future_value => look_value,
        :total_value => look_value,
        :risk_penalty => 0.0,
        :exploration_bonus => look_features[:info_gain]
    )
    set_action_value!(look_builder, value_features)
    
    look_node = GraphNode(:action, "look", build(look_builder), Dict())
    action_indices["look"] = add_regular_node!(look_node)
    
    # Find action
    if DEBUG_GRAPH_CONSTRUCTION >= 1
       println("  Creating :action node 'find'")
    end
    find_builder = MOSNodeFeatureBuilder()
    set_node_type!(find_builder, :action)
    set_action_type!(find_builder, :find)
    
    find_features = compute_comprehensive_find_features(
        robot_pos,
        belief.robot_state.camera_direction,
        belief.object_distributions,
        belief.sensor_range,
        belief.robot_state.objects_found,
        pomdp.find_reward
    )
    if DEBUG_GRAPH_CONSTRUCTION >= 2
       println("    Computed find_features: $find_features")
    end
    set_find_features!(find_builder, find_features)
    
    # Validity for find
    validity_features = Dict{Symbol, Any}(
        :is_valid => find_features[:can_find],
        :obstacle_free => 1.0,
        :in_bounds => 1.0,
        :precondition_satisfied => find_features[:precondition_met],
        :action_enabled => find_features[:can_find]
    )
    set_action_validity!(find_builder, validity_features)
   
    # Progress for find
    progress_features = Dict{Symbol, Any}(
        :goal_progress => find_features[:find_probability],
        :exploration_progress => 0.0,
        :collection_progress => find_features[:find_probability],
        :distance_reduction => 0.0,
        :uncertainty_reduction => find_features[:find_probability]
    )
    set_action_progress!(find_builder, progress_features)
    
    # Value for find
    find_value = find_features[:can_find] * find_features[:expected_reward] * pomdp.find_reward
    action_values["find"] = find_value
    
    value_features = Dict{Symbol, Any}(
        :immediate_reward => find_value,
        :future_value => 0.0,
        :total_value => find_value,
        :risk_penalty => 0.0,
        :exploration_bonus => 0.0
    )
    set_action_value!(find_builder, value_features)
    
    find_node = GraphNode(:action, "find", build(find_builder), Dict())
   action_indices["find"] = add_regular_node!(find_node)
    
    # Now add comparison features to all actions
    if !isempty(action_values)
        if DEBUG_GRAPH_CONSTRUCTION >= 1
            println("  Applying comparison features to all actions...")
        end
        mean_value = mean(values(action_values))
        std_value = std(values(action_values))
        max_value = maximum(values(action_values))
        
       sorted_actions = sort(collect(action_values), by=x->x[2], rev=true)
        
        for (action_name, action_idx) in action_indices
            value = action_values[action_name]
            rank = findfirst(x -> x[1] == action_name, sorted_actions)
            
            comparison_features = Dict{Symbol, Any}(
               :is_best_action => (value == max_value && value > 0) ? 1.0 : 0.0,
                :relative_value => (max_value > 0) ? (value / max_value) : 0.0,
                :value_rank => Float64(rank) / length(action_values),
                :above_mean_value => value > mean_value ? 1.0 : 0.0,
                :value_zscore => (std_value > 1e-6) ? ((value - mean_value) / std_value) : 0.0
            )
            
            if DEBUG_GRAPH_CONSTRUCTION >= 2
                println("    Comparison features for '$action_name': $comparison_features")
            end
            
           # Update the node's comparison features
            builder = MOSNodeFeatureBuilder()
            builder.features = copy(regular_nodes[action_idx].features)
            set_action_comparison!(builder, comparison_features)
            
            regular_nodes[action_idx] = GraphNode(
                regular_nodes[action_idx].node_type,
               regular_nodes[action_idx].name,
                build(builder),
                regular_nodes[action_idx].properties
            )
        end
    end
    
    # ============= CREATE PREDICATE NODES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [4] Creating Predicate Nodes ---")
   end
    
    # Robot at location predicate (deterministic)
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("  Creating :predicate node 'at_robot'")
    end
    at_robot_builder = MOSNodeFeatureBuilder()
    set_node_type!(at_robot_builder, :predicate)
    set_predicate_type!(at_robot_builder, :at_robot)
    pred_features = Dict{Symbol, Any}(
        :is_instance => 1.0,
        :confidence => 1.0,
        :support_level => 1.0,
        :truth_value => 1.0,
       :uncertainty => 0.0
    )
    set_predicate_instance!(at_robot_builder, pred_features)
    
    at_robot_node = GraphNode(:predicate, "at_robot", build(at_robot_builder), Dict())
    at_robot_idx = add_regular_node!(at_robot_node)
    
    # Create predicate instances for plausible object locations
    # VERIFICATION: Probability/belief stored on PREDICATES, not locations or objects
    predicate_indices = Dict{String, Int}()
    
    for obj in pomdp.target_objects
        if obj.objid ∉ belief.robot_state.objects_found
            if haskey(belief.object_distributions, obj.objid)
                dist = belief.object_distributions[obj.objid]
                
                for (pos, prob) in dist
                    if prob >= BELIEF_SUPPORT_THRESHOLD
                        pred_name = "atLocation_obj$(obj.objid)_$(pos[1])_$(pos[2])"
                        
                        if DEBUG_GRAPH_CONSTRUCTION >= 1
                            println("  Creating :predicate instance node '$pred_name' (prob: $prob)")
                        end
                        
                        pred_builder = MOSNodeFeatureBuilder()
                        set_node_type!(pred_builder, :predicate)
                        set_predicate_type!(pred_builder, :at_location)
                        
                        # Set belief discretization features (THIS is where probability lives!)
                        discr_features = Dict{Symbol, Any}(
                            :belief_low => (prob < 0.3) ? 1.0 : 0.0,
                            :belief_medium => (0.3 <= prob < 0.7) ? 1.0 : 0.0,
                            :belief_high => (0.7 <= prob < 0.95) ? 1.0 : 0.0,
                            :belief_certain => (prob >= 0.95) ? 1.0 : 0.0,
                            :belief_unknown => (prob < 0.1) ? 1.0 : 0.0
                        )
                        set_belief_discretization!(pred_builder, discr_features)
                        
                        # Set predicate instance features
                        set_predicate_instance!(pred_builder, Dict{Symbol, Any}(
                            :is_instance => 1.0,
                            :confidence => prob,
                            :support_level => prob,
                            :truth_value => 0.0,
                            :uncertainty => compute_entropy(prob)
                        ))
                        
                        pred_node = GraphNode(:predicate, pred_name, build(pred_builder), Dict())
                        pred_idx = add_regular_node!(pred_node)
                        predicate_indices[pred_name] = pred_idx
                        
                        # ============= ADD EDGES FOR THIS PREDICATE =============
                        # 1. Connect Predicate <-> Object
                        if haskey(object_indices, obj.objid)
                            obj_idx = object_indices[obj.objid]
                            # Store the belief probability on the edge with rich features
                            edge_features = Dict{Symbol, Any}(
                                :particle_support => Dict{Symbol, Any}(
                                    :particle_1 => prob,
                                    :particle_2 => compute_entropy(prob),
                                    :particle_3 => prob > 0.5 ? 1.0 : 0.0,  # High confidence indicator
                                    :particle_4 => 1.0,  # This is a belief edge
                                    :particle_5 => 0.0   # Reserved
                                ),
                                :predicate => Dict{Symbol, Any}(
                                    :predicate_1 => 1.0,  # This is an atLocation predicate
                                    :predicate_2 => prob,  # Belief probability
                                    :predicate_3 => compute_entropy(prob),  # Uncertainty
                                    :predicate_4 => Float64(obj.objid) / K,  # Object ID normalized
                                    :predicate_5 => 0.0,  # Reserved
                                    :predicate_6 => 0.0,
                                    :predicate_7 => 0.0,
                                    :predicate_8 => 0.0,
                                    :predicate_9 => 0.0,
                                    :predicate_10 => 0.0
                                )
                            )
                            add_bidirectional_edge_full!(pred_idx, obj_idx, :predicate_object, 
                                                         prob, edge_features)
                        end

                        # 2. Connect Predicate <-> Location
                        if haskey(location_indices, pos)
                            loc_idx = location_indices[pos]
                            location_features = Dict{Symbol, Any}(
                                :predicate => Dict{Symbol, Any}(
                                    :predicate_1 => 1.0,  # Location predicate
                                    :predicate_2 => Float64(pos[1]) / grid_size[1],  # Normalized x
                                    :predicate_3 => Float64(pos[2]) / grid_size[2],  # Normalized y
                                    :predicate_4 => compute_distance(robot_pos, pos) / sqrt(grid_size[1]^2 + grid_size[2]^2),
                                    :predicate_5 => is_position_visible(robot_pos, pos, belief.sensor_range) ? 1.0 : 0.0,
                                    :predicate_6 => 0.0,
                                    :predicate_7 => 0.0,
                                    :predicate_8 => 0.0,
                                    :predicate_9 => 0.0,
                                    :predicate_10 => 0.0
                                )
                            )
                            add_bidirectional_edge_full!(pred_idx, loc_idx, :predicate_location, 1.0, location_features)
                        end
                    end
                end
            end
        end
    end

    # ============= CREATE GOAL NODE =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [5] Creating Goal Node ---")
    end
    goal_builder = MOSNodeFeatureBuilder()
    set_node_type!(goal_builder, :goal)
    
    # Check if goal is achieved (all objects found)
    goal_achieved = length(belief.robot_state.objects_found) == K
    goal_builder.features[24] = goal_achieved ? 1.0 : 0.0
    _log_set_feature(24, "goal_achieved", goal_builder.features[24])

    # Add goal type
    goal_builder.features[22] = 1.0  # find_all_objects goal
    _log_set_feature(22, "goal_type_find_all", 1.0)
    
    goal_node = GraphNode(:goal, "find_all_objects", build(goal_builder), Dict())
    goal_idx = add_regular_node!(goal_node)
    
    # ============= CREATE EDGES WITH FULL FEATURES =============
    if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [6] Creating Edges ---")
    end
    
    # Connect robot to its location
    if haskey(location_indices, robot_pos)
        add_bidirectional_edge_full!(robot_idx, location_indices[robot_pos], :object_location, 
                                 1.0, Dict(:distance => 0.0, :visible => true))
    end
    
    # Connect robot at location predicate
    add_bidirectional_edge_full!(at_robot_idx, robot_idx, :predicate_object, 
                                 1.0, Dict(:argument_position => 1))
    if haskey(location_indices, robot_pos)
       add_bidirectional_edge_full!(at_robot_idx, location_indices[robot_pos], 
                                     :predicate_location, 1.0, Dict(:argument_position => 2))
    end
    
    # Connect objects to their expected locations (argmax only, for distance features)
    for obj in pomdp.target_objects
        if haskey(belief.object_distributions, obj.objid) && haskey(object_indices, obj.objid)
           dist = belief.object_distributions[obj.objid]
            if !isempty(dist)
                max_prob_pos = argmax(dist)
                if haskey(location_indices, max_prob_pos)
                    distance = compute_distance(robot_pos, max_prob_pos) / 
                               sqrt(grid_size[1]^2 + grid_size[2]^2)
                    visible = is_position_visible(robot_pos, max_prob_pos, belief.sensor_range)
                    
                    add_bidirectional_edge_full!(object_indices[obj.objid], 
                                                 location_indices[max_prob_pos], 
                                                 :object_location, dist[max_prob_pos],
                                                 Dict(:distance => distance, :visible => visible))
                end
            end
        end
    end
    
    # Connect actions to robot
    for (action_name, action_idx) in action_indices
        # Add rich edge features for action-robot connections
        action_edge_features = Dict{Symbol, Any}(
            :action_object => Dict{Symbol, Any}(
                :action_obj_1 => 1.0,  # This is a valid action
                :action_obj_2 => 1.0,  # Robot is the agent
                :action_obj_3 => action_values[action_name] / 1000.0,  # Normalized action value
                :action_obj_4 => 0.0,  # Reserved
                :action_obj_5 => 0.0,  # Reserved
                :action_obj_6 => 0.0,
                :action_obj_7 => 0.0,
                :action_obj_8 => 0.0,
                :action_obj_9 => 0.0,
                :action_obj_10 => 0.0
            )
        )
        add_bidirectional_edge_full!(action_idx, robot_idx, :action_object, 1.0, action_edge_features)
    end
    
    # Connect find action to objects in sensor range
    if haskey(action_indices, "find")
        for obj in pomdp.target_objects
            if obj.objid ∉ belief.robot_state.objects_found
                if haskey(belief.object_distributions, obj.objid)
                    dist = belief.object_distributions[obj.objid]
                   prob_in_range = 0.0
                    for (pos, prob) in dist
                        if is_position_visible(robot_pos, pos, belief.sensor_range)
                            prob_in_range += prob
                       end
                    end
                    
                    if prob_in_range > 0.01 && haskey(object_indices, obj.objid)
                        # Add precondition and global context features for find action
                        find_edge_features = Dict{Symbol, Any}(
                            :visible => true,
                            :action_object => Dict{Symbol, Any}(
                                :action_obj_1 => prob_in_range,  # Probability object is in range
                                :action_obj_2 => 1.0,  # Can find (camera is looking)
                                :action_obj_3 => Float64(obj.objid) / K,  # Object ID
                                :action_obj_4 => 0.0,
                                :action_obj_5 => 0.0,
                                :action_obj_6 => 0.0,
                                :action_obj_7 => 0.0,
                                :action_obj_8 => 0.0,
                                :action_obj_9 => 0.0,
                                :action_obj_10 => 0.0
                            ),
                            :precondition => Dict{Symbol, Any}(
                                :precond_1 => 1.0,  # Camera must be looking
                                :precond_2 => prob_in_range,  # Object must be in range
                                :precond_3 => 1.0,  # Action is valid
                                :precond_4 => 0.0,
                                :precond_5 => 0.0
                            ),
                            :global_context => Dict{Symbol, Any}(
                                :global_1 => Float64(length(belief.robot_state.objects_found)) / K,
                                :global_2 => prob_in_range,
                                :global_3 => 1.0,  # High priority action
                                :global_4 => 0.0,
                                :global_5 => 0.0
                            )
                        )
                        add_bidirectional_edge_full!(action_indices["find"], 
                                                     object_indices[obj.objid], 
                                                     :action_object, prob_in_range,
                                                     find_edge_features)
                    end
                end
            end
        end
    end
    
    # Connect goal to objects
    for obj in pomdp.target_objects
        if haskey(object_indices, obj.objid)
            add_bidirectional_edge_full!(goal_idx, object_indices[obj.objid], :goal_object)
        end
    end
    
    # ============= CREATE GLOBAL NODE WITH COMPREHENSIVE FEATURES =============
   if DEBUG_GRAPH_CONSTRUCTION >= 1
        println("\n--- [7] Creating Global Node ---")
    end
    global_features = zeros(MOS_FEATURES[:global_features])
    
    function set_global_and_log(idx, name, val)
        global_features[idx] = val
        if DEBUG_GRAPH_CONSTRUCTION >= 2 && DEBUG_FEATURE_NAMES
            println("      > Set *global* feature [$idx] ($name) = $val")
        end
    end

   # Basic grid info (1-10)
    set_global_and_log(1, "grid_width_norm", Float64(grid_size[1]) / 50.0)
    set_global_and_log(2, "grid_height_norm", Float64(grid_size[2]) / 50.0)
    set_global_and_log(3, "num_objects_norm", Float64(K) / 20.0)
    set_global_and_log(4, "obstacle_density", Float64(length(belief.obstacles)) / (grid_size[1] * grid_size[2]))
    set_global_and_log(5, "sensor_range_norm", belief.sensor_range / 20.0)
    set_global_and_log(6, "found_count_norm", Float64(length(belief.robot_state.objects_found)) / K)
    set_global_and_log(7, "unfound_count_norm", Float64(K - length(belief.robot_state.objects_found)) / K)
    
    # Robot state (11-20)
    set_global_and_log(11, "robot_x_norm", robot_pos[1] / grid_size[1])
    set_global_and_log(12, "robot_y_norm", robot_pos[2] / grid_size[2])
    set_global_and_log(13, "camera_look", belief.robot_state.camera_direction == :look ? 1.0 : 0.0)
    set_global_and_log(14, "robot_orientation", Float64(belief.robot_state.pose[3]) / 3.0)
    
    # Object search state (21-30)
    set_global_and_log(21, "found_progress", Float64(length(belief.robot_state.objects_found)) / K)
    set_global_and_log(22, "remaining_progress", Float64(K - length(belief.robot_state.objects_found)) / K)
    
    # Calculate average entropy and belief
    total_entropy = 0.0
    total_max_belief = 0.0
    n_unfound = 0
    
    for (objid, dist) in belief.object_distributions
        if objid ∉ belief.robot_state.objects_found && !isempty(dist)
            total_entropy += compute_distribution_entropy(dist)
            total_max_belief += maximum(values(dist))
            n_unfound += 1
        end
    end
    
    if n_unfound > 0
        set_global_and_log(23, "avg_entropy", total_entropy / n_unfound)
        set_global_and_log(24, "avg_max_belief", total_max_belief / n_unfound)
    end
    
   # Sensor features (31-35)
    set_global_and_log(31, "sensor_range_grid_norm", belief.sensor_range / max(grid_size...))
    
    # Count objects potentially in sensor range
    objects_in_range_prob = 0.0
    for (objid, dist) in belief.object_distributions
        if objid ∉ belief.robot_state.objects_found
            for (pos, prob) in dist
                if is_position_visible(robot_pos, pos, belief.sensor_range)
               objects_in_range_prob += prob
                end
            end
        end
    end
    set_global_and_log(32, "prob_objects_in_range", objects_in_range_prob / K)
    
    # Phase indicators (101-110)
    set_global_and_log(101, "phase_is_looking", belief.robot_state.camera_direction == :look ? 1.0 : 0.0)
    set_global_and_log(102, "phase_can_find", objects_in_range_prob > 0.5 ? 1.0 : 0.0)
    set_global_and_log(103, "phase_is_done", length(belief.robot_state.objects_found) == K ? 1.0 : 0.0)
    set_global_and_log(104, "phase_uncertainty", n_unfound > 0 ? total_entropy / n_unfound : 0.0)
    set_global_and_log(105, "phase_progress", Float64(length(belief.robot_state.objects_found)) / K)
    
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
        :num_found => length(belief.robot_state.objects_found),
        :robot_position => robot_pos,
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

# ========================= ROLLOUT AND HEURISTIC FUNCTIONS =========================

function mos_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    
    particles = try
        ParticleFilters.particles(b)
    catch
        [rand(initialstate(pomdp))]
    end
    
    if isempty(particles)
        return 0.0
    end
    
    # Sample one particle for rollout
    s = rand(particles)
    value = 0.0
    discount = 1.0
    
    for step in 1:min(d, 50)
        # Robot state is certain - same in all particles
        robot_x = s.robot_state.pose[1]
        robot_y = s.robot_state.pose[2]
        robot_pos_2d = MOSPos2D(robot_x, robot_y)
        camera_state = s.robot_state.camera_direction
        objects_found = s.robot_state.objects_found
        grid_x, grid_y = pomdp.map_size
        
        # Find nearest unfound object in this sampled world state
        min_dist = Inf
        nearest_target_pos = nothing
        
        for obj in s.object_states
            if obj.objid ∉ objects_found
                dist2 = manhattan_distance(robot_pos_2d, obj.pose)
                dist = compute_distance(robot_pos_2d, obj.pose)
                println("Object $(obj.objid) at $(obj.pose) distance $dist")
                println("  Manhattan distance: $dist2")
                if dist < min_dist
                    min_dist = dist
                    nearest_target_pos = obj.pose
                end
            end
        end

        
        # Simple greedy policy for rollout
        a = if camera_state == :look
            println("Camera is looking.")

            println("Nearest target at $nearest_target_pos with min_dist $min_dist")
            println("Sensor range: $(pomdp.sensor_range)")
            # We just looked - FIND only if target actually in range
            if !isnothing(nearest_target_pos) && min_dist <= pomdp.sensor_range
                FIND
            else
                # Nothing in range after look - move toward nearest target
                if !isnothing(nearest_target_pos)
                    select_movement_action(robot_pos_2d, nearest_target_pos, robot_x, robot_y, grid_x, grid_y)
                else
                    # All found - just move randomly
                    select_random_valid_move(robot_x, robot_y, grid_x, grid_y)
                end
            end
            
        elseif !isnothing(nearest_target_pos) && min_dist <= pomdp.sensor_range
            # Target in range and haven't looked - LOOK first
            LOOK
            
        elseif !isnothing(nearest_target_pos)
            # Move toward nearest unfound object
            select_movement_action(robot_pos_2d, nearest_target_pos, robot_x, robot_y, grid_x, grid_y)
            
        else
            # All objects found - terminal soon, just move
            select_random_valid_move(robot_x, robot_y, grid_x, grid_y)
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

# Helper function to select movement action with boundary checking
function select_movement_action(robot_pos::MOSPos2D, target_pos::MOSPos2D, 
                               robot_x::Int, robot_y::Int, grid_x::Int, grid_y::Int)
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    # Prioritize the dimension with larger difference
    if abs(dx) >= abs(dy)
        if dx > 0 && robot_x < grid_x
            return MOVE_EAST
        elseif dx < 0 && robot_x > 1
            return MOVE_WEST
        elseif dy > 0 && robot_y < grid_y
            return MOVE_NORTH  
        elseif dy < 0 && robot_y > 1
            return MOVE_SOUTH
        end
    else
        if dy > 0 && robot_y < grid_y
            return MOVE_NORTH
        elseif dy < 0 && robot_y > 1
            return MOVE_SOUTH
        elseif dx > 0 && robot_x < grid_x
            return MOVE_EAST
        elseif dx < 0 && robot_x > 1
            return MOVE_WEST
        end
    end
    
    # If preferred direction blocked, try any valid move
    return select_random_valid_move(robot_x, robot_y, grid_x, grid_y)
end

# Helper function to select a random valid move respecting boundaries
function select_random_valid_move(robot_x::Int, robot_y::Int, grid_x::Int, grid_y::Int)
    valid_moves = Int[]
    
    if robot_x < grid_x
        push!(valid_moves, MOVE_EAST)
    end
    if robot_x > 1
        push!(valid_moves, MOVE_WEST)
    end
    if robot_y < grid_y
        push!(valid_moves, MOVE_NORTH)
    end
    if robot_y > 1
        push!(valid_moves, MOVE_SOUTH)
    end
    
    if !isempty(valid_moves)
        return rand(valid_moves)
    else
        # Should never happen with proper boundary checks
        return LOOK
    end
end

# Simplified default action - robot state is certain
function mos_default_action(bmdp, b)
    pomdp = bmdp.pomdp
    
    particles = try
        ParticleFilters.particles(b)
    catch
        []
    end
    
    if isempty(particles)
        return rand(1:4)  # Random movement
    end
    
    # Robot state is certain - just use first particle
    robot_state = particles[1].robot_state
    robot_x = robot_state.pose[1]
    robot_y = robot_state.pose[2]
    camera_state = robot_state.camera_direction
    objects_found = robot_state.objects_found
    grid_x, grid_y = pomdp.map_size
    
    if camera_state == :look
        # Check if any unfound object might be in range across particles
        robot_pos = MOSPos2D(robot_x, robot_y)
        probability_target_in_range = 0.0
        
        # Check multiple particles for object locations
        n_samples = min(100, length(particles))
        for i in 1:n_samples
            p = particles[i]
            for obj in p.object_states
                if obj.objid ∉ objects_found
                    dist = manhattan_distance(robot_pos, obj.pose)
                    if dist <= pomdp.sensor_range
                        probability_target_in_range += 1.0 / n_samples
                    end
                end
            end
        end
        
        # FIND if high probability of success
        if probability_target_in_range > 0.3
            return FIND
        else
            # Move to explore
            return select_random_valid_move(robot_x, robot_y, grid_x, grid_y)
        end
    else
        # Haven't looked - high chance to look, small chance to move
        if rand() < 0.8
            return LOOK
        else
            return select_random_valid_move(robot_x, robot_y, grid_x, grid_y)
        end
    end
end