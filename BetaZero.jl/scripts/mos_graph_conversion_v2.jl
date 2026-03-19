# mos_graph_conversion.jl
# Graph conversion for Multi-Object Search domain with COMPLETE feature population

using MultiObjectSearch
using ParticleFilters
using ParticleBeliefs
using Statistics
using LinearAlgebra
using POMDPTools
using StatsBase
using POMDPs

# ========================= CONFIGURATION =========================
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

function set_node_type!(builder::MOSNodeFeatureBuilder, node_type::Symbol)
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

function set_position!(builder::MOSNodeFeatureBuilder, position::Tuple{Float64, Float64})
    builder.features[24] = position[1]
    builder.features[25] = position[2]
    return builder
end

function set_belief!(builder::MOSNodeFeatureBuilder, belief_prob::Float64, belief_entropy::Float64)
    builder.features[26] = clamp(belief_prob, 0.0, 1.0)
    builder.features[27] = clamp(belief_entropy, 0.0, 1.0)
    return builder
end

function set_visibility!(builder::MOSNodeFeatureBuilder, is_visible::Bool)
    builder.features[28] = is_visible ? 1.0 : 0.0
    return builder
end

function set_found_status!(builder::MOSNodeFeatureBuilder, is_found::Bool)
    builder.features[29] = is_found ? 1.0 : 0.0
    return builder
end

function set_sensor_coverage!(builder::MOSNodeFeatureBuilder, coverage::Float64, quality::Float64)
    builder.features[30] = clamp(coverage, 0.0, 1.0)
    builder.features[31] = clamp(quality, 0.0, 1.0)
    return builder
end

function set_observation_quality!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:observation_quality]
    builder.features[32] = get(features, :detection_probability, 0.0)
    builder.features[33] = get(features, :false_positive_rate, 0.0)
    builder.features[34] = get(features, :observation_noise, 0.0)
    builder.features[35] = get(features, :sensor_reliability, 1.0)
    return builder
end

function set_movement_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:movement_features]
    builder.features[36] = get(features, :is_valid, 0.0)
    builder.features[37] = get(features, :distance_to_nearest_target, 0.0)
    builder.features[38] = get(features, :progress_to_nearest, 0.0)
    builder.features[39] = get(features, :exploration_value, 0.0)
    builder.features[40] = get(features, :is_blocked, 0.0)
    
    # Direction scores
    for i in 1:5
        builder.features[40 + i] = get(features, Symbol("direction_score_$i"), 0.0)
    end
    return builder
end

function set_look_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:look_features]
    builder.features[46] = get(features, :can_look, 0.0)
    builder.features[47] = get(features, :expected_observations, 0.0)
    builder.features[48] = get(features, :info_gain, 0.0)
    builder.features[49] = get(features, :coverage_area, 0.0)
    builder.features[50] = get(features, :uncertainty_in_range, 0.0)
    
    # Object visibility scores
    for i in 1:5
        builder.features[50 + i] = get(features, Symbol("object_visibility_$i"), 0.0)
    end
    return builder
end

function set_find_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:find_features]
    builder.features[56] = get(features, :can_find, 0.0)
    builder.features[57] = get(features, :objects_in_range, 0.0)
    builder.features[58] = get(features, :find_probability, 0.0)
    builder.features[59] = get(features, :expected_reward, 0.0)
    builder.features[60] = get(features, :precondition_met, 0.0)
    
    # Object probabilities
    for i in 1:5
        builder.features[60 + i] = get(features, Symbol("object_probability_$i"), 0.0)
    end
    return builder
end

function set_action_validity!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:action_validity]
    builder.features[66] = get(features, :is_valid, 0.0)
    builder.features[67] = get(features, :obstacle_free, 0.0)
    builder.features[68] = get(features, :in_bounds, 0.0)
    builder.features[69] = get(features, :precondition_satisfied, 0.0)
    builder.features[70] = get(features, :action_enabled, 1.0)
    return builder
end

function set_action_progress!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:action_progress]
    builder.features[71] = get(features, :goal_progress, 0.0)
    builder.features[72] = get(features, :exploration_progress, 0.0)
    builder.features[73] = get(features, :collection_progress, 0.0)
    builder.features[74] = get(features, :distance_reduction, 0.0)
    builder.features[75] = get(features, :uncertainty_reduction, 0.0)
    return builder
end

function set_action_value!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:action_value]
    builder.features[76] = get(features, :immediate_reward, 0.0)
    builder.features[77] = get(features, :future_value, 0.0)
    builder.features[78] = get(features, :total_value, 0.0)
    builder.features[79] = get(features, :risk_penalty, 0.0)
    builder.features[80] = get(features, :exploration_bonus, 0.0)
    return builder
end

function set_action_comparison!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:action_comparison]
    builder.features[81] = get(features, :is_best_action, 0.0)
    builder.features[82] = get(features, :relative_value, 0.0)
    builder.features[83] = get(features, :value_rank, 0.0)
    builder.features[84] = get(features, :above_mean_value, 0.0)
    builder.features[85] = get(features, :value_zscore, 0.0)
    return builder
end

function set_predicate_instance!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:predicate_instance]
    builder.features[86] = get(features, :is_instance, 0.0)
    builder.features[87] = get(features, :confidence, 0.0)
    builder.features[88] = get(features, :support_level, 0.0)
    builder.features[89] = get(features, :truth_value, 0.0)
    builder.features[90] = get(features, :uncertainty, 0.0)
    return builder
end

function set_belief_discretization!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:belief_discretization]
    builder.features[91] = get(features, :belief_low, 0.0)
    builder.features[92] = get(features, :belief_medium, 0.0)
    builder.features[93] = get(features, :belief_high, 0.0)
    builder.features[94] = get(features, :belief_certain, 0.0)
    builder.features[95] = get(features, :belief_unknown, 0.0)
    return builder
end

function set_particle_support!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:particle_support]
    builder.features[96] = get(features, :particle_count, 0.0)
    builder.features[97] = get(features, :weight_sum, 0.0)
    builder.features[98] = get(features, :weight_variance, 0.0)
    builder.features[99] = get(features, :effective_particles, 0.0)
    builder.features[100] = get(features, :resampling_needed, 0.0)
    return builder
end

function set_mos_specific!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:mos_specific]
    for i in 1:10
        builder.features[100 + i] = get(features, Symbol("mos_feature_$i"), 0.0)
    end
    return builder
end

function set_temporal_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:temporal_features]
    for i in 1:5
        builder.features[110 + i] = get(features, Symbol("temporal_feature_$i"), 0.0)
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

function set_edge_type!(builder::MOSEdgeFeatureBuilder, edge_type::Symbol)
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
    return builder
end

function set_edge_weight!(builder::MOSEdgeFeatureBuilder, weight::Float64)
    builder.features[13] = weight
    return builder
end

function set_spatial_distance!(builder::MOSEdgeFeatureBuilder, distance::Float64)
    builder.features[14] = distance
    return builder
end

function set_visibility_status!(builder::MOSEdgeFeatureBuilder, is_visible::Bool)
    builder.features[15] = is_visible ? 1.0 : 0.0
    return builder
end

function set_action_object_features!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_EDGE_FEATURE_RANGES[:action_object_features]
    for i in 1:10
        builder.features[15 + i] = get(features, Symbol("action_obj_$i"), 0.0)
    end
    return builder
end

function set_predicate_features!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_EDGE_FEATURE_RANGES[:predicate_features]
    for i in 1:10
        builder.features[25 + i] = get(features, Symbol("predicate_$i"), 0.0)
    end
    return builder
end

function set_particle_support_edge!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_EDGE_FEATURE_RANGES[:particle_support]
    for i in 1:5
        builder.features[35 + i] = get(features, Symbol("particle_$i"), 0.0)
    end
    return builder
end

function set_precondition_features!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_EDGE_FEATURE_RANGES[:precondition]
    for i in 1:5
        builder.features[40 + i] = get(features, Symbol("precond_$i"), 0.0)
    end
    return builder
end

function set_global_context_edge!(builder::MOSEdgeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_EDGE_FEATURE_RANGES[:global_context]
    for i in 1:5
        builder.features[45 + i] = get(features, Symbol("global_$i"), 0.0)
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
    return entropy / log(2)  # Normalize to [0,1] range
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
            obj_dist[obj.pose] = 1.0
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
        if objid ∉ found_objects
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
            if objid ∉ found_objects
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
        object_visibilities[Symbol("object_visibility_$i")] = 0.0
    end
    
    obj_counter = 1
    for (objid, dist) in object_distributions
        if objid ∉ found_objects
            visibility = 0.0
            for (pos, prob) in dist
                if is_position_visible(robot_pos, pos, sensor_range)
                    visibility += prob
                    expected_obs += prob
                    entropy = compute_entropy(prob)
                    info_gain += prob * entropy
                    uncertainty_in_range += entropy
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
    coverage_area = min(sensor_range^2 / (grid_size[1] * grid_size[2]), 1.0)
    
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
    max_reward = find_reward * max_objects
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
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()
    
    # Helper to add nodes
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end
    
    # Extract basic info
    robot_pos = MOSPos2D(belief.robot_state.pose[1], belief.robot_state.pose[2])
    grid_size = belief.grid_size
    normalize = true
    
    # ============= CREATE LOCATION NODES =============
    location_indices = Dict{MOSPos2D, Int}()
    
    # Add robot location
    builder = MOSNodeFeatureBuilder()
    set_node_type!(builder, :location)
    norm_pos = normalize ? (robot_pos[1]/grid_size[1], robot_pos[2]/grid_size[2]) : 
                          (Float64(robot_pos[1]), Float64(robot_pos[2]))
    set_position!(builder, norm_pos)
    
    loc_name = "location_$(robot_pos[1])_$(robot_pos[2])"
    loc_node = GraphNode(:location, loc_name, build(builder), Dict())
    location_indices[robot_pos] = add_regular_node!(loc_node)
    
    # Add object locations (expected positions)
    for (objid, dist) in belief.object_distributions
        if !isempty(dist)
            max_prob_pos = argmax(dist)
            if !haskey(location_indices, max_prob_pos)
                builder = MOSNodeFeatureBuilder()
                set_node_type!(builder, :location)
                norm_pos = normalize ? (max_prob_pos[1]/grid_size[1], max_prob_pos[2]/grid_size[2]) : 
                                      (Float64(max_prob_pos[1]), Float64(max_prob_pos[2]))
                set_position!(builder, norm_pos)
                
                loc_name = "location_$(max_prob_pos[1])_$(max_prob_pos[2])"
                loc_node = GraphNode(:location, loc_name, build(builder), Dict())
                location_indices[max_prob_pos] = add_regular_node!(loc_node)
            end
        end
    end
    
    # ============= CREATE OBJECT NODES =============
    
    # Robot node
    robot_builder = MOSNodeFeatureBuilder()
    set_node_type!(robot_builder, :object)
    set_object_type!(robot_builder, :robot)
    set_found_status!(robot_builder, false)
    
    # Add sensor coverage for robot
    coverage = min(belief.sensor_range^2 / (grid_size[1] * grid_size[2]), 1.0)
    set_sensor_coverage!(robot_builder, coverage, 1.0)
    
    robot_node = GraphNode(:object, "robot", build(robot_builder), Dict())
    robot_idx = add_regular_node!(robot_node)
    
    # Target object nodes
    object_indices = Dict{Int, Int}()
    for obj in pomdp.target_objects
        obj_builder = MOSNodeFeatureBuilder()
        set_node_type!(obj_builder, :object)
        set_object_type!(obj_builder, :target)
        
        is_found = obj.objid in belief.robot_state.objects_found
        set_found_status!(obj_builder, is_found)
        
        if !is_found && haskey(belief.object_distributions, obj.objid)
            dist = belief.object_distributions[obj.objid]
            if !isempty(dist)
                max_prob = maximum(values(dist))
                entropy = compute_distribution_entropy(dist)
                set_belief!(obj_builder, max_prob, entropy)
                
                # Check visibility
                max_prob_pos = argmax(dist)
                is_visible = is_position_visible(robot_pos, max_prob_pos, belief.sensor_range)
                set_visibility!(obj_builder, is_visible)
            end
        else
            set_belief!(obj_builder, 1.0, 0.0)
            set_visibility!(obj_builder, false)
        end
        
        obj_name = "object_$(obj.objid)"
        obj_node = GraphNode(:object, obj_name, build(obj_builder), Dict())
        object_indices[obj.objid] = add_regular_node!(obj_node)
    end
    
    # Obstacle nodes
    obstacle_indices = Dict{Int, Int}()
    for (i, obs) in enumerate(belief.obstacles)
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
    
    # ============= CREATE ACTION NODES WITH FULL FEATURES =============
    action_indices = Dict{String, Int}()
    
    # Compute action values for comparison features
    action_values = Dict{String, Float64}()
    
    # Movement actions
    for (action_name, action_symbol) in [("move_north", :move_north), 
                                          ("move_south", :move_south),
                                          ("move_east", :move_east), 
                                          ("move_west", :move_west)]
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
    find_value = find_features[:can_find] * find_features[:expected_reward]
    action_values["find"] = find_value
    
    value_features = Dict{Symbol, Any}(
        :immediate_reward => find_features[:expected_reward],
        :future_value => 0.0,
        :total_value => find_features[:expected_reward],
        :risk_penalty => 0.0,
        :exploration_bonus => 0.0
    )
    set_action_value!(find_builder, value_features)
    
    find_node = GraphNode(:action, "find", build(find_builder), Dict())
    action_indices["find"] = add_regular_node!(find_node)
    
    # Now add comparison features to all actions
    if !isempty(action_values)
        mean_value = mean(values(action_values))
        std_value = std(values(action_values))
        max_value = maximum(values(action_values))
        
        sorted_actions = sort(collect(action_values), by=x->x[2], rev=true)
        
        for (action_name, action_idx) in action_indices
            value = action_values[action_name]
            rank = findfirst(x -> x[1] == action_name, sorted_actions)
            
            comparison_features = Dict{Symbol, Any}(
                :is_best_action => value == max_value ? 1.0 : 0.0,
                :relative_value => max_value > 0 ? value / max_value : 0.0,
                :value_rank => Float64(rank) / length(action_values),
                :above_mean_value => value > mean_value ? 1.0 : 0.0,
                :value_zscore => std_value > 0 ? (value - mean_value) / std_value : 0.0
            )
            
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
    
    # Robot at location predicate
    at_robot_builder = MOSNodeFeatureBuilder()
    set_node_type!(at_robot_builder, :predicate)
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
    
    # Object predicates
    predicate_indices = Dict{String, Int}()
    for obj in pomdp.target_objects
        if obj.objid in belief.robot_state.objects_found
            pred_name = "found_$(obj.objid)"
        else
            pred_name = "unfound_$(obj.objid)"
        end
        
        pred_builder = MOSNodeFeatureBuilder()
        set_node_type!(pred_builder, :predicate)
        
        is_found = obj.objid in belief.robot_state.objects_found
        pred_features = Dict{Symbol, Any}(
            :is_instance => 1.0,
            :confidence => is_found ? 1.0 : 0.5,
            :support_level => is_found ? 1.0 : 0.5,
            :truth_value => is_found ? 1.0 : 0.0,
            :uncertainty => is_found ? 0.0 : 0.5
        )
        set_predicate_instance!(pred_builder, pred_features)
        
        pred_node = GraphNode(:predicate, pred_name, build(pred_builder), Dict())
        predicate_indices[pred_name] = add_regular_node!(pred_node)
    end
    
    # ============= CREATE GOAL NODE =============
    goal_builder = MOSNodeFeatureBuilder()
    set_node_type!(goal_builder, :goal)
    
    # Check if goal is achieved (all objects found)
    goal_achieved = length(belief.robot_state.objects_found) == K
    goal_builder.features[24] = goal_achieved ? 1.0 : 0.0
    
    # Add goal type
    goal_builder.features[22] = 1.0  # find_all_objects goal
    
    goal_node = GraphNode(:goal, "find_all_objects", build(goal_builder), Dict())
    goal_idx = add_regular_node!(goal_node)
    
    # ============= CREATE EDGES WITH FULL FEATURES =============
    
    # Helper function to add bidirectional edges with features
    function add_bidirectional_edge_full!(src_idx::Int, dst_idx::Int, edge_type::Symbol, 
                                          weight::Float64 = 1.0, extra_features::Dict = Dict())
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
        
        forward_features = build(forward_builder)
        push!(edges, GraphEdgeWithFeatures(src_idx, dst_idx, edge_type, weight, forward_features))
        
        # Reverse edge
        reverse_type = get_reverse_edge_type(edge_type)
        reverse_builder = MOSEdgeFeatureBuilder()
        set_edge_type!(reverse_builder, reverse_type)
        set_edge_weight!(reverse_builder, weight)
        
        if haskey(extra_features, :distance)
            set_spatial_distance!(reverse_builder, extra_features[:distance])
        end
        if haskey(extra_features, :visible)
            set_visibility_status!(reverse_builder, extra_features[:visible])
        end
        
        reverse_features = build(reverse_builder)
        push!(edges, GraphEdgeWithFeatures(dst_idx, src_idx, reverse_type, weight, reverse_features))
    end
    
    function get_reverse_edge_type(edge_type::Symbol)
        reverse_map = Dict(
            :action_object => :object_action,
            :predicate_object => :object_predicate,
            :predicate_location => :location_predicate,
            :goal_object => :object_goal,
            :location_obstacle => :obstacle_location
        )
        return get(reverse_map, edge_type, edge_type)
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
    
    # Connect objects to their expected locations with distance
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
        add_bidirectional_edge_full!(action_idx, robot_idx, :action_object, 1.0)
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
                        add_bidirectional_edge_full!(action_indices["find"], 
                                                     object_indices[obj.objid], 
                                                     :action_object, prob_in_range,
                                                     Dict(:visible => true))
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
    
    # Connect predicates to objects
    for obj in pomdp.target_objects
        pred_name = obj.objid in belief.robot_state.objects_found ? 
                    "found_$(obj.objid)" : "unfound_$(obj.objid)"
        if haskey(predicate_indices, pred_name) && haskey(object_indices, obj.objid)
            add_bidirectional_edge_full!(predicate_indices[pred_name], 
                                        object_indices[obj.objid], :predicate_object)
        end
    end
    
    # ============= CREATE GLOBAL NODE WITH COMPREHENSIVE FEATURES =============
    global_features = zeros(MOS_FEATURES[:global_features])
    
    # Basic grid info (1-10)
    global_features[1] = Float64(grid_size[1]) / 50.0
    global_features[2] = Float64(grid_size[2]) / 50.0
    global_features[3] = Float64(K) / 20.0
    global_features[4] = Float64(length(belief.obstacles)) / (grid_size[1] * grid_size[2])
    global_features[5] = belief.sensor_range / 20.0
    global_features[6] = Float64(length(belief.robot_state.objects_found)) / K
    global_features[7] = Float64(K - length(belief.robot_state.objects_found)) / K
    
    # Robot state (11-20)
    global_features[11] = robot_pos[1] / grid_size[1]
    global_features[12] = robot_pos[2] / grid_size[2]
    global_features[13] = belief.robot_state.camera_direction == :look ? 1.0 : 0.0
    global_features[14] = Float64(belief.robot_state.pose[3]) / 3.0
    
    # Object search state (21-30)
    global_features[21] = Float64(length(belief.robot_state.objects_found)) / K
    global_features[22] = Float64(K - length(belief.robot_state.objects_found)) / K
    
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
        global_features[23] = total_entropy / n_unfound
        global_features[24] = total_max_belief / n_unfound
    end
    
    # Sensor features (31-35)
    global_features[31] = belief.sensor_range / max(grid_size...)
    
    # Count objects potentially in sensor range
    objects_in_range = 0.0
    for (objid, dist) in belief.object_distributions
        if objid ∉ belief.robot_state.objects_found
            for (pos, prob) in dist
                if is_position_visible(robot_pos, pos, belief.sensor_range)
                    objects_in_range += prob
                end
            end
        end
    end
    global_features[32] = objects_in_range / K
    
    # Phase indicators (101-110)
    global_features[101] = belief.robot_state.camera_direction == :look ? 1.0 : 0.0
    global_features[102] = objects_in_range > 0.5 ? 1.0 : 0.0
    global_features[103] = length(belief.robot_state.objects_found) == K ? 1.0 : 0.0
    global_features[104] = n_unfound > 0 ? total_entropy / n_unfound : 0.0
    global_features[105] = Float64(length(belief.robot_state.objects_found)) / K
    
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
    
    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

# ========================= ROLLOUT AND HEURISTIC FUNCTIONS =========================

function mos_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    
    # Handle different belief types
    particles = try
        ParticleFilters.particles(b)
    catch
        # If we can't get particles, sample from initial state
        [rand(initialstate(pomdp))]
    end
    
    if isempty(particles)
        return 0.0
    end
    
    s = rand(particles)
    value = 0.0
    discount = 1.0
    
    for step in 1:min(d, 50)
        # Simple heuristic policy
        a = if s.robot_state.camera_direction == :look
            FIND  # Try to find after looking
        elseif rand() < 0.3
            LOOK  # Look with some probability
        else
            # Move toward nearest expected unfound object
            robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
            best_action = MOVE_EAST
            min_dist = Inf
            
            for obj in s.object_states
                if obj.objid ∉ s.robot_state.objects_found
                    dist = manhattan_distance(robot_pos, obj.pose)
                    if dist < min_dist
                        min_dist = dist
                        dx = obj.pose[1] - robot_pos[1]
                        dy = obj.pose[2] - robot_pos[2]
                        
                        if abs(dx) > abs(dy)
                            best_action = dx > 0 ? MOVE_EAST : MOVE_WEST
                        else
                            best_action = dy > 0 ? MOVE_SOUTH : MOVE_NORTH
                        end
                    end
                end
            end
            best_action
        end
        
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

function mos_default_action(bmdp, b)
    pomdp = bmdp.pomdp
    
    # Extract robot state from belief
    particles = try
        ParticleFilters.particles(b)
    catch
        []
    end
    
    if isempty(particles)
        return rand(1:6)  # Random action
    end
    
    robot_state = particles[1].robot_state
    
    # Simple default policy
    if robot_state.camera_direction == :look
        return FIND
    else
        return rand() < 0.5 ? LOOK : rand([MOVE_NORTH, MOVE_SOUTH, MOVE_EAST, MOVE_WEST])
    end
end