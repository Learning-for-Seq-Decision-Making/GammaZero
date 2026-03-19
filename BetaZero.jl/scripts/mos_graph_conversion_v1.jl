# mos_graph_conversion.jl
# Graph conversion for Multi-Object Search domain with support for both particle and factored beliefs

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

# Belief discretization thresholds
const BELIEF_THRESHOLDS = [0.3, 0.7]
const MIN_PARTICLE_SUPPORT = 0.01

# ========================= DATA STRUCTURES =========================

"""
Unified belief representation that abstracts over particles and factored beliefs
"""
struct MOSUnifiedBelief{K}
    robot_state::RobotState
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}}  # objid -> position distribution
    grid_size::Tuple{Int, Int}
    sensor_range::Float64
    obstacles::Vector{ObjectState}
    num_objects::Int
end

struct PredicateInstance
    predicate_type::Symbol
    arguments::Vector{String}
    belief_level::Symbol
    particle_support::Float64
end

# ========================= BELIEF ABSTRACTION LAYER =========================

"""
Extract unified belief representation from particle-based belief
"""
function extract_unified_belief(pomdp::MOSPOMDP{K}, b::ParticleCollection{MOSState{K}}) where K
    particles = ParticleFilters.particles(b)
    weights = ParticleFilters.weights(b)
    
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

"""
Extract unified belief representation from factored belief
"""
function extract_unified_belief(pomdp::MOSPOMDP{K}, b::MOSBelief{K}) where K
    # Factored belief already has explicit distributions
    object_distributions = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        if obj.objid in b.robot_state.objects_found
            # Object found - deterministic
            object_distributions[obj.objid] = Dict(obj.pose => 1.0)
        else
            # Use the factored distribution
            object_distributions[obj.objid] = b.object_beliefs[obj.objid]
        end
    end
    
    return MOSUnifiedBelief{K}(
        b.robot_state,
        object_distributions,
        pomdp.map_size,
        pomdp.sensor_range,
        pomdp.obstacles,
        K
    )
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
    builder.features[26] = belief_prob
    builder.features[27] = belief_entropy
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
    builder.features[30] = coverage
    builder.features[31] = quality
    return builder
end

function set_movement_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:movement_features]
    builder.features[36] = get(features, :is_valid, 0.0)
    builder.features[37] = get(features, :distance_to_nearest_target, 0.0)
    builder.features[38] = get(features, :progress_to_nearest, 0.0)
    builder.features[39] = get(features, :exploration_value, 0.0)
    builder.features[40] = get(features, :is_blocked, 0.0)
    builder.features[41:45] .= get(features, :direction_scores, zeros(5))
    return builder
end

function set_look_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:look_features]
    builder.features[46] = get(features, :can_look, 0.0)
    builder.features[47] = get(features, :expected_observations, 0.0)
    builder.features[48] = get(features, :info_gain, 0.0)
    builder.features[49] = get(features, :coverage_area, 0.0)
    builder.features[50] = get(features, :uncertainty_in_range, 0.0)
    builder.features[51:55] .= get(features, :object_visibility, zeros(5))
    return builder
end

function set_find_features!(builder::MOSNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = MOS_FEATURE_RANGES[:find_features]
    builder.features[56] = get(features, :can_find, 0.0)
    builder.features[57] = get(features, :objects_in_range, 0.0)
    builder.features[58] = get(features, :find_probability, 0.0)
    builder.features[59] = get(features, :expected_reward, 0.0)
    builder.features[60] = get(features, :precondition_met, 0.0)
    builder.features[61:65] .= get(features, :object_probabilities, zeros(5))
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
    return entropy
end

compute_distance(pos1, pos2) = sqrt((pos1[1]-pos2[1])^2 + (pos1[2]-pos2[2])^2)
manhattan_distance(pos1, pos2) = abs(pos1[1]-pos2[1]) + abs(pos1[2]-pos2[2])

function discretize_belief(belief_val::Float64)
    if belief_val < BELIEF_THRESHOLDS[1]
        return :low
    elseif belief_val < BELIEF_THRESHOLDS[2]
        return :uncertain
    else
        return :high
    end
end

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

# ========================= ACTION FEATURE COMPUTATION =========================

function compute_movement_features(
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
    
    # Progress metric
    progress = 0.0
    if min_dist < Inf
        old_dist = compute_distance(robot_pos, argmax(first(object_distributions)[2]))
        progress = (old_dist - min_dist) / max(grid_size...)
    end
    
    # Exploration value (moving to high entropy areas)
    exploration_value = 0.0
    for (objid, dist) in object_distributions
        if objid ∉ found_objects && haskey(dist, new_pos)
            exploration_value += compute_distribution_entropy(dist) * dist[new_pos]
        end
    end
    
    return Dict{Symbol, Any}(
        :is_valid => is_valid ? 1.0 : 0.0,
        :distance_to_nearest_target => 1.0 / (1.0 + min_dist),
        :progress_to_nearest => progress,
        :exploration_value => exploration_value,
        :is_blocked => is_valid ? 0.0 : 1.0,
        :direction_scores => zeros(5)  # Can be expanded for more sophisticated scoring
    )
end

function compute_look_features(
    robot_pos::MOSPos2D,
    camera_direction::Union{Nothing, Symbol},
    object_distributions::Dict{Int, Dict{MOSPos2D, Float64}},
    sensor_range::Float64,
    found_objects::Set{Int}
)
    can_look = camera_direction !== :look
    
    # Count expected observations
    expected_obs = 0.0
    info_gain = 0.0
    uncertainty_in_range = 0.0
    
    for (objid, dist) in object_distributions
        if objid ∉ found_objects
            for (pos, prob) in dist
                if is_position_visible(robot_pos, pos, sensor_range)
                    expected_obs += prob
                    info_gain += prob * compute_entropy(prob)
                    uncertainty_in_range += compute_entropy(prob)
                end
            end
        end
    end
    
    # Coverage area
    coverage_area = π * sensor_range^2 / 100.0  # Normalized
    
    return Dict{Symbol, Any}(
        :can_look => can_look ? 1.0 : 0.0,
        :expected_observations => expected_obs,
        :info_gain => info_gain,
        :coverage_area => coverage_area,
        :uncertainty_in_range => uncertainty_in_range,
        :object_visibility => zeros(5)
    )
end

function compute_find_features(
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
    
    for (objid, dist) in object_distributions
        if objid ∉ found_objects
            for (pos, prob) in dist
                if is_position_visible(robot_pos, pos, sensor_range)
                    objects_in_range += prob
                    find_probability = max(find_probability, prob)
                    expected_reward += prob * find_reward
                end
            end
        end
    end
    
    return Dict{Symbol, Any}(
        :can_find => can_find ? 1.0 : 0.0,
        :objects_in_range => objects_in_range,
        :find_probability => find_probability,
        :expected_reward => expected_reward,
        :precondition_met => can_find ? 1.0 : 0.0,
        :object_probabilities => zeros(5)
    )
end

# ========================= MAIN CONVERSION FUNCTION =========================

function create_mos_graph_converter(pomdp::MOSPOMDP{K}) where K
    return function(b)
        return mos_graph_converter(b, pomdp)
    end
end

function mos_graph_converter(b, pomdp::MOSPOMDP{K}) where K
    # Extract unified belief representation
    if isa(b, ParticleCollection)
        unified_belief = extract_unified_belief(pomdp, b)
    elseif isa(b, MOSBelief)
        unified_belief = extract_unified_belief(pomdp, b)
    elseif isa(b, ParticleHistoryBelief)
        # ParticleHistoryBelief contains particles, extract them
        particles = ParticleFilters.particles(b)
        # Create ParticleCollection with just particles (weights will be uniform)
        particle_collection = ParticleCollection(particles)
        unified_belief = extract_unified_belief(pomdp, particle_collection)
    else
        error("Unsupported belief type: $(typeof(b))")
    end
    
    # Convert to graph
    graph = mos_belief_to_graph(unified_belief, pomdp)
    
    # Convert to GNN format
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    return gnn_graph
end

function mos_belief_to_graph(belief::MOSUnifiedBelief{K}, pomdp::MOSPOMDP{K}) where K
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
    normalize = true  # Can be made configurable
    
    # ============= CREATE LOCATION NODES =============
    location_indices = Dict{MOSPos2D, Int}()
    
    # Add robot location
    builder = MOSNodeFeatureBuilder()
    set_node_type!(builder, :location)
    norm_pos = normalize ? (robot_pos[1]/grid_size[1], robot_pos[2]/grid_size[2]) : (Float64(robot_pos[1]), Float64(robot_pos[2]))
    set_position!(builder, norm_pos)
    
    loc_name = "location_$(robot_pos[1])_$(robot_pos[2])"
    loc_node = GraphNode(:location, loc_name, build(builder), Dict())
    location_indices[robot_pos] = add_regular_node!(loc_node)
    
    # Add object locations (expected positions)
    for (objid, dist) in belief.object_distributions
        if !isempty(dist)
            # Use most likely position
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
    set_found_status!(robot_builder, false)  # Robot is always "not found"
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
            max_prob = maximum(values(dist))
            entropy = compute_distribution_entropy(dist)
            set_belief!(obj_builder, max_prob, entropy)
        else
            set_belief!(obj_builder, 1.0, 0.0)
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
    
    # ============= CREATE ACTION NODES =============
    action_indices = Dict{String, Int}()
    
    # Movement actions
    for (action_name, action_symbol) in [("move_north", :move_north), 
                                          ("move_south", :move_south),
                                          ("move_east", :move_east), 
                                          ("move_west", :move_west)]
        action_builder = MOSNodeFeatureBuilder()
        set_node_type!(action_builder, :action)
        set_action_type!(action_builder, action_symbol)
        
        # Compute movement features
        move_features = compute_movement_features(
            action_symbol,
            robot_pos,
            belief.object_distributions,
            grid_size,
            belief.obstacles,
            belief.robot_state.objects_found
        )
        set_movement_features!(action_builder, move_features)
        
        action_node = GraphNode(:action, action_name, build(action_builder), Dict())
        action_indices[action_name] = add_regular_node!(action_node)
    end
    
    # Look action
    look_builder = MOSNodeFeatureBuilder()
    set_node_type!(look_builder, :action)
    set_action_type!(look_builder, :look)
    
    look_features = compute_look_features(
        robot_pos,
        belief.robot_state.camera_direction,
        belief.object_distributions,
        belief.sensor_range,
        belief.robot_state.objects_found
    )
    set_look_features!(look_builder, look_features)
    
    look_node = GraphNode(:action, "look", build(look_builder), Dict())
    action_indices["look"] = add_regular_node!(look_node)
    
    # Find action
    find_builder = MOSNodeFeatureBuilder()
    set_node_type!(find_builder, :action)
    set_action_type!(find_builder, :find)
    
    find_features = compute_find_features(
        robot_pos,
        belief.robot_state.camera_direction,
        belief.object_distributions,
        belief.sensor_range,
        belief.robot_state.objects_found,
        pomdp.find_reward
    )
    set_find_features!(find_builder, find_features)
    
    find_node = GraphNode(:action, "find", build(find_builder), Dict())
    action_indices["find"] = add_regular_node!(find_node)
    
    # ============= CREATE PREDICATE NODES =============
    
    # Robot at location predicate
    at_robot_builder = MOSNodeFeatureBuilder()
    set_node_type!(at_robot_builder, :predicate)
    at_robot_node = GraphNode(:predicate, "at_robot", build(at_robot_builder), Dict())
    at_robot_idx = add_regular_node!(at_robot_node)
    
    # Object predicates (found/unfound)
    predicate_indices = Dict{String, Int}()
    for obj in pomdp.target_objects
        if obj.objid in belief.robot_state.objects_found
            pred_name = "found_$(obj.objid)"
        else
            pred_name = "unfound_$(obj.objid)"
        end
        
        pred_builder = MOSNodeFeatureBuilder()
        set_node_type!(pred_builder, :predicate)
        pred_node = GraphNode(:predicate, pred_name, build(pred_builder), Dict())
        predicate_indices[pred_name] = add_regular_node!(pred_node)
    end
    
    # ============= CREATE GOAL NODE =============
    goal_builder = MOSNodeFeatureBuilder()
    set_node_type!(goal_builder, :goal)
    
    # Check if goal is achieved (all objects found)
    goal_achieved = length(belief.robot_state.objects_found) == K
    goal_builder.features[24] = goal_achieved ? 1.0 : 0.0
    
    goal_node = GraphNode(:goal, "find_all_objects", build(goal_builder), Dict())
    goal_idx = add_regular_node!(goal_node)
    
    # ============= CREATE EDGES =============
    
    # Helper function to add bidirectional edges
    function add_bidirectional_edge!(src_idx::Int, dst_idx::Int, edge_type::Symbol, weight::Float64 = 1.0)
        # Forward edge
        forward_builder = MOSEdgeFeatureBuilder()
        set_edge_type!(forward_builder, edge_type)
        set_edge_weight!(forward_builder, weight)
        forward_features = build(forward_builder)
        push!(edges, GraphEdgeWithFeatures(src_idx, dst_idx, edge_type, weight, forward_features))
        
        # Reverse edge
        reverse_type = get_reverse_edge_type(edge_type)
        reverse_builder = MOSEdgeFeatureBuilder()
        set_edge_type!(reverse_builder, reverse_type)
        set_edge_weight!(reverse_builder, weight)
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
        add_bidirectional_edge!(robot_idx, location_indices[robot_pos], :object_location)
    end
    
    # Connect robot at location predicate
    add_bidirectional_edge!(at_robot_idx, robot_idx, :predicate_object)
    if haskey(location_indices, robot_pos)
        add_bidirectional_edge!(at_robot_idx, location_indices[robot_pos], :predicate_location)
    end
    
    # Connect objects to their expected locations
    for obj in pomdp.target_objects
        if haskey(belief.object_distributions, obj.objid) && haskey(object_indices, obj.objid)
            dist = belief.object_distributions[obj.objid]
            if !isempty(dist)
                max_prob_pos = argmax(dist)
                if haskey(location_indices, max_prob_pos)
                    add_bidirectional_edge!(object_indices[obj.objid], location_indices[max_prob_pos], 
                                          :object_location, dist[max_prob_pos])
                end
            end
        end
    end
    
    # Connect actions to robot
    for (action_name, action_idx) in action_indices
        add_bidirectional_edge!(action_idx, robot_idx, :action_object)
    end
    
    # Connect find action to unfound objects in sensor range
    if haskey(action_indices, "find")
        for obj in pomdp.target_objects
            if obj.objid ∉ belief.robot_state.objects_found
                # Check if object might be in sensor range
                if haskey(belief.object_distributions, obj.objid)
                    dist = belief.object_distributions[obj.objid]
                    prob_in_range = 0.0
                    for (pos, prob) in dist
                        if is_position_visible(robot_pos, pos, belief.sensor_range)
                            prob_in_range += prob
                        end
                    end
                    
                    if prob_in_range > MIN_PARTICLE_SUPPORT && haskey(object_indices, obj.objid)
                        add_bidirectional_edge!(action_indices["find"], object_indices[obj.objid], 
                                              :action_object, prob_in_range)
                    end
                end
            end
        end
    end
    
    # Connect goal to objects
    for obj in pomdp.target_objects
        if haskey(object_indices, obj.objid)
            add_bidirectional_edge!(goal_idx, object_indices[obj.objid], :goal_object)
        end
    end
    
    # Connect predicates to objects
    for obj in pomdp.target_objects
        pred_name = obj.objid in belief.robot_state.objects_found ? "found_$(obj.objid)" : "unfound_$(obj.objid)"
        if haskey(predicate_indices, pred_name) && haskey(object_indices, obj.objid)
            add_bidirectional_edge!(predicate_indices[pred_name], object_indices[obj.objid], :predicate_object)
        end
    end
    
    # ============= CREATE GLOBAL NODE =============
    global_builder = MOSNodeFeatureBuilder()
    global_features = zeros(MOS_FEATURES[:global_features])
    
    # Basic grid info (1-10)
    global_features[1] = Float64(grid_size[1]) / 50.0
    global_features[2] = Float64(grid_size[2]) / 50.0
    global_features[3] = Float64(K) / 10.0
    global_features[4] = Float64(length(belief.obstacles)) / (grid_size[1] * grid_size[2])
    global_features[5] = belief.sensor_range / 10.0
    
    # Robot state (11-20)
    global_features[11] = robot_pos[1] / grid_size[1]
    global_features[12] = robot_pos[2] / grid_size[2]
    global_features[13] = belief.robot_state.camera_direction == :look ? 1.0 : 0.0
    global_features[14] = Float64(belief.robot_state.pose[3]) / 3.0  # Normalized orientation
    
    # Object search state (21-30)
    global_features[21] = Float64(length(belief.robot_state.objects_found)) / K  # Progress
    global_features[22] = Float64(K - length(belief.robot_state.objects_found)) / K  # Remaining
    
    # Calculate average entropy and belief for unfound objects
    total_entropy = 0.0
    total_max_belief = 0.0
    n_unfound = 0
    
    for (objid, dist) in belief.object_distributions
        if objid ∉ belief.robot_state.objects_found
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
    
    # Domain-specific features (101-110)
    global_features[101] = belief.robot_state.camera_direction == :look ? 1.0 : 0.0
    global_features[102] = objects_in_range > 0.5 ? 1.0 : 0.0  # Can likely find something
    global_features[103] = goal_achieved ? 1.0 : 0.0
    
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
    
    # Handle both belief types
    if isa(b, ParticleCollection)
        particles = ParticleFilters.particles(b)
        if isempty(particles)
            return 0.0
        end
        s = rand(particles)
    elseif isa(b, MOSBelief)
        # Sample from factored belief
        s = sample_from_factored_belief(pomdp, b)
    else
        return 0.0
    end
    
    value = 0.0
    discount = 1.0
    
    for step in 1:min(d, 50)
        # Simple heuristic policy for rollout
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
    robot_state = if isa(b, ParticleCollection)
        particles = ParticleFilters.particles(b)
        isempty(particles) ? pomdp.robot_init_state : particles[1].robot_state
    elseif isa(b, MOSBelief)
        b.robot_state
    else
        pomdp.robot_init_state
    end
    
    # Simple default policy
    if robot_state.camera_direction == :look
        return FIND
    else
        return rand() < 0.5 ? LOOK : rand([MOVE_NORTH, MOVE_SOUTH, MOVE_EAST, MOVE_WEST])
    end
end

# Helper to sample from factored belief
function sample_from_factored_belief(pomdp::MOSPOMDP{K}, b::MOSBelief{K}) where K
    robot_state = b.robot_state
    
    # Sample object positions
    sampled_objects = ObjectState[]
    for obj in pomdp.target_objects
        if obj.objid in robot_state.objects_found
            # Use true position for found objects
            push!(sampled_objects, obj)
        else
            # Sample from belief distribution
            dist = b.object_beliefs[obj.objid]
            positions = collect(keys(dist))
            probs = [dist[p] for p in positions]
            probs ./= sum(probs)  # Normalize
            
            idx = sample(1:length(positions), Weights(probs))
            sampled_pos = positions[idx]
            push!(sampled_objects, ObjectState(obj.objid, obj.objclass, sampled_pos))
        end
    end
    
    return MOSState(robot_state, SVector{K}(sampled_objects...), pomdp.obstacles)
end

# ========================= EPISODE RUNNER IMPLEMENTATIONS =========================

function _run_episode_with_mcts_impl(pomdp::MOSPOMDP, mcts_policy, updater, b0, s0, max_steps, debug::Bool)
    b = b0
    s = s0
    total_reward = 0.0
    γ = discount(pomdp)
    n_actions = 0
    objects_found = 0
    
    K = length(pomdp.target_objects)
    
    if debug
        println("\n" * "="^60)
        println("MCTS EPISODE - Multi-Object Search")
        println("="^60)
        println("Grid size: $(pomdp.map_size)")
        println("Number of objects: $K")
        println("Starting position: $(s.robot_state.pose)")
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        a = action(mcts_policy, b)
        
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        total_reward += γ^t * r
        n_actions += 1
        
        # Track objects found
        newly_found = setdiff(sp.robot_state.objects_found, s.robot_state.objects_found)
        if !isempty(newly_found)
            objects_found += length(newly_found)
            if debug
                println("Step $t: FOUND OBJECT(S) $(collect(newly_found)) - Reward: $r")
            end
        elseif debug && r < 0
            println("Step $t: Penalty - Reward: $r")
        end
        
        if isterminal(pomdp, sp)
            accuracy = objects_found == K
            if debug
                println("\n" * "="^60)
                println("EPISODE COMPLETE")
                println("  Objects found: $objects_found / $K")
                println("  Total reward: $total_reward")
                println("  Actions taken: $n_actions")
                println("  Success: $accuracy")
                println("="^60 * "\n")
            end
            return total_reward, accuracy, n_actions
        end
        
        bp = update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    if debug
        println("Max steps reached. Found $objects_found / $K objects")
    end
    
    accuracy = objects_found == K
    return total_reward, accuracy, n_actions
end

function _run_raw_value_episode_gnn_impl(pomdp::MOSPOMDP, model, graph_converter::Function,
                                        updater, b0, s0, max_steps::Int,
                                        override_model_train_mode::Union{Nothing, String},
                                        n_obs::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    objects_found = 0
    K = length(pomdp.target_objects)
    
    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end
    
    can_compute_value = effective_train_mode != "policy_only"
    
    if debug
        println("\n" * "="^60)
        println("RAW VALUE EPISODE - Multi-Object Search")
        println("="^60)
        println("Grid size: $(pomdp.map_size)")
        println("Number of objects: $K")
        println("Model mode: $effective_train_mode")
        println("Can compute value: $can_compute_value")
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        if can_compute_value
            a = select_greedy_action_by_value_gnn(pomdp, model, graph_converter, b, updater,
                                                 effective_train_mode, n_obs)
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        newly_found = setdiff(sp.robot_state.objects_found, s.robot_state.objects_found)
        if !isempty(newly_found)
            objects_found += length(newly_found)
            if debug
                println("Step $t: Found object(s) $(collect(newly_found))")
            end
        end
        
        if POMDPs.isterminal(pomdp, sp)
            accuracy = objects_found == K
            if debug
                println("\nEpisode complete: $objects_found/$K objects, reward=$total_reward")
            end
            return total_reward, accuracy, n_actions
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    accuracy = objects_found == K
    return total_reward, accuracy, n_actions
end

function _run_raw_policy_episode_impl(pomdp::MOSPOMDP, model, graph_converter::Function,
                                     updater, b0, s0, max_steps::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    objects_found = 0
    K = length(pomdp.target_objects)
    
    capabilities = check_model_capabilities(model)
    
    if !capabilities.can_compute_policy
        @warn "Model cannot compute policy, using random policy"
    end
    
    for t in 0:(max_steps-1)
        if capabilities.can_compute_policy
            policy_probs = GammaZeroEvaluation.gnn_policy_lookup(model, graph_converter, b, pomdp)
            action_space = POMDPs.actions(pomdp)
            a = action_space[sample(1:length(action_space), Weights(policy_probs))]
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        newly_found = setdiff(sp.robot_state.objects_found, s.robot_state.objects_found)
        objects_found += length(newly_found)
        
        if POMDPs.isterminal(pomdp, sp)
            break
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    accuracy = objects_found == K
    return total_reward, accuracy, n_actions
end