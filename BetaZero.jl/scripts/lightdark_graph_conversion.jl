# scripts/lightdark_graph_conversion_enhanced.jl

using Random
using StatsBase
using GNNGraphs
using MCTS
using POMDPs
using POMDPTools
using Statistics
using LinearAlgebra

# ========================= CONFIGURATION =========================
# Centralized configuration for easy feature management
const LIGHTDARK_FEATURES = Dict(
    :node_features => 120,  # Expanded to match LaserTag/RockSample
    :edge_features => 50,   # Expanded edge features
    :global_features => 120, # Match node features for consistency
)

const FEATURE_RANGES = Dict(
    # Base features (1-20)
    :node_type => 1:5,
    :action_type => 6:10,
    :object_type => 11:15,
    :position => 16:17,
    :belief => 18:19,
    :goal_status => 20:20,
    
    # Enhanced action features (21-80)
    :action_validity => 21:25,
    :action_progress => 26:35,
    :action_value => 36:45,
    :action_context => 46:55,
    :action_comparison => 56:65,
    :action_uncertainty => 66:75,
    :action_risk => 76:80,
    
    # Predicate and state features (81-100)
    :predicate_instance => 81:85,
    :belief_discretization => 86:90,
    :particle_support => 91:95,
    :state_phase => 96:100,
    
    # Domain-specific features (101-120)
    :lightdark_specific => 101:110,
    :temporal_features => 111:115,
    :reserved => 116:120,
)

# Belief discretization thresholds
const LIGHTDARK_BELIEF_THRESHOLDS = [0.3, 0.7]
const MIN_PARTICLE_SUPPORT = 0.2
const LIGHT_POSITION = 5.0
const LIGHT_RADIUS = 2.0

# ========================= DATA STRUCTURES =========================

struct LightDarkBeliefParticle
    position::Float64
    weight::Float64
end

struct LightDarkBelief
    particles::Vector{LightDarkBeliefParticle}
    position_range::Tuple{Float64, Float64}
    goal_position::Float64
    light_position::Float64
    light_radius::Float64
    time_step::Int
end

struct PredicateInstance
    predicate_type::Symbol
    arguments::Vector{String}
    belief_level::Symbol
    particle_support::Float64
end

struct GraphNode
    node_type::Symbol
    name::String
    features::Vector{Float64}
    properties::Dict{Symbol, Any}
end

struct GraphEdgeWithFeatures
    source::Int
    target::Int
    edge_type::Symbol
    weight::Float64
    features::Vector{Float64}
end

struct HeteroBeliefGraph
    regular_nodes::Vector{GraphNode}
    global_node::GraphNode
    edges::Vector{GraphEdgeWithFeatures}
    node_index::Dict{String, Int}
    metadata::Dict{Symbol, Any}
end

# ========================= FEATURE CREATION MODULE =========================

"""
Modular feature creation system for nodes
"""
mutable struct LightDarkNodeFeatureBuilder
    features::Vector{Float64}
    
    function LightDarkNodeFeatureBuilder()
        new(zeros(LIGHTDARK_FEATURES[:node_features]))  # 120 features for LaserTag
    end
end

# Alias for backward compatibility within this module
#const LightDarkNodeFeatureBuilder = LightDarkTagLightDarkNodeFeatureBuilder 

function set_node_type!(builder::LightDarkNodeFeatureBuilder, node_type::Symbol)
    idx_range = FEATURE_RANGES[:node_type]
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
    end
    return builder
end

function set_action_type!(builder::LightDarkNodeFeatureBuilder, action_type::Symbol)
    idx_range = FEATURE_RANGES[:action_type]
    builder.features[idx_range] .= 0.0
    
    if action_type == :move_left
        builder.features[6] = 1.0
    elseif action_type == :move_right
        builder.features[7] = 1.0
    elseif action_type == :stop
        builder.features[8] = 1.0
    # Reserved 9-10 for future actions
    end
    return builder
end

function set_object_type!(builder::LightDarkNodeFeatureBuilder, object_type::Symbol)
    idx_range = FEATURE_RANGES[:object_type]
    builder.features[idx_range] .= 0.0
    
    if object_type == :agent
        builder.features[11] = 1.0
    elseif object_type == :goal
        builder.features[12] = 1.0
    elseif object_type == :light_region
        builder.features[13] = 1.0
    elseif object_type == :location
        builder.features[14] = 1.0
    # Reserved 15 for future object types
    end
    return builder
end

function set_position!(builder::LightDarkNodeFeatureBuilder, position::Float64, normalize::Bool, position_range::Tuple{Float64, Float64})
    if normalize
        normalized_pos = (position - position_range[1]) / (position_range[2] - position_range[1])
        builder.features[16] = normalized_pos
    else
        builder.features[16] = position
    end
    builder.features[17] = position / max(abs(position_range[1]), abs(position_range[2]))  # Alternative normalization
    return builder
end

function set_belief!(builder::LightDarkNodeFeatureBuilder, belief_prob::Float64, belief_entropy::Float64)
    builder.features[18] = belief_prob
    builder.features[19] = belief_entropy
    return builder
end

function set_goal_status!(builder::LightDarkNodeFeatureBuilder, goal_achieved::Float64)
    builder.features[20] = goal_achieved
    return builder
end

function set_action_features!(builder::LightDarkNodeFeatureBuilder, features::Dict{Symbol, Any})
    # Validity features (21-25)
    if haskey(features, :validity)
        validity = features[:validity]
        builder.features[21] = get(validity, :is_valid, 0.0)
        builder.features[22] = get(validity, :in_bounds, 0.0)
        builder.features[23] = get(validity, :precondition_met, 0.0)
        builder.features[24] = get(validity, :goal_compatible, 0.0)
        builder.features[25] = get(validity, :risk_level, 0.0)
    end
    
    # Progress features (26-35)
    if haskey(features, :progress)
        progress = features[:progress]
        builder.features[26:35] .= get(progress, :values, zeros(10))
    end
    
    # Value features (36-45)
    if haskey(features, :value)
        value = features[:value]
        builder.features[36:45] .= get(value, :estimates, zeros(10))
    end
    
    # Context features (46-55)
    if haskey(features, :context)
        context = features[:context]
        builder.features[46:55] .= get(context, :state_info, zeros(10))
    end
    
    # Comparison features (56-65)
    if haskey(features, :comparison)
        comparison = features[:comparison]
        builder.features[56:65] .= get(comparison, :relative_values, zeros(10))
    end
    
    # Uncertainty features (66-75)
    if haskey(features, :uncertainty)
        uncertainty = features[:uncertainty]
        builder.features[66:75] .= get(uncertainty, :belief_info, zeros(10))
    end
    
    # Risk features (76-80)
    if haskey(features, :risk)
        risk = features[:risk]
        builder.features[76:80] .= get(risk, :assessments, zeros(5))
    end
    
    return builder
end

function set_predicate_features!(builder::LightDarkNodeFeatureBuilder, features::Dict{Symbol, Any})
    # Predicate instance features (81-85)
    if haskey(features, :predicate_instance)
        pred = features[:predicate_instance]
        builder.features[81] = get(pred, :is_instance, 0.0)
        builder.features[82] = get(pred, :belief_low, 0.0)
        builder.features[83] = get(pred, :belief_uncertain, 0.0)
        builder.features[84] = get(pred, :belief_high, 0.0)
        builder.features[85] = get(pred, :support, 0.0)
    end
    
    # Belief discretization features (86-90)
    if haskey(features, :belief_disc)
        disc = features[:belief_disc]
        builder.features[86:90] .= get(disc, :values, zeros(5))
    end
    
    # Particle support features (91-95)
    if haskey(features, :particle)
        particle = features[:particle]
        builder.features[91:95] .= get(particle, :stats, zeros(5))
    end
    
    # State phase features (96-100)
    if haskey(features, :phase)
        phase = features[:phase]
        builder.features[96:100] .= get(phase, :indicators, zeros(5))
    end
    
    return builder
end

function set_lightdark_specific!(builder::LightDarkNodeFeatureBuilder, features::Dict{Symbol, Any})
    # LightDark-specific features (101-110)
    if haskey(features, :lightdark)
        ld = features[:lightdark]
        builder.features[101] = get(ld, :in_light, 0.0)
        builder.features[102] = get(ld, :light_distance, 0.0)
        builder.features[103] = get(ld, :observation_quality, 0.0)
        builder.features[104] = get(ld, :exploration_value, 0.0)
        builder.features[105] = get(ld, :goal_proximity, 0.0)
        builder.features[106:110] .= get(ld, :reserved, zeros(5))
    end
    return builder
end

function build(builder::LightDarkNodeFeatureBuilder)
    return copy(builder.features)
end

# ========================= EDGE FEATURE CREATION =========================

mutable struct LightDarkEdgeFeatureBuilder
    features::Vector{Float64}
    
    function LightDarkEdgeFeatureBuilder()
        new(zeros(LIGHTDARK_FEATURES[:edge_features]))  # 50 features for LaserTag  
    end
end

# Alias for backward compatibility within this module
#const LightDarkEdgeFeatureBuilder = LightDarkLightDarkEdgeFeatureBuilder 

function set_edge_type!(builder::LightDarkEdgeFeatureBuilder, edge_type::Symbol)
    # Basic edge types (1-10)
    if edge_type == :action_object
        builder.features[1] = 1.0
    elseif edge_type == :object_action
        builder.features[2] = 1.0
    elseif edge_type == :predicate_object
        builder.features[3] = 1.0
    elseif edge_type == :object_predicate
        builder.features[4] = 1.0
    elseif edge_type == :location_object
        builder.features[5] = 1.0
    elseif edge_type == :object_location
        builder.features[6] = 1.0
    elseif edge_type == :goal_object
        builder.features[7] = 1.0
    elseif edge_type == :object_goal
        builder.features[8] = 1.0
    elseif edge_type == :action_predicate
        builder.features[9] = 1.0
    elseif edge_type == :predicate_action
        builder.features[10] = 1.0
    end
    return builder
end

function set_edge_weight!(builder::LightDarkEdgeFeatureBuilder, weight::Float64)
    builder.features[11] = weight
    return builder
end

function set_argument_position!(builder::LightDarkEdgeFeatureBuilder, position::Union{Int, Nothing})
    if position == 1
        builder.features[12] = 1.0
    elseif position == 2
        builder.features[13] = 1.0
    end
    return builder
end

function set_relational_features!(builder::LightDarkEdgeFeatureBuilder, features::Dict{Symbol, Any})
    # Spatial relationship features (14-20)
    if haskey(features, :spatial)
        spatial = features[:spatial]
        builder.features[14] = get(spatial, :distance, 0.0)
        builder.features[15] = get(spatial, :normalized_distance, 0.0)
        builder.features[16] = get(spatial, :direction, 0.0)
        builder.features[17:20] .= get(spatial, :reserved, zeros(4))
    end
    
    # Semantic relationship features (21-30)
    if haskey(features, :semantic)
        semantic = features[:semantic]
        builder.features[21:30] .= get(semantic, :compatibility, zeros(10))
    end
    
    # Particle support features (31-35)
    if haskey(features, :particle_support)
        support = features[:particle_support]
        builder.features[31] = get(support, :value, 0.0)
        builder.features[32] = get(support, :unanimous, 0.0)
        builder.features[33] = get(support, :strong, 0.0)
        builder.features[34] = get(support, :weak, 0.0)
        builder.features[35] = get(support, :split, 0.0)
    end
    
    # Precondition features (36-40)
    if haskey(features, :precondition)
        precond = features[:precondition]
        builder.features[36] = get(precond, :is_precondition, 0.0)
        builder.features[37] = get(precond, :satisfaction_level, 0.0)
        builder.features[38:40] .= get(precond, :requirements, zeros(3))
    end
    
    # Information value features (41-45)
    if haskey(features, :information)
        info = features[:information]
        builder.features[41] = get(info, :entropy_reduction, 0.0)
        builder.features[42] = get(info, :observation_quality, 0.0)
        builder.features[43:45] .= get(info, :metrics, zeros(3))
    end
    
    # Global context (46-50)
    if haskey(features, :global_context)
        global_ctx = features[:global_context]
        builder.features[46:50] .= get(global_ctx, :state_summary, zeros(5))
    end
    
    return builder
end

function build(builder::LightDarkEdgeFeatureBuilder)
    return copy(builder.features)
end

# ========================= HELPER FUNCTIONS =========================

compute_entropy(p) = p > 0 && p < 1 ? -p*log(p) - (1-p)*log(1-p) : 0.0
compute_distance(pos1, pos2) = abs(pos1 - pos2)
normalize_position(pos, range) = (pos - range[1]) / (range[2] - range[1])

function safe_divide(numerator, denominator, default=0.0)
    if isnan(numerator) || isnan(denominator) || denominator == 0
        return default
    end
    result = numerator / denominator
    return isnan(result) || isinf(result) ? default : result
end

function discretize_belief(belief_val::Float64)
    if belief_val < LIGHTDARK_BELIEF_THRESHOLDS[1]
        return :low
    elseif belief_val < LIGHTDARK_BELIEF_THRESHOLDS[2]
        return :uncertain
    else
        return :high
    end
end

function categorize_support(support::Float64)
    if support > 0.95
        return :unanimous
    elseif support > 0.7
        return :strong
    elseif support > 0.3
        return :weak
    else
        return :split
    end
end

function in_light_region(position::Float64, light_pos::Float64, light_radius::Float64)
    return abs(position - light_pos) <= light_radius
end

function observation_quality(position::Float64, light_pos::Float64, light_radius::Float64)
    if in_light_region(position, light_pos, light_radius)
        return 1.0  # Perfect observation
    else
        # Observation quality decays with distance from light
        dist_from_light = abs(position - light_pos)
        return exp(-0.5 * (dist_from_light - light_radius))
    end
end

# ========================= ACTION FEATURE COMPUTATION =========================

function compute_movement_features(
    action_type::Symbol,
    current_pos_mean::Float64,
    current_pos_std::Float64,
    goal_pos::Float64,
    light_pos::Float64,
    light_radius::Float64,
    position_range::Tuple{Float64, Float64},
    particles::Vector{LightDarkBeliefParticle}
)
    features = Dict{Symbol, Any}()
    
    # Determine new position based on action
    move_amount = if action_type == :move_left
        -1.0
    elseif action_type == :move_right
        1.0
    else  # :stop
        0.0
    end
    
    new_pos = current_pos_mean + move_amount
    is_valid = position_range[1] <= new_pos <= position_range[2]
    
    # Validity features
    features[:validity] = Dict(
        :is_valid => is_valid,
        :in_bounds => is_valid,
        :precondition_met => true,  # Movement always allowed
        :goal_compatible => action_type == :stop ? abs(current_pos_mean - goal_pos) < 1.0 : true,
        :risk_level => is_valid ? 0.0 : 1.0
    )
    
    # Progress features
    progress_values = zeros(10)
    
    # Progress toward goal
    curr_dist_to_goal = abs(current_pos_mean - goal_pos)
    new_dist_to_goal = abs(new_pos - goal_pos)
    progress_values[1] = safe_divide(curr_dist_to_goal - new_dist_to_goal, 
                                    position_range[2] - position_range[1])
    progress_values[2] = exp(-0.2 * new_dist_to_goal)  # Goal proximity score
    
    # Progress toward light region (for better observations)
    curr_dist_to_light = abs(current_pos_mean - light_pos)
    new_dist_to_light = abs(new_pos - light_pos)
    progress_values[3] = safe_divide(curr_dist_to_light - new_dist_to_light,
                                    position_range[2] - position_range[1])
    progress_values[4] = in_light_region(new_pos, light_pos, light_radius) ? 1.0 : 0.0
    
    # Uncertainty reduction potential
    current_obs_quality = observation_quality(current_pos_mean, light_pos, light_radius)
    new_obs_quality = observation_quality(new_pos, light_pos, light_radius)
    progress_values[5] = new_obs_quality - current_obs_quality
    
    # Exploration value (moving to high-uncertainty areas)
    progress_values[6] = current_pos_std * exp(-0.1 * new_dist_to_light)
    
    features[:progress] = Dict(:values => progress_values)
    
    # Value estimates
    value_estimates = zeros(10)
    value_estimates[1] = is_valid ? 1.0 : -1.0
    value_estimates[2] = progress_values[1]  # Goal progress value
    value_estimates[3] = progress_values[5]  # Information value
    
    # Stop action value (when near goal)
    if action_type == :stop
        value_estimates[4] = exp(-curr_dist_to_goal)  # Higher when closer to goal
        value_estimates[5] = current_pos_std < 2.0 ? 1.0 : -1.0  # Penalize stopping with high uncertainty
    end
    
    features[:value] = Dict(:estimates => value_estimates)
    
    # Context information
    context_info = zeros(10)
    context_info[1] = normalize_position(current_pos_mean, position_range)
    context_info[2] = normalize_position(new_pos, position_range)
    context_info[3] = current_pos_std / (position_range[2] - position_range[1])
    context_info[4] = current_obs_quality
    context_info[5] = new_obs_quality
    
    features[:context] = Dict(:state_info => context_info)
    
    # Uncertainty features
    uncertainty_info = zeros(10)
    uncertainty_info[1] = current_pos_std
    uncertainty_info[2] = compute_entropy(0.5 + 0.5 * exp(-current_pos_std))
    
    # How uncertain are we about being at the goal?
    goal_prob = sum(abs(p.position - goal_pos) < 1.0 ? p.weight : 0.0 for p in particles)
    uncertainty_info[3] = goal_prob
    uncertainty_info[4] = compute_entropy(goal_prob)
    
    features[:uncertainty] = Dict(:belief_info => uncertainty_info)
    
    # Risk assessment
    risk_assessments = zeros(5)
    risk_assessments[1] = is_valid ? 0.0 : 1.0  # Out of bounds risk
    risk_assessments[2] = action_type == :stop && curr_dist_to_goal > 1.0 ? 1.0 : 0.0  # Stopping too far
    risk_assessments[3] = current_pos_std / 10.0  # Uncertainty risk
    
    features[:risk] = Dict(:assessments => risk_assessments)
    
    return features
end

function compute_action_comparison_features(
    action_type::Symbol,
    action_features::Dict{Symbol, Any},
    all_action_features::Vector{Tuple{Symbol, Dict{Symbol, Any}}}
)
    comparison = zeros(10)
    
    if haskey(action_features, :value)
        my_value = sum(action_features[:value][:estimates][1:3])
        other_values = [sum(f[:value][:estimates][1:3]) for (a, f) in all_action_features if a != action_type]
        
        if !isempty(other_values)
            comparison[1] = my_value > maximum(other_values) ? 1.0 : 0.0
            comparison[2] = my_value > mean(other_values) ? 1.0 : 0.0
            comparison[3] = safe_divide(my_value - mean(other_values), std(other_values))
        end
    end
    
    if haskey(action_features, :progress)
        my_progress = action_features[:progress][:values][1]  # Goal progress
        other_progress = [f[:progress][:values][1] for (a, f) in all_action_features if a != action_type]
        
        if !isempty(other_progress)
            comparison[4] = my_progress > maximum(other_progress) ? 1.0 : 0.0
            comparison[5] = my_progress > mean(other_progress) ? 1.0 : 0.0
        end
    end
    
    return Dict(:comparison => Dict(:relative_values => comparison))
end

# ========================= MAIN CONVERSION FUNCTIONS =========================

function create_lightdark_graph_converter(pomdp=nothing)
    return function(b)
        return lightdark_graph_converter_enhanced(b, pomdp)
    end
end

function lightdark_graph_converter_enhanced(b, pomdp=nothing)
    # Get normalization settings
    normalize_features = true  # Default to true, can be made configurable
    
    # Extract particles and weights
    particles = ParticleFilters.particles(b)
    weights = ones(length(particles)) / length(particles)
    
    # Convert to LightDarkBelief structure
    ld_particles = [LightDarkBeliefParticle(p.y, w) for (p, w) in zip(particles, weights)]
    
    # Compute belief statistics
    positions = [p.position for p in ld_particles]
    weights_vec = [p.weight for p in ld_particles]
    mean_pos = sum(positions .* weights_vec)
    std_pos = sqrt(sum(((positions .- mean_pos).^2) .* weights_vec))
    
    # Domain parameters
    position_range = (-10.0, 10.0)
    goal_position = 0.0
    light_position = LIGHT_POSITION
    light_radius = LIGHT_RADIUS
    time_step = 0  # Can be tracked if needed
    
    ld_belief = LightDarkBelief(
        ld_particles,
        position_range,
        goal_position,
        light_position,
        light_radius,
        time_step
    )
    
    # Convert to enhanced graph
    graph = lightdark_belief_to_enhanced_hetero_graph(ld_belief, normalize_features)
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    
    return gnn_graph
end

function lightdark_belief_to_enhanced_hetero_graph(
    belief::LightDarkBelief,
    normalize::Bool = true
)
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()
    
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end
    
    # Compute belief statistics
    positions = [p.position for p in belief.particles]
    weights = [p.weight for p in belief.particles]
    mean_pos = sum(positions .* weights)
    std_pos = sqrt(sum(((positions .- mean_pos).^2) .* weights))
    
    # Sample particles for discrete representation
    k = min(20, length(belief.particles))
    sampled_indices = sample(1:length(belief.particles), Weights(weights), k, replace=true)
    sampled_particles = belief.particles[sampled_indices]
    
    # Create location nodes
    position_discretization = 1.0
    location_indices = Dict{Float64, Int}()
    
    for pos in belief.position_range[1]:position_discretization:belief.position_range[2]
        builder = LightDarkNodeFeatureBuilder()
        set_node_type!(builder, :location)
        set_position!(builder, pos, normalize, belief.position_range)
        
        # Add light region features
        lightdark_features = Dict{Symbol, Any}(
            :lightdark => Dict(
                :in_light => in_light_region(pos, belief.light_position, belief.light_radius) ? 1.0 : 0.0,
                :light_distance => abs(pos - belief.light_position) / (belief.position_range[2] - belief.position_range[1]),
                :observation_quality => observation_quality(pos, belief.light_position, belief.light_radius),
                :goal_proximity => exp(-0.2 * abs(pos - belief.goal_position))
            )
        )
        set_lightdark_specific!(builder, lightdark_features)
        
        loc_name = "loc_$(pos)"
        loc_node = GraphNode(:location, loc_name, build(builder), Dict())
        location_indices[pos] = add_regular_node!(loc_node)
    end
    
    # Create object nodes
    
    # Agent node
    agent_builder = LightDarkNodeFeatureBuilder()
    set_node_type!(agent_builder, :object)
    set_object_type!(agent_builder, :agent)
    set_position!(agent_builder, mean_pos, normalize, belief.position_range)
    set_belief!(agent_builder, 1.0, std_pos / (belief.position_range[2] - belief.position_range[1]))
    
    agent_node = GraphNode(:object, "agent", build(agent_builder), Dict())
    agent_idx = add_regular_node!(agent_node)
    
    # Goal node
    goal_builder = LightDarkNodeFeatureBuilder()
    set_node_type!(goal_builder, :goal)
    set_position!(goal_builder, belief.goal_position, normalize, belief.position_range)
    
    # Check if goal is achieved
    goal_prob = sum(abs(p.position - belief.goal_position) < 1.0 ? p.weight : 0.0 for p in belief.particles)
    set_goal_status!(goal_builder, goal_prob)
    
    goal_node = GraphNode(:goal, "goal", build(goal_builder), Dict())
    goal_idx = add_regular_node!(goal_node)
    
    # Light region node
    light_builder = LightDarkNodeFeatureBuilder()
    set_node_type!(light_builder, :object)
    set_object_type!(light_builder, :light_region)
    set_position!(light_builder, belief.light_position, normalize, belief.position_range)
    
    light_node = GraphNode(:object, "light_region", build(light_builder), Dict())
    light_idx = add_regular_node!(light_node)
    
    # Create action nodes with enhanced features
    action_types = [:move_left, :stop, :move_right]
    action_indices = Dict{Symbol, Int}()
    all_action_features = Tuple{Symbol, Dict{Symbol, Any}}[]
    
    # First pass: compute features for all actions
    for action_type in action_types
        action_features = compute_movement_features(
            action_type,
            mean_pos,
            std_pos,
            belief.goal_position,
            belief.light_position,
            belief.light_radius,
            belief.position_range,
            belief.particles
        )
        push!(all_action_features, (action_type, action_features))
    end
    
    # Second pass: create action nodes with comparison features
    for (action_type, action_features) in all_action_features
        builder = LightDarkNodeFeatureBuilder()
        set_node_type!(builder, :action)
        set_action_type!(builder, action_type)
        set_action_features!(builder, action_features)
        
        # Add comparison features
        comparison_features = compute_action_comparison_features(
            action_type,
            action_features,
            all_action_features
        )
        set_action_features!(builder, comparison_features)
        
        action_name = string(action_type)
        action_node = GraphNode(:action, action_name, build(builder), Dict())
        action_indices[action_type] = add_regular_node!(action_node)
    end
    
    # Create predicate instance nodes based on discretized beliefs
    predicate_instances = PredicateInstance[]
    predicate_indices = Dict{String, Int}()
    
    # Discretize position beliefs
    location_counts = Dict{Float64, Int}()
    for particle in sampled_particles
        disc_pos = round(particle.position / position_discretization) * position_discretization
        disc_pos = clamp(disc_pos, belief.position_range[1], belief.position_range[2])
        location_counts[disc_pos] = get(location_counts, disc_pos, 0) + 1
    end
    
    # Create atLocation predicate instances
    for (loc, count) in location_counts
        prob = count / k
        if prob > MIN_PARTICLE_SUPPORT
            belief_level = discretize_belief(prob)
            
            pred_inst = PredicateInstance(
                :atLocation,
                ["agent", "loc_$(loc)"],
                belief_level,
                prob
            )
            push!(predicate_instances, pred_inst)
            
            # Create node for this predicate instance
            pred_builder = LightDarkNodeFeatureBuilder()
            set_node_type!(pred_builder, :predicate)
            
            pred_features = Dict{Symbol, Any}(
                :predicate_instance => Dict(
                    :is_instance => 1.0,
                    :belief_low => belief_level == :low ? 1.0 : 0.0,
                    :belief_uncertain => belief_level == :uncertain ? 1.0 : 0.0,
                    :belief_high => belief_level == :high ? 1.0 : 0.0,
                    :support => prob
                ),
                :belief_disc => Dict(
                    :values => [prob, compute_entropy(prob), 0.0, 0.0, 0.0]
                )
            )
            set_predicate_features!(pred_builder, pred_features)
            
            pred_name = "atLocation_agent_$(loc)_$(belief_level)"
            pred_node = GraphNode(:predicate_instance, pred_name, build(pred_builder), Dict())
            pred_idx = add_regular_node!(pred_node)
            predicate_indices[pred_name] = pred_idx
            
            # Connect predicate to agent and location
            add_edge_with_features!(edges, pred_idx, agent_idx, :predicate_object, prob,
                                   belief, 1, prob)
            add_edge_with_features!(edges, agent_idx, pred_idx, :object_predicate, prob,
                                   belief, 1, prob)
            
            if haskey(location_indices, loc)
                add_edge_with_features!(edges, pred_idx, location_indices[loc], :predicate_location, prob,
                                       belief, 2, prob)
                add_edge_with_features!(edges, location_indices[loc], pred_idx, :location_predicate, prob,
                                       belief, 2, prob)
            end
        end
    end
    
    # Create nearGoal predicate
    goal_tolerance = 1.0
    near_goal_count = count(p -> abs(p.position - belief.goal_position) <= goal_tolerance, sampled_particles)
    near_goal_prob = near_goal_count / k
    
    if near_goal_prob > 0.01
        near_goal_level = discretize_belief(near_goal_prob)
        
        near_goal_inst = PredicateInstance(
            :nearGoal,
            ["agent"],
            near_goal_level,
            near_goal_prob
        )
        push!(predicate_instances, near_goal_inst)
        
        near_goal_builder = LightDarkNodeFeatureBuilder()
        set_node_type!(near_goal_builder, :predicate)
        
        near_goal_features = Dict{Symbol, Any}(
            :predicate_instance => Dict(
                :is_instance => 1.0,
                :belief_low => near_goal_level == :low ? 1.0 : 0.0,
                :belief_uncertain => near_goal_level == :uncertain ? 1.0 : 0.0,
                :belief_high => near_goal_level == :high ? 1.0 : 0.0,
                :support => near_goal_prob
            )
        )
        set_predicate_features!(near_goal_builder, near_goal_features)
        
        # LightDark specific: being near goal is valuable
        lightdark_features = Dict{Symbol, Any}(
            :lightdark => Dict(
                :goal_proximity => near_goal_prob,
                :reserved => zeros(5)
            )
        )
        set_lightdark_specific!(near_goal_builder, lightdark_features)
        
        near_goal_name = "nearGoal_agent_$(near_goal_level)"
        near_goal_node = GraphNode(:predicate_instance, near_goal_name, build(near_goal_builder), Dict())
        near_goal_idx = add_regular_node!(near_goal_node)
        predicate_indices[near_goal_name] = near_goal_idx
        
        # Connect nearGoal predicate
        add_edge_with_features!(edges, near_goal_idx, agent_idx, :predicate_object, near_goal_prob,
                               belief, 1, near_goal_prob)
        add_edge_with_features!(edges, agent_idx, near_goal_idx, :object_predicate, near_goal_prob,
                               belief, 1, near_goal_prob)
        add_edge_with_features!(edges, near_goal_idx, goal_idx, :predicate_object, near_goal_prob,
                               belief, nothing, near_goal_prob)
        add_edge_with_features!(edges, goal_idx, near_goal_idx, :object_predicate, near_goal_prob,
                               belief, nothing, near_goal_prob)
        
        # Connect stop action to nearGoal as precondition
        stop_idx = action_indices[:stop]
        precond_features = Dict{Symbol, Any}(
            :precondition => Dict(
                :is_precondition => 1.0,
                :satisfaction_level => near_goal_prob,
                :requirements => [1.0, 0.0, 0.0]  # Position requirement
            )
        )
        add_edge_with_features!(edges, stop_idx, near_goal_idx, :action_predicate, near_goal_prob,
                               belief, nothing, near_goal_prob, precond_features)
        add_edge_with_features!(edges, near_goal_idx, stop_idx, :predicate_action, near_goal_prob,
                               belief, nothing, near_goal_prob, precond_features)
    end
    
    # Create inLightRegion predicate
    in_light_count = count(p -> in_light_region(p.position, belief.light_position, belief.light_radius), 
                          sampled_particles)
    in_light_prob = in_light_count / k
    
    if in_light_prob > 0.01
        in_light_level = discretize_belief(in_light_prob)
        
        in_light_inst = PredicateInstance(
            :inLightRegion,
            ["agent"],
            in_light_level,
            in_light_prob
        )
        push!(predicate_instances, in_light_inst)
        
        in_light_builder = LightDarkNodeFeatureBuilder()
        set_node_type!(in_light_builder, :predicate)
        
        in_light_features = Dict{Symbol, Any}(
            :predicate_instance => Dict(
                :is_instance => 1.0,
                :belief_low => in_light_level == :low ? 1.0 : 0.0,
                :belief_uncertain => in_light_level == :uncertain ? 1.0 : 0.0,
                :belief_high => in_light_level == :high ? 1.0 : 0.0,
                :support => in_light_prob
            )
        )
        set_predicate_features!(in_light_builder, in_light_features)
        
        # LightDark specific: being in light improves observation
        lightdark_features = Dict{Symbol, Any}(
            :lightdark => Dict(
                :in_light => in_light_prob,
                :observation_quality => in_light_prob,
                :reserved => zeros(5)
            )
        )
        set_lightdark_specific!(in_light_builder, lightdark_features)
        
        in_light_name = "inLightRegion_agent_$(in_light_level)"
        in_light_node = GraphNode(:predicate_instance, in_light_name, build(in_light_builder), Dict())
        in_light_idx = add_regular_node!(in_light_node)
        predicate_indices[in_light_name] = in_light_idx
        
        # Connect inLightRegion predicate
        add_edge_with_features!(edges, in_light_idx, agent_idx, :predicate_object, in_light_prob,
                               belief, 1, in_light_prob)
        add_edge_with_features!(edges, agent_idx, in_light_idx, :object_predicate, in_light_prob,
                               belief, 1, in_light_prob)
        add_edge_with_features!(edges, in_light_idx, light_idx, :predicate_object, in_light_prob,
                               belief, nothing, in_light_prob)
        add_edge_with_features!(edges, light_idx, in_light_idx, :object_predicate, in_light_prob,
                               belief, nothing, in_light_prob)
    end
    
    # Connect action nodes to objects
    for (action_type, action_idx) in action_indices
        # All actions connect to agent
        add_edge_with_features!(edges, action_idx, agent_idx, :action_object, 1.0,
                               belief, nothing, 1.0)
        add_edge_with_features!(edges, agent_idx, action_idx, :object_action, 1.0,
                               belief, nothing, 1.0)
        
        # Stop action connects to goal
        if action_type == :stop
            add_edge_with_features!(edges, action_idx, goal_idx, :action_object, 1.0,
                                   belief, nothing, 1.0)
            add_edge_with_features!(edges, goal_idx, action_idx, :object_action, 1.0,
                                   belief, nothing, 1.0)
        end
        
        # Movement actions have information-seeking edges to light region
        if action_type in [:move_left, :move_right]
            obs_quality = observation_quality(mean_pos, belief.light_position, belief.light_radius)
            info_features = Dict{Symbol, Any}(
                :information => Dict(
                    :entropy_reduction => std_pos * obs_quality,
                    :observation_quality => obs_quality,
                    :metrics => [std_pos, obs_quality, 0.0]
                )
            )
            add_edge_with_features!(edges, action_idx, light_idx, :action_object, obs_quality,
                                   belief, nothing, obs_quality, info_features)
            add_edge_with_features!(edges, light_idx, action_idx, :object_action, obs_quality,
                                   belief, nothing, obs_quality, info_features)
        end
    end
    
    # Create global node with comprehensive features
    global_builder = LightDarkNodeFeatureBuilder()
    global_features_dict = Dict{Symbol, Any}()
    
    # Basic state info
    global_features_dict[:context] = Dict(
        :state_info => [
            normalize_position(mean_pos, belief.position_range),
            std_pos / (belief.position_range[2] - belief.position_range[1]),
            Float64(length(predicate_instances)),
            Float64(belief.time_step) / 100.0,
            0.0
        ]
    )
    
    # Belief statistics
    if !isempty(predicate_instances)
        support_values = [p.particle_support for p in predicate_instances]
        global_features_dict[:particle] = Dict(
            :stats => [
                mean(support_values),
                std(support_values),
                minimum(support_values),
                maximum(support_values),
                sum(s > 0.7 for s in support_values) / length(support_values)
            ]
        )
    end
    
    # LightDark-specific global features
    global_features_dict[:lightdark] = Dict(
        :in_light => in_light_region(mean_pos, belief.light_position, belief.light_radius) ? 1.0 : 0.0,
        :light_distance => abs(mean_pos - belief.light_position) / (belief.position_range[2] - belief.position_range[1]),
        :observation_quality => observation_quality(mean_pos, belief.light_position, belief.light_radius),
        :exploration_value => std_pos * exp(-0.1 * abs(mean_pos - belief.goal_position)),
        :goal_proximity => exp(-0.2 * abs(mean_pos - belief.goal_position)),
        :reserved => zeros(5)
    )
    
    # Phase indicators
    exploration_phase = std_pos > 2.0 ? 1.0 : 0.0
    convergence_phase = std_pos < 1.0 ? 1.0 : 0.0
    goal_phase = abs(mean_pos - belief.goal_position) < 2.0 ? 1.0 : 0.0
    
    global_features_dict[:phase] = Dict(
        :indicators => [exploration_phase, convergence_phase, goal_phase, 0.0, 0.0]
    )
    
    set_action_features!(global_builder, global_features_dict)
    set_predicate_features!(global_builder, global_features_dict)
    set_lightdark_specific!(global_builder, global_features_dict)
    
    global_node = GraphNode(
        :global,
        "global",
        build(global_builder),
        Dict()
    )
    
    # Create metadata
    metadata = Dict{Symbol, Any}(
        :num_particles => length(belief.particles),
        :position_range => belief.position_range,
        :goal_position => belief.goal_position,
        :light_position => belief.light_position,
        :light_radius => belief.light_radius,
        :mean_position => mean_pos,
        :std_position => std_pos,
        :num_predicate_instances => length(predicate_instances),
        :normalized => normalize,
        :time_step => belief.time_step
    )
    
    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

# Helper function to add edges with features
function add_edge_with_features!(
    edges::Vector{GraphEdgeWithFeatures},
    src_idx::Int,
    dst_idx::Int,
    edge_type::Symbol,
    weight::Float64,
    belief::LightDarkBelief,
    arg_position::Union{Int, Nothing} = nothing,
    particle_support::Union{Float64, Nothing} = nothing,
    additional_features::Dict{Symbol, Any} = Dict{Symbol, Any}()
)
    edge_builder = LightDarkEdgeFeatureBuilder()
    set_edge_type!(edge_builder, edge_type)
    set_edge_weight!(edge_builder, weight)
    set_argument_position!(edge_builder, arg_position)
    
    # Add particle support features
    if particle_support !== nothing
        support_level = categorize_support(particle_support)
        support_features = Dict{Symbol, Any}(
            :particle_support => Dict(
                :value => particle_support,
                :unanimous => support_level == :unanimous ? 1.0 : 0.0,
                :strong => support_level == :strong ? 1.0 : 0.0,
                :weak => support_level == :weak ? 1.0 : 0.0,
                :split => support_level == :split ? 1.0 : 0.0
            )
        )
        set_relational_features!(edge_builder, support_features)
    end
    
    # Add any additional features
    if !isempty(additional_features)
        set_relational_features!(edge_builder, additional_features)
    end
    
    # Add global context
    positions = [p.position for p in belief.particles]
    weights = [p.weight for p in belief.particles]
    mean_pos = sum(positions .* weights)
    std_pos = sqrt(sum(((positions .- mean_pos).^2) .* weights))
    
    global_context = Dict{Symbol, Any}(
        :global_context => Dict(
            :state_summary => [
                mean_pos / max(abs(belief.position_range[1]), abs(belief.position_range[2])),
                std_pos / (belief.position_range[2] - belief.position_range[1]),
                in_light_region(mean_pos, belief.light_position, belief.light_radius) ? 1.0 : 0.0,
                exp(-0.2 * abs(mean_pos - belief.goal_position)),
                Float64(belief.time_step) / 100.0
            ]
        )
    )
    set_relational_features!(edge_builder, global_context)
    
    push!(edges, GraphEdgeWithFeatures(src_idx, dst_idx, edge_type, weight, build(edge_builder)))
end

# Generic function to convert HeteroBeliefGraph to GNNHeteroGraph
function hetero_belief_graph_to_gnn_explicit(graph::HeteroBeliefGraph)
    n_regular = length(graph.regular_nodes)
    
    # Create edge list and collect edge features
    src = Int[]
    dst = Int[]
    edge_feature_vectors = []
    
    for edge in graph.edges
        push!(src, edge.source)
        push!(dst, edge.target)
        push!(edge_feature_vectors, edge.features)
    end
    
    # Determine edge feature dimension from first edge (if edges exist)
    edge_feature_dim = length(graph.edges) > 0 ? length(graph.edges[1].features) : 0
    
    # Convert edge features to matrix
    edge_feature_matrix = if length(edge_feature_vectors) > 0
        Float32.(hcat(edge_feature_vectors...))
    else
        zeros(Float32, edge_feature_dim, 0)
    end
    
    # Create feature matrices for nodes
    regular_features = hcat([Float32.(node.features) for node in graph.regular_nodes]...)
    global_features = reshape(Float32.(graph.global_node.features), :, 1)

    # Build heterograph with edge data
    edge_data = (src, dst)
    
    g = GNNHeteroGraph(
        (:regular, :connects, :regular) => edge_data,
        (:global, :self, :global) => ([1], [1])  # Dummy self-loop
    )
    
    # Set node data
    g.ndata[:regular] = DataStore(x = regular_features)
    g.ndata[:global] = DataStore(x = global_features)
    
    # Set edge data with features
    if length(src) > 0
        g.edata[(:regular, :connects, :regular)] = DataStore(
            features = edge_feature_matrix,
            weight = Float32[edge.weight for edge in graph.edges]
        )
    else
        g.edata[(:regular, :connects, :regular)] = DataStore(
            features = zeros(Float32, edge_feature_dim, 0),
            weight = Float32[]
        )
    end
    
    g.edata[(:global, :self, :global)] = DataStore(
        features = zeros(Float32, 1, 1),
        weight = Float32[1.0]
    )
    
    return g
end

# Export the converter
const lightdark_graph_converter = lightdark_graph_converter_enhanced

#=
# Override GammaZero functions for MCTS integration
function GammaZero.solve_for_action_value(collector::GammaZeroUtils.GeneralMCTSCollector, belief)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    a = POMDPs.action(planner, belief)
    
    value = 0.0
    try
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            if hasproperty(tree, :q) && !isempty(tree.q)
                root_idx = tree.s_lookup[belief]
                if haskey(tree.q, (root_idx, a))
                    value = tree.q[(root_idx, a)]
                else
                    println("No Q value found for action $a at root.")
                end
            elseif hasproperty(tree, :v) && !isempty(tree.v)
                value = tree.v[1]
            else
                println("No Q or V values found in tree.")
            end
        else 
            println("No tree info available in planner info.")
        end
    catch e
        @debug "Could not extract value from tree: $e"
    end
    
    return a, value
end


function GammaZero.solve_for_action_value(collector::GammaZeroUtils.GeneralMCTSCollector, belief)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    a = POMDPs.action(planner, belief)
    
    value = 0.0
    
    # Check if it's a DPWPlanner
    if isa(planner, DPWPlanner)
        _, info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        if haskey(info, :tree)
            tree = info.tree
            if haskey(tree.s_lookup, belief)
                snode = tree.s_lookup[belief]
                if haskey(tree.a_lookup, (snode, a))
                    sanode = tree.a_lookup[(snode, a)]
                    value = tree.q[sanode]
                end
            end
        end
    elseif isa(planner, MCTSPlanner)
        # Handle vanilla MCTS differently
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        if haskey(info, :tree)
            tree = info.tree
            snode = get_state_node(tree, belief)
            for san in children(snode)
                if action(san) == a
                    value = q(san)
                    break
                end
            end
        end
    end
    
    return a, value
end
function GammaZero.solve_for_action_value(collector::GammaZeroUtils.GeneralMCTSCollector, belief)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    a = POMDPs.action(planner, belief)
    
    value = 0.0
    try
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        if haskey(info, :tree)
            tree = info.tree
            
            # DPW tree structure is different - q and n are indexed by action nodes
            if hasproperty(tree, :s_lookup) && haskey(tree.s_lookup, belief)
                snode = tree.s_lookup[belief]
                
                # Find the action node for this action
                if snode <= length(tree.children)
                    for sanode in tree.children[snode]
                        if sanode <= length(tree.a_labels) && tree.a_labels[sanode] == a
                            value = tree.q[sanode]
                            #println("Found Q-value for action $a: $value (visits: $(tree.n[sanode]))")
                            break
                        end
                    end
                end
            end
        end
    catch e
        println("Error extracting value: $e")
    end
    
    return a, value
end
=#
function GammaZero.solve_for_action_value(collector::GammaZeroUtils.GeneralMCTSCollector, belief)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    
    # Get action and info with counts
    a, info = POMDPTools.action_info(planner, belief, counts_in_info=true)
    
    value = 0.0
    if haskey(info, :counts)
        counts_dict = info[:counts]
        if haskey(counts_dict, a)
            visits, q_value = counts_dict[a]
            value = q_value
            #println("Action $a: Q=$q_value, visits=$visits")
        end
    end
    
    return a, value
end

function GammaZero.compute_policy_vector(collector::GammaZeroUtils.GeneralMCTSCollector, belief, pomdp)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    action_space = POMDPs.actions(pomdp)
    
    _, info = POMDPTools.action_info(planner, belief, counts_in_info=true)
    
    policy_vec = zeros(Float32, length(action_space))
    
    if haskey(info, :counts)
        counts_dict = info[:counts]
        total_visits = sum(first(v) for v in values(counts_dict))
        
        for (i, a) in enumerate(action_space)
            if haskey(counts_dict, a)
                visits, _ = counts_dict[a]
                policy_vec[i] = visits / total_visits
            end
        end
    else
        println("No counts info available; using uniform policy.")
        policy_vec .= 1.0 / length(action_space)
    end
    
    return policy_vec
end