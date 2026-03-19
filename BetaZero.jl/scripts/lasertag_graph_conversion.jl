# scripts/lasertag_graph_conversion_enhanced.jl

using LaserTag
using ParticleFilters
using Statistics
using LinearAlgebra
using POMDPTools
using StatsBase
using POMDPs
using StaticArrays  

# ========================= CONFIGURATION =========================
# Centralized configuration for easy feature management
const LASERTAG_FEATURES = Dict(
    :node_features => 120,  # Expanded from 17 to 120 for enhanced features
    :edge_features => 50,   # Expanded from 13 to 50
    :global_features => 120, # Match node features for consistency
)

const LASERTAG_FEATURE_RANGES = Dict(
    # Base features (1-20)
    :node_type => 1:5,
    :action_type => 6:10,
    :object_type => 11:12,
    :position => 13:14,
    :belief => 15:16,
    :visibility => 17:17,
    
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
    :lasertag_specific => 101:110,
    :temporal_features => 111:115,
    :reserved => 116:120,
)

# Belief discretization thresholds
const BELIEF_THRESHOLDS = [0.3, 0.7]
const MIN_PARTICLE_SUPPORT = 0.2

# ========================= DATA STRUCTURES =========================

struct LaserTagBeliefParticle
    robot_pos::SVector{2, Int}
    robot_belief::Union{Nothing, Matrix{Float64}}
    weight::Float64
end

struct LaserTagBelief
    particles::Vector{LaserTagBeliefParticle}
    agent_pos::SVector{2, Int}
    grid_size::Tuple{Int, Int}
    obstacles::Set{SVector{2, Int}}
    robot_position_known::Bool
    visibility_map::Union{Nothing, Matrix{Bool}}  # New: visibility from agent position
    belief_entropy::Float64  # New: overall belief entropy
    time_step::Int  # New: current time step for temporal features
end

struct PredicateInstance
    predicate_type::Symbol
    arguments::Vector{String}
    belief_level::Symbol
    particle_support::Float64
end

# ========================= FEATURE CREATION MODULE =========================

"""
Modular feature creation system for nodes
"""
mutable struct LaserTagNodeFeatureBuilder
    features::Vector{Float64}
    
    function LaserTagNodeFeatureBuilder()
        new(zeros(LASERTAG_FEATURES[:node_features]))  # 120 features for LaserTag
    end
end

# Alias for backward compatibility within this module
#const LaserTagNodeFeatureBuilder = LaserTagLaserTagNodeFeatureBuilder

function set_node_type!(builder::LaserTagNodeFeatureBuilder, node_type::Symbol)
    idx_range = LASERTAG_FEATURE_RANGES[:node_type]
    builder.features[idx_range] .= 0.0
    
    if node_type == :action
        builder.features[1] = 1.0
    elseif node_type == :object
        builder.features[2] = 1.0
    elseif node_type == :location
        builder.features[3] = 1.0
    elseif node_type == :obstacle
        builder.features[4] = 1.0
    elseif node_type == :goal
        builder.features[5] = 1.0
    end
    return builder
end

function set_action_type!(builder::LaserTagNodeFeatureBuilder, action_type::Symbol)
    idx_range = LASERTAG_FEATURE_RANGES[:action_type]
    builder.features[idx_range] .= 0.0
    
    if action_type == :north
        builder.features[6] = 1.0
    elseif action_type == :south
        builder.features[7] = 1.0
    elseif action_type == :east
        builder.features[8] = 1.0
    elseif action_type == :west
        builder.features[9] = 1.0
    elseif action_type == :tag
        builder.features[10] = 1.0
    end
    return builder
end

function set_object_type!(builder::LaserTagNodeFeatureBuilder, object_type::Symbol)
    idx_range = LASERTAG_FEATURE_RANGES[:object_type]
    builder.features[idx_range] .= 0.0
    
    if object_type == :agent
        builder.features[11] = 1.0
    elseif object_type == :robot
        builder.features[12] = 1.0
    end
    return builder
end

function set_position!(builder::LaserTagNodeFeatureBuilder, position::Tuple{Float64, Float64}, normalize::Bool, grid_size::Tuple{Int, Int})
    if normalize
        builder.features[13] = position[1] / grid_size[1]
        builder.features[14] = position[2] / grid_size[2]
    else
        builder.features[13] = position[1]
        builder.features[14] = position[2]
    end
    return builder
end

function set_belief!(builder::LaserTagNodeFeatureBuilder, belief_prob::Float64, belief_entropy::Float64)
    builder.features[15] = belief_prob
    builder.features[16] = belief_entropy
    return builder
end

function set_visibility!(builder::LaserTagNodeFeatureBuilder, is_visible::Bool)
    builder.features[17] = is_visible ? 1.0 : 0.0
    return builder
end

function set_action_features!(builder::LaserTagNodeFeatureBuilder, features::Dict{Symbol, Any})
    # Validity features (21-25)
    if haskey(features, :validity)
        validity = features[:validity]
        builder.features[21] = validity[:is_valid] ? 1.0 : 0.0
        builder.features[22] = validity[:obstacle_free] ? 1.0 : 0.0
        builder.features[23] = validity[:in_bounds] ? 1.0 : 0.0
        builder.features[24] = validity[:precondition_met] ? 1.0 : 0.0
        builder.features[25] = validity[:risk_level]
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

function build(builder::LaserTagNodeFeatureBuilder)
    return copy(builder.features)
end

# ========================= EDGE FEATURE CREATION =========================

mutable struct LaserTagEdgeFeatureBuilder
    features::Vector{Float64}
    
    function LaserTagEdgeFeatureBuilder()
        new(zeros(LASERTAG_FEATURES[:edge_features]))  # 50 features for LaserTag  
    end
end

# Alias for backward compatibility within this module
#const LaserTagEdgeFeatureBuilder = LaserTagLaserTagEdgeFeatureBuilder

function set_edge_type!(builder::LaserTagEdgeFeatureBuilder, edge_type::Symbol)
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
    elseif edge_type == :location_obstacle
        builder.features[9] = 1.0
    elseif edge_type == :obstacle_location
        builder.features[10] = 1.0
    end
    return builder
end

function set_edge_weight!(builder::LaserTagEdgeFeatureBuilder, weight::Float64)
    builder.features[11] = weight
    return builder
end

function set_argument_position!(builder::LaserTagEdgeFeatureBuilder, position::Union{Int, Nothing})
    if position == 1
        builder.features[12] = 1.0
    elseif position == 2
        builder.features[13] = 1.0
    end
    return builder
end

function set_relational_features!(builder::LaserTagEdgeFeatureBuilder, features::Dict{Symbol, Any})
    # Spatial relationship features (14-20)
    if haskey(features, :spatial)
        spatial = features[:spatial]
        builder.features[14] = get(spatial, :distance, 0.0)
        builder.features[15] = get(spatial, :line_of_sight, 0.0)
        builder.features[16] = get(spatial, :adjacency, 0.0)
        builder.features[17:20] .= get(spatial, :direction_vector, zeros(4))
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
    
    # Global context (41-45)
    if haskey(features, :global_context)
        global_ctx = features[:global_context]
        builder.features[41:45] .= get(global_ctx, :state_summary, zeros(5))
    end
    
    # Reserved (46-50)
    
    return builder
end

function build(builder::LaserTagEdgeFeatureBuilder)
    return copy(builder.features)
end

# ========================= HELPER FUNCTIONS =========================

compute_entropy(p) = p > 0 && p < 1 ? -p*log(p) - (1-p)*log(1-p) : 0.0
compute_distance(pos1, pos2) = sqrt((pos1[1]-pos2[1])^2 + (pos1[2]-pos2[2])^2)
manhattan_distance(pos1, pos2) = abs(pos1[1]-pos2[1]) + abs(pos1[2]-pos2[2])

function safe_divide(numerator, denominator, default=0.0)
    if isnan(numerator) || isnan(denominator) || denominator == 0
        return default
    end
    result = numerator / denominator
    return isnan(result) || isinf(result) ? default : result
end

function safe_zscore(value, values_array)
    if isempty(values_array)
        return 0.0
    end
    
    mean_val = mean(values_array)
    std_val = std(values_array)
    
    if std_val < 1e-6 || isnan(mean_val) || isnan(std_val)
        return 0.0
    end
    
    z_score = (value - mean_val) / std_val
    return clamp(z_score, -3.0, 3.0)
end

function discretize_belief(belief_val::Float64)
    if belief_val < BELIEF_THRESHOLDS[1]
        return :low
    elseif belief_val < BELIEF_THRESHOLDS[2]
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

function compute_visibility(agent_pos::SVector{2, Int}, target_pos::SVector{2, Int}, obstacles::Set{SVector{2, Int}})
    # Simple line-of-sight check
    steps = max(abs(target_pos[1] - agent_pos[1]), abs(target_pos[2] - agent_pos[2]))
    if steps == 0
        return true
    end
    
    for i in 1:steps
        t = i / steps
        x = round(Int, agent_pos[1] + t * (target_pos[1] - agent_pos[1]))
        y = round(Int, agent_pos[2] + t * (target_pos[2] - agent_pos[2]))
        if SVector(x, y) in obstacles
            return false
        end
    end
    return true
end

function compute_new_position(pos::SVector{2, Int}, action::Symbol, grid_size::Tuple{Int, Int})
    x, y = pos[1], pos[2]
    if action == :north
        y = min(y + 1, grid_size[2])
    elseif action == :south
        y = max(y - 1, 1)
    elseif action == :east
        x = min(x + 1, grid_size[1])
    elseif action == :west
        x = max(x - 1, 1)
    end
    return SVector(x, y)
end

function is_within_bounds(pos::SVector{2, Int}, grid_size::Tuple{Int, Int})
    return 1 <= pos[1] <= grid_size[1] && 1 <= pos[2] <= grid_size[2]
end

# ========================= ACTION FEATURE COMPUTATION =========================

function compute_movement_features(
    action_type::Symbol,
    agent_pos::SVector{2, Int},
    robot_belief::Union{Nothing, Matrix{Float64}},
    robot_pos::Union{Nothing, SVector{2, Int}},
    obstacles::Set{SVector{2, Int}},
    grid_size::Tuple{Int, Int}
)
    features = Dict{Symbol, Any}()
    
    new_pos = compute_new_position(agent_pos, action_type, grid_size)
    is_valid = is_within_bounds(new_pos, grid_size) && new_pos ∉ obstacles
    
    # Validity features
    features[:validity] = Dict(
        :is_valid => is_valid,
        :obstacle_free => new_pos ∉ obstacles,
        :in_bounds => is_within_bounds(new_pos, grid_size),
        :precondition_met => true,  # Movement always allowed
        :risk_level => is_valid ? 0.0 : 1.0
    )
    
    # Progress features
    progress_values = zeros(10)
    if !isnothing(robot_pos)
        # Progress toward known robot
        curr_dist = manhattan_distance(agent_pos, robot_pos)
        new_dist = manhattan_distance(new_pos, robot_pos)
        progress_values[1] = safe_divide(curr_dist - new_dist, max(grid_size...))
        progress_values[2] = exp(-0.2 * new_dist)  # Proximity score
    elseif !isnothing(robot_belief)
        # Progress toward high-probability areas
        max_prob_pos = argmax(robot_belief)
        target = SVector(max_prob_pos[1], max_prob_pos[2])
        curr_dist = manhattan_distance(agent_pos, target)
        new_dist = manhattan_distance(new_pos, target)
        progress_values[1] = safe_divide(curr_dist - new_dist, max(grid_size...))
        progress_values[3] = robot_belief[new_pos[1], new_pos[2]]  # Belief at new position
    end
    
    # Exploration value
    if !isnothing(robot_belief)
        # Entropy at new position (higher entropy = more uncertain = valuable to explore)
        local_belief = robot_belief[max(1, new_pos[1]-1):min(grid_size[1], new_pos[1]+1),
                                    max(1, new_pos[2]-1):min(grid_size[2], new_pos[2]+1)]
        progress_values[4] = mean(compute_entropy.(local_belief))
    end
    
    features[:progress] = Dict(:values => progress_values)
    
    # Value estimates
    value_estimates = zeros(10)
    value_estimates[1] = is_valid ? 1.0 : -1.0
    value_estimates[2] = progress_values[1]  # Progress value
    value_estimates[3] = progress_values[4]  # Exploration value
    
    features[:value] = Dict(:estimates => value_estimates)
    
    # Context information
    context_info = zeros(10)
    context_info[1] = agent_pos[1] / grid_size[1]  # Current x position
    context_info[2] = agent_pos[2] / grid_size[2]  # Current y position
    context_info[3] = new_pos[1] / grid_size[1]    # New x position
    context_info[4] = new_pos[2] / grid_size[2]    # New y position
    
    features[:context] = Dict(:state_info => context_info)
    
    return features
end

function compute_tag_features(
    agent_pos::SVector{2, Int},
    robot_belief::Union{Nothing, Matrix{Float64}},
    robot_pos::Union{Nothing, SVector{2, Int}},
    obstacles::Set{SVector{2, Int}},
    grid_size::Tuple{Int, Int}
)
    features = Dict{Symbol, Any}()
    
    can_tag = false
    tag_confidence = 0.0
    
    if !isnothing(robot_pos)
        # Known robot position
        dist = manhattan_distance(agent_pos, robot_pos)
        can_tag = dist <= 1  # Adjacent cells
        tag_confidence = can_tag ? 1.0 : 0.0
        
        # Check line of sight
        has_los = compute_visibility(agent_pos, robot_pos, obstacles)
        
        features[:validity] = Dict(
            :is_valid => can_tag && has_los,
            :obstacle_free => has_los,
            :in_bounds => true,
            :precondition_met => can_tag,
            :risk_level => can_tag ? 0.0 : 1.0
        )
        
        # Value based on distance
        value_estimates = zeros(10)
        value_estimates[1] = can_tag ? 10.0 : -1.0
        value_estimates[2] = exp(-0.5 * dist)
        value_estimates[3] = has_los ? 1.0 : 0.0
        
    else
        # Uncertain robot position
        if !isnothing(robot_belief)
            # Check adjacent cells for robot probability
            for dx in -1:1, dy in -1:1
                if abs(dx) + abs(dy) == 1  # Adjacent cells only
                    nx, ny = agent_pos[1] + dx, agent_pos[2] + dy
                    if 1 <= nx <= grid_size[1] && 1 <= ny <= grid_size[2]
                        tag_confidence = max(tag_confidence, robot_belief[nx, ny])
                    end
                end
            end
            can_tag = tag_confidence > 0.1
        end
        
        features[:validity] = Dict(
            :is_valid => can_tag,
            :obstacle_free => true,
            :in_bounds => true,
            :precondition_met => can_tag,
            :risk_level => 1.0 - tag_confidence
        )
        
        value_estimates = zeros(10)
        value_estimates[1] = tag_confidence * 10.0
        value_estimates[2] = tag_confidence
        value_estimates[4] = compute_entropy(tag_confidence)  # Uncertainty in success
    end
    
    features[:value] = Dict(:estimates => value_estimates)
    
    # Uncertainty features
    uncertainty_info = zeros(10)
    uncertainty_info[1] = tag_confidence
    uncertainty_info[2] = compute_entropy(tag_confidence)
    
    features[:uncertainty] = Dict(:belief_info => uncertainty_info)
    
    # Risk assessment
    risk_assessments = zeros(5)
    risk_assessments[1] = 1.0 - tag_confidence  # Risk of failure
    risk_assessments[2] = can_tag ? 0.0 : 1.0   # Risk of wasted action
    
    features[:risk] = Dict(:assessments => risk_assessments)
    
    return features
end

# ========================= ROLLOUT AND HEURISTIC FUNCTIONS =========================

    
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

# ========================= MAIN CONVERSION FUNCTIONS =========================

function create_lasertag_graph_converter(pomdp::LaserTagPOMDP)
    return function(b)
        return lasertag_graph_converter_enhanced(b, pomdp)
    end
end

function lasertag_graph_converter_enhanced(b, pomdp::LaserTag.LaserTagPOMDP)
    normalize_features = TrainingConfig.get_domain_param(:normalize_features, true)
    
    particles = ParticleFilters.particles(b)
    weights = ones(length(particles)) / length(particles)
    
    grid_size = (pomdp.floor.n_rows, pomdp.floor.n_cols)
    obstacles = pomdp.obstacles
    
    agent_pos = if !isempty(particles)
        particles[1].robot
    else
        SVector(1, 1)
    end
    
    # Process opponent beliefs
    robot_position_known = !isnothing(pomdp.robot_init)
    robot_pos = nothing
    robot_belief = nothing
    belief_entropy = 0.0
    
    if robot_position_known && !isempty(particles)
        robot_pos = particles[1].opponent
    else
        robot_belief = zeros(grid_size...)
        for (p, w) in zip(particles, weights)
            robot_belief[p.opponent[1], p.opponent[2]] += w
        end
        belief_entropy = sum(compute_entropy.(robot_belief))
    end
    
    # Compute visibility map from agent position
    visibility_map = Matrix{Bool}(undef, grid_size...)
    for x in 1:grid_size[1], y in 1:grid_size[2]
        visibility_map[x, y] = compute_visibility(agent_pos, SVector(x, y), obstacles)
    end
    
    # Create enhanced belief structure
    lt_particles = [LaserTagBeliefParticle(
        robot_position_known ? p.opponent : SVector(0, 0),
        robot_position_known ? nothing : robot_belief,
        w
    ) for (p, w) in zip(particles, weights)]
    
    # Time step is not available in the standard LaserTag POMDP
    # You could track this externally if needed
    time_step = 0  # Default value, or you could pass this as a parameter
    
    lt_belief = LaserTagBelief(
        lt_particles,
        agent_pos,
        grid_size,
        obstacles,
        robot_position_known,
        visibility_map,
        belief_entropy,
        time_step
    )
    
    graph = lasertag_belief_to_enhanced_hetero_graph(lt_belief, normalize_features)
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    
    return gnn_graph
end

function lasertag_belief_to_enhanced_hetero_graph(
    belief::LaserTagBelief,
    normalize::Bool
)
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()
    
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end
    
    # Create location nodes
    location_indices = Dict{Tuple{Int, Int}, Int}()
    for x in 1:belief.grid_size[1]
        for y in 1:belief.grid_size[2]
            if SVector(x, y) ∉ belief.obstacles
                builder = LaserTagNodeFeatureBuilder()
                set_node_type!(builder, :location)
                set_position!(builder, (Float64(x), Float64(y)), normalize, belief.grid_size)
                
                # Add visibility feature
                if !isnothing(belief.visibility_map)
                    set_visibility!(builder, belief.visibility_map[x, y])
                end
                
                loc_name = "location_$(x)_$(y)"
                loc_node = GraphNode(:location, loc_name, build(builder), Dict())
                location_indices[(x, y)] = add_regular_node!(loc_node)
            end
        end
    end
    
    # Create obstacle nodes
    obstacle_indices = Dict{Tuple{Int, Int}, Int}()
    for obs_pos in belief.obstacles
        builder = LaserTagNodeFeatureBuilder()
        set_node_type!(builder, :obstacle)
        set_position!(builder, (Float64(obs_pos[1]), Float64(obs_pos[2])), normalize, belief.grid_size)
        
        obs_name = "obstacle_$(obs_pos[1])_$(obs_pos[2])"
        obs_node = GraphNode(:obstacle, obs_name, build(builder), Dict())
        obstacle_indices[(obs_pos[1], obs_pos[2])] = add_regular_node!(obs_node)
    end
    
    # Create agent node
    agent_builder = LaserTagNodeFeatureBuilder()
    set_node_type!(agent_builder, :object)
    set_object_type!(agent_builder, :agent)
    set_belief!(agent_builder, 1.0, 0.0)  # Agent position is certain
    
    agent_node = GraphNode(:object, "agent", build(agent_builder), Dict())
    agent_idx = add_regular_node!(agent_node)
    
    # Create robot node with enhanced features
    robot_builder = LaserTagNodeFeatureBuilder()
    set_node_type!(robot_builder, :object)
    set_object_type!(robot_builder, :robot)
    
    if belief.robot_position_known
        set_belief!(robot_builder, 1.0, 0.0)
        set_visibility!(robot_builder, true)
    else
        max_prob = maximum(belief.particles[1].robot_belief)
        entropy = belief.belief_entropy / (belief.grid_size[1] * belief.grid_size[2])
        set_belief!(robot_builder, max_prob, entropy)
        set_visibility!(robot_builder, false)
    end
    
    robot_node = GraphNode(:object, "robot", build(robot_builder), Dict())
    robot_idx = add_regular_node!(robot_node)
    
    # Create action nodes with enhanced features
    action_indices = Dict{String, Int}()
    
    # Movement actions
    for (name, action_type) in [("north", :north), ("south", :south), 
                                 ("east", :east), ("west", :west)]
        builder = LaserTagNodeFeatureBuilder()
        set_node_type!(builder, :action)
        set_action_type!(builder, action_type)
        
        # Compute action-specific features
        action_features = compute_movement_features(
            action_type,
            belief.agent_pos,
            belief.robot_position_known ? nothing : belief.particles[1].robot_belief,
            belief.robot_position_known ? belief.particles[1].robot_pos : nothing,
            belief.obstacles,
            belief.grid_size
        )
        
        set_action_features!(builder, action_features)
        
        action_node = GraphNode(:action, name, build(builder), Dict())
        action_indices[name] = add_regular_node!(action_node)
    end
    
    # Tag action with enhanced features
    tag_builder = LaserTagNodeFeatureBuilder()
    set_node_type!(tag_builder, :action)
    set_action_type!(tag_builder, :tag)
    
    tag_features = compute_tag_features(
        belief.agent_pos,
        belief.robot_position_known ? nothing : belief.particles[1].robot_belief,
        belief.robot_position_known ? belief.particles[1].robot_pos : nothing,
        belief.obstacles,
        belief.grid_size
    )
    
    set_action_features!(tag_builder, tag_features)
    
    tag_node = GraphNode(:action, "tag", build(tag_builder), Dict())
    action_indices["tag"] = add_regular_node!(tag_node)
    
    # Create edges with enhanced features
    function create_edge_with_features(src_idx::Int, dst_idx::Int, edge_type::Symbol, 
                                      src_node::GraphNode, dst_node::GraphNode,
                                      belief::LaserTagBelief)
        edge_builder = LaserTagEdgeFeatureBuilder()
        set_edge_type!(edge_builder, edge_type)
        set_edge_weight!(edge_builder, 1.0)
        
        # Collect all features in a single dictionary
        all_features = Dict{Symbol, Any}()
        
        # Add spatial features if both nodes have positions
        spatial_features = Dict{Symbol, Any}()
        
        # Extract positions from node features if available
        if src_node.features[13] != 0.0 && dst_node.features[13] != 0.0
            src_pos = (src_node.features[13], src_node.features[14])
            dst_pos = (dst_node.features[13], dst_node.features[14])
            
            # Denormalize if needed
            if normalize
                src_pos = (src_pos[1] * belief.grid_size[1], src_pos[2] * belief.grid_size[2])
                dst_pos = (dst_pos[1] * belief.grid_size[1], dst_pos[2] * belief.grid_size[2])
            end
            
            dist = compute_distance(src_pos, dst_pos)
            spatial_features[:distance] = exp(-0.2 * dist)
            spatial_features[:line_of_sight] = compute_visibility(
                SVector(Int(round(src_pos[1])), Int(round(src_pos[2]))),
                SVector(Int(round(dst_pos[1])), Int(round(dst_pos[2]))),
                belief.obstacles
            ) ? 1.0 : 0.0
            spatial_features[:adjacency] = (manhattan_distance(src_pos, dst_pos) == 1) ? 1.0 : 0.0
            
            # Direction vector (normalized)
            dx = dst_pos[1] - src_pos[1]
            dy = dst_pos[2] - src_pos[2]
            norm_factor = sqrt(dx^2 + dy^2) + 1e-8
            spatial_features[:direction_vector] = [dx/norm_factor, dy/norm_factor, 0.0, 0.0]
        end
        
        all_features[:spatial] = spatial_features
        
        # Add global context
        global_context = Dict{Symbol, Any}()
        global_context[:state_summary] = [
            belief.belief_entropy,
            length(belief.obstacles) / (belief.grid_size[1] * belief.grid_size[2]),
            belief.robot_position_known ? 1.0 : 0.0,
            Float64(belief.time_step) / 100.0,
            0.0  # Reserved
        ]
        
        all_features[:global_context] = global_context
        
        # Set all relational features at once
        set_relational_features!(edge_builder, all_features)
        
        return build(edge_builder)
    end
    
    function add_bidirectional_edge!(src_idx::Int, dst_idx::Int, edge_type::Symbol,
                                    src_node::GraphNode, dst_node::GraphNode,
                                    belief::LaserTagBelief)
        # Determine reverse edge type
        reverse_type = if edge_type == :action_object
            :object_action
        elseif edge_type == :object_location
            :location_object
        elseif edge_type == :location_obstacle
            :obstacle_location
        elseif edge_type == :goal_object
            :object_goal
        else
            edge_type
        end
        
        # Create forward edge
        forward_features = create_edge_with_features(src_idx, dst_idx, edge_type, 
                                                    src_node, dst_node, belief)
        push!(edges, GraphEdgeWithFeatures(src_idx, dst_idx, edge_type, 1.0, forward_features))
        
        # Create reverse edge
        reverse_features = create_edge_with_features(dst_idx, src_idx, reverse_type,
                                                    dst_node, src_node, belief)
        push!(edges, GraphEdgeWithFeatures(dst_idx, src_idx, reverse_type, 1.0, reverse_features))
    end
    
    # Connect agent to its location
    if haskey(location_indices, (belief.agent_pos[1], belief.agent_pos[2]))
        loc_idx = location_indices[(belief.agent_pos[1], belief.agent_pos[2])]
        add_bidirectional_edge!(agent_idx, loc_idx, :object_location,
                              regular_nodes[agent_idx], regular_nodes[loc_idx], belief)
    end
    
    # Connect robot to location if known
    if belief.robot_position_known
        robot_pos = (belief.particles[1].robot_pos[1], belief.particles[1].robot_pos[2])
        if haskey(location_indices, robot_pos)
            loc_idx = location_indices[robot_pos]
            add_bidirectional_edge!(robot_idx, loc_idx, :object_location,
                                  regular_nodes[robot_idx], regular_nodes[loc_idx], belief)
        end
    end
    
    # Connect actions to objects
    for (action_name, action_idx) in action_indices
        # All actions connect to agent
        add_bidirectional_edge!(action_idx, agent_idx, :action_object,
                              regular_nodes[action_idx], regular_nodes[agent_idx], belief)
        
        # Tag action also connects to robot
        if action_name == "tag"
            add_bidirectional_edge!(action_idx, robot_idx, :action_object,
                                  regular_nodes[action_idx], regular_nodes[robot_idx], belief)
        end
    end
    
    # Create predicate instances for belief discretization
    predicate_instances = PredicateInstance[]
    predicate_indices = Dict{String, Int}()
    
    if !belief.robot_position_known && !isnothing(belief.particles[1].robot_belief)
        robot_belief_mat = belief.particles[1].robot_belief
        
        # Create predicate instances for high-probability robot locations
        for x in 1:belief.grid_size[1], y in 1:belief.grid_size[2]
            prob = robot_belief_mat[x, y]
            if prob > MIN_PARTICLE_SUPPORT
                belief_level = discretize_belief(prob)
                
                pred_inst = PredicateInstance(
                    :atLocation,
                    ["robot", "$(x)_$(y)"],
                    belief_level,
                    prob
                )
                push!(predicate_instances, pred_inst)
                
                # Create node for this predicate instance
                pred_builder = LaserTagNodeFeatureBuilder()
                set_node_type!(pred_builder, :predicate)
                pred_builder.features[81] = 1.0  # Is predicate instance
                pred_builder.features[82:84] = [
                    belief_level == :low ? 1.0 : 0.0,
                    belief_level == :uncertain ? 1.0 : 0.0,
                    belief_level == :high ? 1.0 : 0.0
                ]
                pred_builder.features[85] = prob
                
                pred_name = "atLocation_robot_$(x)_$(y)_$(belief_level)"
                pred_node = GraphNode(:predicate_instance, pred_name, build(pred_builder), Dict())
                pred_idx = add_regular_node!(pred_node)
                predicate_indices[pred_name] = pred_idx
                
                # Connect to robot and location
                add_bidirectional_edge!(pred_idx, robot_idx, :predicate_object,
                                      regular_nodes[pred_idx], regular_nodes[robot_idx], belief)
                
                if haskey(location_indices, (x, y))
                    loc_idx = location_indices[(x, y)]
                    add_bidirectional_edge!(pred_idx, loc_idx, :predicate_location,
                                          regular_nodes[pred_idx], regular_nodes[loc_idx], belief)
                end
            end
        end
    end
    
    # Create atAgent predicate (agent is at its current location)
    at_agent_builder = LaserTagNodeFeatureBuilder()
    set_node_type!(at_agent_builder, :predicate)
    at_agent_builder.features[81] = 1.0  # Is predicate instance
    at_agent_builder.features[84] = 1.0  # High belief (certain)
    at_agent_builder.features[85] = 1.0  # Full support
    at_agent_builder.features[97] = 1.0  # Is atLocation predicate
    
    at_agent_node = GraphNode(:predicate_instance, "atLocation_agent", build(at_agent_builder), Dict())
    at_agent_idx = add_regular_node!(at_agent_node)
    
    # Connect atAgent predicate
    add_bidirectional_edge!(at_agent_idx, agent_idx, :predicate_object,
                          regular_nodes[at_agent_idx], regular_nodes[agent_idx], belief)
    
    if haskey(location_indices, (belief.agent_pos[1], belief.agent_pos[2]))
        loc_idx = location_indices[(belief.agent_pos[1], belief.agent_pos[2])]
        add_bidirectional_edge!(at_agent_idx, loc_idx, :predicate_location,
                              regular_nodes[at_agent_idx], regular_nodes[loc_idx], belief)
    end
    
    # Create canTag predicate if applicable
    can_tag = false
    tag_confidence = 0.0
    
    if belief.robot_position_known
        dist = manhattan_distance(belief.agent_pos, belief.particles[1].robot_pos)
        can_tag = dist <= 1
        tag_confidence = can_tag ? 1.0 : 0.0
    elseif !isnothing(belief.particles[1].robot_belief)
        # Check adjacent cells
        for dx in -1:1, dy in -1:1
            if abs(dx) + abs(dy) == 1
                nx, ny = belief.agent_pos[1] + dx, belief.agent_pos[2] + dy
                if 1 <= nx <= belief.grid_size[1] && 1 <= ny <= belief.grid_size[2]
                    tag_confidence = max(tag_confidence, belief.particles[1].robot_belief[nx, ny])
                end
            end
        end
        can_tag = tag_confidence > 0.1
    end
    
    if can_tag
        can_tag_builder = LaserTagNodeFeatureBuilder()
        set_node_type!(can_tag_builder, :predicate)
        can_tag_builder.features[81] = 1.0  # Is predicate instance
        can_tag_builder.features[82:84] = [
            tag_confidence < 0.3 ? 1.0 : 0.0,
            0.3 <= tag_confidence < 0.7 ? 1.0 : 0.0,
            tag_confidence >= 0.7 ? 1.0 : 0.0
        ]
        can_tag_builder.features[85] = tag_confidence
        can_tag_builder.features[99] = 1.0  # Precondition satisfaction
        can_tag_builder.features[101] = 1.0  # LaserTag-specific: canTag predicate
        
        can_tag_node = GraphNode(:predicate_instance, "canTag", build(can_tag_builder), Dict())
        can_tag_idx = add_regular_node!(can_tag_node)
        
        # Connect to tag action as precondition
        tag_action_idx = action_indices["tag"]
        
        # Create precondition edge
        precond_edge_builder = LaserTagEdgeFeatureBuilder()
        set_edge_type!(precond_edge_builder, :predicate_object)
        set_edge_weight!(precond_edge_builder, tag_confidence)
        
        # Combine all features into a single dictionary
        all_precond_features = Dict{Symbol, Any}()
        all_precond_features[:precondition] = Dict{Symbol, Any}(
            :is_precondition => 1.0,
            :satisfaction_level => tag_confidence,
            :requirements => [1.0, 0.0, 0.0]  # Distance requirement
        )
        
        set_relational_features!(precond_edge_builder, all_precond_features)
        
        precond_edge_features = build(precond_edge_builder)
        push!(edges, GraphEdgeWithFeatures(can_tag_idx, tag_action_idx,
                                          :predicate_action, tag_confidence, precond_edge_features))
        
        # Reverse edge
        push!(edges, GraphEdgeWithFeatures(tag_action_idx, can_tag_idx,
                                          :action_predicate, tag_confidence, precond_edge_features))
    end
    
    # Create goal node
    goal_builder = LaserTagNodeFeatureBuilder()
    set_node_type!(goal_builder, :goal)
    goal_builder.features[18] = 1.0  # Tag goal
    goal_builder.features[24] = 0.0  # Not achieved yet (would be terminal)
    
    goal_node = GraphNode(:goal, "tag_robot", build(goal_builder), Dict())
    goal_idx = add_regular_node!(goal_node)
    
    # Connect goal to robot and tag action
    add_bidirectional_edge!(goal_idx, robot_idx, :goal_object,
                          regular_nodes[goal_idx], regular_nodes[robot_idx], belief)
    add_bidirectional_edge!(goal_idx, action_indices["tag"], :goal_object,
                          regular_nodes[goal_idx], regular_nodes[action_indices["tag"]], belief)
    
    # Create global node with comprehensive features
    global_builder = LaserTagNodeFeatureBuilder()
    global_features = global_builder.features
    
    # Basic grid info (1-5)
    global_features[1] = normalize ? belief.grid_size[1] / 50.0 : Float64(belief.grid_size[1])
    global_features[2] = normalize ? belief.grid_size[2] / 50.0 : Float64(belief.grid_size[2])
    global_features[3] = Float64(length(belief.obstacles)) / (belief.grid_size[1] * belief.grid_size[2])
    global_features[4] = belief.robot_position_known ? 1.0 : 0.0
    global_features[5] = belief.belief_entropy
    
    # Agent state (6-10)
    global_features[6] = belief.agent_pos[1] / belief.grid_size[1]
    global_features[7] = belief.agent_pos[2] / belief.grid_size[2]
    
    if belief.robot_position_known
        dist_to_robot = manhattan_distance(belief.agent_pos, belief.particles[1].robot_pos)
        global_features[8] = exp(-0.2 * dist_to_robot)
        global_features[9] = can_tag ? 1.0 : 0.0
    else
        global_features[8] = 0.0
        global_features[9] = tag_confidence
    end
    global_features[10] = Float64(belief.time_step) / 100.0
    
    # Belief statistics (86-95)
    if !isempty(predicate_instances)
        support_values = [p.particle_support for p in predicate_instances]
        global_features[90] = mean(support_values)
        global_features[91] = std(support_values)
        global_features[92] = minimum(support_values)
        global_features[93] = maximum(support_values)
        global_features[94] = sum(s > 0.7 for s in support_values) / length(support_values)
        global_features[95] = sum(s < 0.3 for s in support_values) / length(support_values)
    end
    
    # LaserTag-specific features (101-110)
    global_features[101] = can_tag ? 1.0 : 0.0
    global_features[102] = tag_confidence
    
    if !isnothing(belief.visibility_map)
        visible_cells = sum(belief.visibility_map)
        total_cells = belief.grid_size[1] * belief.grid_size[2]
        global_features[103] = visible_cells / total_cells
    end
    
    global_node = GraphNode(
        :global,
        "global",
        global_features,
        Dict()
    )
    
    # Create metadata
    metadata = Dict{Symbol, Any}(
        :num_particles => length(belief.particles),
        :grid_size => belief.grid_size,
        :agent_position => belief.agent_pos,
        :robot_position_known => belief.robot_position_known,
        :num_obstacles => length(belief.obstacles),
        :belief_entropy => belief.belief_entropy,
        :time_step => belief.time_step,
        :num_predicate_instances => length(predicate_instances),
        :normalized => normalize
    )
    
    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

const lasertag_graph_converter = lasertag_graph_converter_enhanced

# ============================================================================
# LaserTag Domain Implementations
# ============================================================================

function _run_episode_with_mcts_impl(pomdp::LaserTagPOMDP, mcts_policy, updater, b0, s0, max_steps, debug::Bool)
    b = b0
    s = s0
    total_reward = 0.0
    γ = discount(pomdp)
    n_actions = 0
    tagged = false
    
    if debug
        println("\n" * "="^60)
        println("MCTS EPISODE - LaserTag")
        println("="^60)
        println("Starting state: robot=$(s.robot), opponent=$(s.opponent)")
        println("Grid size: $(pomdp.floor.n_rows)x$(pomdp.floor.n_cols)")
        println("Action method: ", @which action(mcts_policy, b))
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        a = action(mcts_policy, b)
        
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        total_reward += γ^t * r
        n_actions += 1
        
        if debug
            if r > 0
                println("Step $t: TAGGED! Reward: $r")
                tagged = true
            elseif r < 0
                println("Step $t: Penalty: $r")
            end
        end
        
        if isterminal(pomdp, sp)
            accuracy = tagged
            if debug
                println("\n" * "="^60)
                println("EPISODE COMPLETE")
                println("  Tagged: $tagged")
                println("  Total reward: $total_reward")
                println("  Actions taken: $n_actions")
                println("="^60 * "\n")
            end
            return total_reward, accuracy, n_actions
        end
        
        bp = update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    if debug
        println("Max steps reached without termination")
    end
    
    return total_reward, false, n_actions
end

function _run_raw_value_episode_gnn_impl(pomdp::LaserTagPOMDP, model, graph_converter::Function,
                                        updater, b0, s0, max_steps::Int,
                                        override_model_train_mode::Union{Nothing, String},
                                        n_obs::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    tagged = false
    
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
        println("RAW VALUE EPISODE - LaserTag")
        println("="^60)
        println("Starting state: robot=$(s0.robot), opponent=$(s0.opponent)")
        println("Model mode: $effective_train_mode")
        println("Can compute value: $can_compute_value")
        println("Observations per action: $n_obs")
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        if can_compute_value
            if debug
                println("\n--- Step $t ---")
                println("Robot: $(s.robot), Opponent: $(s.opponent)")
            end
            
            start_time = time()
            a = select_greedy_action_by_value_gnn(pomdp, model, graph_converter, b, updater,
                                                 effective_train_mode, n_obs)
            computation_time = time() - start_time
            
            if debug
                println("Selected action: $a ($(round(computation_time, digits=3))s)")
            end
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if debug && r != 0
            if r > 0
                println("  Result: TAGGED! Reward = $r")
                tagged = true
            else
                println("  Result: PENALTY! Reward = $r")
            end
        end
        
        if POMDPs.isterminal(pomdp, sp)
            accuracy = tagged
            
            if debug
                println("\n" * "="^60)
                println("EPISODE SUMMARY")
                println("  Tagged: $tagged")
                println("  Total reward: $total_reward")
                println("  Total actions: $n_actions")
                println("="^60 * "\n")
            end
            
            return total_reward, accuracy, n_actions
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    if debug
        println("\nEpisode ended (max steps). Reward: $total_reward")
    end
    
    return total_reward, false, n_actions
end

function _run_raw_policy_episode_impl(pomdp::LaserTagPOMDP, model, graph_converter::Function,
                                     updater, b0, s0, max_steps::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    tagged = false
    
    capabilities = check_model_capabilities(model)
    
    if debug
        println("\n" * "="^60)
        println("RAW POLICY EPISODE - LaserTag")
        println("="^60)
        println("Starting state: robot=$(s0.robot), opponent=$(s0.opponent)")
        println("Can compute policy: $(capabilities.can_compute_policy)")
        println("="^60 * "\n")
    end
    
    if !capabilities.can_compute_policy
        @warn "Model cannot compute policy, using random policy"
    end
    
    for t in 0:(max_steps-1)
        if capabilities.can_compute_policy
            policy_probs = GammaZeroEvaluation.gnn_policy_lookup(model, graph_converter, b, pomdp)
            action_space = POMDPs.actions(pomdp)
            a = action_space[sample(1:length(action_space), Weights(policy_probs))]
            
            if debug
                println("Step $t: robot=$(s.robot), action=$a")
            end
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if debug && r != 0
            if r > 0
                println("  TAGGED! Reward: $r")
                tagged = true
            else
                println("  Penalty: $r")
            end
        end
        
        if POMDPs.isterminal(pomdp, sp)
            accuracy = tagged
            if debug
                println("\nEpisode complete: tagged=$tagged, reward=$total_reward")
            end
            return total_reward, accuracy, n_actions
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    return total_reward, false, n_actions
end
