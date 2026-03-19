using BetaZero
using RockSample
using ParticleFilters
using Statistics
using LinearAlgebra
using POMDPTools
using StatsBase
using RockSample
using POMDPs
using Statistics: mean
using Printf

# ========================= EDGE FEATURE BUILDER =========================
# RockSample-specific builder to avoid conflicts with other domains

mutable struct RockSampleEdgeFeatureBuilder
    features::Vector{Float64}
    
    function RockSampleEdgeFeatureBuilder()
        new(zeros(ROCKSAMPLE_FEATURES[:edge_features]))  # 40 features for RockSample
    end
end

function set_edge_type!(builder::RockSampleEdgeFeatureBuilder, edge_type::Symbol)
    idx_range = EDGE_FEATURE_RANGES[:edge_type]
    builder.features[idx_range] .= 0.0
    
    if edge_type == :action_object
        builder.features[1] = 1.0
    elseif edge_type == :object_action
        builder.features[2] = 1.0
    elseif edge_type == :predicate_object
        builder.features[3] = 1.0
    elseif edge_type == :object_predicate
        builder.features[4] = 1.0
    elseif edge_type == :predicate_location
        builder.features[5] = 1.0
    elseif edge_type == :location_predicate
        builder.features[6] = 1.0
    elseif edge_type == :goal_object
        builder.features[7] = 1.0
    elseif edge_type == :object_goal
        builder.features[8] = 1.0
    elseif edge_type == :goal_location
        builder.features[9] = 1.0
    elseif edge_type == :location_goal
        builder.features[10] = 1.0
    end
    return builder
end

function set_argument_position!(builder::RockSampleEdgeFeatureBuilder, position::Union{Int, Nothing})
    if position == 1
        builder.features[11] = 1.0
    elseif position == 2
        builder.features[12] = 1.0
    end
    return builder
end

function set_edge_weight!(builder::RockSampleEdgeFeatureBuilder, weight::Float64)
    builder.features[13] = weight
    return builder
end

function set_check_rock_edge_features!(builder::RockSampleEdgeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = EDGE_FEATURE_RANGES[:check_rock_features]
    
    builder.features[14] = get(features, :observation_accuracy, 0.0)
    builder.features[15] = get(features, :rock_belief, 0.0)
    builder.features[16] = get(features, :rock_entropy, 0.0)
    builder.features[17] = get(features, :rock_id_normalized, 0.0)
    builder.features[18] = get(features, :inverse_distance, 0.0)
    builder.features[19] = get(features, :is_highest_entropy, 0.0)
    builder.features[20] = get(features, :is_closest_uncertain, 0.0)
    builder.features[21] = get(features, :relative_info_gain, 0.0)
    builder.features[22] = get(features, :above_median_gain, 0.0)
    builder.features[23] = get(features, :is_check_action, 0.0)
    
    return builder
end

function set_movement_edge_features!(builder::RockSampleEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[19] = get(features, :is_movement, 0.0)
    builder.features[20] = get(features, :is_north, 0.0)
    builder.features[21] = get(features, :is_south, 0.0)
    builder.features[22] = get(features, :is_east, 0.0)
    builder.features[23] = get(features, :is_west, 0.0)
    
    return builder
end

function set_sample_edge_features!(builder::RockSampleEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[24] = get(features, :observation_accuracy, 0.0)
    builder.features[25] = get(features, :rock_id_normalized, 0.0)
    builder.features[26] = get(features, :is_sample_action, 0.0)
    
    return builder
end

function set_action_predicate_edge_features!(builder::RockSampleEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[27] = get(features, :is_action_predicate, 0.0)
    builder.features[28] = get(features, :information_value, 0.0)
    
    return builder
end

function set_global_context_edge_features!(builder::RockSampleEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[29] = get(features, :total_entropy, 0.0)
    builder.features[30] = get(features, :avg_belief, 0.0)
    
    return builder
end

function set_particle_support_features!(builder::RockSampleEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[31] = get(features, :support_value, 0.0)
    builder.features[32] = get(features, :unanimous, 0.0)
    builder.features[33] = get(features, :strong, 0.0)
    builder.features[34] = get(features, :weak, 0.0)
    builder.features[35] = get(features, :split, 0.0)
    
    return builder
end

function set_precondition_features!(builder::RockSampleEdgeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[36] = get(features, :is_precondition, 0.0)
    builder.features[37] = get(features, :is_at_rock_edge, 0.0)
    builder.features[38] = get(features, :satisfaction_strength, 0.0)
    builder.features[39] = get(features, :reserved1, 0.0)
    builder.features[40] = get(features, :reserved2, 0.0)
    
    return builder
end

function build(builder::RockSampleEdgeFeatureBuilder)
    return copy(builder.features)
end

# ========================= CONFIGURATION =========================
# Centralized configuration for easy feature management
const ROCKSAMPLE_FEATURES = Dict(
    :node_features => 100,  # Total node features
    :edge_features => 40,   # Total edge features  
    :global_features => 100, # Total global features
)

const ROCKSAMPLE_FEATURE_RANGES = Dict(
    # Base features (1-24)
    :node_type => 1:5,
    :action_type => 6:11,
    :object_type => 12:14,
    :predicate_type => 15:16,
    :location_indicator => 17:17,
    :goal_type => 18:19,
    :position => 20:21,
    :belief => 22:23,
    :goal_achievement => 24:24,
    
    # Enhanced action features (25-80)
    :check_features => 25:34,
    :sample_features => 35:42,
    :movement_features => 43:52,
    :global_state => 53:65,
    :action_value => 66:70,
    :pairwise_comparison => 71:80,
    
    # Discretization and predicate features (81-95)
    :predicate_instance => 81:85,
    :belief_discretization => 86:90,
    :particle_support => 91:95,
    
    # Domain-specific features (96-100)
    :rocksample_specific => 96:100,
)

const EDGE_FEATURE_RANGES = Dict(
    # Base edge types (1-13)
    :edge_type => 1:10,
    :argument_position => 11:12,
    :edge_weight => 13:13,
    
    # Specialized features (14-30)
    :check_rock_features => 14:23,
    :movement_features => 19:23,
    :sample_features => 24:26,
    :action_predicate => 27:28,
    :global_context => 29:30,
    
    # Particle support (31-35)
    :particle_support => 31:35,
    
    # Precondition features (36-40)
    :precondition => 36:40,
)

# Belief discretization thresholds
const BELIEF_THRESHOLDS = [0.3, 0.7]
const MIN_PARTICLE_SUPPORT = 0.2

# ========================= DATA STRUCTURES =========================

struct RockSampleBeliefParticle
    position::Tuple{Int, Int}
    rock_beliefs::Vector{Float64}
    weight::Float64
end

struct RockSampleBelief
    particles::Vector{RockSampleBeliefParticle}
    rock_positions::Vector{Tuple{Int, Int}}
    grid_size::Tuple{Int, Int}
end

struct PredicateInstance
    predicate_type::Symbol
    arguments::Vector{String}
    belief_level::Symbol
    particle_support::Float64
end

# ========================= HELPER FUNCTIONS =========================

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

compute_entropy(p) = p > 0 && p < 1 ? -p*log(p) - (1-p)*log(1-p) : 0.0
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

function compute_new_position(pos, action, grid_size)
    x, y = pos
    if action == :north
        y = min(y + 1, grid_size[2])
    elseif action == :south
        y = max(y - 1, 1)
    elseif action == :east
        x = min(x + 1, grid_size[1])
    elseif action == :west
        x = max(x - 1, 1)
    end
    return (x, y)
end

function is_within_bounds(pos, grid_size) 
    return 1 <= pos[1] <= grid_size[1] && 1 <= pos[2] <= grid_size[2]
end

# ========================= NODE FEATURE BUILDER =========================
# RockSample-specific builder to avoid conflicts with other domains

mutable struct RockSampleNodeFeatureBuilder
    features::Vector{Float64}
    
    function RockSampleNodeFeatureBuilder()
        new(zeros(ROCKSAMPLE_FEATURES[:node_features]))  # 100 features for RockSample
    end
end

# Create instances using the specific type
function create_node_feature_builder()
    return RockSampleNodeFeatureBuilder()
end

# Now we need to update all methods to work with RockSampleNodeFeatureBuilder

function set_node_type!(builder::RockSampleNodeFeatureBuilder, node_type::Symbol)
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:node_type]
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

function set_action_type!(builder::RockSampleNodeFeatureBuilder, action_type::Symbol)
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:action_type]
    builder.features[idx_range] .= 0.0
    
    if action_type == :north
        builder.features[6] = 1.0
    elseif action_type == :south
        builder.features[7] = 1.0
    elseif action_type == :east
        builder.features[8] = 1.0
    elseif action_type == :west
        builder.features[9] = 1.0
    elseif action_type == :sample
        builder.features[10] = 1.0
    elseif action_type == :check
        builder.features[11] = 1.0
    end
    return builder
end

function set_object_type!(builder::RockSampleNodeFeatureBuilder, object_type::Symbol)
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:object_type]
    builder.features[idx_range] .= 0.0
    
    if object_type == :rover
        builder.features[12] = 1.0
    elseif object_type == :exit_zone
        builder.features[13] = 1.0
    elseif object_type == :rock
        builder.features[14] = 1.0
    end
    return builder
end

function set_predicate_type!(builder::RockSampleNodeFeatureBuilder, predicate_type::Symbol)
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:predicate_type]
    builder.features[idx_range] .= 0.0
    
    if predicate_type == :atLocation
        builder.features[15] = 1.0
    elseif predicate_type == :isGood
        builder.features[16] = 1.0
    end
    return builder
end

function set_location_indicator!(builder::RockSampleNodeFeatureBuilder, is_location::Bool)
    builder.features[17] = is_location ? 1.0 : 0.0
    return builder
end

function set_goal_type!(builder::RockSampleNodeFeatureBuilder, goal_type::Symbol)
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:goal_type]
    builder.features[idx_range] .= 0.0
    
    if goal_type == :reach_exit
        builder.features[18] = 1.0
    elseif goal_type == :collect_rocks
        builder.features[19] = 1.0
    end
    return builder
end

function set_position!(builder::RockSampleNodeFeatureBuilder, position::Tuple{Float64, Float64})
    builder.features[20] = position[1]
    builder.features[21] = position[2]
    return builder
end

function set_belief!(builder::RockSampleNodeFeatureBuilder, belief_prob::Float64, belief_entropy::Float64)
    builder.features[22] = belief_prob
    builder.features[23] = belief_entropy
    return builder
end

function set_goal_achievement!(builder::RockSampleNodeFeatureBuilder, achieved::Float64)
    builder.features[24] = achieved
    return builder
end

function set_check_action_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:check_features]
    
    builder.features[25] = get(features, :proximity_score, 0.0)
    builder.features[26] = get(features, :inverse_distance, 0.0)
    builder.features[27] = get(features, :target_belief, 0.0)
    builder.features[28] = get(features, :target_entropy, 0.0)
    builder.features[29] = get(features, :target_id_normalized, 0.0)
    builder.features[30] = get(features, :is_highest_entropy, 0.0)
    builder.features[31] = get(features, :is_closest_uncertain, 0.0)
    builder.features[32] = get(features, :expected_info_gain, 0.0)
    builder.features[33] = get(features, :relative_value, 0.0)
    builder.features[34] = get(features, :suboptimality, 0.0)
    
    return builder
end

function set_sample_action_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:sample_features]
    
    builder.features[35] = get(features, :can_sample, 0.0)
    builder.features[36] = get(features, :target_belief, 0.0)
    builder.features[37] = get(features, :target_entropy, 0.0)
    builder.features[38] = get(features, :target_id_normalized, 0.0)
    builder.features[39] = get(features, :expected_value, 0.0)
    builder.features[40] = get(features, :normalized_value, 0.0)
    builder.features[41] = get(features, :is_best_rock, 0.0)
    builder.features[42] = get(features, :feasibility, 0.0)
    
    return builder
end

function set_movement_action_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:movement_features]
    
    builder.features[43] = get(features, :is_valid, 0.0)
    builder.features[44] = get(features, :invalidity_penalty, 0.0)
    builder.features[45] = get(features, :exit_progress, 0.0)
    builder.features[46] = get(features, :info_progress, 0.0)
    builder.features[47] = get(features, :value_progress, 0.0)
    builder.features[48] = get(features, :is_north, 0.0)
    builder.features[49] = get(features, :is_south, 0.0)
    builder.features[50] = get(features, :is_east, 0.0)
    builder.features[51] = get(features, :is_west, 0.0)
    builder.features[52] = get(features, :combined_value, 0.0)
    
    return builder
end

function set_global_state_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:global_state]
    
    builder.features[53] = get(features, :rover_x_normalized, 0.0)
    builder.features[54] = get(features, :rover_y_normalized, 0.0)
    builder.features[55] = get(features, :distance_to_exit, 0.0)
    builder.features[56] = get(features, :avg_belief, 0.0)
    builder.features[57] = get(features, :avg_entropy, 0.0)
    builder.features[58] = get(features, :frac_uncertain, 0.0)
    builder.features[59] = get(features, :frac_good, 0.0)
    builder.features[60] = get(features, :frac_bad, 0.0)
    builder.features[61] = get(features, :frac_collected, 0.0)
    builder.features[62] = get(features, :no_good_remaining, 0.0)
    builder.features[63] = get(features, :low_entropy_phase, 0.0)
    builder.features[64] = get(features, :high_entropy_phase, 0.0)
    builder.features[65] = get(features, :near_exit, 0.0)
    
    return builder
end

function set_action_value_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:action_value]
    
    for (i, key) in enumerate([:exit_value, :check_penalty, :check_value, :sample_value, :min_rock_dist])
        builder.features[65 + i] = get(features, key, 0.0)
    end
    
    return builder
end

function set_pairwise_comparison_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:pairwise_comparison]
    
    builder.features[71] = get(features, :check_is_best, 0.0)
    builder.features[72] = get(features, :check_above_median, 0.0)
    builder.features[73] = get(features, :check_zscore, 0.0)
    builder.features[74] = get(features, :dist_percentile, 0.0)
    builder.features[75] = get(features, :entropy_percentile, 0.0)
    builder.features[76] = get(features, :move_is_best, 0.0)
    builder.features[77] = get(features, :move_above_mean, 0.0)
    builder.features[78] = get(features, :move_zscore, 0.0)
    builder.features[79] = get(features, :east_when_done, 0.0)
    builder.features[80] = get(features, :not_east_when_remaining, 0.0)
    
    return builder
end

function set_predicate_instance_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    builder.features[81] = get(features, :is_instance, 0.0)
    builder.features[82] = get(features, :belief_low, 0.0)
    builder.features[83] = get(features, :belief_uncertain, 0.0)
    builder.features[84] = get(features, :belief_high, 0.0)
    builder.features[85] = get(features, :particle_support, 0.0)
    
    return builder
end

function set_rocksample_specific_features!(builder::RockSampleNodeFeatureBuilder, features::Dict{Symbol, Any})
    idx_range = ROCKSAMPLE_FEATURE_RANGES[:rocksample_specific]
    
    builder.features[96] = get(features, :is_at_rock, 0.0)
    builder.features[97] = get(features, :at_rock_type, 0.0)
    builder.features[98] = get(features, :which_rock_normalized, 0.0)
    builder.features[99] = get(features, :precondition_satisfied, 0.0)
    builder.features[100] = get(features, :at_any_rock, 0.0)
    
    return builder
end

function build(builder::RockSampleNodeFeatureBuilder)
    return copy(builder.features)
end

# ========================= ACTION FEATURE COMPUTATION =========================

function compute_check_features(
    target_idx::Int,
    rover_pos::Tuple{Int, Int},
    rock_positions::Vector{Tuple{Int, Int}},
    rock_beliefs::Vector{Float64},
    highest_entropy_rock_idx::Int,
    closest_uncertain_rock_idx::Int
)
    dist = compute_distance(rover_pos, rock_positions[target_idx])
    accuracy = exp(-0.2 * dist)
    entropy = compute_entropy(rock_beliefs[target_idx])
    info_gain = entropy * accuracy
    
    # Compute max possible gain for relative value
    max_possible_gain = maximum(
        compute_entropy(rock_beliefs[i]) * exp(-0.2 * compute_distance(rover_pos, rock_positions[i]))
        for i in 1:length(rock_beliefs)
    )
    
    return Dict{Symbol, Any}(
        :proximity_score => accuracy,
        :inverse_distance => 1.0 / (1.0 + dist),
        :target_belief => rock_beliefs[target_idx],
        :target_entropy => entropy,
        :target_id_normalized => Float64(target_idx) / length(rock_positions),
        :is_highest_entropy => (target_idx == highest_entropy_rock_idx) ? 1.0 : 0.0,
        :is_closest_uncertain => (target_idx == closest_uncertain_rock_idx) ? 1.0 : 0.0,
        :expected_info_gain => info_gain,
        :relative_value => safe_divide(info_gain, max_possible_gain, 0.0),
        :suboptimality => info_gain - max_possible_gain
    )
end

function compute_sample_features(
    rover_pos::Tuple{Int, Int},
    rock_positions::Vector{Tuple{Int, Int}},
    rock_beliefs::Vector{Float64}
)
    # Check if rover is at any rock position
    at_rock_idx = 0
    for i in 1:length(rock_positions)
        if rover_pos == rock_positions[i]
            at_rock_idx = i
            break
        end
    end
    
    can_sample = at_rock_idx > 0
    
    if can_sample
        belief = rock_beliefs[at_rock_idx]
        expected_value = belief > 0.5 ? belief : -(1 - belief)
        
        return Dict{Symbol, Any}(
            :can_sample => 1.0,
            :target_belief => belief,
            :target_entropy => compute_entropy(belief),
            :target_id_normalized => Float64(at_rock_idx) / length(rock_positions),
            :expected_value => expected_value,
            :normalized_value => expected_value / 1.0,
            :is_best_rock => belief == maximum(rock_beliefs) ? 1.0 : 0.0,
            :feasibility => 1.0
        )
    else
        return Dict{Symbol, Any}(
            :can_sample => 0.0,
            :target_belief => 0.0,
            :target_entropy => 0.0,
            :target_id_normalized => 0.0,
            :expected_value => 0.0,
            :normalized_value => 0.0,
            :is_best_rock => 0.0,
            :feasibility => 0.0
        )
    end
end

function compute_movement_features(
    action_type::Symbol,
    rover_pos::Tuple{Int, Int},
    rock_positions::Vector{Tuple{Int, Int}},
    rock_beliefs::Vector{Float64},
    grid_size::Tuple{Int, Int},
    exit_pos::Tuple{Int, Int}
)
    new_pos = compute_new_position(rover_pos, action_type, grid_size)
    is_valid = is_within_bounds(new_pos, grid_size)
    
    # Progress metrics
    curr_dist_to_exit = compute_distance(rover_pos, exit_pos)
    new_dist_to_exit = compute_distance(new_pos, exit_pos)
    exit_progress = (curr_dist_to_exit - new_dist_to_exit) / max(grid_size...)
    
    # Progress toward uncertain rocks
    uncertain_dists_old = [compute_distance(rover_pos, rock_positions[i]) 
                          for i in 1:length(rock_beliefs) if 0.3 < rock_beliefs[i] < 0.7]
    uncertain_dists_new = [compute_distance(new_pos, rock_positions[i])
                          for i in 1:length(rock_beliefs) if 0.3 < rock_beliefs[i] < 0.7]
    
    info_progress = if !isempty(uncertain_dists_old)
        (minimum(uncertain_dists_old) - minimum(uncertain_dists_new)) / max(grid_size...)
    else
        0.0
    end
    
    # Progress toward good rocks
    good_dists_old = [compute_distance(rover_pos, rock_positions[i])
                      for i in 1:length(rock_beliefs) if rock_beliefs[i] > 0.6]
    good_dists_new = [compute_distance(new_pos, rock_positions[i])
                      for i in 1:length(rock_beliefs) if rock_beliefs[i] > 0.6]
    
    value_progress = if !isempty(good_dists_old)
        (minimum(good_dists_old) - minimum(good_dists_new)) / max(grid_size...)
    else
        0.0
    end
    
    combined_value = 0.3 * exit_progress + 0.4 * info_progress + 0.3 * value_progress
    
    return Dict{Symbol, Any}(
        :is_valid => is_valid ? 1.0 : 0.0,
        :invalidity_penalty => is_valid ? 0.0 : -1.0,
        :exit_progress => exit_progress,
        :info_progress => info_progress,
        :value_progress => value_progress,
        :is_north => action_type == :north ? 1.0 : 0.0,
        :is_south => action_type == :south ? 1.0 : 0.0,
        :is_east => action_type == :east ? 1.0 : 0.0,
        :is_west => action_type == :west ? 1.0 : 0.0,
        :combined_value => combined_value
    )
end

# ========================= MAIN CONVERSION FUNCTIONS =========================

function create_rocksample_graph_converter(pomdp::RockSamplePOMDP)
    return function(b)
        return rocksample_graph_converter_modular(b, pomdp)
    end
end

function rocksample_graph_converter_modular(b, pomdp::RockSamplePOMDP)
    normalize_features = TrainingConfig.get_domain_param(:normalize_features, true)
    
    # Extract belief information
    particles = ParticleFilters.particles(b)
    weights = ones(length(particles)) / length(particles)
    
    # Get grid size
    grid_size = pomdp.map_size
    
    # Extract rock information
    first_particle = particles[1]
    actual_n_rocks = length(first_particle.rocks)
    
    # Calculate average rock beliefs
    rock_beliefs_per_particle = [p.rocks for p in particles]
    avg_rock_beliefs = zeros(actual_n_rocks)
    for i in 1:actual_n_rocks
        avg_rock_beliefs[i] = mean(Float64(p[i]) for p in rock_beliefs_per_particle)
    end
    
    # Get rover position and rock positions
    rover_pos = Tuple(particles[1].pos)
    rock_positions_subset = [Tuple(pomdp.rocks_positions[i]) for i in 1:actual_n_rocks]
    
    # Create belief representation
    rs_particles = [RockSampleBeliefParticle(
        rover_pos,
        avg_rock_beliefs,
        w
    ) for w in weights]
    
    rs_belief = RockSampleBelief(
        rs_particles,
        rock_positions_subset,
        grid_size
    )
    
    # Convert to graph with normalization
    #println("Enteging graph createion")
    graph = rocksample_belief_to_modular_hetero_graph(rs_belief, normalize_features)
    #println("Dine wuitg graph createion")
    #exit()
    
    # Validate and clean the graph
    for node in graph.regular_nodes
        if any(isnan.(node.features)) || any(isinf.(node.features))
            for i in 1:length(node.features)
                if isnan(node.features[i]) || isinf(node.features[i])
                    node.features[i] = 0.0
                end
            end
        end
    end
    
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    return gnn_graph
end

function rocksample_belief_to_modular_hetero_graph(
    belief::RockSampleBelief,
    normalize::Bool
)
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()
    
    # Extract basic information
    rover_pos = belief.particles[1].position
    rock_beliefs = belief.particles[1].rock_beliefs
    grid_size = belief.grid_size
    actual_rocks = length(belief.rock_positions)
    exit_pos = (grid_size[1], div(grid_size[2], 2))
    
    # Helper function to add nodes
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end
    
    # Find indices for action features
    entropies = [compute_entropy(b) for b in rock_beliefs]
    distances_to_rover = [compute_distance(rover_pos, rp) for rp in belief.rock_positions]
    
    highest_entropy_rock_idx = isempty(entropies) ? 0 : argmax(entropies)
    
    closest_uncertain_rock_idx = let
        min_dist = Inf
        idx = 0
        for i in 1:length(rock_beliefs)
            if 0.3 < rock_beliefs[i] < 0.7 && distances_to_rover[i] < min_dist
                min_dist = distances_to_rover[i]
                idx = i
            end
        end
        idx
    end
    
    # Calculate global state features
    rocks_cleared = sum(b < 0.1 for b in rock_beliefs)
    remaining_good = sum(b > 0.5 for b in rock_beliefs)
    avg_entropy = sum(entropies) / length(rock_beliefs)
    
    global_state_features = Dict{Symbol, Any}(
        :rover_x_normalized => rover_pos[1] / grid_size[1],
        :rover_y_normalized => rover_pos[2] / grid_size[2],
        :distance_to_exit => compute_distance(rover_pos, exit_pos) / sqrt(grid_size[1]^2 + grid_size[2]^2),
        :avg_belief => sum(rock_beliefs) / length(rock_beliefs),
        :avg_entropy => avg_entropy,
        :frac_uncertain => sum(0.3 < b < 0.7 for b in rock_beliefs) / length(rock_beliefs),
        :frac_good => sum(b > 0.6 for b in rock_beliefs) / length(rock_beliefs),
        :frac_bad => sum(b < 0.3 for b in rock_beliefs) / length(rock_beliefs),
        :frac_collected => rocks_cleared / length(rock_beliefs),
        :no_good_remaining => (remaining_good == 0) ? 1.0 : 0.0,
        :low_entropy_phase => (avg_entropy < 0.2) ? 1.0 : 0.0,
        :high_entropy_phase => (avg_entropy > 0.5) ? 1.0 : 0.0,
        :near_exit => (rover_pos[1] > grid_size[1] * 0.7) ? 1.0 : 0.0
    )

    #println("Starting node creation")
    
    # ============= CREATE LOCATION NODES =============
    location_positions = Set{Tuple{Int, Int}}()
    push!(location_positions, rover_pos)
    for rock_pos in belief.rock_positions
        push!(location_positions, rock_pos)
    end
    push!(location_positions, exit_pos)
    
    location_indices = Dict{Tuple{Int, Int}, Int}()
    for loc_pos in location_positions
        builder = RockSampleNodeFeatureBuilder()
        set_node_type!(builder, :location)
        set_location_indicator!(builder, true)
        
        norm_x = normalize ? loc_pos[1] / grid_size[1] : Float64(loc_pos[1])
        norm_y = normalize ? loc_pos[2] / grid_size[2] : Float64(loc_pos[2])
        set_position!(builder, (norm_x, norm_y))
        
        loc_name = "location_$(loc_pos[1])_$(loc_pos[2])"
        loc_node = GraphNode(:location, loc_name, build(builder), Dict())
        location_indices[loc_pos] = add_regular_node!(loc_node)
    end
    
    # ============= CREATE OBJECT NODES =============
    # Rover node
    rover_builder = RockSampleNodeFeatureBuilder()
    set_node_type!(rover_builder, :object)
    set_object_type!(rover_builder, :rover)
    rover_node = GraphNode(:object, "rover", build(rover_builder), Dict())
    rover_idx = add_regular_node!(rover_node)
    
    # Exit zone node
    exit_builder = RockSampleNodeFeatureBuilder()
    set_node_type!(exit_builder, :object)
    set_object_type!(exit_builder, :exit_zone)
    exit_node = GraphNode(:object, "exit_zone", build(exit_builder), Dict())
    exit_idx = add_regular_node!(exit_node)
    
    # Rock nodes
    rock_indices = Dict{Int, Int}()
    for i in 1:actual_rocks
        rock_builder = RockSampleNodeFeatureBuilder()
        set_node_type!(rock_builder, :object)
        set_object_type!(rock_builder, :rock)
        set_belief!(rock_builder, rock_beliefs[i], 0.0)
        
        rock_name = "rock_$i"
        rock_node = GraphNode(:object, rock_name, build(rock_builder), Dict())
        rock_indices[i] = add_regular_node!(rock_node)
    end
    
    # ============= CREATE PREDICATE INSTANCE NODES =============
    predicate_instances = PredicateInstance[]
    predicate_indices = Dict{String, Int}()
    
    for i in 1:actual_rocks
        belief_val = rock_beliefs[i]
        belief_bin = discretize_belief(belief_val)
        
        # Create main belief bin instance
        push!(predicate_instances, PredicateInstance(
            :isGood, ["rock_$i"], belief_bin, belief_val
        ))
        
        # Add boundary instances if near thresholds
        if 0.25 < belief_val < 0.35 && belief_val > MIN_PARTICLE_SUPPORT
            push!(predicate_instances, PredicateInstance(
                :isGood, ["rock_$i"], :uncertain, 0.5
            ))
        elseif 0.65 < belief_val < 0.75
            push!(predicate_instances, PredicateInstance(
                :isGood, ["rock_$i"], :uncertain, 0.5
            ))
        end
    end
    
    # Create predicate nodes
    for pred_inst in predicate_instances
        builder = RockSampleNodeFeatureBuilder()
        set_node_type!(builder, :predicate)
        set_predicate_type!(builder, pred_inst.predicate_type)
        
        pred_features = Dict{Symbol, Any}(
            :is_instance => 1.0,
            :belief_low => pred_inst.belief_level == :low ? 1.0 : 0.0,
            :belief_uncertain => pred_inst.belief_level == :uncertain ? 1.0 : 0.0,
            :belief_high => pred_inst.belief_level == :high ? 1.0 : 0.0,
            :particle_support => pred_inst.particle_support
        )
        set_predicate_instance_features!(builder, pred_features)
        
        args_str = join(pred_inst.arguments, "_")
        pred_name = "$(pred_inst.predicate_type)_$(args_str)_$(pred_inst.belief_level)"
        pred_node = GraphNode(:predicate_instance, pred_name, build(builder), Dict())
        predicate_indices[pred_name] = add_regular_node!(pred_node)
    end

    #println("Starting node creation 2")
    
    # ============= CREATE atRock PREDICATE IF APPLICABLE =============
    at_rock_idx = nothing
    at_rock_rock_id = nothing
    
    for i in 1:actual_rocks
        if belief.rock_positions[i] == rover_pos
            at_rock_rock_id = i
            
            builder = RockSampleNodeFeatureBuilder()
            set_node_type!(builder, :predicate)
            set_belief!(builder, 1.0, 0.0)
            
            at_rock_features = Dict{Symbol, Any}(
                :is_instance => 1.0,
                :belief_low => 0.0,
                :belief_uncertain => 0.0,
                :belief_high => 1.0,
                :particle_support => 1.0
            )
            set_predicate_instance_features!(builder, at_rock_features)
            
            rs_specific_features = Dict{Symbol, Any}(
                :is_at_rock => 1.0,
                :at_rock_type => 1.0,
                :which_rock_normalized => Float64(i) / actual_rocks,
                :precondition_satisfied => 1.0,
                :at_any_rock => 1.0
            )
            set_rocksample_specific_features!(builder, rs_specific_features)
            
            at_rock_node = GraphNode(:predicate_instance, "atRock_rock_$i", build(builder), Dict())
            at_rock_idx = add_regular_node!(at_rock_node)
            break
        end
    end
    
    # ============= CREATE atLocation PREDICATES =============
    # Rover at location
    at_rover_builder = RockSampleNodeFeatureBuilder()
    set_node_type!(at_rover_builder, :predicate)
    set_predicate_type!(at_rover_builder, :atLocation)
    set_belief!(at_rover_builder, 1.0, 0.0)
    
    at_rover_pred = GraphNode(:predicate, "atLocation_rover", build(at_rover_builder), Dict())
    at_rover_idx = add_regular_node!(at_rover_pred)
    
    # Rocks at locations
    for i in 1:actual_rocks
        at_rock_builder = RockSampleNodeFeatureBuilder()
        set_node_type!(at_rock_builder, :predicate)
        set_predicate_type!(at_rock_builder, :atLocation)
        set_belief!(at_rock_builder, 1.0, 0.0)
        
        at_rock_pred = GraphNode(:predicate, "atLocation_rock_$i", build(at_rock_builder), Dict())
        at_rock_location_idx = add_regular_node!(at_rock_pred)
    end

    #println("Starting node creation 3")
    
    # Exit at location
    at_exit_builder = RockSampleNodeFeatureBuilder()
    set_node_type!(at_exit_builder, :predicate)
    set_predicate_type!(at_exit_builder, :atLocation)
    set_belief!(at_exit_builder, 1.0, 0.0)
    
    at_exit_pred = GraphNode(:predicate, "atLocation_exit", build(at_exit_builder), Dict())
    at_exit_idx = add_regular_node!(at_exit_pred)
    
    # ============= CREATE ACTION NODES =============
    action_indices = Dict{String, Int}()
    
    # Movement actions
    for (name, action_type) in [("north", :north), ("south", :south), 
                                ("east", :east), ("west", :west)]
        builder = RockSampleNodeFeatureBuilder()
        set_node_type!(builder, :action)
        set_action_type!(builder, action_type)
        
        # Compute and set movement features
        move_features = compute_movement_features(
            action_type, rover_pos, belief.rock_positions, 
            rock_beliefs, grid_size, exit_pos
        )
        set_movement_action_features!(builder, move_features)
        set_global_state_features!(builder, global_state_features)
        
        # Action value features
        action_value_features = Dict{Symbol, Any}()
        if global_state_features[:no_good_remaining] == 1.0 && action_type == :east
            action_value_features[:exit_value] = 1.0
        end
        set_action_value_features!(builder, action_value_features)
        
        action_node = GraphNode(:action, name, build(builder), Dict())
        action_indices[name] = add_regular_node!(action_node)
    end
    
    # Sample action
    sample_builder = RockSampleNodeFeatureBuilder()
    set_node_type!(sample_builder, :action)
    set_action_type!(sample_builder, :sample)
    
    sample_features = compute_sample_features(rover_pos, belief.rock_positions, rock_beliefs)
    set_sample_action_features!(sample_builder, sample_features)
    set_global_state_features!(sample_builder, global_state_features)
    
    sample_node = GraphNode(:action, "sample", build(sample_builder), Dict())
    action_indices["sample"] = add_regular_node!(sample_node)
    
    # Check actions
    for i in 1:actual_rocks
        check_builder = RockSampleNodeFeatureBuilder()
        set_node_type!(check_builder, :action)
        set_action_type!(check_builder, :check)
        
        check_features = compute_check_features(
            i, rover_pos, belief.rock_positions, rock_beliefs,
            highest_entropy_rock_idx, closest_uncertain_rock_idx
        )
        set_check_action_features!(check_builder, check_features)
        set_global_state_features!(check_builder, global_state_features)
        
        # Pairwise comparison features
        comparison_features = compute_check_comparison_features(
            i, rover_pos, belief.rock_positions, rock_beliefs, check_features
        )
        set_pairwise_comparison_features!(check_builder, comparison_features)
        
        check_name = "check_rock_$i"
        check_node = GraphNode(:action, check_name, build(check_builder), Dict())
        action_indices[check_name] = add_regular_node!(check_node)
    end
    
    # ============= CREATE GOAL NODE =============
    goal_achieved = (rover_pos == exit_pos) ? 1.0 : 0.0
    
    goal_builder = RockSampleNodeFeatureBuilder()
    set_node_type!(goal_builder, :goal)
    set_goal_type!(goal_builder, :reach_exit)
    set_goal_achievement!(goal_builder, goal_achieved)
    
    goal_node = GraphNode(:goal, "reach_exit", build(goal_builder), Dict())
    goal_idx = add_regular_node!(goal_node)

    #println("Starting edge creation")
    
    # ============= CREATE EDGES =============
    
    # Helper function to add bidirectional edges
    function add_bidirectional_edge!(src_idx::Int, dst_idx::Int, edge_type::Symbol,
                                    weight::Float64 = 1.0, arg_position::Union{Int, Nothing} = nothing,
                                    edge_features::Dict{Symbol, Any} = Dict{Symbol, Any}())
        # Determine reverse edge type
        reverse_type = get_reverse_edge_type(edge_type)
        
        # Create forward edge
        forward_builder = RockSampleEdgeFeatureBuilder()
        set_edge_type!(forward_builder, edge_type)
        set_edge_weight!(forward_builder, weight)
        set_argument_position!(forward_builder, arg_position)
        
        # Add global context
        edge_features[:total_entropy] = sum(entropies) / actual_rocks
        edge_features[:avg_belief] = mean(rock_beliefs)
        set_global_context_edge_features!(forward_builder, edge_features)
        
        # Add any additional features passed in
        for (key, func) in [(:check_rock_features, set_check_rock_edge_features!),
                            (:movement_features, set_movement_edge_features!),
                            (:sample_features, set_sample_edge_features!),
                            (:particle_support, set_particle_support_features!),
                            (:precondition, set_precondition_features!)]
            if haskey(edge_features, key)
                func(forward_builder, edge_features[key])
            end
        end
        
        forward_features = build(forward_builder)
        push!(edges, GraphEdgeWithFeatures(src_idx, dst_idx, edge_type, weight, forward_features))
        
        # Create reverse edge
        reverse_builder = RockSampleEdgeFeatureBuilder()
        set_edge_type!(reverse_builder, reverse_type)
        set_edge_weight!(reverse_builder, weight)
        set_argument_position!(reverse_builder, arg_position)
        set_global_context_edge_features!(reverse_builder, edge_features)
        
        reverse_features = build(reverse_builder)
        push!(edges, GraphEdgeWithFeatures(dst_idx, src_idx, reverse_type, weight, reverse_features))
    end
    
    function get_reverse_edge_type(edge_type::Symbol)
        if edge_type == :action_object
            return :object_action
        elseif edge_type == :predicate_object
            return :object_predicate
        elseif edge_type == :predicate_location
            return :location_predicate
        elseif edge_type == :goal_object
            return :object_goal
        elseif edge_type == :goal_location
            return :location_goal
        else
            return edge_type
        end
    end
    
    # Connect predicates
    add_bidirectional_edge!(at_rover_idx, rover_idx, :predicate_object, 1.0, 1)
    add_bidirectional_edge!(at_rover_idx, location_indices[rover_pos], :predicate_location, 1.0, 2)
    
    add_bidirectional_edge!(at_exit_idx, exit_idx, :predicate_object, 1.0, 1)
    add_bidirectional_edge!(at_exit_idx, location_indices[exit_pos], :predicate_location, 1.0, 2)
    
    # Connect goal
    add_bidirectional_edge!(goal_idx, rover_idx, :goal_object, 1.0)
    add_bidirectional_edge!(goal_idx, exit_idx, :goal_object, 1.0)
    add_bidirectional_edge!(goal_idx, location_indices[exit_pos], :goal_location, 1.0)
    
    # Connect action edges
    for action_name in ["north", "south", "east", "west"]
        movement_features = Dict{Symbol, Any}(
            :movement_features => Dict{Symbol, Any}(
                :is_movement => 1.0,
                :is_north => action_name == "north" ? 1.0 : 0.0,
                :is_south => action_name == "south" ? 1.0 : 0.0,
                :is_east => action_name == "east" ? 1.0 : 0.0,
                :is_west => action_name == "west" ? 1.0 : 0.0
            )
        )
        add_bidirectional_edge!(action_indices[action_name], rover_idx, 
                               :action_object, 1.0, nothing, movement_features)
    end
    
    # Connect sample action
    add_bidirectional_edge!(action_indices["sample"], rover_idx, :action_object, 1.0)
    
    # Connect sample to rocks at position
    for i in 1:actual_rocks
        if belief.rock_positions[i] == rover_pos
            sample_edge_features = Dict{Symbol, Any}(
                :sample_features => Dict{Symbol, Any}(
                    :observation_accuracy => 1.0,
                    :rock_id_normalized => Float64(i) / actual_rocks,
                    :is_sample_action => 1.0
                )
            )
            add_bidirectional_edge!(action_indices["sample"], rock_indices[i], 
                                   :action_object, 1.0, nothing, sample_edge_features)
        end
    end
    
    # Connect check actions
    for i in 1:actual_rocks
        check_name = "check_rock_$i"
        dist = compute_distance(rover_pos, belief.rock_positions[i])
        observation_accuracy = exp(-0.2 * dist)
        
        # Create check-rock edge features
        check_rock_features = Dict{Symbol, Any}(
            :check_rock_features => Dict{Symbol, Any}(
                :observation_accuracy => observation_accuracy,
                :rock_belief => rock_beliefs[i],
                :rock_entropy => compute_entropy(rock_beliefs[i]),
                :rock_id_normalized => Float64(i) / actual_rocks,
                :inverse_distance => 1.0 / (1.0 + dist),
                :is_highest_entropy => (i == highest_entropy_rock_idx) ? 1.0 : 0.0,
                :is_closest_uncertain => (i == closest_uncertain_rock_idx) ? 1.0 : 0.0,
                :relative_info_gain => 0.0,  # Will compute below
                :above_median_gain => 0.0,   # Will compute below
                :is_check_action => 1.0
            )
        )
        
        # Compute relative info gain
        all_info_gains = [compute_entropy(rock_beliefs[j]) * 
                         exp(-0.2 * compute_distance(rover_pos, belief.rock_positions[j]))
                         for j in 1:actual_rocks]
        my_info_gain = compute_entropy(rock_beliefs[i]) * observation_accuracy
        check_rock_features[:check_rock_features][:relative_info_gain] = 
            my_info_gain / (maximum(all_info_gains) + 1e-8)
        check_rock_features[:check_rock_features][:above_median_gain] = 
            my_info_gain > median(all_info_gains) ? 1.0 : 0.0
        
        # Add particle support
        support_level = categorize_support(observation_accuracy)
        check_rock_features[:particle_support] = Dict{Symbol, Any}(
            :support_value => observation_accuracy,
            :unanimous => support_level == :unanimous ? 1.0 : 0.0,
            :strong => support_level == :strong ? 1.0 : 0.0,
            :weak => support_level == :weak ? 1.0 : 0.0,
            :split => support_level == :split ? 1.0 : 0.0
        )
        
        add_bidirectional_edge!(action_indices[check_name], rock_indices[i],
                               :action_object, observation_accuracy, 1, check_rock_features)
        
        # Also connect check to rover
        add_bidirectional_edge!(action_indices[check_name], rover_idx,
                               :action_object, 1.0, 0)
    end

    #println("Starting edge creation 2")
    
    # Connect predicate instances to rocks
    for pred_inst in predicate_instances
        args_str = join(pred_inst.arguments, "_")
        pred_name = "$(pred_inst.predicate_type)_$(args_str)_$(pred_inst.belief_level)"
        pred_idx = predicate_indices[pred_name]
        
        if pred_inst.predicate_type == :isGood && length(pred_inst.arguments) == 1
            rock_match = match(r"rock_(\d+)", pred_inst.arguments[1])
            if rock_match !== nothing
                rock_id = parse(Int, rock_match.captures[1])
                rock_idx = rock_indices[rock_id]
                
                support_level = categorize_support(pred_inst.particle_support)
                particle_features = Dict{Symbol, Any}(
                    :particle_support => Dict{Symbol, Any}(
                        :support_value => pred_inst.particle_support,
                        :unanimous => support_level == :unanimous ? 1.0 : 0.0,
                        :strong => support_level == :strong ? 1.0 : 0.0,
                        :weak => support_level == :weak ? 1.0 : 0.0,
                        :split => support_level == :split ? 1.0 : 0.0
                    )
                )
                
                add_bidirectional_edge!(pred_idx, rock_idx, :predicate_object,
                                       pred_inst.particle_support, nothing, particle_features)
            end
        end
    end
    
    # Connect atRock predicate if exists
    if at_rock_idx !== nothing && at_rock_rock_id !== nothing
        # Connect to rover
        add_bidirectional_edge!(at_rock_idx, rover_idx, :predicate_object, 1.0, 1)
        
        # Connect to rock
        add_bidirectional_edge!(at_rock_idx, rock_indices[at_rock_rock_id], 
                               :predicate_object, 1.0, 2)
        
        # Connect to sample action as precondition
        precond_features = Dict{Symbol, Any}(
            :precondition => Dict{Symbol, Any}(
                :is_precondition => 1.0,
                :is_at_rock_edge => 1.0,
                :satisfaction_strength => 1.0,
                :reserved1 => 0.0,
                :reserved2 => 0.0
            )
        )
        
        add_bidirectional_edge!(action_indices["sample"], at_rock_idx,
                               :action_predicate, 1.0, nothing, precond_features)
    end

    # ============= CREATE GLOBAL NODE =============
    global_builder = RockSampleNodeFeatureBuilder()
    global_features_dict = Dict{Symbol, Any}()
    
    # Basic grid info
    global_features_dict[:grid_width] = Float64(grid_size[1]) / 20.0
    global_features_dict[:grid_height] = Float64(grid_size[2]) / 20.0
    global_features_dict[:num_rocks] = Float64(actual_rocks) / 10.0
    global_features_dict[:avg_entropy] = sum(entropies) / actual_rocks
    global_features_dict[:rocks_cleared] = rocks_cleared / actual_rocks
    global_features_dict[:potential_value] = sum(rock_beliefs) / actual_rocks
    
    # Distance to nearest uncertain rock
    dist_to_nearest_uncertain = isempty(distances_to_rover) ? grid_size[1] : 
        minimum([d for (i, d) in enumerate(distances_to_rover) if 0.3 < rock_beliefs[i] < 0.7], 
                init=grid_size[1])
    global_features_dict[:proximity_to_uncertain] = exp(-0.2 * dist_to_nearest_uncertain)
    
    # Predicate instance statistics
    if !isempty(predicate_instances)
        support_values = [p.particle_support for p in predicate_instances]
        global_features_dict[:mean_support] = mean(support_values)
        global_features_dict[:std_support] = std(support_values)
        global_features_dict[:min_support] = minimum(support_values)
        global_features_dict[:max_support] = maximum(support_values)
        global_features_dict[:frac_strong_support] = sum(s > 0.7 for s in support_values) / length(support_values)
        global_features_dict[:frac_weak_support] = sum(s < 0.3 for s in support_values) / length(support_values)
    end
    
    global_features_dict[:at_any_rock] = at_rock_idx !== nothing ? 1.0 : 0.0
    
    # Build global features vector
    global_features = zeros(ROCKSAMPLE_FEATURES[:global_features])
    global_features[1] = global_features_dict[:grid_width]
    global_features[2] = global_features_dict[:grid_height]
    global_features[3] = global_features_dict[:num_rocks]
    global_features[4] = global_features_dict[:avg_entropy]
    global_features[5] = global_features_dict[:rocks_cleared]
    global_features[6] = global_features_dict[:potential_value]
    global_features[7] = global_features_dict[:proximity_to_uncertain]
    
    # Add predicate statistics if available
    if haskey(global_features_dict, :mean_support)
        global_features[90] = global_features_dict[:mean_support]
        global_features[91] = global_features_dict[:std_support]
        global_features[92] = global_features_dict[:min_support]
        global_features[93] = global_features_dict[:max_support]
        global_features[94] = global_features_dict[:frac_strong_support]
        global_features[95] = global_features_dict[:frac_weak_support]
    end
    
    global_features[100] = global_features_dict[:at_any_rock]
    
    global_node = GraphNode(
        :global,
        "global",
        global_features,
        Dict()
    )
    
    # Create metadata
    metadata = Dict{Symbol, Any}(
        :num_particles => length(belief.particles),
        :grid_size => grid_size,
        :num_rocks => actual_rocks,
        :rover_position => rover_pos,
        :normalized => normalize,
        :num_predicate_instances => length(predicate_instances),
        :belief_discretization => BELIEF_THRESHOLDS,
        :min_particle_support => MIN_PARTICLE_SUPPORT
    )
    
    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

# Helper function for computing check comparison features
function compute_check_comparison_features(
    target_idx::Int,
    rover_pos::Tuple{Int, Int},
    rock_positions::Vector{Tuple{Int, Int}},
    rock_beliefs::Vector{Float64},
    check_features::Dict{Symbol, Any}
)
    features = Dict{Symbol, Any}()
    
    my_value = check_features[:expected_info_gain]
    other_check_values = [
        compute_entropy(rock_beliefs[i]) * exp(-0.2 * compute_distance(rover_pos, rock_positions[i]))
        for i in 1:length(rock_beliefs) if i != target_idx
    ]
    
    if !isempty(other_check_values)
        features[:check_is_best] = my_value > maximum(other_check_values) ? 1.0 : 0.0
        features[:check_above_median] = my_value > median(other_check_values) ? 1.0 : 0.0
        features[:check_zscore] = safe_zscore(my_value, other_check_values)
    else
        features[:check_is_best] = 0.0
        features[:check_above_median] = 0.0
        features[:check_zscore] = 0.0
    end
    
    # Distance percentile
    my_dist = compute_distance(rover_pos, rock_positions[target_idx])
    all_dists = [compute_distance(rover_pos, rock_positions[i]) for i in 1:length(rock_beliefs)]
    features[:dist_percentile] = sum(my_dist < d for d in all_dists) / length(all_dists)
    
    # Entropy percentile
    my_entropy = compute_entropy(rock_beliefs[target_idx])
    all_entropies = [compute_entropy(rock_beliefs[i]) for i in 1:length(rock_beliefs)]
    features[:entropy_percentile] = sum(my_entropy > e for e in all_entropies) / length(all_entropies)
    
    # Fill in remaining features with defaults
    features[:move_is_best] = 0.0
    features[:move_above_mean] = 0.0
    features[:move_zscore] = 0.0
    features[:east_when_done] = 0.0
    features[:not_east_when_remaining] = 0.0
    
    return features
end

# ========================= DEBUG FUNCTIONS =========================

function debug_graph_dimensions(graph::HeteroBeliefGraph)
    println("\n=== GRAPH DIMENSION DEBUG ===")
    
    # Check node features
    println("Node feature dimensions:")
    for (i, node) in enumerate(graph.regular_nodes)
        println("  Node $i ($(node.name)): $(length(node.features)) features")
        if i == 1
            first_len = length(node.features)
        elseif length(node.features) != length(graph.regular_nodes[1].features)
            println("    ⚠️ MISMATCH! Expected $(length(graph.regular_nodes[1].features)), got $(length(node.features))")
        end
    end
    
    # Check global node
    println("Global node: $(length(graph.global_node.features)) features")
    
    # Check edge features
    println("\nEdge feature dimensions:")
    edge_lengths = Set{Int}()
    for (i, edge) in enumerate(graph.edges)
        push!(edge_lengths, length(edge.features))
        if i <= 5  # Show first few
            src_name = graph.regular_nodes[edge.source].name
            dst_name = graph.regular_nodes[edge.target].name
            println("  Edge $i ($src_name -> $dst_name): $(length(edge.features)) features")
        end
    end
    
    if length(edge_lengths) > 1
        println("  ⚠️ INCONSISTENT EDGE FEATURES! Found lengths: $edge_lengths")
    else
        println("  All edges have $(first(edge_lengths)) features")
    end
    
    println("=== END DEBUG ===\n")
end

function audit_single_graph(graph::HeteroBeliefGraph)
    println("="^60)
    println("🔍 STARTING SINGLE GRAPH AUDIT")
    println("="^60)

    # Collect all action nodes
    action_nodes = filter(n -> n.node_type == :action, graph.regular_nodes)
    if isempty(action_nodes)
        println("No action nodes found in the graph.")
        return
    end

    println("Found $(length(action_nodes)) action nodes.")
    action_features_matrix = hcat([node.features for node in action_nodes]...)
    action_names = [node.name for node in action_nodes]

    # Pairwise Action Feature Distances
    println("\n" * "-"^40)
    println("ACTION NODE FEATURE SEPARATION")
    println("-"^40)
    
    num_actions = length(action_nodes)
    distances = zeros(Float32, num_actions, num_actions)
    for i in 1:num_actions
        for j in i+1:num_actions
            dist = norm(action_features_matrix[:, i] - action_features_matrix[:, j])
            distances[i, j] = dist
            distances[j, i] = dist
        end
    end

    println("Pairwise Euclidean Distances between Action Node Features:")
    @printf "        "
    for name in action_names @printf "%-12s" name end
    println()
    for i in 1:num_actions
        @printf "%-8s" action_names[i]
        for j in 1:num_actions
            @printf "%-12.4f" distances[i, j]
        end
        println()
    end
    
    if mean(distances[distances .> 0]) < 0.5
        println("\n⚠️ WARNING: Overall feature separation between actions is low.")
    else
        println("\n✅ INFO: Overall feature separation seems reasonable.")
    end

    println("\n" * "="^60)
    println("✅ AUDIT COMPLETE")
    println("="^60)
end

# ========================= ROLLOUT AND HEURISTIC FUNCTIONS =========================

function get_heuristic_function(pomdp::RockSamplePOMDP)
    function rocksample_heuristic(bmdp, b, d)
        particles = ParticleFilters.particles(b)
        if isempty(particles)
            return 0.0
        end
        
        max_x = maximum(rock_pos[1] for rock_pos in pomdp.rocks_positions)
        grid_width = max_x + 1
        
        total_value = 0.0
        for s in particles
            dist_to_exit = grid_width - s.pos[1]
            good_rocks = sum(s.rocks .== :good)
            value = good_rocks * 20.0 - dist_to_exit * 0.5
            total_value += value
        end
        
        return total_value / length(particles)
    end
    return rocksample_heuristic
end

function rocksample_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return 0.0
    end
    
    s = rand(particles)
    value = 0.0
    discount = 1.0
    
    for step in 1:min(d, 30)
        a = if sum(s.rocks) == 0
            3  # Move east toward exit
        elseif any(s.pos == pomdp.rocks_positions[i] && s.rocks[i] for i in 1:length(s.rocks))
            1  # Sample if on a good rock
        else
            rand([2, 3, 4, 5])  # Move randomly
        end
        
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        value += discount * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        discount *= 0.95
    end
    
    return value
end

function rocksample_default_action(bmdp, b)
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return rand(actions(bmdp))
    end
    
    action_scores = Dict(a => 0.0 for a in actions(bmdp))
    
    for s in particles
        for (i, rock_pos) in enumerate(pomdp.rocks_positions)
            if s.rocks[i] == :good
                dist = norm(s.pos - rock_pos)
                check_action = Symbol("check_$i")
                if check_action in keys(action_scores)
                    action_scores[check_action] += 1.0 / (dist + 1.0)
                end
            end
        end
        
        action_scores[3] += 0.5  # East action
        
        for (i, rock_pos) in enumerate(pomdp.rocks_positions)
            if s.pos == rock_pos && s.rocks[i] == :good
                action_scores[1] += 10.0  # Sample action
            end
        end
    end
    
    return argmax(action_scores)
end

# ========================= EPISODE RUNNER IMPLEMENTATIONS =========================

function _run_episode_with_mcts_impl(pomdp::RockSamplePOMDP, mcts_policy, updater, b0, s0, max_steps, debug::Bool)
    b = b0
    s = s0
    total_reward = 0.0
    γ = discount(pomdp)
    n_actions = 0
    rocks_sampled = 0
    
    if debug
        println("\n" * "="^60)
        println("MCTS EPISODE - RockSample")
        println("="^60)
        println("Starting state: pos=$(s.pos), rocks=$(s.rocks)")
        println("Rock positions: ", pomdp.rocks_positions)
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        a = action(mcts_policy, b)
        
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        total_reward += γ^t * r
        n_actions += 1
        
        if debug && r != 0
            if r > 0
                if isterminal(pomdp, sp)
                    println("Step $t: EXIT - Reward: $r at position $(s.pos)")
                else
                    rocks_sampled += 1
                    println("Step $t: SAMPLED GOOD ROCK - Reward: $r at position $(s.pos)")
                end
            else
                println("Step $t: PENALTY - Reward: $r")
            end
        end
        
        if isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            if debug
                println("\n" * "="^60)
                println("EPISODE COMPLETE")
                println("  Rocks sampled: $rocks_sampled")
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
        println("Max steps reached without termination")
    end
    
    return total_reward, false, n_actions
end

function _run_raw_value_episode_gnn_impl(pomdp::RockSamplePOMDP, model, graph_converter::Function,
                                        updater, b0, s0, max_steps::Int,
                                        override_model_train_mode::Union{Nothing, String},
                                        n_obs::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    rocks_sampled = 0
    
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
        println("RAW VALUE EPISODE - RockSample")
        println("="^60)
        println("Starting state: pos=$(s0.pos), rocks=$(s0.rocks)")
        println("Rock positions: ", pomdp.rocks_positions)
        println("Model mode: $effective_train_mode")
        println("Can compute value: $can_compute_value")
        println("Observations per action: $n_obs")
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        if can_compute_value
            if debug
                println("\n--- Step $t ---")
                println("Current: pos=$(s.pos), rocks=$(s.rocks)")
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
            if debug
                println("Step $t: Random action = $a")
            end
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if debug && r != 0
            if r > 0
                if POMDPs.isterminal(pomdp, sp)
                    println("  Result: EXIT reward = $r")
                else
                    rocks_sampled += 1
                    println("  Result: GOOD ROCK SAMPLED! Reward = $r")
                end
            else
                println("  Result: PENALTY! Reward = $r")
            end
        end
        
        if POMDPs.isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            
            if debug
                println("\n" * "="^60)
                println("EPISODE SUMMARY")
                println("  Rocks sampled: $rocks_sampled")
                println("  Total reward: $total_reward")
                println("  Total actions: $n_actions")
                println("  Success: $accuracy")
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

function _run_raw_policy_episode_impl(pomdp::RockSamplePOMDP, model, graph_converter::Function,
                                     updater, b0, s0, max_steps::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    rocks_sampled = 0
    
    capabilities = check_model_capabilities(model)
    
    if debug
        println("\n" * "="^60)
        println("RAW POLICY EPISODE - RockSample")
        println("="^60)
        println("Starting state: pos=$(s0.pos), rocks=$(s0.rocks)")
        println("Rock positions: ", pomdp.rocks_positions)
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
                println("Step $t: pos=$(s.pos), action=$a")
            end
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if debug && r != 0
            if r > 0
                if POMDPs.isterminal(pomdp, sp)
                    println("  EXIT reward: $r")
                else
                    rocks_sampled += 1
                    println("  SAMPLING reward: $r")
                end
            else
                println("  Penalty: $r")
            end
        end
        
        if POMDPs.isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            if debug
                println("\nEpisode complete: $rocks_sampled rocks sampled, reward=$total_reward")
            end
            return total_reward, accuracy, n_actions
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    return total_reward, false, n_actions
end

# Export the modular converter as the default
const rocksample_graph_converter = rocksample_graph_converter_modular