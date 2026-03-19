# cryingbabies_graph_conversion.jl - Graph conversion for scalable CryingBabies POMDP
#
# This file implements belief-to-graph conversion for the multi-baby extension
# of the CryingBaby domain.
#
# Graph structure:
# - Object nodes: One node per baby (baby_1, baby_2, ..., baby_N)
# - Action nodes: feed_baby_1, feed_baby_2, ..., feed_baby_N, ignore_all
# - Predicate nodes: hungry(baby_i), full(baby_i) for each baby
# - Observation nodes: crying(baby_i), quiet(baby_i) with likelihood features
# - Edges: action→object, predicate→object, observation→predicate relationships
#
# This creates a scalable graph that grows with N (number of babies).
# Unlike the single-baby case, here we have meaningful graph structure.

using Random
using StatsBase

# ============================================================================
# Feature dimensions
# ============================================================================

const CRYINGBABIES_NUM_NODE_FEATURES = 100
const CRYINGBABIES_NUM_EDGE_FEATURES = 20

const CRYINGBABIES_FEATURE_RANGES = Dict(
    # Node type encoding (1-6)
    :node_type => 1:6,          # action, object, predicate, observation, global, reserved

    # Object features (7-20)
    :object_id => 7:10,         # baby index (normalized)
    :object_belief => 11:16,    # belief about this baby's state
    :object_context => 17:20,   # contextual features (priority, urgency)

    # Action features (21-40)
    :action_type => 21:24,      # feed_specific vs ignore_all
    :action_target => 25:30,    # which baby is targeted (normalized)
    :action_context => 31:40,   # expected value, priority

    # Observation features (41-55)
    :obs_type => 41:44,         # crying/quiet
    :obs_likelihood => 45:50,   # P(obs|state) for this baby
    :obs_history => 51:55,      # recent observation pattern

    # Predicate features (56-70)
    :predicate_type => 56:60,   # hungry/full
    :predicate_belief => 61:70, # probability, entropy, support

    # Context features (71-90)
    :belief_summary => 71:80,   # overall belief statistics
    :urgency => 81:90,          # priority indicators

    # Global features (91-100)
    :global_stats => 91:100,    # n_babies, total hungry estimate, etc.
)

const CRYINGBABIES_BELIEF_THRESHOLDS = [0.3, 0.7]

# ============================================================================
# Data Structures
# ============================================================================

struct CryingBabiesUnifiedBelief
    p_hungry::Vector{Float64}       # P(hungry) for each baby
    last_obs::Union{Nothing, Vector{Bool}}  # Last observation per baby
    pomdp::Any                      # Reference to POMDP
end

# ============================================================================
# Feature Builders
# ============================================================================

mutable struct CryingBabiesNodeFeatureBuilder
    features::Vector{Float64}
end

CryingBabiesNodeFeatureBuilder() = CryingBabiesNodeFeatureBuilder(zeros(CRYINGBABIES_NUM_NODE_FEATURES))

function reset!(builder::CryingBabiesNodeFeatureBuilder)
    fill!(builder.features, 0.0)
    return builder
end

function get_features(builder::CryingBabiesNodeFeatureBuilder)
    return copy(builder.features)
end

# Node type encoding
function set_node_type!(builder::CryingBabiesNodeFeatureBuilder, node_type::Symbol)
    idx = CRYINGBABIES_FEATURE_RANGES[:node_type][1]
    builder.features[idx:idx+5] .= 0.0

    if node_type == :action
        builder.features[idx] = 1.0
    elseif node_type == :object
        builder.features[idx + 1] = 1.0
    elseif node_type == :predicate
        builder.features[idx + 2] = 1.0
    elseif node_type == :observation
        builder.features[idx + 3] = 1.0
    elseif node_type == :global
        builder.features[idx + 4] = 1.0
    end
    return builder
end

# Object features (for baby nodes)
function set_object_features!(builder::CryingBabiesNodeFeatureBuilder,
                              baby_id::Int, n_babies::Int,
                              p_hungry::Float64)
    # Object ID (normalized)
    idx = CRYINGBABIES_FEATURE_RANGES[:object_id][1]
    builder.features[idx] = baby_id / n_babies  # Normalized position
    builder.features[idx + 1] = baby_id == 1 ? 1.0 : 0.0  # First baby
    builder.features[idx + 2] = baby_id == n_babies ? 1.0 : 0.0  # Last baby

    # Belief about this baby
    idx = CRYINGBABIES_FEATURE_RANGES[:object_belief][1]
    builder.features[idx] = p_hungry
    builder.features[idx + 1] = 1.0 - p_hungry
    # Entropy
    if p_hungry > 0 && p_hungry < 1
        entropy = -p_hungry * log(p_hungry) - (1-p_hungry) * log(1-p_hungry)
    else
        entropy = 0.0
    end
    builder.features[idx + 2] = entropy
    # Support (discretized)
    if p_hungry < CRYINGBABIES_BELIEF_THRESHOLDS[1]
        builder.features[idx + 3] = 0.0  # Likely full
    elseif p_hungry > CRYINGBABIES_BELIEF_THRESHOLDS[2]
        builder.features[idx + 3] = 1.0  # Likely hungry
    else
        builder.features[idx + 3] = 0.5  # Uncertain
    end

    # Context: urgency based on hunger probability
    idx = CRYINGBABIES_FEATURE_RANGES[:object_context][1]
    builder.features[idx] = p_hungry > 0.5 ? 1.0 : 0.0  # Needs attention
    builder.features[idx + 1] = p_hungry  # Priority score

    return builder
end

# Action features
function set_action_features!(builder::CryingBabiesNodeFeatureBuilder,
                              action_type::Symbol, target_baby::Int, n_babies::Int,
                              expected_value::Float64 = 0.0)
    # Action type
    idx = CRYINGBABIES_FEATURE_RANGES[:action_type][1]
    builder.features[idx:idx+3] .= 0.0
    if action_type == :feed
        builder.features[idx] = 1.0
    elseif action_type == :ignore
        builder.features[idx + 1] = 1.0
    end

    # Target (0 for ignore_all)
    idx = CRYINGBABIES_FEATURE_RANGES[:action_target][1]
    if target_baby > 0
        builder.features[idx] = target_baby / n_babies  # Normalized
        builder.features[idx + 1] = 1.0  # Has target
    else
        builder.features[idx] = 0.0
        builder.features[idx + 1] = 0.0  # No target (ignore all)
    end

    # Context
    idx = CRYINGBABIES_FEATURE_RANGES[:action_context][1]
    builder.features[idx] = expected_value

    return builder
end

# Observation features
function set_observation_features!(builder::CryingBabiesNodeFeatureBuilder,
                                   obs_type::Symbol, baby_id::Int,
                                   p_cry_hungry::Float64, p_cry_full::Float64)
    # Observation type
    idx = CRYINGBABIES_FEATURE_RANGES[:obs_type][1]
    builder.features[idx:idx+3] .= 0.0
    if obs_type == :crying
        builder.features[idx] = 1.0
    elseif obs_type == :quiet
        builder.features[idx + 1] = 1.0
    end

    # Likelihood features (like RockSample's observation_accuracy)
    idx = CRYINGBABIES_FEATURE_RANGES[:obs_likelihood][1]
    if obs_type == :crying
        builder.features[idx] = p_cry_hungry      # P(crying|hungry)
        builder.features[idx + 1] = p_cry_full    # P(crying|full)
    else
        builder.features[idx] = 1.0 - p_cry_hungry  # P(quiet|hungry)
        builder.features[idx + 1] = 1.0 - p_cry_full  # P(quiet|full)
    end
    # Informativeness (how much this observation discriminates)
    builder.features[idx + 2] = abs(p_cry_hungry - p_cry_full)

    return builder
end

# Predicate features
function set_predicate_features!(builder::CryingBabiesNodeFeatureBuilder,
                                 predicate_type::Symbol, baby_id::Int,
                                 belief_prob::Float64)
    # Predicate type
    idx = CRYINGBABIES_FEATURE_RANGES[:predicate_type][1]
    builder.features[idx:idx+4] .= 0.0
    if predicate_type == :hungry
        builder.features[idx] = 1.0
    elseif predicate_type == :full
        builder.features[idx + 1] = 1.0
    end

    # Belief probability
    idx = CRYINGBABIES_FEATURE_RANGES[:predicate_belief][1]
    builder.features[idx] = belief_prob

    # Entropy
    if belief_prob > 0 && belief_prob < 1
        entropy = -belief_prob * log(belief_prob) - (1-belief_prob) * log(1-belief_prob)
    else
        entropy = 0.0
    end
    builder.features[idx + 1] = entropy

    # Support (discretized)
    if belief_prob < CRYINGBABIES_BELIEF_THRESHOLDS[1]
        builder.features[idx + 2] = -1.0  # Unlikely
    elseif belief_prob > CRYINGBABIES_BELIEF_THRESHOLDS[2]
        builder.features[idx + 2] = 1.0   # Likely
    else
        builder.features[idx + 2] = 0.0   # Uncertain
    end

    return builder
end

# Global features
function set_global_features!(builder::CryingBabiesNodeFeatureBuilder,
                              n_babies::Int, p_hungry::Vector{Float64})
    idx = CRYINGBABIES_FEATURE_RANGES[:global_stats][1]
    builder.features[idx] = n_babies / 10.0  # Normalized
    builder.features[idx + 1] = mean(p_hungry)  # Average hunger probability
    builder.features[idx + 2] = maximum(p_hungry)  # Most hungry
    builder.features[idx + 3] = minimum(p_hungry)  # Least hungry
    builder.features[idx + 4] = count(p -> p > 0.5, p_hungry) / n_babies  # Fraction likely hungry

    # Total expected hungry babies
    builder.features[idx + 5] = sum(p_hungry)

    return builder
end

# ============================================================================
# Edge Feature Builder
# ============================================================================

mutable struct CryingBabiesEdgeFeatureBuilder
    features::Vector{Float64}
end

CryingBabiesEdgeFeatureBuilder() = CryingBabiesEdgeFeatureBuilder(zeros(CRYINGBABIES_NUM_EDGE_FEATURES))

function reset!(builder::CryingBabiesEdgeFeatureBuilder)
    fill!(builder.features, 0.0)
    return builder
end

function get_features(builder::CryingBabiesEdgeFeatureBuilder)
    return copy(builder.features)
end

function set_edge_type!(builder::CryingBabiesEdgeFeatureBuilder, edge_type::Symbol)
    builder.features[1:10] .= 0.0

    if edge_type == :action_object
        builder.features[1] = 1.0
    elseif edge_type == :object_action
        builder.features[2] = 1.0
    elseif edge_type == :predicate_object
        builder.features[3] = 1.0
    elseif edge_type == :object_predicate
        builder.features[4] = 1.0
    elseif edge_type == :observation_predicate
        builder.features[5] = 1.0
    elseif edge_type == :predicate_observation
        builder.features[6] = 1.0
    elseif edge_type == :global_object
        builder.features[7] = 1.0
    elseif edge_type == :object_global
        builder.features[8] = 1.0
    elseif edge_type == :global_action
        builder.features[9] = 1.0
    elseif edge_type == :action_global
        builder.features[10] = 1.0
    end

    return builder
end

# ============================================================================
# Main Graph Conversion Function
# ============================================================================

"""
    cryingbabies_belief_to_graph(pomdp, belief)

Convert a CryingBabies belief state to a heterogeneous graph for GNN processing.

Graph structure:
- Object nodes: baby_1, baby_2, ..., baby_N
- Action nodes: feed_1, feed_2, ..., feed_N, ignore_all
- Predicate nodes: hungry(baby_i), full(baby_i) for each baby
- Observation nodes: crying(baby_i), quiet(baby_i) for each baby
- Global node: aggregated statistics

Returns: (node_features, edge_index, edge_features, node_types)
"""
function cryingbabies_belief_to_graph(pomdp, belief)
    n = n_babies(pomdp)

    # Get belief probabilities
    if belief isa CryingBabiesBelief
        p_hungry = belief.p_hungry
    else
        # Handle particle beliefs or other representations
        p_hungry = estimate_p_hungry(pomdp, belief)
    end

    node_builder = CryingBabiesNodeFeatureBuilder()
    edge_builder = CryingBabiesEdgeFeatureBuilder()

    node_features = Vector{Vector{Float64}}()
    node_types = Symbol[]
    node_ids = Dict{String, Int}()

    edges_src = Int[]
    edges_dst = Int[]
    edge_features = Vector{Vector{Float64}}()

    # ==================== Create Nodes ====================

    # 1. Object nodes (babies)
    for i in 1:n
        reset!(node_builder)
        set_node_type!(node_builder, :object)
        set_object_features!(node_builder, i, n, p_hungry[i])

        node_ids["baby_$i"] = length(node_features) + 1
        push!(node_features, get_features(node_builder))
        push!(node_types, :object)
    end

    # 2. Action nodes
    # Feed actions (one per baby)
    for i in 1:n
        reset!(node_builder)
        set_node_type!(node_builder, :action)
        # Expected value: feeding a hungry baby is good
        ev = p_hungry[i] * (-5) + (1 - p_hungry[i]) * (-5)  # Always -5 for feed
        set_action_features!(node_builder, :feed, i, n, ev)

        node_ids["feed_$i"] = length(node_features) + 1
        push!(node_features, get_features(node_builder))
        push!(node_types, :action)
    end

    # Ignore all action
    reset!(node_builder)
    set_node_type!(node_builder, :action)
    # Expected value: penalty for each hungry baby
    ev = sum(p_hungry) * (-10)  # Expected hungry penalty
    set_action_features!(node_builder, :ignore, 0, n, ev)
    node_ids["ignore_all"] = length(node_features) + 1
    push!(node_features, get_features(node_builder))
    push!(node_types, :action)

    # 3. Predicate nodes
    for i in 1:n
        # hungry(baby_i)
        reset!(node_builder)
        set_node_type!(node_builder, :predicate)
        set_predicate_features!(node_builder, :hungry, i, p_hungry[i])

        node_ids["hungry_$i"] = length(node_features) + 1
        push!(node_features, get_features(node_builder))
        push!(node_types, :predicate)

        # full(baby_i)
        reset!(node_builder)
        set_node_type!(node_builder, :predicate)
        set_predicate_features!(node_builder, :full, i, 1.0 - p_hungry[i])

        node_ids["full_$i"] = length(node_features) + 1
        push!(node_features, get_features(node_builder))
        push!(node_types, :predicate)
    end

    # 4. Observation nodes
    for i in 1:n
        # crying(baby_i)
        reset!(node_builder)
        set_node_type!(node_builder, :observation)
        set_observation_features!(node_builder, :crying, i,
                                  pomdp.p_cry_hungry, pomdp.p_cry_full)

        node_ids["crying_$i"] = length(node_features) + 1
        push!(node_features, get_features(node_builder))
        push!(node_types, :observation)

        # quiet(baby_i)
        reset!(node_builder)
        set_node_type!(node_builder, :observation)
        set_observation_features!(node_builder, :quiet, i,
                                  pomdp.p_cry_hungry, pomdp.p_cry_full)

        node_ids["quiet_$i"] = length(node_features) + 1
        push!(node_features, get_features(node_builder))
        push!(node_types, :observation)
    end

    # 5. Global node
    reset!(node_builder)
    set_node_type!(node_builder, :global)
    set_global_features!(node_builder, n, p_hungry)
    node_ids["global"] = length(node_features) + 1
    push!(node_features, get_features(node_builder))
    push!(node_types, :global)

    # ==================== Create Edges ====================

    function add_edge!(src_id::Int, dst_id::Int, edge_type::Symbol)
        push!(edges_src, src_id)
        push!(edges_dst, dst_id)
        reset!(edge_builder)
        set_edge_type!(edge_builder, edge_type)
        push!(edge_features, get_features(edge_builder))
    end

    # Connect actions to their target babies
    for i in 1:n
        baby_id = node_ids["baby_$i"]
        feed_id = node_ids["feed_$i"]

        # Feed action targets this baby (bidirectional)
        add_edge!(feed_id, baby_id, :action_object)
        add_edge!(baby_id, feed_id, :object_action)
    end

    # Ignore action connects to all babies
    ignore_id = node_ids["ignore_all"]
    for i in 1:n
        baby_id = node_ids["baby_$i"]
        add_edge!(ignore_id, baby_id, :action_object)
        add_edge!(baby_id, ignore_id, :object_action)
    end

    # Connect predicates to their objects
    for i in 1:n
        baby_id = node_ids["baby_$i"]
        hungry_id = node_ids["hungry_$i"]
        full_id = node_ids["full_$i"]

        add_edge!(hungry_id, baby_id, :predicate_object)
        add_edge!(baby_id, hungry_id, :object_predicate)
        add_edge!(full_id, baby_id, :predicate_object)
        add_edge!(baby_id, full_id, :object_predicate)
    end

    # Connect observations to predicates
    for i in 1:n
        crying_id = node_ids["crying_$i"]
        quiet_id = node_ids["quiet_$i"]
        hungry_id = node_ids["hungry_$i"]
        full_id = node_ids["full_$i"]

        # Crying correlates with hungry
        add_edge!(crying_id, hungry_id, :observation_predicate)
        add_edge!(hungry_id, crying_id, :predicate_observation)
        add_edge!(crying_id, full_id, :observation_predicate)
        add_edge!(full_id, crying_id, :predicate_observation)

        # Quiet correlates with full
        add_edge!(quiet_id, hungry_id, :observation_predicate)
        add_edge!(hungry_id, quiet_id, :predicate_observation)
        add_edge!(quiet_id, full_id, :observation_predicate)
        add_edge!(full_id, quiet_id, :predicate_observation)
    end

    # Connect global node to all objects and actions
    global_id = node_ids["global"]
    for i in 1:n
        baby_id = node_ids["baby_$i"]
        add_edge!(global_id, baby_id, :global_object)
        add_edge!(baby_id, global_id, :object_global)

        feed_id = node_ids["feed_$i"]
        add_edge!(global_id, feed_id, :global_action)
        add_edge!(feed_id, global_id, :action_global)
    end
    add_edge!(global_id, ignore_id, :global_action)
    add_edge!(ignore_id, global_id, :action_global)

    # ==================== Build Output ====================

    # Stack node features
    X = hcat(node_features...)'  # [num_nodes, num_features]

    # Build edge index
    edge_index = [edges_src edges_dst]'  # [2, num_edges]

    # Stack edge features
    E = hcat(edge_features...)'  # [num_edges, num_edge_features]

    return X, edge_index, E, node_types, node_ids
end

# ============================================================================
# Helper function to estimate P(hungry) from various belief types
# ============================================================================

function estimate_p_hungry(pomdp, belief)
    n = n_babies(pomdp)

    if hasfield(typeof(belief), :p_hungry)
        return belief.p_hungry
    elseif hasfield(typeof(belief), :particles)
        # Particle belief: estimate from samples
        p_hungry = zeros(n)
        for (state, weight) in weighted_particles(belief)
            for i in 1:n
                if state.babies[i] == baby_hungry
                    p_hungry[i] += weight
                end
            end
        end
        return p_hungry
    else
        # Default: uniform uncertainty
        return fill(0.5, n)
    end
end

# ============================================================================
# Graph statistics for debugging
# ============================================================================

function print_graph_stats(X, edge_index, E, node_types, node_ids)
    println("CryingBabies Graph Statistics:")
    println("  Nodes: $(size(X, 1))")
    println("  Edges: $(size(edge_index, 2))")
    println("  Node features: $(size(X, 2))")
    println("  Edge features: $(size(E, 2))")
    println("\n  Node type counts:")
    for t in unique(node_types)
        println("    $t: $(count(==(t), node_types))")
    end
end
