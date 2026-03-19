# scripts/cryingbaby_graph_conversion.jl
#
# Graph conversion for CryingBaby POMDP
#
# This demonstrates GammaZero working on a CLASSIC NON-SPATIAL POMDP domain!
#
# The CryingBaby problem is a fundamental POMDP benchmark with NO physical structure:
# - States: {hungry, full} - the baby's hidden hunger state
# - Actions: {feed, ignore}
# - Observations: {crying, quiet} - noisy signal of hunger
#
# Partial observability: The baby cries with P=0.8 when hungry, P=0.1 when full.
# The caregiver must infer hunger from observations and decide whether to feed.
#
# Graph structure (consistent with paper's description):
# - Object nodes: Baby (the single object in this domain)
# - Action nodes: feed, ignore
# - Predicate nodes: hungry(baby), full(baby) - with belief probabilities
# - Observation nodes: crying, quiet - with likelihood features
# - Edges: action-object, predicate-object, observation-predicate relationships

using Random
using StatsBase
using GNNGraphs
using POMDPs
using POMDPTools
using Statistics
using LinearAlgebra

# ========================= CONFIGURATION =========================

const CRYINGBABY_FEATURES = Dict(
    :node_features => 120,
    :edge_features => 50,
    :global_features => 120,
)

const CRYINGBABY_FEATURE_RANGES = Dict(
    # Node type encoding (1-6)
    :node_type => 1:6,          # action, object, predicate, observation, global, reserved

    # Object features (7-20)
    :object_type => 7:10,       # baby (single object type)
    :object_belief => 11:16,    # belief about object state
    :object_context => 17:20,   # contextual features

    # Action features (21-40)
    :action_encoding => 21:24,  # feed/ignore one-hot
    :action_validity => 25:30,  # always valid but context-dependent value
    :action_value => 31:40,     # Q-value estimates, risk, information gain

    # Observation features (41-55)
    :obs_encoding => 41:44,     # crying/quiet one-hot
    :obs_likelihood => 45:50,   # P(obs|state) - observation model (like sensor accuracy)
    :obs_history => 51:55,      # recent observation pattern

    # Predicate features (56-70)
    :predicate_type => 56:60,   # hungry, full
    :predicate_belief => 61:70, # probability, entropy, support (discretized)

    # Context features (71-90)
    :belief_context => 71:80,   # overall belief statistics
    :action_context => 81:90,   # action comparison features

    # Global features (91-120)
    :global_belief => 91:100,   # belief state summary
    :global_history => 101:110, # observation history summary
    :global_phase => 111:120,   # uncertainty level indicators
)

# Belief support thresholds (consistent with other domains)
const CRYINGBABY_BELIEF_THRESHOLDS = [0.3, 0.7]

# ========================= DATA STRUCTURES =========================

struct CryingBabyUnifiedBelief
    p_hungry::Float64           # Probability baby is hungry
    recent_observations::Vector{Symbol}  # Recent observations (crying/quiet)
    recent_actions::Vector{Symbol}       # Recent actions (feed/ignore)
    timestep::Int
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

# ========================= FEATURE BUILDERS =========================

mutable struct CryingBabyNodeFeatureBuilder
    features::Vector{Float64}

    function CryingBabyNodeFeatureBuilder()
        new(zeros(CRYINGBABY_FEATURES[:node_features]))
    end
end

function set_node_type!(builder::CryingBabyNodeFeatureBuilder, node_type::Symbol)
    idx_range = CRYINGBABY_FEATURE_RANGES[:node_type]
    builder.features[idx_range] .= 0.0

    if node_type == :action
        builder.features[1] = 1.0
    elseif node_type == :object
        builder.features[2] = 1.0
    elseif node_type == :predicate
        builder.features[3] = 1.0
    elseif node_type == :observation
        builder.features[4] = 1.0
    elseif node_type == :global
        builder.features[5] = 1.0
    end
    return builder
end

function set_object_type!(builder::CryingBabyNodeFeatureBuilder, object_type::Symbol)
    idx = CRYINGBABY_FEATURE_RANGES[:object_type][1]
    builder.features[idx:idx+3] .= 0.0

    if object_type == :baby
        builder.features[idx] = 1.0
    end
    return builder
end

function set_object_belief!(builder::CryingBabyNodeFeatureBuilder,
                           p_hungry::Float64,
                           entropy::Float64)
    idx = CRYINGBABY_FEATURE_RANGES[:object_belief][1]
    builder.features[idx] = p_hungry
    builder.features[idx + 1] = 1.0 - p_hungry  # p_full
    builder.features[idx + 2] = entropy
    builder.features[idx + 3] = p_hungry > 0.5 ? 1.0 : 0.0  # likely hungry
    builder.features[idx + 4] = abs(p_hungry - 0.5) * 2.0   # certainty
    return builder
end

function set_action_encoding!(builder::CryingBabyNodeFeatureBuilder, action::Symbol)
    idx = CRYINGBABY_FEATURE_RANGES[:action_encoding][1]
    builder.features[idx:idx+3] .= 0.0

    if action == :feed
        builder.features[idx] = 1.0
    elseif action == :ignore
        builder.features[idx + 1] = 1.0
    end
    return builder
end

function set_action_value_features!(builder::CryingBabyNodeFeatureBuilder,
                                   expected_reward::Float64,
                                   risk::Float64,
                                   info_gain::Float64,
                                   is_optimal::Bool)
    idx = CRYINGBABY_FEATURE_RANGES[:action_value][1]
    builder.features[idx] = clamp(expected_reward / 15.0, -1.0, 1.0)  # Normalize
    builder.features[idx + 1] = risk
    builder.features[idx + 2] = info_gain
    builder.features[idx + 3] = is_optimal ? 1.0 : 0.0

    # Action preference encoding
    builder.features[idx + 4] = expected_reward > -5.0 ? 1.0 : 0.0  # Good action
    builder.features[idx + 5] = expected_reward < -10.0 ? 1.0 : 0.0 # Bad action
    return builder
end

function set_observation_encoding!(builder::CryingBabyNodeFeatureBuilder, obs::Symbol)
    idx = CRYINGBABY_FEATURE_RANGES[:obs_encoding][1]
    builder.features[idx:idx+3] .= 0.0

    if obs == :crying
        builder.features[idx] = 1.0
    elseif obs == :quiet
        builder.features[idx + 1] = 1.0
    end
    return builder
end

function set_observation_likelihood!(builder::CryingBabyNodeFeatureBuilder,
                                    p_obs_given_hungry::Float64,
                                    p_obs_given_full::Float64)
    # This is analogous to RockSample's observation_accuracy
    idx = CRYINGBABY_FEATURE_RANGES[:obs_likelihood][1]
    builder.features[idx] = p_obs_given_hungry
    builder.features[idx + 1] = p_obs_given_full
    builder.features[idx + 2] = p_obs_given_hungry - p_obs_given_full  # Informativeness
    builder.features[idx + 3] = abs(p_obs_given_hungry - p_obs_given_full)  # Discriminability
    return builder
end

function set_predicate_features!(builder::CryingBabyNodeFeatureBuilder,
                                predicate_type::Symbol,
                                belief_prob::Float64,
                                entropy::Float64)
    idx = CRYINGBABY_FEATURE_RANGES[:predicate_type][1]
    builder.features[idx:idx+4] .= 0.0

    if predicate_type == :hungry
        builder.features[idx] = 1.0
    elseif predicate_type == :full
        builder.features[idx + 1] = 1.0
    end

    belief_idx = CRYINGBABY_FEATURE_RANGES[:predicate_belief][1]
    builder.features[belief_idx] = belief_prob
    builder.features[belief_idx + 1] = entropy

    # Discretized belief support (consistent with paper)
    if belief_prob < CRYINGBABY_BELIEF_THRESHOLDS[1]
        builder.features[belief_idx + 2] = 1.0  # Low support
    elseif belief_prob < CRYINGBABY_BELIEF_THRESHOLDS[2]
        builder.features[belief_idx + 3] = 1.0  # Uncertain
    else
        builder.features[belief_idx + 4] = 1.0  # High support
    end
    return builder
end

function set_global_features!(builder::CryingBabyNodeFeatureBuilder,
                             p_hungry::Float64,
                             belief_entropy::Float64,
                             n_recent_crying::Int,
                             n_recent_feed::Int,
                             timestep::Int)
    idx = CRYINGBABY_FEATURE_RANGES[:global_belief][1]
    builder.features[idx] = p_hungry
    builder.features[idx + 1] = 1.0 - p_hungry  # p_full
    builder.features[idx + 2] = belief_entropy
    builder.features[idx + 3] = p_hungry > 0.5 ? 1.0 : 0.0  # Likely hungry
    builder.features[idx + 4] = abs(p_hungry - 0.5) * 2.0   # Certainty

    hist_idx = CRYINGBABY_FEATURE_RANGES[:global_history][1]
    builder.features[hist_idx] = n_recent_crying / 5.0      # Normalized crying rate
    builder.features[hist_idx + 1] = n_recent_feed / 5.0    # Normalized feed rate
    builder.features[hist_idx + 2] = timestep / 100.0       # Normalized timestep

    phase_idx = CRYINGBABY_FEATURE_RANGES[:global_phase][1]
    # High uncertainty = exploration
    builder.features[phase_idx] = belief_entropy > 0.5 ? 1.0 : 0.0
    # High certainty = exploitation
    builder.features[phase_idx + 1] = belief_entropy < 0.3 ? 1.0 : 0.0
    # Critical state (likely hungry)
    builder.features[phase_idx + 2] = p_hungry > 0.7 ? 1.0 : 0.0

    return builder
end

function build(builder::CryingBabyNodeFeatureBuilder)
    return copy(builder.features)
end

# ========================= EDGE FEATURE BUILDER =========================

mutable struct CryingBabyEdgeFeatureBuilder
    features::Vector{Float64}

    function CryingBabyEdgeFeatureBuilder()
        new(zeros(CRYINGBABY_FEATURES[:edge_features]))
    end
end

function set_edge_type!(builder::CryingBabyEdgeFeatureBuilder, edge_type::Symbol)
    builder.features[1:10] .= 0.0

    if edge_type == :action_object
        builder.features[1] = 1.0
    elseif edge_type == :object_action
        builder.features[2] = 1.0
    elseif edge_type == :predicate_object
        builder.features[3] = 1.0
    elseif edge_type == :object_predicate
        builder.features[4] = 1.0
    elseif edge_type == :action_predicate
        builder.features[5] = 1.0
    elseif edge_type == :predicate_action
        builder.features[6] = 1.0
    elseif edge_type == :observation_predicate
        builder.features[7] = 1.0
    elseif edge_type == :predicate_observation
        builder.features[8] = 1.0
    end
    return builder
end

function set_edge_weight!(builder::CryingBabyEdgeFeatureBuilder, weight::Float64)
    builder.features[11] = weight
    return builder
end

function set_argument_position!(builder::CryingBabyEdgeFeatureBuilder, position::Union{Int, Nothing})
    if position == 1
        builder.features[12] = 1.0
    elseif position == 2
        builder.features[13] = 1.0
    end
    return builder
end

function set_belief_support_features!(builder::CryingBabyEdgeFeatureBuilder, support::Float64)
    # Categorize support level (consistent with paper)
    builder.features[14] = support

    if support > 0.95
        builder.features[15] = 1.0  # Unanimous
    elseif support > 0.7
        builder.features[16] = 1.0  # Strong
    elseif support > 0.3
        builder.features[17] = 1.0  # Weak
    else
        builder.features[18] = 1.0  # Split
    end
    return builder
end

function build(builder::CryingBabyEdgeFeatureBuilder)
    return copy(builder.features)
end

# ========================= HELPER FUNCTIONS =========================

function compute_entropy(p::Float64)
    if p <= 0 || p >= 1
        return 0.0
    end
    return -p * log(p) - (1-p) * log(1-p)
end

# CryingBaby reward calculation
function compute_expected_reward(p_hungry::Float64, action::Symbol)
    # R(s,a) = (s == hungry ? -10 : 0) + (a == feed ? -5 : 0)
    if action == :feed
        # Always costs -5, no hunger penalty (feeding makes baby full)
        return -5.0
    else  # ignore
        # Expected hunger penalty
        return -10.0 * p_hungry + 0.0 * (1.0 - p_hungry)
    end
end

# Q-value estimates
function compute_q_values(p_hungry::Float64)
    q_feed = compute_expected_reward(p_hungry, :feed)
    q_ignore = compute_expected_reward(p_hungry, :ignore)
    return q_feed, q_ignore
end

# ========================= BELIEF EXTRACTION =========================

"""
Extract unified belief from various belief types.
"""
function extract_cryingbaby_unified_belief(pomdp, b)
    p_hungry = 0.5
    recent_obs = Symbol[]
    recent_actions = Symbol[]
    timestep = 0

    # Handle different belief types
    if hasproperty(b, :belief)
        # DiscreteHistoryBelief
        belief_vec = b.belief.b
        p_hungry = belief_vec[1]  # First element is P(hungry)

        if hasproperty(b, :observations)
            recent_obs = [o == CryingBaby.crying ? :crying : :quiet for o in b.observations]
        end
        if hasproperty(b, :actions)
            recent_actions = [a == CryingBaby.feed ? :feed : :ignore for a in b.actions]
        end
        timestep = length(recent_actions)
    elseif hasproperty(b, :b)
        # DiscreteBelief
        p_hungry = b.b[1]
    else
        # Try particle filter
        try
            particles = ParticleFilters.particles(b)
            if !isempty(particles)
                n_hungry = count(p -> p == CryingBaby.hungry, particles)
                p_hungry = n_hungry / length(particles)
            end
        catch
            p_hungry = 0.5
        end
    end

    # Keep last 5 observations/actions
    recent_obs = length(recent_obs) > 5 ? recent_obs[end-4:end] : recent_obs
    recent_actions = length(recent_actions) > 5 ? recent_actions[end-4:end] : recent_actions

    return CryingBabyUnifiedBelief(p_hungry, recent_obs, recent_actions, timestep)
end

# ========================= MAIN GRAPH CONVERSION =========================

"""
Factory function to create the graph converter.
"""
function create_cryingbaby_graph_converter(pomdp)
    return function(b)
        return cryingbaby_graph_converter(b, pomdp)
    end
end

"""
Main graph converter function.
"""
function cryingbaby_graph_converter(b, pomdp)
    unified_belief = extract_cryingbaby_unified_belief(pomdp, b)
    graph = cryingbaby_belief_to_graph(unified_belief, pomdp)
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    return gnn_graph
end

"""
Convert CryingBaby belief to heterogeneous graph.

This demonstrates GammaZero on a CLASSIC NON-SPATIAL POMDP domain.

Graph structure (consistent with paper):
- Object node: baby
- Action nodes: feed, ignore
- Predicate nodes: hungry(baby), full(baby) with belief probabilities
- Observation nodes: crying, quiet with likelihood features
- Edges: action-object, predicate-object relationships
"""
function cryingbaby_belief_to_graph(belief::CryingBabyUnifiedBelief, pomdp)
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()

    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end

    p_hungry = belief.p_hungry
    p_full = 1.0 - p_hungry
    belief_entropy = compute_entropy(p_hungry)

    # ==================== CREATE OBJECT NODE ====================
    # The baby is the single object in this domain

    baby_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(baby_builder, :object)
    set_object_type!(baby_builder, :baby)
    set_object_belief!(baby_builder, p_hungry, belief_entropy)
    baby_node = GraphNode(:object, "baby", build(baby_builder), Dict())
    baby_idx = add_regular_node!(baby_node)

    # ==================== CREATE ACTION NODES ====================

    q_feed, q_ignore = compute_q_values(p_hungry)
    optimal_action = q_feed > q_ignore ? :feed : :ignore

    # Feed action node
    feed_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(feed_builder, :action)
    set_action_encoding!(feed_builder, :feed)
    feed_risk = 0.0  # Feed always works
    feed_info_gain = 0.0  # No information gain from feeding
    set_action_value_features!(feed_builder, q_feed, feed_risk, feed_info_gain,
                              optimal_action == :feed)
    feed_node = GraphNode(:action, "action_feed", build(feed_builder), Dict())
    feed_idx = add_regular_node!(feed_node)

    # Ignore action node
    ignore_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(ignore_builder, :action)
    set_action_encoding!(ignore_builder, :ignore)
    ignore_risk = p_hungry  # Higher risk when likely hungry
    ignore_info_gain = belief_entropy  # Observing after ignore gives information
    set_action_value_features!(ignore_builder, q_ignore, ignore_risk, ignore_info_gain,
                              optimal_action == :ignore)
    ignore_node = GraphNode(:action, "action_ignore", build(ignore_builder), Dict())
    ignore_idx = add_regular_node!(ignore_node)

    # ==================== CREATE PREDICATE NODES ====================

    # hungry(baby) predicate - with belief probability
    hungry_pred_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(hungry_pred_builder, :predicate)
    set_predicate_features!(hungry_pred_builder, :hungry, p_hungry, belief_entropy)
    hungry_pred_node = GraphNode(:predicate, "hungry_baby", build(hungry_pred_builder), Dict())
    hungry_pred_idx = add_regular_node!(hungry_pred_node)

    # full(baby) predicate - with belief probability
    full_pred_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(full_pred_builder, :predicate)
    set_predicate_features!(full_pred_builder, :full, p_full, belief_entropy)
    full_pred_node = GraphNode(:predicate, "full_baby", build(full_pred_builder), Dict())
    full_pred_idx = add_regular_node!(full_pred_node)

    # ==================== CREATE OBSERVATION NODES ====================
    # These capture the observation model (like sensor accuracy in RockSample)

    # Crying observation node
    crying_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(crying_builder, :observation)
    set_observation_encoding!(crying_builder, :crying)
    # P(crying|hungry) = 0.8, P(crying|full) = 0.1
    set_observation_likelihood!(crying_builder, 0.8, 0.1)
    crying_node = GraphNode(:observation, "obs_crying", build(crying_builder), Dict())
    crying_idx = add_regular_node!(crying_node)

    # Quiet observation node
    quiet_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(quiet_builder, :observation)
    set_observation_encoding!(quiet_builder, :quiet)
    # P(quiet|hungry) = 0.2, P(quiet|full) = 0.9
    set_observation_likelihood!(quiet_builder, 0.2, 0.9)
    quiet_node = GraphNode(:observation, "obs_quiet", build(quiet_builder), Dict())
    quiet_idx = add_regular_node!(quiet_node)

    # ==================== CREATE EDGES ====================

    # Action -> Object edges (both actions affect the baby)
    for (action_idx, action_name) in [(feed_idx, "feed"), (ignore_idx, "ignore")]
        edge_builder = CryingBabyEdgeFeatureBuilder()
        set_edge_type!(edge_builder, :action_object)
        set_edge_weight!(edge_builder, 1.0)
        set_argument_position!(edge_builder, 1)
        push!(edges, GraphEdgeWithFeatures(action_idx, baby_idx, :action_object, 1.0,
                                           build(edge_builder)))

        # Reverse edge
        edge_builder2 = CryingBabyEdgeFeatureBuilder()
        set_edge_type!(edge_builder2, :object_action)
        set_edge_weight!(edge_builder2, 1.0)
        push!(edges, GraphEdgeWithFeatures(baby_idx, action_idx, :object_action, 1.0,
                                           build(edge_builder2)))
    end

    # Predicate -> Object edges (predicates are about the baby)
    for (pred_idx, belief_val) in [(hungry_pred_idx, p_hungry), (full_pred_idx, p_full)]
        edge_builder = CryingBabyEdgeFeatureBuilder()
        set_edge_type!(edge_builder, :predicate_object)
        set_edge_weight!(edge_builder, belief_val)
        set_argument_position!(edge_builder, 1)
        set_belief_support_features!(edge_builder, belief_val)
        push!(edges, GraphEdgeWithFeatures(pred_idx, baby_idx, :predicate_object, belief_val,
                                           build(edge_builder)))

        # Reverse edge
        edge_builder2 = CryingBabyEdgeFeatureBuilder()
        set_edge_type!(edge_builder2, :object_predicate)
        set_edge_weight!(edge_builder2, belief_val)
        set_belief_support_features!(edge_builder2, belief_val)
        push!(edges, GraphEdgeWithFeatures(baby_idx, pred_idx, :object_predicate, belief_val,
                                           build(edge_builder2)))
    end

    # Action -> Predicate edges (feed affects hungry/full predicates)
    # Feed action connects to both predicates (it changes the state)
    for pred_idx in [hungry_pred_idx, full_pred_idx]
        edge_builder = CryingBabyEdgeFeatureBuilder()
        set_edge_type!(edge_builder, :action_predicate)
        set_edge_weight!(edge_builder, 1.0)
        push!(edges, GraphEdgeWithFeatures(feed_idx, pred_idx, :action_predicate, 1.0,
                                           build(edge_builder)))

        edge_builder2 = CryingBabyEdgeFeatureBuilder()
        set_edge_type!(edge_builder2, :predicate_action)
        set_edge_weight!(edge_builder2, 1.0)
        push!(edges, GraphEdgeWithFeatures(pred_idx, feed_idx, :predicate_action, 1.0,
                                           build(edge_builder2)))
    end

    # Observation -> Predicate edges (observations indicate predicates)
    # Crying is more strongly connected to hungry predicate
    crying_hungry_builder = CryingBabyEdgeFeatureBuilder()
    set_edge_type!(crying_hungry_builder, :observation_predicate)
    set_edge_weight!(crying_hungry_builder, 0.8)  # P(crying|hungry)
    set_belief_support_features!(crying_hungry_builder, 0.8)
    push!(edges, GraphEdgeWithFeatures(crying_idx, hungry_pred_idx, :observation_predicate, 0.8,
                                       build(crying_hungry_builder)))
    push!(edges, GraphEdgeWithFeatures(hungry_pred_idx, crying_idx, :predicate_observation, 0.8,
                                       build(crying_hungry_builder)))

    # Crying weakly connected to full predicate
    crying_full_builder = CryingBabyEdgeFeatureBuilder()
    set_edge_type!(crying_full_builder, :observation_predicate)
    set_edge_weight!(crying_full_builder, 0.1)  # P(crying|full)
    set_belief_support_features!(crying_full_builder, 0.1)
    push!(edges, GraphEdgeWithFeatures(crying_idx, full_pred_idx, :observation_predicate, 0.1,
                                       build(crying_full_builder)))
    push!(edges, GraphEdgeWithFeatures(full_pred_idx, crying_idx, :predicate_observation, 0.1,
                                       build(crying_full_builder)))

    # Quiet weakly connected to hungry predicate
    quiet_hungry_builder = CryingBabyEdgeFeatureBuilder()
    set_edge_type!(quiet_hungry_builder, :observation_predicate)
    set_edge_weight!(quiet_hungry_builder, 0.2)  # P(quiet|hungry)
    set_belief_support_features!(quiet_hungry_builder, 0.2)
    push!(edges, GraphEdgeWithFeatures(quiet_idx, hungry_pred_idx, :observation_predicate, 0.2,
                                       build(quiet_hungry_builder)))
    push!(edges, GraphEdgeWithFeatures(hungry_pred_idx, quiet_idx, :predicate_observation, 0.2,
                                       build(quiet_hungry_builder)))

    # Quiet strongly connected to full predicate
    quiet_full_builder = CryingBabyEdgeFeatureBuilder()
    set_edge_type!(quiet_full_builder, :observation_predicate)
    set_edge_weight!(quiet_full_builder, 0.9)  # P(quiet|full)
    set_belief_support_features!(quiet_full_builder, 0.9)
    push!(edges, GraphEdgeWithFeatures(quiet_idx, full_pred_idx, :observation_predicate, 0.9,
                                       build(quiet_full_builder)))
    push!(edges, GraphEdgeWithFeatures(full_pred_idx, quiet_idx, :predicate_observation, 0.9,
                                       build(quiet_full_builder)))

    # ==================== CREATE GLOBAL NODE ====================

    n_recent_crying = count(o -> o == :crying, belief.recent_observations)
    n_recent_feed = count(a -> a == :feed, belief.recent_actions)

    global_builder = CryingBabyNodeFeatureBuilder()
    set_node_type!(global_builder, :global)
    set_global_features!(global_builder, p_hungry, belief_entropy,
                        n_recent_crying, n_recent_feed, belief.timestep)

    global_node = GraphNode(:global, "global", build(global_builder), Dict())

    # ==================== CREATE METADATA ====================

    metadata = Dict{Symbol, Any}(
        :p_hungry => p_hungry,
        :p_full => p_full,
        :belief_entropy => belief_entropy,
        :optimal_action => optimal_action,
        :q_feed => q_feed,
        :q_ignore => q_ignore,
        :timestep => belief.timestep,
        :domain_type => :non_spatial,
        :graph_type => :belief_state,
    )

    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

# ========================= GNN GRAPH CONVERSION =========================

"""
Convert HeteroBeliefGraph to GNNHeteroGraph for training.
"""
function hetero_belief_graph_to_gnn_explicit(graph::HeteroBeliefGraph)
    n_regular = length(graph.regular_nodes)

    # Create edge list
    src = Int[]
    dst = Int[]
    edge_feature_vectors = []

    for edge in graph.edges
        push!(src, edge.source)
        push!(dst, edge.target)
        push!(edge_feature_vectors, edge.features)
    end

    edge_feature_dim = length(graph.edges) > 0 ? length(graph.edges[1].features) : CRYINGBABY_FEATURES[:edge_features]

    # Convert edge features to matrix
    edge_feature_matrix = if length(edge_feature_vectors) > 0
        Float32.(hcat(edge_feature_vectors...))
    else
        zeros(Float32, edge_feature_dim, 0)
    end

    # Create feature matrices
    regular_features = hcat([Float32.(node.features) for node in graph.regular_nodes]...)
    global_features = reshape(Float32.(graph.global_node.features), :, 1)

    # Build heterograph
    edge_data = (src, dst)

    g = GNNHeteroGraph(
        (:regular, :connects, :regular) => edge_data,
        (:global, :self, :global) => ([1], [1])
    )

    # Set node data
    g.ndata[:regular] = DataStore(x = regular_features)
    g.ndata[:global] = DataStore(x = global_features)

    # Set edge data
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

# ========================= EXPORTS =========================

const cryingbaby_graph_converter = cryingbaby_graph_converter
