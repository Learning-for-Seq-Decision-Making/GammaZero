# scripts/academic_advising_graph_conversion.jl
#
# Graph conversion for Academic Advising POMDP
#
# This demonstrates GammaZero working on a NON-PHYSICAL, NON-SPATIAL domain!
#
# Key insight: The graph structure here is the PREREQUISITE DEPENDENCY GRAPH,
# not a spatial grid. This directly addresses reviewer concerns about applicability
# to non-physical domains.
#
# Graph structure:
# - Course nodes: Each course is a node with features about its state
# - Prerequisite edges: PREREQ(c1, c2) forms directed edges in the graph
# - Action nodes: takeCourse(c) for each course
# - Predicate nodes: passed(course), taken(course), prerequisiteMet(course)
#
# The partial observability (1-step delayed grades) creates genuine uncertainty
# in the belief representation.

using Random
using StatsBase
using GNNGraphs
using POMDPs
using POMDPTools
using Statistics
using LinearAlgebra
using ParticleFilters

# ========================= CONFIGURATION =========================

const ACADEMIC_FEATURES = Dict(
    :node_features => 120,
    :edge_features => 50,
    :global_features => 120,
)

const ACADEMIC_FEATURE_RANGES = Dict(
    # Node type encoding (1-6)
    :node_type => 1:6,          # action, course, predicate, requirement_marker, global, reserved

    # Course-specific features (7-30)
    :course_id_encoding => 7:16,      # One-hot or embedding of course ID
    :course_properties => 17:22,       # is_requirement, has_prereqs, n_prereqs, etc.
    :course_belief => 23:30,           # pass_prob, taken, pass_entropy, etc.

    # Action features (31-50)
    :action_type => 31:35,             # takeCourse encoding
    :action_validity => 36:40,         # prereqs_met, already_passed, is_retake, etc.
    :action_value => 41:50,            # expected value, risk, etc.

    # Predicate features (51-70)
    :predicate_type => 51:55,          # passed, taken, prereqMet, programComplete
    :predicate_belief => 56:65,        # probability, entropy, support
    :predicate_args => 66:70,          # argument encoding

    # Relational features (71-90)
    :prerequisite_info => 71:80,       # how many prereqs satisfied, etc.
    :dependency_info => 81:90,         # how many courses depend on this

    # Global/context features (91-120)
    :progress_features => 91:100,      # courses_taken, courses_passed, reqs_completed
    :uncertainty_features => 101:110,  # belief entropy, uncertain courses
    :phase_features => 111:120,        # exploration, exploitation, near_completion
)

# Belief thresholds
const ACADEMIC_BELIEF_THRESHOLDS = [0.3, 0.7]
const MIN_PARTICLE_SUPPORT = 0.1

# ========================= DATA STRUCTURES =========================

struct AcademicUnifiedBelief
    # Per-course belief about passing
    pass_probabilities::Dict{Int, Float64}

    # Known information
    taken::Dict{Int, Bool}
    timestep::Int

    # Domain info
    n_courses::Int
    course_names::Vector{Symbol}
    is_requirement::Vector{Bool}
    prerequisites::Dict{Int, Vector{Int}}
    program_requirements::Vector{Int}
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

mutable struct AcademicNodeFeatureBuilder
    features::Vector{Float64}

    function AcademicNodeFeatureBuilder()
        new(zeros(ACADEMIC_FEATURES[:node_features]))
    end
end

function set_node_type!(builder::AcademicNodeFeatureBuilder, node_type::Symbol)
    idx_range = ACADEMIC_FEATURE_RANGES[:node_type]
    builder.features[idx_range] .= 0.0

    if node_type == :action
        builder.features[1] = 1.0
    elseif node_type == :course
        builder.features[2] = 1.0
    elseif node_type == :predicate
        builder.features[3] = 1.0
    elseif node_type == :requirement
        builder.features[4] = 1.0
    elseif node_type == :global
        builder.features[5] = 1.0
    end
    return builder
end

function set_course_id!(builder::AcademicNodeFeatureBuilder, course_id::Int, n_courses::Int)
    idx_range = ACADEMIC_FEATURE_RANGES[:course_id_encoding]
    builder.features[idx_range] .= 0.0

    # Normalized ID
    builder.features[7] = course_id / n_courses

    # One-hot style encoding (for small numbers of courses)
    if course_id <= 10
        builder.features[7 + course_id - 1] = 1.0
    end
    return builder
end

function set_course_properties!(builder::AcademicNodeFeatureBuilder,
                                is_requirement::Bool,
                                has_prereqs::Bool,
                                n_prereqs::Int,
                                n_dependents::Int,
                                prereq_satisfaction::Float64,
                                pass_probability::Float64)
    idx = ACADEMIC_FEATURE_RANGES[:course_properties][1]
    builder.features[idx] = is_requirement ? 1.0 : 0.0
    builder.features[idx + 1] = has_prereqs ? 1.0 : 0.0
    builder.features[idx + 2] = min(n_prereqs / 5.0, 1.0)  # Normalized
    builder.features[idx + 3] = min(n_dependents / 5.0, 1.0)
    builder.features[idx + 4] = prereq_satisfaction
    builder.features[idx + 5] = pass_probability
    return builder
end

function set_course_belief!(builder::AcademicNodeFeatureBuilder,
                           pass_prob::Float64,
                           taken::Bool,
                           uncertain::Bool,
                           entropy::Float64)
    idx = ACADEMIC_FEATURE_RANGES[:course_belief][1]
    builder.features[idx] = pass_prob
    builder.features[idx + 1] = taken ? 1.0 : 0.0
    builder.features[idx + 2] = uncertain ? 1.0 : 0.0
    builder.features[idx + 3] = entropy

    # Discretized belief level
    if pass_prob < 0.3
        builder.features[idx + 4] = 1.0  # Low
    elseif pass_prob < 0.7
        builder.features[idx + 5] = 1.0  # Uncertain
    else
        builder.features[idx + 6] = 1.0  # High
    end
    return builder
end

function set_action_features!(builder::AcademicNodeFeatureBuilder,
                             target_course_id::Int,
                             prereqs_met::Float64,
                             already_passed::Bool,
                             is_retake::Bool,
                             expected_value::Float64)
    # Action type - always takeCourse
    builder.features[31] = 1.0

    # Target course (normalized)
    builder.features[32] = target_course_id / 10.0

    # Validity features
    builder.features[36] = prereqs_met
    builder.features[37] = already_passed ? 1.0 : 0.0
    builder.features[38] = is_retake ? 1.0 : 0.0
    builder.features[39] = prereqs_met > 0.99 ? 1.0 : 0.0  # All prereqs satisfied

    # Value features
    builder.features[41] = clamp(expected_value / 100.0, -1.0, 1.0)  # Normalized
    builder.features[42] = is_retake ? 0.0 : 1.0  # Prefer new courses
    builder.features[43] = prereqs_met  # Higher value with more prereqs met

    return builder
end

function set_predicate_features!(builder::AcademicNodeFeatureBuilder,
                                predicate_type::Symbol,
                                belief_prob::Float64,
                                entropy::Float64,
                                support::Float64)
    idx = ACADEMIC_FEATURE_RANGES[:predicate_type][1]
    builder.features[idx:(idx+4)] .= 0.0

    if predicate_type == :passed
        builder.features[idx] = 1.0
    elseif predicate_type == :taken
        builder.features[idx + 1] = 1.0
    elseif predicate_type == :prereqMet
        builder.features[idx + 2] = 1.0
    elseif predicate_type == :programComplete
        builder.features[idx + 3] = 1.0
    end

    # Belief features
    belief_idx = ACADEMIC_FEATURE_RANGES[:predicate_belief][1]
    builder.features[belief_idx] = belief_prob
    builder.features[belief_idx + 1] = entropy
    builder.features[belief_idx + 2] = support

    # Discretized belief
    if belief_prob < 0.3
        builder.features[belief_idx + 3] = 1.0  # Low
    elseif belief_prob < 0.7
        builder.features[belief_idx + 4] = 1.0  # Uncertain
    else
        builder.features[belief_idx + 5] = 1.0  # High
    end

    return builder
end

function set_global_features!(builder::AcademicNodeFeatureBuilder,
                             courses_taken::Int,
                             courses_passed::Float64,  # Expected value
                             reqs_completed::Float64,
                             total_courses::Int,
                             total_reqs::Int,
                             timestep::Int,
                             belief_entropy::Float64,
                             uncertain_courses::Int)
    idx = ACADEMIC_FEATURE_RANGES[:progress_features][1]
    builder.features[idx] = courses_taken / total_courses
    builder.features[idx + 1] = courses_passed / total_courses
    builder.features[idx + 2] = reqs_completed / max(total_reqs, 1)
    builder.features[idx + 3] = timestep / 40.0  # Normalized by typical max

    # Uncertainty features
    unc_idx = ACADEMIC_FEATURE_RANGES[:uncertainty_features][1]
    builder.features[unc_idx] = belief_entropy
    builder.features[unc_idx + 1] = uncertain_courses / total_courses

    # Phase features
    phase_idx = ACADEMIC_FEATURE_RANGES[:phase_features][1]
    # Exploration phase (early, high uncertainty)
    builder.features[phase_idx] = (timestep < 10 && courses_passed < 3) ? 1.0 : 0.0
    # Exploitation phase (have info, making progress)
    builder.features[phase_idx + 1] = (courses_passed >= 3 && reqs_completed < total_reqs) ? 1.0 : 0.0
    # Near completion
    builder.features[phase_idx + 2] = (reqs_completed / max(total_reqs, 1) > 0.75) ? 1.0 : 0.0

    return builder
end

function build(builder::AcademicNodeFeatureBuilder)
    return copy(builder.features)
end

# ========================= EDGE FEATURE BUILDER =========================

mutable struct AcademicEdgeFeatureBuilder
    features::Vector{Float64}

    function AcademicEdgeFeatureBuilder()
        new(zeros(ACADEMIC_FEATURES[:edge_features]))
    end
end

function set_edge_type!(builder::AcademicEdgeFeatureBuilder, edge_type::Symbol)
    builder.features[1:10] .= 0.0

    if edge_type == :prerequisite
        builder.features[1] = 1.0
    elseif edge_type == :depends_on
        builder.features[2] = 1.0
    elseif edge_type == :action_target
        builder.features[3] = 1.0
    elseif edge_type == :course_action
        builder.features[4] = 1.0
    elseif edge_type == :predicate_arg
        builder.features[5] = 1.0
    elseif edge_type == :requirement
        builder.features[6] = 1.0
    elseif edge_type == :action_precondition
        builder.features[7] = 1.0
    elseif edge_type == :action_effect
        builder.features[8] = 1.0
    end
    return builder
end

function set_edge_weight!(builder::AcademicEdgeFeatureBuilder, weight::Float64)
    builder.features[11] = weight
    return builder
end

function set_prerequisite_features!(builder::AcademicEdgeFeatureBuilder,
                                   prereq_satisfied::Bool,
                                   satisfaction_prob::Float64)
    builder.features[12] = prereq_satisfied ? 1.0 : 0.0
    builder.features[13] = satisfaction_prob
    return builder
end

function set_belief_features!(builder::AcademicEdgeFeatureBuilder,
                             source_belief::Float64,
                             target_belief::Float64,
                             combined_support::Float64)
    builder.features[14] = source_belief
    builder.features[15] = target_belief
    builder.features[16] = combined_support
    return builder
end

function build(builder::AcademicEdgeFeatureBuilder)
    return copy(builder.features)
end

# ========================= HELPER FUNCTIONS =========================

function compute_entropy(p::Float64)
    if p <= 0 || p >= 1
        return 0.0
    end
    return -p * log(p) - (1-p) * log(1-p)
end

function safe_divide(num, denom, default=0.0)
    if isnan(num) || isnan(denom) || denom == 0
        return default
    end
    result = num / denom
    return isnan(result) || isinf(result) ? default : result
end

# ========================= BELIEF EXTRACTION =========================

"""
Extract unified belief from particle belief or custom belief.
"""
function extract_unified_belief(pomdp, b)
    n = length(pomdp.courses)

    pass_probs = Dict{Int, Float64}()
    taken = Dict{Int, Bool}()
    timestep = 0

    # Handle different belief types
    if hasproperty(b, :pass_probabilities)
        # Custom AcademicAdvisingBelief
        pass_probs = copy(b.pass_probabilities)
        taken = copy(b.taken)
        timestep = b.timestep
    else
        # Particle belief - compute statistics
        particles = ParticleFilters.particles(b)

        if isempty(particles)
            # Default to initial belief
            for c in pomdp.courses
                pass_probs[c.id] = 0.0
                taken[c.id] = false
            end
        else
            # Count passing states across particles
            for c in pomdp.courses
                pass_count = count(p -> p.course_states[c.id].passed, particles)
                taken_any = any(p -> p.course_states[c.id].taken, particles)

                pass_probs[c.id] = pass_count / length(particles)
                taken[c.id] = taken_any
            end

            timestep = particles[1].timestep
        end
    end

    course_names = [c.name for c in pomdp.courses]
    is_requirement = [c.is_requirement for c in pomdp.courses]

    return AcademicUnifiedBelief(
        pass_probs,
        taken,
        timestep,
        n,
        course_names,
        is_requirement,
        pomdp.prerequisites,
        pomdp.program_requirements
    )
end

# ========================= MAIN GRAPH CONVERSION =========================

"""
Factory function to create the graph converter.
"""
function create_academic_advising_graph_converter(pomdp)
    return function(b)
        return academic_advising_graph_converter(b, pomdp)
    end
end

"""
Main graph converter function.
"""
function academic_advising_graph_converter(b, pomdp)
    unified_belief = extract_unified_belief(pomdp, b)
    graph = academic_belief_to_graph(unified_belief, pomdp)
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    return gnn_graph
end

"""
Convert academic advising belief to heterogeneous graph.

This is the key function showing how NON-PHYSICAL domains work with GammaZero.
The graph structure is the PREREQUISITE DEPENDENCY GRAPH, not a spatial grid!
"""
function academic_belief_to_graph(belief::AcademicUnifiedBelief, pomdp)
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()

    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end

    # ==================== CREATE COURSE NODES ====================
    # Courses are the "objects" in this domain (like locations in spatial domains)

    course_indices = Dict{Int, Int}()

    # Compute dependents for each course
    dependents = Dict{Int, Vector{Int}}()
    for c in pomdp.courses
        dependents[c.id] = Int[]
    end
    for (cid, prereqs) in pomdp.prerequisites
        for prereq_id in prereqs
            push!(dependents[prereq_id], cid)
        end
    end

    for c in pomdp.courses
        builder = AcademicNodeFeatureBuilder()
        set_node_type!(builder, :course)
        set_course_id!(builder, c.id, belief.n_courses)

        # Get prerequisites info
        prereqs = get(pomdp.prerequisites, c.id, Int[])
        has_prereqs = !isempty(prereqs)
        n_prereqs = length(prereqs)
        n_dependents = length(dependents[c.id])

        # Compute prerequisite satisfaction from belief
        if has_prereqs
            prereq_sat = mean(belief.pass_probabilities[p] for p in prereqs)
        else
            prereq_sat = 1.0
        end

        # Pass probability considering prerequisites
        if has_prereqs
            base_prob = c.prior_prob_pass
            pass_prob = base_prob + (1 - base_prob) * prereq_sat
        else
            pass_prob = c.prior_prob_pass_no_prereq
        end

        set_course_properties!(builder, c.is_requirement, has_prereqs,
                              n_prereqs, n_dependents, prereq_sat, pass_prob)

        # Belief about this course
        course_pass_prob = belief.pass_probabilities[c.id]
        taken = belief.taken[c.id]
        uncertain = 0.1 < course_pass_prob < 0.9
        entropy = compute_entropy(course_pass_prob)

        set_course_belief!(builder, course_pass_prob, taken, uncertain, entropy)

        course_name = "course_$(c.id)_$(c.name)"
        course_node = GraphNode(:course, course_name, build(builder), Dict())
        course_indices[c.id] = add_regular_node!(course_node)
    end

    # ==================== CREATE PREREQUISITE EDGES ====================
    # This forms the DEPENDENCY GRAPH structure

    for (course_id, prereq_ids) in pomdp.prerequisites
        for prereq_id in prereq_ids
            prereq_satisfied = belief.pass_probabilities[prereq_id] > 0.5
            sat_prob = belief.pass_probabilities[prereq_id]

            # Edge from prerequisite to dependent course
            edge_builder = AcademicEdgeFeatureBuilder()
            set_edge_type!(edge_builder, :prerequisite)
            set_edge_weight!(edge_builder, 1.0)
            set_prerequisite_features!(edge_builder, prereq_satisfied, sat_prob)
            set_belief_features!(edge_builder,
                               belief.pass_probabilities[prereq_id],
                               belief.pass_probabilities[course_id],
                               sat_prob)

            push!(edges, GraphEdgeWithFeatures(
                course_indices[prereq_id],
                course_indices[course_id],
                :prerequisite,
                1.0,
                build(edge_builder)
            ))

            # Reverse edge for message passing
            edge_builder2 = AcademicEdgeFeatureBuilder()
            set_edge_type!(edge_builder2, :depends_on)
            set_edge_weight!(edge_builder2, 1.0)
            set_prerequisite_features!(edge_builder2, prereq_satisfied, sat_prob)

            push!(edges, GraphEdgeWithFeatures(
                course_indices[course_id],
                course_indices[prereq_id],
                :depends_on,
                1.0,
                build(edge_builder2)
            ))
        end
    end

    # ==================== CREATE ACTION NODES ====================
    # Actions are takeCourse(c) for each course

    action_indices = Dict{Int, Int}()

    for c in pomdp.courses
        builder = AcademicNodeFeatureBuilder()
        set_node_type!(builder, :action)

        # Compute action features
        prereqs = get(pomdp.prerequisites, c.id, Int[])
        prereqs_met = isempty(prereqs) ? 1.0 :
                     mean(belief.pass_probabilities[p] for p in prereqs)

        already_passed = belief.pass_probabilities[c.id] > 0.99
        is_retake = belief.taken[c.id]

        # Expected value of taking this course
        expected_value = 0.0
        if !already_passed
            if c.is_requirement
                expected_value += 50.0 * prereqs_met  # Value of completing requirement
            end
            # Value from enabling other courses
            for dependent_id in dependents[c.id]
                if belief.pass_probabilities[dependent_id] < 0.99
                    expected_value += 10.0 * prereqs_met
                end
            end
        end
        expected_value += is_retake ? c.retake_cost : c.course_cost

        set_action_features!(builder, c.id, prereqs_met, already_passed,
                           is_retake, expected_value)

        action_name = "takeCourse_$(c.id)_$(c.name)"
        action_node = GraphNode(:action, action_name, build(builder), Dict())
        action_indices[c.id] = add_regular_node!(action_node)

        # Connect action to target course
        edge_builder = AcademicEdgeFeatureBuilder()
        set_edge_type!(edge_builder, :action_target)
        set_edge_weight!(edge_builder, 1.0)

        push!(edges, GraphEdgeWithFeatures(
            action_indices[c.id],
            course_indices[c.id],
            :action_target,
            1.0,
            build(edge_builder)
        ))

        # Connect course back to action
        edge_builder2 = AcademicEdgeFeatureBuilder()
        set_edge_type!(edge_builder2, :course_action)
        set_edge_weight!(edge_builder2, 1.0)

        push!(edges, GraphEdgeWithFeatures(
            course_indices[c.id],
            action_indices[c.id],
            :course_action,
            1.0,
            build(edge_builder2)
        ))

        # Connect action to prerequisites (as preconditions)
        for prereq_id in prereqs
            edge_builder3 = AcademicEdgeFeatureBuilder()
            set_edge_type!(edge_builder3, :action_precondition)
            set_edge_weight!(edge_builder3, belief.pass_probabilities[prereq_id])

            push!(edges, GraphEdgeWithFeatures(
                action_indices[c.id],
                course_indices[prereq_id],
                :action_precondition,
                belief.pass_probabilities[prereq_id],
                build(edge_builder3)
            ))
        end
    end

    # ==================== CREATE PREDICATE NODES ====================
    # Predicates capture belief state

    predicate_indices = Dict{String, Int}()

    # Create passed(course) predicates for courses with non-trivial belief
    for c in pomdp.courses
        pass_prob = belief.pass_probabilities[c.id]

        if pass_prob > MIN_PARTICLE_SUPPORT || belief.taken[c.id]
            builder = AcademicNodeFeatureBuilder()
            set_node_type!(builder, :predicate)

            entropy = compute_entropy(pass_prob)
            support = pass_prob > 0.5 ? pass_prob : (1 - pass_prob)

            set_predicate_features!(builder, :passed, pass_prob, entropy, support)

            pred_name = "passed_$(c.id)"
            pred_node = GraphNode(:predicate, pred_name, build(builder), Dict())
            pred_idx = add_regular_node!(pred_node)
            predicate_indices[pred_name] = pred_idx

            # Connect predicate to course
            edge_builder = AcademicEdgeFeatureBuilder()
            set_edge_type!(edge_builder, :predicate_arg)
            set_edge_weight!(edge_builder, pass_prob)

            push!(edges, GraphEdgeWithFeatures(
                pred_idx,
                course_indices[c.id],
                :predicate_arg,
                pass_prob,
                build(edge_builder)
            ))

            # Reverse edge
            push!(edges, GraphEdgeWithFeatures(
                course_indices[c.id],
                pred_idx,
                :predicate_arg,
                pass_prob,
                build(edge_builder)
            ))
        end
    end

    # Create taken(course) predicates
    for c in pomdp.courses
        if belief.taken[c.id]
            builder = AcademicNodeFeatureBuilder()
            set_node_type!(builder, :predicate)
            set_predicate_features!(builder, :taken, 1.0, 0.0, 1.0)

            pred_name = "taken_$(c.id)"
            pred_node = GraphNode(:predicate, pred_name, build(builder), Dict())
            pred_idx = add_regular_node!(pred_node)
            predicate_indices[pred_name] = pred_idx

            # Connect to course
            edge_builder = AcademicEdgeFeatureBuilder()
            set_edge_type!(edge_builder, :predicate_arg)
            set_edge_weight!(edge_builder, 1.0)

            push!(edges, GraphEdgeWithFeatures(
                pred_idx,
                course_indices[c.id],
                :predicate_arg,
                1.0,
                build(edge_builder)
            ))
        end
    end

    # Create programComplete predicate
    completion_prob = prod(belief.pass_probabilities[r] for r in belief.program_requirements)
    if completion_prob > 0.01 || length(belief.program_requirements) > 0
        builder = AcademicNodeFeatureBuilder()
        set_node_type!(builder, :predicate)
        entropy = compute_entropy(min(completion_prob, 0.99))
        set_predicate_features!(builder, :programComplete, completion_prob, entropy, completion_prob)

        pred_name = "programComplete"
        pred_node = GraphNode(:predicate, pred_name, build(builder), Dict())
        pred_idx = add_regular_node!(pred_node)
        predicate_indices[pred_name] = pred_idx

        # Connect to all requirement courses
        for req_id in belief.program_requirements
            edge_builder = AcademicEdgeFeatureBuilder()
            set_edge_type!(edge_builder, :requirement)
            set_edge_weight!(edge_builder, belief.pass_probabilities[req_id])

            push!(edges, GraphEdgeWithFeatures(
                pred_idx,
                course_indices[req_id],
                :requirement,
                belief.pass_probabilities[req_id],
                build(edge_builder)
            ))
        end
    end

    # ==================== CREATE GLOBAL NODE ====================

    global_builder = AcademicNodeFeatureBuilder()
    set_node_type!(global_builder, :global)

    # Compute global statistics
    courses_taken = sum(belief.taken[c.id] ? 1 : 0 for c in pomdp.courses)
    courses_passed = sum(belief.pass_probabilities[c.id] for c in pomdp.courses)
    reqs_completed = sum(belief.pass_probabilities[r] for r in belief.program_requirements)

    total_entropy = sum(compute_entropy(belief.pass_probabilities[c.id]) for c in pomdp.courses)
    n_uncertain = count(c -> 0.1 < belief.pass_probabilities[c.id] < 0.9, pomdp.courses)

    set_global_features!(global_builder,
                        courses_taken, courses_passed, reqs_completed,
                        belief.n_courses, length(belief.program_requirements),
                        belief.timestep, total_entropy / belief.n_courses, n_uncertain)

    global_node = GraphNode(:global, "global", build(global_builder), Dict())

    # ==================== CREATE METADATA ====================

    metadata = Dict{Symbol, Any}(
        :n_courses => belief.n_courses,
        :n_requirements => length(belief.program_requirements),
        :timestep => belief.timestep,
        :courses_taken => courses_taken,
        :expected_courses_passed => courses_passed,
        :completion_probability => prod(belief.pass_probabilities[r] for r in belief.program_requirements),
        :domain_type => :non_physical,  # Explicitly mark as non-physical domain
        :graph_type => :prerequisite_dependency,  # Graph is prerequisite structure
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

    edge_feature_dim = length(graph.edges) > 0 ? length(graph.edges[1].features) : ACADEMIC_FEATURES[:edge_features]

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

const academic_advising_graph_converter = academic_advising_graph_converter
