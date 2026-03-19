"""
Academic Advising POMDP Domain

A non-physical, non-spatial POMDP domain where a student takes courses and receives
delayed feedback about passing. The goal is to complete all program requirements
while minimizing costs.

Key Features:
- No physical/spatial structure - objects are courses with prerequisite relationships
- Partial observability via 1-step delayed grade reporting
- Graph structure is the prerequisite dependency graph (not spatial)

This domain demonstrates that GammaZero can handle:
1. Non-physical domains (no locations, no grid)
2. Abstract graph structures (prerequisite dependencies)
3. Delayed observations (grade reporting delay)
"""
module AcademicAdvising

using LinearAlgebra
using POMDPs
using POMDPTools
using Random
using Distributions
using Parameters
using ParticleFilters
using StatsBase: sample, Weights

export
    # Types
    Course,
    CourseState,
    AcademicAdvisingState,
    AcademicAdvisingObservation,
    AcademicAdvisingPOMDP,
    AcademicAdvisingBelief,
    # Actions
    TakeCourseAction,
    NO_ACTION,
    # Helper functions
    is_program_complete,
    get_passing_probability,
    prerequisite_satisfaction,
    create_course_graph,
    n_courses,
    # Problem constructors
    create_academic_advising_10,
    create_academic_advising_scalable,
    # Belief
    AcademicAdvisingBeliefUpdater,
    initialize_belief

# ============================================================================
# TYPE DEFINITIONS
# ============================================================================

"""
    Course

Represents a course in the academic program.
"""
struct Course
    id::Int
    name::Symbol
    is_requirement::Bool
    prior_prob_pass::Float64          # Base probability of passing (with prereqs)
    prior_prob_pass_no_prereq::Float64 # Probability of passing (intro course)
    course_cost::Float64
    retake_cost::Float64
end

"""
    CourseState

State of a single course for a student.
"""
struct CourseState
    course_id::Int
    passed::Bool      # Has the student passed this course?
    taken::Bool       # Has the student attempted this course?
    passed_prev::Bool # Previous timestep's passed value (for delayed observation)
end

"""
    AcademicAdvisingState

Complete state of the academic advising problem.
"""
struct AcademicAdvisingState
    course_states::Vector{CourseState}  # State of each course
    timestep::Int                        # Current semester/timestep
end

# Equality and hashing for state
function Base.:(==)(s1::AcademicAdvisingState, s2::AcademicAdvisingState)
    return s1.course_states == s2.course_states && s1.timestep == s2.timestep
end

function Base.hash(s::AcademicAdvisingState, h::UInt)
    for cs in s.course_states
        h = hash(cs.course_id, h)
        h = hash(cs.passed, h)
        h = hash(cs.taken, h)
        h = hash(cs.passed_prev, h)
    end
    h = hash(s.timestep, h)
    return h
end

# Make state iterable for particle filters
Base.iterate(s::AcademicAdvisingState) = (s, nothing)
Base.iterate(s::AcademicAdvisingState, ::Nothing) = nothing

"""
    AcademicAdvisingObservation

Observation is the delayed passing status for each course.
"""
struct AcademicAdvisingObservation
    passed_obs::Dict{Int, Bool}  # course_id -> observed passing status (delayed)
end

AcademicAdvisingObservation() = AcademicAdvisingObservation(Dict{Int, Bool}())

function Base.:(==)(o1::AcademicAdvisingObservation, o2::AcademicAdvisingObservation)
    return o1.passed_obs == o2.passed_obs
end

function Base.hash(o::AcademicAdvisingObservation, h::UInt)
    return hash(o.passed_obs, h)
end

"""
    TakeCourseAction

Action to take a specific course.
"""
struct TakeCourseAction
    course_id::Int
end

const NO_ACTION = TakeCourseAction(-1)  # No action (wait)

function Base.:(==)(a1::TakeCourseAction, a2::TakeCourseAction)
    return a1.course_id == a2.course_id
end

function Base.hash(a::TakeCourseAction, h::UInt)
    return hash(a.course_id, h)
end

"""
    AcademicAdvisingPOMDP

The main POMDP structure for academic advising.
"""
@with_kw struct AcademicAdvisingPOMDP <: POMDP{AcademicAdvisingState, TakeCourseAction, AcademicAdvisingObservation}
    courses::Vector{Course}
    prerequisites::Dict{Int, Vector{Int}}  # course_id -> list of prerequisite course_ids
    program_requirements::Vector{Int}       # course_ids that are requirements

    # Cost/reward parameters (scaled to match MOS/Rearrangement domains)
    program_incomplete_penalty::Float64 = -1.0   # Per-step penalty while incomplete (was -5.0)
    requirement_pass_reward::Float64 = 20.0      # Reward for passing a required course
    graduation_reward::Float64 = 100.0           # Large reward for completing program

    # Timing
    max_timesteps::Int = 40

    # Discount (0.99 for compatibility with tree search solvers)
    discount_factor::Float64 = 0.99
end

# ============================================================================
# CONSTRUCTOR HELPERS
# ============================================================================

"""
Create an AcademicAdvisingPOMDP from RDDL-style specification.
"""
function AcademicAdvisingPOMDP(
    course_names::Vector{Symbol};
    prerequisites::Dict{Symbol, Vector{Symbol}} = Dict{Symbol, Vector{Symbol}}(),
    program_requirements::Vector{Symbol} = Symbol[],
    prior_prob_pass::Float64 = 0.2,
    prior_prob_pass_no_prereq::Float64 = 0.8,
    course_cost::Float64 = -1.0,
    retake_cost::Float64 = -2.0,
    program_incomplete_penalty::Float64 = -5.0,
    max_timesteps::Int = 40,
    discount_factor::Float64 = 1.0
)
    # Create courses
    name_to_id = Dict{Symbol, Int}()
    courses = Course[]

    for (i, name) in enumerate(course_names)
        name_to_id[name] = i
        is_req = name in program_requirements
        push!(courses, Course(
            i, name, is_req,
            prior_prob_pass, prior_prob_pass_no_prereq,
            course_cost, retake_cost
        ))
    end

    # Convert prerequisite dict from names to IDs
    prereq_ids = Dict{Int, Vector{Int}}()
    for (course_name, prereq_names) in prerequisites
        course_id = name_to_id[course_name]
        prereq_ids[course_id] = [name_to_id[p] for p in prereq_names]
    end

    # Convert program requirements to IDs
    req_ids = [name_to_id[r] for r in program_requirements]

    return AcademicAdvisingPOMDP(
        courses = courses,
        prerequisites = prereq_ids,
        program_requirements = req_ids,
        program_incomplete_penalty = program_incomplete_penalty,
        max_timesteps = max_timesteps,
        discount_factor = discount_factor
    )
end

"""
Create the 10-course example from the RDDL specification.
"""
function create_academic_advising_10()
    course_names = [:CS11, :CS12, :CS21, :CS22, :CS31, :CS32, :CS41, :CS42, :CS51, :CS52]

    prerequisites = Dict{Symbol, Vector{Symbol}}(
        :CS21 => [:CS12],
        :CS22 => [:CS12, :CS21],
        :CS31 => [:CS22],
        :CS32 => [:CS12, :CS22],
        :CS41 => [:CS21],
        :CS42 => [:CS11, :CS22, :CS21],
        :CS51 => [:CS22, :CS32, :CS21],
        :CS52 => [:CS11]
    )

    program_requirements = [:CS12, :CS22, :CS32, :CS41]

    return AcademicAdvisingPOMDP(
        course_names;
        prerequisites = prerequisites,
        program_requirements = program_requirements
    )
end

"""
Create a scalable academic advising problem with n courses.
"""
function create_academic_advising_scalable(n_courses::Int;
                                           n_requirements::Int = div(n_courses, 3),
                                           prereq_density::Float64 = 0.3,
                                           rng::AbstractRNG = Random.GLOBAL_RNG)
    course_names = [Symbol("C$i") for i in 1:n_courses]

    # Generate prerequisites (earlier courses can be prereqs for later courses)
    prerequisites = Dict{Symbol, Vector{Symbol}}()
    for i in 2:n_courses
        prereqs = Symbol[]
        for j in 1:(i-1)
            if rand(rng) < prereq_density
                push!(prereqs, course_names[j])
            end
        end
        if !isempty(prereqs)
            prerequisites[course_names[i]] = prereqs
        end
    end

    # Random requirements (prefer later courses)
    weights = [i^2 for i in 1:n_courses]
    req_indices = sample(rng, 1:n_courses, Weights(weights), n_requirements; replace=false)
    program_requirements = course_names[sort(req_indices)]

    return AcademicAdvisingPOMDP(
        course_names;
        prerequisites = prerequisites,
        program_requirements = program_requirements
    )
end

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

"""Get the number of courses in the POMDP."""
n_courses(pomdp::AcademicAdvisingPOMDP) = length(pomdp.courses)

"""Check if the student has completed all program requirements."""
function is_program_complete(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)
    for req_id in pomdp.program_requirements
        if !s.course_states[req_id].passed
            return false
        end
    end
    return true
end

"""
Get the probability of passing a course given current passed courses.

Formula from RDDL:
- If course has no prereqs: PRIOR_PROB_PASS_NO_PREREQ (default 0.8)
- Otherwise: PRIOR_PROB_PASS + (1 - PRIOR_PROB_PASS) * (passed_prereqs / (1 + total_prereqs))
"""
function get_passing_probability(pomdp::AcademicAdvisingPOMDP, course_id::Int, s::AcademicAdvisingState)
    course = pomdp.courses[course_id]
    prereqs = get(pomdp.prerequisites, course_id, Int[])

    if isempty(prereqs)
        # No prerequisites - easier introductory course
        return course.prior_prob_pass_no_prereq
    else
        # Count how many prerequisites have been passed
        passed_prereqs = count(p -> s.course_states[p].passed, prereqs)
        total_prereqs = length(prereqs)

        # Probability increases with more passed prerequisites
        return course.prior_prob_pass +
               (1 - course.prior_prob_pass) * (passed_prereqs / (1 + total_prereqs))
    end
end

"""
Compute the fraction of prerequisites satisfied for a course.
"""
function prerequisite_satisfaction(pomdp::AcademicAdvisingPOMDP, course_id::Int, s::AcademicAdvisingState)
    prereqs = get(pomdp.prerequisites, course_id, Int[])
    if isempty(prereqs)
        return 1.0
    end
    passed_prereqs = count(p -> s.course_states[p].passed, prereqs)
    return passed_prereqs / length(prereqs)
end

"""
Create a graph representation of course prerequisites.
Returns edges as (from_course_id, to_course_id) pairs.
"""
function create_course_graph(pomdp::AcademicAdvisingPOMDP)
    edges = Tuple{Int, Int}[]
    for (course_id, prereq_ids) in pomdp.prerequisites
        for prereq_id in prereq_ids
            push!(edges, (prereq_id, course_id))
        end
    end
    return edges
end

# Include component files
include("actions.jl")
include("transition.jl")
include("observations.jl")
include("reward.jl")
include("belief.jl")

end # module
