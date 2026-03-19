# belief.jl - Belief representation and update for Academic Advising POMDP

"""
    AcademicAdvisingBelief

Factored belief representation for Academic Advising.

The belief tracks:
- For each course: probability of having passed
- Known information: which courses have been taken (deterministic from actions)
- Uncertainty: whether recently-taken courses were passed (due to delay)
"""
struct AcademicAdvisingBelief
    # Probability that each course has been passed
    pass_probabilities::Dict{Int, Float64}

    # Known: which courses have been taken (this is deterministic)
    taken::Dict{Int, Bool}

    # The current timestep
    timestep::Int

    # Reference to POMDP for accessing course info
    n_courses::Int
end

"""
Initialize belief from initial state distribution.
"""
function initialize_belief(pomdp::AcademicAdvisingPOMDP)
    # Initially, no courses have been taken or passed
    pass_probs = Dict{Int, Float64}()
    taken = Dict{Int, Bool}()

    for c in pomdp.courses
        pass_probs[c.id] = 0.0
        taken[c.id] = false
    end

    return AcademicAdvisingBelief(pass_probs, taken, 0, n_courses(pomdp))
end

"""
Custom belief updater for Academic Advising.
"""
struct AcademicAdvisingBeliefUpdater <: POMDPs.Updater
    pomdp::AcademicAdvisingPOMDP
    particle_filter::Any  # SIRParticleFilter with type parameters
end

function AcademicAdvisingBeliefUpdater(pomdp::AcademicAdvisingPOMDP; n_particles::Int=1000)
    pf = SIRParticleFilter(pomdp, n_particles)
    return AcademicAdvisingBeliefUpdater(pomdp, pf)
end

"""
Initialize belief from the updater.
"""
function POMDPs.initialize_belief(updater::AcademicAdvisingBeliefUpdater, dist)
    if !isnothing(updater.particle_filter)
        return ParticleFilters.initialize_belief(updater.particle_filter, dist)
    end
    return initialize_belief(updater.pomdp)
end

"""
Update belief given action and observation.
"""
function POMDPs.update(updater::AcademicAdvisingBeliefUpdater, b, a::TakeCourseAction, o::AcademicAdvisingObservation)
    if !isnothing(updater.particle_filter)
        return ParticleFilters.update(updater.particle_filter, b, a, o)
    end
    return update_belief(updater.pomdp, b, a, o)
end

"""
Update the factored belief representation.
"""
function update_belief(pomdp::AcademicAdvisingPOMDP, b::AcademicAdvisingBelief,
                       a::TakeCourseAction, o::AcademicAdvisingObservation)
    new_pass_probs = copy(b.pass_probabilities)
    new_taken = copy(b.taken)

    course_id = a.course_id

    # Update taken status (deterministic)
    new_taken[course_id] = true

    # Update pass probabilities based on observation
    for (cid, passed_obs) in o.passed_obs
        if passed_obs
            # Observation confirms passed
            new_pass_probs[cid] = 1.0
        end
    end

    # For the course just taken, update based on transition model
    # (if we haven't already confirmed it from observation)
    if !get(o.passed_obs, course_id, false)
        if b.pass_probabilities[course_id] < 1.0
            # Need to compute expected pass probability
            # This is the Bayesian update given the observation
            # Since observation is delayed, we update based on prior action

            # Create a synthetic state for computing pass probability
            # using current belief about prerequisites
            estimated_state = estimate_state_from_belief(pomdp, b)
            pass_prob = get_passing_probability(pomdp, course_id, estimated_state)

            # If we're taking a course that wasn't already passed,
            # update belief about whether we passed
            if b.pass_probabilities[course_id] < 1.0
                # Prior: already passed or pass now
                new_pass_probs[course_id] = b.pass_probabilities[course_id] +
                    (1 - b.pass_probabilities[course_id]) * pass_prob
            end
        end
    end

    return AcademicAdvisingBelief(new_pass_probs, new_taken, b.timestep + 1, b.n_courses)
end

"""
Estimate the most likely state from the belief.
"""
function estimate_state_from_belief(pomdp::AcademicAdvisingPOMDP, b::AcademicAdvisingBelief)
    course_states = CourseState[]

    for c in pomdp.courses
        passed = b.pass_probabilities[c.id] > 0.5  # Most likely value
        taken = b.taken[c.id]
        # passed_prev is approximated as passed (for state estimation)
        push!(course_states, CourseState(c.id, passed, taken, passed))
    end

    return AcademicAdvisingState(course_states, b.timestep)
end

"""
Sample a state from the belief.
"""
function sample_state_from_belief(pomdp::AcademicAdvisingPOMDP, b::AcademicAdvisingBelief,
                                  rng::AbstractRNG)
    course_states = CourseState[]

    for c in pomdp.courses
        passed = rand(rng) < b.pass_probabilities[c.id]
        taken = b.taken[c.id]
        # passed_prev needs more careful handling for accurate sampling
        # For now, use passed as approximation
        push!(course_states, CourseState(c.id, passed, taken, passed))
    end

    return AcademicAdvisingState(course_states, b.timestep)
end

"""
Get the entropy of the belief (uncertainty measure).
"""
function belief_entropy(b::AcademicAdvisingBelief)
    entropy = 0.0
    for (cid, p) in b.pass_probabilities
        if 0 < p < 1
            entropy -= p * log(p) + (1-p) * log(1-p)
        end
    end
    return entropy
end

"""
Get courses with uncertain passing status.
"""
function uncertain_courses(b::AcademicAdvisingBelief; threshold::Float64=0.1)
    uncertain = Int[]
    for (cid, p) in b.pass_probabilities
        if threshold < p < (1 - threshold)
            push!(uncertain, cid)
        end
    end
    return uncertain
end

"""
Get the probability of program completion from belief.
"""
function completion_probability(pomdp::AcademicAdvisingPOMDP, b::AcademicAdvisingBelief)
    prob = 1.0
    for req in pomdp.program_requirements
        prob *= b.pass_probabilities[req]
    end
    return prob
end

# ============================================================================
# Default updater
# ============================================================================

function POMDPs.updater(pomdp::AcademicAdvisingPOMDP)
    return AcademicAdvisingBeliefUpdater(pomdp)
end

# Note: Particle filter compatibility is handled through ParticleFilters.jl directly
# The AcademicAdvisingBeliefUpdater wraps a particle filter internally
