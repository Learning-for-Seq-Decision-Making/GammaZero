# observations.jl - Observation model for Academic Advising POMDP

"""
    POMDPs.observation(pomdp::AcademicAdvisingPOMDP, a::TakeCourseAction, sp::AcademicAdvisingState)

Observation function: returns the delayed passing status.

KEY PARTIAL OBSERVABILITY:
The observation `passed_obs(course)` equals `passed_prev(course)`, which is
the PREVIOUS timestep's passed value. This creates a 1-step delay in grade
reporting - you don't know if you passed until the next semester.

This means:
- When you take a course, you don't immediately know if you passed
- You must decide on next semester's courses before knowing current grades
"""
function POMDPs.observation(pomdp::AcademicAdvisingPOMDP, a::TakeCourseAction, sp::AcademicAdvisingState)
    # Observation is the passed_prev values (delayed observation)
    passed_obs = Dict{Int, Bool}()
    for cs in sp.course_states
        # passed_obs shows the PREVIOUS passed status (delayed by 1 step)
        passed_obs[cs.course_id] = cs.passed_prev
    end

    obs = AcademicAdvisingObservation(passed_obs)
    return Deterministic(obs)
end

"""
Alternative signature for observation function.
"""
function POMDPs.observation(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState,
                            a::TakeCourseAction, sp::AcademicAdvisingState)
    return POMDPs.observation(pomdp, a, sp)
end

"""
    POMDPs.observations(pomdp::AcademicAdvisingPOMDP)

Returns all possible observations.
Each observation is a combination of passed/not-passed for each course.
"""
function POMDPs.observations(pomdp::AcademicAdvisingPOMDP)
    n = n_courses(pomdp)

    # Generate all 2^n possible observation combinations
    # This can be large, so for practical purposes we generate on-demand
    all_obs = AcademicAdvisingObservation[]

    for bits in 0:(2^n - 1)
        passed_obs = Dict{Int, Bool}()
        for i in 1:n
            passed_obs[i] = (bits >> (i-1)) & 1 == 1
        end
        push!(all_obs, AcademicAdvisingObservation(passed_obs))
    end

    return all_obs
end

"""
    POMDPs.obsindex(pomdp::AcademicAdvisingPOMDP, o::AcademicAdvisingObservation)

Convert observation to index.
"""
function POMDPs.obsindex(pomdp::AcademicAdvisingPOMDP, o::AcademicAdvisingObservation)
    idx = 1
    for i in 1:n_courses(pomdp)
        if get(o.passed_obs, i, false)
            idx += 2^(i-1)
        end
    end
    return idx
end

"""
Sample an observation given the next state.
Since observations are deterministic given sp, this just returns the observation.
"""
function sample_observation(pomdp::AcademicAdvisingPOMDP, a::TakeCourseAction,
                           sp::AcademicAdvisingState, rng::AbstractRNG)
    dist = POMDPs.observation(pomdp, a, sp)
    return dist.val
end

"""
Get the probability of an observation given next state.
"""
function observation_probability(pomdp::AcademicAdvisingPOMDP, a::TakeCourseAction,
                                sp::AcademicAdvisingState, o::AcademicAdvisingObservation)
    expected_obs = sample_observation(pomdp, a, sp, Random.GLOBAL_RNG)
    return expected_obs == o ? 1.0 : 0.0
end

"""
Check what we can infer from an observation.
Returns courses that are confirmed passed from the delayed observation.
"""
function confirmed_passed_courses(o::AcademicAdvisingObservation)
    return [cid for (cid, passed) in o.passed_obs if passed]
end

"""
Check what we DON'T know from the observation.
The most recent course taken is not yet confirmed.
"""
function unconfirmed_courses(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState,
                            o::AcademicAdvisingObservation)
    # Any course where taken but passed_prev doesn't match current reality
    unconfirmed = Int[]
    for cs in s.course_states
        if cs.taken && !cs.passed_prev && cs.passed
            # This course was just passed but observation doesn't show it yet
            push!(unconfirmed, cs.course_id)
        end
    end
    return unconfirmed
end
