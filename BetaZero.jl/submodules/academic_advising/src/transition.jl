# transition.jl - Transition model for Academic Advising POMDP

"""
    POMDPs.initialstate(pomdp::AcademicAdvisingPOMDP)

Returns the initial state distribution.
All courses start as not taken and not passed.
"""
function POMDPs.initialstate(pomdp::AcademicAdvisingPOMDP)
    initial_state = create_initial_state(pomdp)
    return Deterministic(initial_state)
end

"""
Create the initial state where no courses have been taken or passed.
"""
function create_initial_state(pomdp::AcademicAdvisingPOMDP)
    course_states = [
        CourseState(c.id, false, false, false)
        for c in pomdp.courses
    ]
    return AcademicAdvisingState(course_states, 0)
end

"""
    POMDPs.transition(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState, a::TakeCourseAction)

Transition function for taking a course.

The key dynamics:
1. If course already passed, state persists
2. If course not passed and action is taken, pass with probability based on prerequisites
3. passed_prev gets the old passed value (for delayed observation)
4. taken becomes true if action is taken
"""
function POMDPs.transition(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState, a::TakeCourseAction)
    course_id = a.course_id

    # Build possible next states with their probabilities
    new_course_states_pass = CourseState[]
    new_course_states_fail = CourseState[]

    for cs in s.course_states
        if cs.course_id == course_id
            # This is the course being taken
            if cs.passed
                # Already passed - state persists
                new_cs = CourseState(cs.course_id, true, true, cs.passed)
                push!(new_course_states_pass, new_cs)
                push!(new_course_states_fail, new_cs)
            else
                # Not yet passed - attempt the course
                # passed_prev gets the old passed value
                # Pass outcome:
                cs_pass = CourseState(cs.course_id, true, true, cs.passed)
                # Fail outcome:
                cs_fail = CourseState(cs.course_id, false, true, cs.passed)

                push!(new_course_states_pass, cs_pass)
                push!(new_course_states_fail, cs_fail)
            end
        else
            # Not the course being taken - update passed_prev only
            new_cs = CourseState(cs.course_id, cs.passed, cs.taken, cs.passed)
            push!(new_course_states_pass, new_cs)
            push!(new_course_states_fail, new_cs)
        end
    end

    # Compute pass probability
    if s.course_states[course_id].passed
        # Already passed - deterministic transition
        new_state = AcademicAdvisingState(new_course_states_pass, s.timestep + 1)
        return Deterministic(new_state)
    else
        # Not yet passed - stochastic outcome
        pass_prob = get_passing_probability(pomdp, course_id, s)

        state_pass = AcademicAdvisingState(new_course_states_pass, s.timestep + 1)
        state_fail = AcademicAdvisingState(new_course_states_fail, s.timestep + 1)

        return SparseCat([state_pass, state_fail], [pass_prob, 1.0 - pass_prob])
    end
end

"""
    POMDPs.isterminal(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)

Terminal condition: all program requirements passed OR max timesteps reached.
"""
function POMDPs.isterminal(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)
    # Terminal if program complete
    if is_program_complete(pomdp, s)
        return true
    end

    # Terminal if max timesteps reached
    if s.timestep >= pomdp.max_timesteps
        return true
    end

    return false
end

"""
    POMDPs.discount(pomdp::AcademicAdvisingPOMDP)

Returns the discount factor.
"""
POMDPs.discount(pomdp::AcademicAdvisingPOMDP) = pomdp.discount_factor

"""
Generate a sample next state (for particle filters).
"""
function sample_next_state(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState,
                          a::TakeCourseAction, rng::AbstractRNG)
    dist = POMDPs.transition(pomdp, s, a)

    if dist isa Deterministic
        return dist.val
    else
        # SparseCat distribution
        r = rand(rng)
        cumprob = 0.0
        for (state, prob) in zip(dist.vals, dist.probs)
            cumprob += prob
            if r <= cumprob
                return state
            end
        end
        return dist.vals[end]  # Fallback
    end
end
