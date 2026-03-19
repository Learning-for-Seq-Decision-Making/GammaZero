# reward.jl - Reward model for Academic Advising POMDP
#
# Reward scaling designed to match MOS and Rearrangement domains:
# - MOS: find_reward = +100.0, false_find_penalty = -100.0, move_cost = -1.0
# - Rearrangement: goal_reward = +100.0, terminal_bonus = +500.0, move_cost = -1.0

"""
    POMDPs.reward(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState, a::TakeCourseAction)

Reward function for academic advising.

Adapted from RDDL with reward scaling to match other GammaZero domains:
1. COURSE_COST: Cost for taking a new course (default -1)
2. COURSE_RETAKE_COST: Extra cost for retaking a course (default -2)
3. PROGRAM_INCOMPLETE_PENALTY: Penalty per timestep while not graduated (default -1)
4. REQUIREMENT_PASS_REWARD: Reward for passing a required course (+20)
5. GRADUATION_REWARD: Large reward for completing program (+100)
"""
function POMDPs.reward(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState, a::TakeCourseAction)
    total_reward = 0.0

    course_id = a.course_id
    course = pomdp.courses[course_id]
    cs = s.course_states[course_id]

    # Course cost or retake cost
    if !cs.taken
        # First time taking the course
        total_reward += course.course_cost
    else
        # Retaking the course (heavily discouraged)
        total_reward += course.retake_cost
    end

    # Program incomplete penalty (small per-step cost)
    if !is_program_complete(pomdp, s)
        total_reward += pomdp.program_incomplete_penalty
    end

    return total_reward
end

"""
Alternative reward signature with next state.
This version adds positive rewards for progress (passing requirements, graduation).
"""
function POMDPs.reward(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState,
                       a::TakeCourseAction, sp::AcademicAdvisingState)
    # Base reward from R(s,a)
    total_reward = POMDPs.reward(pomdp, s, a)

    course_id = a.course_id

    # Check if a required course was just passed (wasn't passed before, is passed now)
    if course_id in pomdp.program_requirements
        if !s.course_states[course_id].passed && sp.course_states[course_id].passed
            # Passed a required course!
            total_reward += pomdp.requirement_pass_reward
        end
    end

    # Check if program was just completed
    if !is_program_complete(pomdp, s) && is_program_complete(pomdp, sp)
        # Just graduated!
        total_reward += pomdp.graduation_reward
    end

    return total_reward
end

"""
Compute expected reward from a belief state.
"""
function belief_reward(pomdp::AcademicAdvisingPOMDP, b, a::TakeCourseAction)
    total = 0.0
    particles = ParticleFilters.particles(b)
    weights = ParticleFilters.weights(b)

    if isempty(weights) || all(w -> w == 0, weights)
        weights = fill(1.0 / length(particles), length(particles))
    end

    for (s, w) in zip(particles, weights)
        total += w * POMDPs.reward(pomdp, s, a)
    end

    return total
end

"""
Compute the value of completing a course (useful for heuristics).
Takes into account:
- Whether it's a requirement
- How many courses depend on it
- Current progress toward graduation
"""
function course_value(pomdp::AcademicAdvisingPOMDP, course_id::Int, s::AcademicAdvisingState)
    course = pomdp.courses[course_id]

    # Skip if already passed
    if s.course_states[course_id].passed
        return 0.0
    end

    value = 0.0

    # Value from being a requirement (scaled to match reward structure)
    if course.is_requirement
        value += pomdp.requirement_pass_reward  # Reward for completing requirements
    end

    # Value from enabling other courses
    for (cid, prereqs) in pomdp.prerequisites
        if course_id in prereqs
            # This course is a prerequisite for cid
            if !s.course_states[cid].passed
                # Count how many other prereqs are needed
                other_prereqs_needed = count(p -> !s.course_states[p].passed, prereqs)
                # More valuable if it's the last prereq needed
                value += 10.0 / other_prereqs_needed
            end
        end
    end

    # Adjust by passing probability
    pass_prob = get_passing_probability(pomdp, course_id, s)
    value *= pass_prob

    # Subtract expected cost
    cs = s.course_states[course_id]
    if cs.taken
        value += course.retake_cost  # Negative cost
    else
        value += course.course_cost  # Negative cost
    end

    return value
end

"""
Compute total expected reward to graduation (heuristic value function).
Updated for new reward structure with positive rewards.
"""
function heuristic_value(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)
    if is_program_complete(pomdp, s)
        return 0.0
    end

    # Count remaining requirements
    remaining_reqs = count(
        req -> !s.course_states[req].passed,
        pomdp.program_requirements
    )

    # Estimate courses needed (including prerequisites)
    courses_needed = estimate_courses_to_completion(pomdp, s)

    # Expected costs
    expected_timesteps = courses_needed
    expected_cost = courses_needed * abs(pomdp.courses[1].course_cost)
    expected_penalty = expected_timesteps * abs(pomdp.program_incomplete_penalty)

    # Expected rewards (new positive incentives)
    expected_req_rewards = remaining_reqs * pomdp.requirement_pass_reward
    expected_grad_reward = pomdp.graduation_reward

    # Net expected value: rewards minus costs
    return (expected_req_rewards + expected_grad_reward) - (expected_cost + expected_penalty)
end

"""
Estimate the minimum number of additional courses needed to graduate.
"""
function estimate_courses_to_completion(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)
    needed = Set{Int}()

    # Add all unpassed requirements
    for req in pomdp.program_requirements
        if !s.course_states[req].passed
            push!(needed, req)
            # Add unpassed prerequisites recursively
            add_unpassed_prerequisites!(needed, pomdp, s, req)
        end
    end

    return length(needed)
end

"""
Recursively add unpassed prerequisites to the needed set.
"""
function add_unpassed_prerequisites!(needed::Set{Int}, pomdp::AcademicAdvisingPOMDP,
                                     s::AcademicAdvisingState, course_id::Int)
    prereqs = get(pomdp.prerequisites, course_id, Int[])
    for prereq in prereqs
        if !s.course_states[prereq].passed && !(prereq in needed)
            push!(needed, prereq)
            add_unpassed_prerequisites!(needed, pomdp, s, prereq)
        end
    end
end
