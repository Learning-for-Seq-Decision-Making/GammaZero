# actions.jl - Action definitions for Academic Advising POMDP

"""
    POMDPs.actions(pomdp::AcademicAdvisingPOMDP)

Returns all possible actions: take any course.
"""
function POMDPs.actions(pomdp::AcademicAdvisingPOMDP)
    return [TakeCourseAction(c.id) for c in pomdp.courses]
end

"""
    POMDPs.actions(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)

Returns valid actions from state s.
All courses can be attempted (even if already taken - with retake penalty).
"""
function POMDPs.actions(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)
    # All courses can be taken (retaking has extra cost)
    return [TakeCourseAction(c.id) for c in pomdp.courses]
end

"""
    POMDPs.actionindex(pomdp::AcademicAdvisingPOMDP, a::TakeCourseAction)

Returns the index of action a.
"""
function POMDPs.actionindex(pomdp::AcademicAdvisingPOMDP, a::TakeCourseAction)
    return a.course_id
end

"""
Get the course name for an action.
"""
function action_name(pomdp::AcademicAdvisingPOMDP, a::TakeCourseAction)
    if a.course_id < 1 || a.course_id > length(pomdp.courses)
        return :no_action
    end
    return pomdp.courses[a.course_id].name
end

"""
Check if taking a course is a retake (already taken before).
"""
function is_retake(s::AcademicAdvisingState, a::TakeCourseAction)
    return s.course_states[a.course_id].taken
end

"""
Check if the course has already been passed.
"""
function already_passed(s::AcademicAdvisingState, a::TakeCourseAction)
    return s.course_states[a.course_id].passed
end

"""
Get recommended actions based on prerequisites.
Returns courses where all prerequisites are passed.
"""
function recommended_actions(pomdp::AcademicAdvisingPOMDP, s::AcademicAdvisingState)
    recommended = TakeCourseAction[]

    for course in pomdp.courses
        # Skip already passed courses
        if s.course_states[course.id].passed
            continue
        end

        # Check if all prerequisites are passed
        prereqs = get(pomdp.prerequisites, course.id, Int[])
        all_prereqs_passed = all(p -> s.course_states[p].passed, prereqs)

        if all_prereqs_passed
            push!(recommended, TakeCourseAction(course.id))
        end
    end

    return recommended
end
