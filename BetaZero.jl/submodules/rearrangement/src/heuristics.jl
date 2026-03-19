# ============================================================================
# src/heuristics.jl - Heuristic Policies
# ============================================================================

struct RearrangeGreedyPolicy{K} <: Policy
    pomdp::RearrangePOMDP{K}
end

function POMDPs.action(policy::RearrangeGreedyPolicy{K}, s::RearrangeState{K}) where K
    pomdp = policy.pomdp
    robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
    
    # If holding object, try to place at goal
    if !isempty(s.robot_state.held_objects)
        held_id = s.robot_state.held_objects[1]
        
        # Find goal position for held object
        goal_pos = nothing
        for obj in pomdp.target_objects
            if obj.objid == held_id
                goal_pos = obj.goal_pose
                break
            end
        end
        
        if goal_pos !== nothing
            # Move toward goal
            dist_to_goal = norm(robot_pos - goal_pos)
            
            if dist_to_goal <= 1
                # Adjacent to goal - look then place
                if s.robot_state.camera_direction === :look
                    return PLACE_ACTION(1)
                else
                    return LOOK
                end
            else
                # Move toward goal
                dx = goal_pos[1] - robot_pos[1]
                dy = goal_pos[2] - robot_pos[2]
                
                if abs(dx) > abs(dy)
                    return dx > 0 ? MOVE_EAST : MOVE_WEST
                else
                    return dy > 0 ? MOVE_SOUTH : MOVE_NORTH
                end
            end
        end
    end
    
    # Not holding - find nearest object not at goal
    min_dist = Inf
    nearest_obj = nothing
    
    for obj in s.object_states
        if obj.pose != obj.goal_pose && !(obj.objid in s.robot_state.held_objects)
            dist = norm(robot_pos - obj.pose)
            if dist < min_dist
                min_dist = dist
                nearest_obj = obj
            end
        end
    end
    
    if nearest_obj === nothing
        return LOOK  # All objects handled
    end
    
    # Move toward nearest object
    if min_dist <= pomdp.pick_range
        # In range - look then pick
        if s.robot_state.camera_direction === :look
            return PICK
        else
            return LOOK
        end
    else
        # Move toward object
        dx = nearest_obj.pose[1] - robot_pos[1]
        dy = nearest_obj.pose[2] - robot_pos[2]
        
        if abs(dx) > abs(dy)
            return dx > 0 ? MOVE_EAST : MOVE_WEST
        else
            return dy > 0 ? MOVE_SOUTH : MOVE_NORTH
        end
    end
end

struct RearrangeRandomPolicy{K} <: Policy
    pomdp::RearrangePOMDP{K}
    rng::AbstractRNG
end

RearrangeRandomPolicy(pomdp::RearrangePOMDP{K}; rng=Random.GLOBAL_RNG) where K = 
    RearrangeRandomPolicy{K}(pomdp, rng)

function POMDPs.action(policy::RearrangeRandomPolicy, s)
    return rand(policy.rng, actions(policy.pomdp))
end

POMDPs.updater(::RearrangeGreedyPolicy) = NothingUpdater()
POMDPs.updater(::RearrangeRandomPolicy) = NothingUpdater()