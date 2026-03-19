# Reward model for MultiObjectSearch - FIXED VERSION

function POMDPs.reward(pomdp::MOSPOMDP, s::MOSState, a::Int, sp::MOSState)
    # Check invalid action sequences BEFORE terminal check
    # These should always be penalized regardless of terminal status
    
    # CRITICAL: Penalize consecutive LOOK actions
    if a == LOOK && s.robot_state.camera_direction === :look
        return pomdp.false_find_penalty
    end
    
    # Penalize FIND without prior LOOK
    if a == FIND && s.robot_state.camera_direction !== :look
        return pomdp.false_find_penalty
    end
    
    # NOW check terminal state
    if isterminal(pomdp, s)
        return 0.0
    end
    
    r = 0.0
    
    # Movement costs
    if a in MOTION_ACTIONS
        r += pomdp.move_cost
    elseif a == LOOK
        r += pomdp.look_cost
    end
    
    # Reward for finding NEW objects
    newly_found = setdiff(sp.robot_state.objects_found, s.robot_state.objects_found)
    
    if a == FIND
        if !isempty(newly_found)
            # Success! Found new objects
            r += pomdp.find_reward * length(newly_found)
        else
            # False find - tried to find but nothing new was found
            r += pomdp.false_find_penalty
        end
    end
    
    return r
end

# Alternative reward function signature (R(s,a))
function POMDPs.reward(pomdp::MOSPOMDP{K}, s::MOSState{K}, a::Int) where K
    # Check invalid action sequences BEFORE terminal check
    if a == LOOK && s.robot_state.camera_direction === :look
        return pomdp.false_find_penalty
    end
    
    if a == FIND && s.robot_state.camera_direction !== :look
        return pomdp.false_find_penalty
    end
    
    # NOW check terminal state
    if isterminal(pomdp, s)
        return 0.0
    end
    
    # Base action costs
    if a in [MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH]
        return pomdp.move_cost
    elseif a == LOOK
        return pomdp.look_cost
    elseif a == FIND
        # Estimate reward based on what's in range
        # This is optimistic - actual reward depends on transition outcome
        robot_pos = s.robot_state.pose
        
        n_findable = 0
        for obj in s.object_states
            if !is_object_found(s, obj.objid)
                if in_sensor_range(pomdp, robot_pos, obj.pose)
                    n_findable += 1
                end
            end
        end
        
        if n_findable > 0
            # Expected reward for finding objects
            return n_findable * pomdp.find_reward
        else
            # No objects in range - this will be a false find
            return pomdp.false_find_penalty
        end
    end
    
    return 0.0
end