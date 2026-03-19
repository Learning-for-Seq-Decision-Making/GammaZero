# Transition model for MultiObjectSearch - FIXED VERSION

using LinearAlgebra

export move_robot, is_valid_position

function POMDPs.transition(pomdp::MOSPOMDP{K}, s::MOSState{K}, a::Int) where K
    if isterminal(pomdp, s)
        return Deterministic(s)
    end

    # Copy current state
    new_robot_state = s.robot_state
    
    # Handle each action type
    if a in [MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH]
        # Movement action - clears camera direction
        new_pose = move_robot(pomdp, s.robot_state.pose, a, s)
        new_robot_state = RobotState(
            s.robot_state.robot_id,
            new_pose,
            s.robot_state.objects_found,
            nothing  # Clear camera direction after move
        )
        
    elseif a == LOOK
        # Look action - set camera direction ONLY if not already looking
        if s.robot_state.camera_direction === :look
            # Already looking - this should be heavily penalized by reward function
            # But transition is still deterministic
            new_robot_state = s.robot_state
        else
            new_robot_state = RobotState(
                s.robot_state.robot_id,
                s.robot_state.pose,
                s.robot_state.objects_found,
                :look  # Set camera direction
            )
        end
        
    elseif a == FIND
        # Find action - mark objects as found if conditions are met
        new_objects_found = s.robot_state.objects_found

        
        # Can ONLY find after looking
        if s.robot_state.camera_direction === :look
            # Find all unfound objects in sensor range
            robot_pos = s.robot_state.pose
            new_found = Set(s.robot_state.objects_found)
            
            for obj in s.object_states
                if !is_object_found(s, obj.objid)
                    # Check if object is in sensor range
                    if in_sensor_range(pomdp, robot_pos, obj.pose)
                        push!(new_found, obj.objid)
                    end
                end
            end
            
            new_objects_found = new_found
        end

        
        # Clear camera direction after FIND attempt
        new_robot_state = RobotState(
            s.robot_state.robot_id,
            s.robot_state.pose,
            new_objects_found,
            nothing  # Clear camera direction
        )
    end
    
    # Create new state
    new_state = MOSState(
        new_robot_state,
        s.object_states,  # Objects don't move
        s.obstacle_states # Obstacles don't move
    )
    
    return Deterministic(new_state)
end

# Move robot based on action
function move_robot(pomdp::MOSPOMDP, robot_pose::MOSPos, action::Int, state::MOSState)
    x, y, theta = robot_pose
    
    # Compute new position based on action
    new_x, new_y = x, y
    new_theta = theta
    
    if action == MOVE_EAST
        new_x = x + 1
        new_theta = 0
    elseif action == MOVE_WEST
        new_x = x - 1
        new_theta = 2
    elseif action == MOVE_NORTH
        new_y = y - 1
        new_theta = 3
    elseif action == MOVE_SOUTH
        new_y = y + 1
        new_theta = 1
    end
    
    # Check if new position is valid
    new_pos_2d = MOSPos2D(new_x, new_y)
    if is_valid_position(pomdp, new_pos_2d, state)
        return MOSPos(new_x, new_y, new_theta)
    else
        # Can't move - stay in place but update orientation
        return MOSPos(x, y, new_theta)
    end
end

# Check if a position is valid (within bounds and not occupied by obstacle)
function is_valid_position(pomdp::MOSPOMDP, pos::MOSPos2D, state::MOSState)
    # Check bounds
    if pos[1] < 1 || pos[1] > pomdp.map_size[1] ||
       pos[2] < 1 || pos[2] > pomdp.map_size[2]
        return false
    end
    
    # Check obstacles
    for obs in state.obstacle_states
        if obs.pose == pos
            return false
        end
    end
    
    return true
end

# For compatibility with different transition function signatures
function POMDPs.transition(pomdp::MOSPOMDP{K}, s::MOSState{K}, a::Int, sp::MOSState{K}) where K
    # This signature is used by some solvers
    dist = transition(pomdp, s, a)
    # Check if sp is in the support of the distribution
    if sp in support(dist)
        return pdf(dist, sp)
    else
        return 0.0
    end
end