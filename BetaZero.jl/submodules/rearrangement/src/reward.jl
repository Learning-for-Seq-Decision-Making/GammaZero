# ============================================================================
# src/reward.jl - Improved Reward Model with Progress Incentives  
# ============================================================================

function POMDPs.reward(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}, a::Int, 
                       sp::RearrangeState{K}) where K
    r = 0.0
    
    # Base action costs
    if a in [1, 2, 3, 4]  # MOVE actions (MOVE_NORTH, SOUTH, EAST, WEST)
        r += pomdp.move_cost
    elseif a in [6, 7]  # ROTATE_LEFT, ROTATE_RIGHT
        r += pomdp.rotate_cost
    elseif a == 5  # LOOK
        r += pomdp.look_cost
    elseif a == 8  # PICK
        r += pomdp.pick_cost
    elseif a >= 9 && a <= 8 + pomdp.max_capacity  # PLACE actions
        r += pomdp.place_cost
    end
    
    # PROGRESS REWARDS - Critical for guiding POMCP!
    
    # 1. Reward for successfully picking an object
    if a == 8  # PICK action
        # Check if pick was successful (robot now holds more objects)
        if length(sp.robot_state.held_objects) > length(s.robot_state.held_objects)
            r += 20.0  # Significant reward for successful pick
            
            # Extra reward if picked object was far from its goal
            picked_id = sp.robot_state.held_objects[end]
            for obj in s.object_states
                if obj.objid == picked_id
                    dist_to_goal = manhattan_distance(obj.pose, obj.goal_pose)
                    if dist_to_goal > 2
                        r += 5.0  # Bonus for picking distant objects
                    end
                    break
                end
            end
        end
    end
    
    # 2. Reward for being near goal while holding object
    if !isempty(sp.robot_state.held_objects)
        robot_pos = MOSPos2D(sp.robot_state.pose[1], sp.robot_state.pose[2])
        
        for obj_id in sp.robot_state.held_objects
            for obj in sp.object_states
                if obj.objid == obj_id
                    dist_to_goal = manhattan_distance(robot_pos, obj.goal_pose)
                    
                    # Distance-based shaping reward
                    if dist_to_goal == 1
                        r += 10.0  # Very close to goal
                    elseif dist_to_goal == 2
                        r += 5.0   # Close to goal
                    elseif dist_to_goal == 3
                        r += 2.0   # Somewhat close
                    end
                    
                    # Orientation reward when adjacent to goal
                    if dist_to_goal == 1 && is_facing_position(sp.robot_state, obj.goal_pose)
                        r += 5.0  # Facing the goal position
                    end
                    break
                end
            end
        end
    end
    
    # 3. Goal completion rewards (unchanged but now cumulative with progress)
    for (obj_s, obj_sp) in zip(s.object_states, sp.object_states)
        if obj_s.pose != obj_s.goal_pose && obj_sp.pose == obj_sp.goal_pose
            r += pomdp.goal_reward
            
            # Extra reward if this was a difficult placement
            dist_traveled = manhattan_distance(obj_s.pose, obj_s.goal_pose)
            if dist_traveled > 5
                r += 20.0  # Bonus for long-distance deliveries
            end
        end
    end
    
    # 4. Exploration incentive - small reward for looking in new areas
    if a == 5 && sp.robot_state.camera_direction === :look  # LOOK action
        r += 1.0  # Small reward for information gathering
    end
    
    # 5. Movement toward unplaced objects when not holding
    if isempty(sp.robot_state.held_objects) && a in [1, 2, 3, 4]  # MOVE actions
        robot_pos = MOSPos2D(sp.robot_state.pose[1], sp.robot_state.pose[2])
        
        # Find nearest unplaced object
        min_dist = typemax(Int)
        for obj in sp.object_states
            if obj.pose != obj.goal_pose && !(obj.objid in sp.robot_state.held_objects)
                dist = manhattan_distance(robot_pos, obj.pose)
                min_dist = min(min_dist, dist)
            end
        end
        
        # Small reward for getting closer to objects
        old_robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
        old_min_dist = typemax(Int)
        for obj in s.object_states
            if obj.pose != obj.goal_pose && !(obj.objid in s.robot_state.held_objects)
                dist = manhattan_distance(old_robot_pos, obj.pose)
                old_min_dist = min(old_min_dist, dist)
            end
        end
        
        if min_dist < old_min_dist
            r += 2.0  # Moved closer to an object
        end
    end
    
    # 6. Terminal bonus (unchanged)
    if isterminal(pomdp, sp)
        r += pomdp.terminal_bonus
        
        # Extra bonus for efficiency
        #if sp.robot_state.pose == s.robot_state.pose
        #    r += 50.0  # Didn't need to move after last placement
        #end
    end
    
    return r
end

"""
Helper function to calculate Manhattan distance.
"""
function manhattan_distance(p1::MOSPos2D, p2::MOSPos2D)
    return abs(p1[1] - p2[1]) + abs(p1[2] - p2[2])
end

"""
Check if robot is facing a specific position.
"""
function is_facing_position(robot_state::RearrangeRobotState, target_pos::MOSPos2D)
    x, y, θ = robot_state.pose
    robot_pos = MOSPos2D(x, y)
    
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    # Check if facing the target
    if θ == 0 && dx > 0 && dy == 0  # East
        return true
    elseif θ == 1 && dy > 0 && dx == 0  # South
        return true
    elseif θ == 2 && dx < 0 && dy == 0  # West
        return true
    elseif θ == 3 && dy < 0 && dx == 0  # North
        return true
    end
    
    return false
end

function POMDPs.isterminal(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}) where K
    # All objects at goals
    for obj in s.object_states
        if obj.pose != obj.goal_pose
            return false
        end
    end
    
    # Robot holding nothing
    return isempty(s.robot_state.held_objects)
end

POMDPs.discount(pomdp::RearrangePOMDP) = pomdp.discount_factor