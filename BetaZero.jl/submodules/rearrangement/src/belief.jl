# ============================================================================
# src/belief.jl - Belief Management
# ============================================================================

function initialize_belief(pomdp::RearrangePOMDP{K}) where K
    robot_state = pomdp.robot_init_state
    
    object_beliefs = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        uniform_dist = Dict{MOSPos2D, Float64}()
        
        # Uniform over all non-obstacle positions
        for x in 1:pomdp.map_size[1]
            for y in 1:pomdp.map_size[2]
                pos = MOSPos2D(x, y)
                
                # Check if not an obstacle
                is_obstacle = false
                for obs in pomdp.obstacles
                    if obs.pose == pos
                        is_obstacle = true
                        break
                    end
                end
                
                if !is_obstacle
                    uniform_dist[pos] = 1.0
                end
            end
        end
        
        # Normalize
        total = sum(values(uniform_dist))
        for pos in keys(uniform_dist)
            uniform_dist[pos] /= total
        end
        
        object_beliefs[obj.objid] = uniform_dist
    end
    
    return RearrangeBelief{K}(robot_state, object_beliefs)
end

function update_belief(pomdp::RearrangePOMDP{K}, b::RearrangeBelief{K}, 
                      a::Int, o::RearrangeObservation, sp::RearrangeState{K}) where K
    # Update robot state (fully observable)
    new_robot_state = sp.robot_state
    
    new_object_beliefs = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        if obj.objid in sp.robot_state.held_objects
            # Held object - deterministic at robot position
            robot_pos = MOSPos2D(sp.robot_state.pose[1], sp.robot_state.pose[2])
            new_object_beliefs[obj.objid] = Dict(robot_pos => 1.0)
        elseif a == LOOK && haskey(o.objposes, obj.objid)
            obs_pos = o.objposes[obj.objid]
            if obs_pos !== nothing
                # Detected
                new_object_beliefs[obj.objid] = update_belief_detected(
                    pomdp, b.object_beliefs[obj.objid], new_robot_state, obs_pos
                )
            else
                # Not detected
                new_object_beliefs[obj.objid] = update_belief_not_detected(
                    pomdp, b.object_beliefs[obj.objid], new_robot_state
                )
            end
        elseif a == PICK && obj.objid in sp.robot_state.held_objects && 
               !(obj.objid in b.robot_state.held_objects)
            # Just picked - deterministic at robot
            robot_pos = MOSPos2D(sp.robot_state.pose[1], sp.robot_state.pose[2])
            new_object_beliefs[obj.objid] = Dict(robot_pos => 1.0)
        elseif a >= 9 && a <= 8 + pomdp.max_capacity
            # Place action
            slot = a - 8
            if slot <= length(b.robot_state.held_objects) && 
               b.robot_state.held_objects[slot] == obj.objid
                # Was placed - find where
                for obj_state in sp.object_states
                    if obj_state.objid == obj.objid
                        new_object_beliefs[obj.objid] = Dict(obj_state.pose => 1.0)
                        break
                    end
                end
            else
                new_object_beliefs[obj.objid] = b.object_beliefs[obj.objid]
            end
        else
            # No change
            new_object_beliefs[obj.objid] = b.object_beliefs[obj.objid]
        end
    end
    
    return RearrangeBelief{K}(new_robot_state, new_object_beliefs)
end

function update_belief_detected(pomdp::RearrangePOMDP, old_belief::Dict{MOSPos2D, Float64},
                               robot_state::RearrangeRobotState, detected_pos::MOSPos2D)
    new_belief = Dict{MOSPos2D, Float64}()
    
    for (pos, prior_prob) in old_belief
        in_range = check_in_sensor_range(pomdp, robot_state.pose, pos)
        
        # Simple sensor model parameters
        α = in_range ? pomdp.epsilon : (1.0 - pomdp.epsilon) / 2.0
        β = (1.0 - pomdp.epsilon) / 2.0
        
        # Likelihood of detecting at detected_pos given true position is pos
        if pos == detected_pos
            likelihood = α + β / length(old_belief)
        else
            likelihood = β / length(old_belief)
        end
        
        new_belief[pos] = prior_prob * likelihood
    end
    
    # Normalize
    total = sum(values(new_belief))
    if total > 0
        for pos in keys(new_belief)
            new_belief[pos] /= total
        end
    else
        new_belief = old_belief
    end
    
    return new_belief
end

function update_belief_not_detected(pomdp::RearrangePOMDP, old_belief::Dict{MOSPos2D, Float64},
                                   robot_state::RearrangeRobotState)
    new_belief = Dict{MOSPos2D, Float64}()
    
    for (pos, prior_prob) in old_belief
        in_range = check_in_sensor_range(pomdp, robot_state.pose, pos)
        
        # Likelihood of NULL observation
        likelihood = in_range ? (1.0 - pomdp.epsilon) : pomdp.epsilon
        
        new_belief[pos] = prior_prob * likelihood
    end
    
    # Normalize
    total = sum(values(new_belief))
    if total > 0
        for pos in keys(new_belief)
            new_belief[pos] /= total
        end
    else
        new_belief = old_belief
    end
    
    return new_belief
end