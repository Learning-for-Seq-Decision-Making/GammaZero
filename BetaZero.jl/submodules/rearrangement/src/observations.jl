# ============================================================================
# src/observations.jl - Observation Model
# ============================================================================

# Wrapper function to use MOS's in_sensor_range with RearrangePOMDP
function check_in_sensor_range(pomdp::RearrangePOMDP, robot_pose::MOSPos, obj_pose::MOSPos2D)
    # Create a temporary MOSPOMDP with matching sensor parameters
    # This is a workaround to reuse the MOS function
    robot_2d = MOSPos2D(robot_pose[1], robot_pose[2])
    distance = norm(robot_2d - obj_pose)
    
    if pomdp.sensor_type == :proximity
        return distance <= pomdp.sensor_range
    elseif pomdp.sensor_type == :laser
        if distance > pomdp.sensor_range
            return false
        end
        
        # Check FOV
        dx = obj_pose[1] - robot_2d[1]
        dy = obj_pose[2] - robot_2d[2]
        angle_to_obj = atan(dy, dx)
        robot_angle = robot_pose[3] * (2π / pomdp.n_orientations)
        angle_diff = abs(angle_to_obj - robot_angle)
        angle_diff = min(angle_diff, 2π - angle_diff)
        
        return angle_diff <= pomdp.sensor_fov / 2
    end
    
    return false
end

function POMDPs.observation(pomdp::RearrangePOMDP{K}, a::Int, sp::RearrangeState{K}) where K
    if a != LOOK
        return Deterministic(RearrangeObservation())
    end
    
    robot_pos = MOSPos2D(sp.robot_state.pose[1], sp.robot_state.pose[2])
    obs_dict = Dict{Int, Union{Nothing, MOSPos2D}}()
    
    for obj in sp.object_states
        # Skip held objects
        if obj.objid in sp.robot_state.held_objects
            continue
        end
        
        # Skip objects at goals
        if obj.pose == obj.goal_pose
            continue
        end
        
        # Check if in range
        if !check_in_sensor_range(pomdp, sp.robot_state.pose, obj.pose)
            obs_dict[obj.objid] = nothing
            continue
        end
        
        # Check if in FOV
        if !in_fov(pomdp, sp.robot_state, obj.pose)
            obs_dict[obj.objid] = nothing
            continue
        end
        
        # Object in range and FOV - detect with probability epsilon
        if rand() < pomdp.epsilon
            obs_dict[obj.objid] = obj.pose
        else
            obs_dict[obj.objid] = nothing
        end
    end
    
    return Deterministic(RearrangeObservation(obs_dict))
end