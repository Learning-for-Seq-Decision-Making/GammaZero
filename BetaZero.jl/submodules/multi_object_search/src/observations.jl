# Fixed Observation model for MultiObjectSearch

using LinearAlgebra
using Random

# Export observation-related functions
export in_sensor_range, compute_obs_probability, compute_sensor_params

# For SARSOP, we need to enumerate ALL possible observations
# For K objects, each can be:
# - Not in observation
# - Observed at one of the valid positions
# For simplicity with SARSOP, let's use a minimal observation space:
# - Empty observation (nothing detected)
# - One observation per target object (detected at its true location)

function POMDPs.observations(pomdp::MOSPOMDP{K}) where K
    return ObservationIterator(pomdp)
end

struct ObservationIterator{K}
    pomdp::MOSPOMDP{K}
    n_obs::Int
    
    function ObservationIterator(pomdp::MOSPOMDP{K}) where K
        # Observation space:
        # 1. Empty observation (nothing detected)
        # 2-K+1. Each object detected individually
        # For simplicity, we limit to K+1 observations
        # In full implementation, would be 2^K for all combinations
        n = K + 1
        new{K}(pomdp, n)
    end
end

function Base.length(iter::ObservationIterator)
    return iter.n_obs
end

function Base.iterate(iter::ObservationIterator{K}, idx::Int=1) where K
    # Check bounds first
    if idx > iter.n_obs
        return nothing
    end
    
    # Generate observation based on index
    if idx == 1
        # Empty observation (index 1)
        obs = MOSObservation()
    else
        # Object detection observation (index 2 to K+1)
        obj_idx = idx - 1  # obj_idx goes from 1 to K
        obj = iter.pomdp.target_objects[obj_idx]
        obs_dict = Dict{Int, Union{Nothing, MOSPos2D}}()
        obs_dict[obj.objid] = obj.pose
        obs = MOSObservation(obs_dict)
    end
    
    return (obs, idx + 1)
end

# Proper observation indexing
function POMDPs.obsindex(pomdp::MOSPOMDP{K}, o::MOSObservation) where K
    if isempty(o.objposes)
        return 1  # Empty observation
    end
    
    # Find which object is observed
    for (objid, pose) in o.objposes
        if pose !== nothing
            return objid + 1  # Object i gets index i+1
        end
    end
    
    return 1  # Default to empty
end

#POMDPs.n_observations(pomdp::MOSPOMDP) = length(observations(pomdp))

function POMDPs.observation(pomdp::MOSPOMDP{K}, a::Int, sp::MOSState{K}) where K
    if a != LOOK
        return Deterministic(MOSObservation())
    end

    robot_pos = robot_position_2d(sp)
    obs_dict = Dict{Int, Union{Nothing, MOSPos2D}}()
    
    # CRITICAL: Include ALL unfound objects in observation!
    for obj in pomdp.target_objects  # ← Use pomdp.target_objects, not sp.object_states
        if !is_object_found(sp, obj.objid)
            distance = norm(robot_pos - obj.pose)
            
            if distance <= pomdp.sensor_range
                # In range - detected with probability epsilon
                if rand() <= pomdp.epsilon
                    obs_dict[obj.objid] = obj.pose
                else
                    obs_dict[obj.objid] = nothing  # False negative
                end
            else
                # Not in range - NULL observation
                obs_dict[obj.objid] = nothing
            end
        end
    end
    
    return Deterministic(MOSObservation(obs_dict))
end

# Helper function to check if object is in sensor range
function in_sensor_range(pomdp::MOSPOMDP, robot_pose::MOSPos, obj_pose::MOSPos2D)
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
        robot_angle = robot_pose[3] * π/2
        angle_diff = abs(angle_to_obj - robot_angle)
        angle_diff = min(angle_diff, 2π - angle_diff)
        
        return angle_diff <= pomdp.sensor_fov / 2
    end
    
    return false
end

# Compute observation probability
function compute_obs_probability(pomdp::MOSPOMDP, obs::MOSObservation, sp::MOSState, a::Int)
    if a != LOOK
        return isempty(obs.objposes) ? 1.0 : 0.0
    end
    
    prob = 1.0
    robot_pos = sp.robot_state.pose
    
    for obj in sp.object_states
        if is_object_found(sp, obj.objid)
            if haskey(obs.objposes, obj.objid) && obs.objposes[obj.objid] !== nothing
                return 0.0
            end
            continue
        end
        
        in_range = in_sensor_range(pomdp, robot_pos, obj.pose)
        alpha, beta, gamma = compute_sensor_params(pomdp, in_range)
        
        if haskey(obs.objposes, obj.objid)
            obs_pose = obs.objposes[obj.objid]
            if obs_pose === nothing
                prob *= gamma
            elseif obs_pose == obj.pose
                prob *= alpha
            else
                prob *= beta / (prod(pomdp.map_size) - 1)
            end
        else
            prob *= gamma
        end
    end
    
    return prob
end

function compute_sensor_params(pomdp::MOSPOMDP, in_range::Bool)
    if in_range
        alpha = pomdp.epsilon
        beta = (1.0 - pomdp.epsilon) / 2.0
        gamma = (1.0 - pomdp.epsilon) / 2.0
    else
        alpha = (1.0 - pomdp.epsilon) / 2.0
        beta = (1.0 - pomdp.epsilon) / 2.0
        gamma = pomdp.epsilon
    end
    return alpha, beta, gamma
end

function POMDPs.pdf(pomdp::MOSPOMDP, a::Int, sp::MOSState, o::MOSObservation)
    return compute_obs_probability(pomdp, o, sp, a)
end