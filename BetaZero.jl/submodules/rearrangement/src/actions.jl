# ============================================================================
# src/actions.jl - Improved Action Space with Smart Filtering
# ============================================================================

# Import action constants from MultiObjectSearch
# MOVE_EAST = 1, MOVE_WEST = 2, MOVE_NORTH = 3, MOVE_SOUTH = 4, LOOK = 5
# are already defined in MultiObjectSearch and imported by Rearrangement module
using ParticleFilters
# Additional action constants for rearrangement
const ROTATE_LEFT = 6
const ROTATE_RIGHT = 7
const PICK = 8

# PLACE actions start at 9
PLACE_ACTION(i::Int) = 8 + i

export ROTATE_LEFT, ROTATE_RIGHT, PICK, PLACE_ACTION

"""
Get all possible actions for the POMDP (unfiltered).
"""
function POMDPs.actions(pomdp::RearrangePOMDP{K}) where K
    if pomdp.sensor_type == :proximity
        # Omnidirectional: no rotation actions
        return vcat(1:5, 8, [PLACE_ACTION(i) for i in 1:pomdp.max_capacity])
    else
        # Directional: include rotation
        return vcat(1:8, [PLACE_ACTION(i) for i in 1:pomdp.max_capacity])
    end
end

"""
Get valid actions given current state/belief - filters out actions that would fail.
This is crucial for POMCP efficiency!
"""
function POMDPs.actions(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}) where K
    valid_actions = Int[]
    
    # Movement actions - always valid (may not move if blocked, but that's ok)
    push!(valid_actions, MOVE_NORTH, MOVE_SOUTH, MOVE_EAST, MOVE_WEST)
    
    # Look action - always valid
    push!(valid_actions, LOOK)
    
    # Rotation actions - only for directional sensors
    if pomdp.sensor_type != :proximity
        push!(valid_actions, ROTATE_LEFT, ROTATE_RIGHT)
    end
    
    # PICK action - only if conditions are met
    if should_attempt_pick(pomdp, s)
        push!(valid_actions, PICK)
    end
    
    # PLACE actions - only for held objects and valid positions
    for (slot, obj_id) in enumerate(s.robot_state.held_objects)
        if should_attempt_place(pomdp, s, slot)
            push!(valid_actions, PLACE_ACTION(slot))
        end
    end
    
    return valid_actions
end

"""
Get valid actions for belief-based planning (uses most likely state).
"""
function POMDPs.actions(pomdp::RearrangePOMDP{K}, b::ParticleFilters.ParticleCollection{RearrangeState{K}}) where K
    # Use most likely particle or mean belief
    particles_vec = particles(b)
    if isempty(particles_vec)
        return actions(pomdp)  # Return all actions if no particles
    end
    
    # Find most common state (mode of particle distribution)
    state_counts = Dict{RearrangeState{K}, Int}()
    for p in particles_vec
        state_counts[p] = get(state_counts, p, 0) + 1
    end
    most_likely_state = argmax(state_counts)
    
    return actions(pomdp, most_likely_state)
end

"""
Check if PICK action should be attempted based on current state.
"""
function should_attempt_pick(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}) where K
    # Check capacity
    if length(s.robot_state.held_objects) >= pomdp.max_capacity
        return false
    end
    
    robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
    
    # Check if any object is pickable
    for obj in s.object_states
        # Skip if already held
        if obj.objid in s.robot_state.held_objects
            continue
        end
        
        # Check distance
        dist = abs(obj.pose[1] - robot_pos[1]) + abs(obj.pose[2] - robot_pos[2])
        
        # Object must be adjacent (not at same position!)
        if dist != 1
            continue
        end
        
        # For directional sensors, check if object is in FOV
        if pomdp.sensor_type != :proximity && !in_fov_simple(pomdp, s.robot_state, obj.pose)
            continue
        end
        
        return true  # Found at least one pickable object
    end
    
    return false
end

"""
Check if PLACE action should be attempted for a specific slot.
"""
function should_attempt_place(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}, slot::Int) where K
    # Check if slot has object
    if slot > length(s.robot_state.held_objects)
        return false
    end
    
    x, y, θ = s.robot_state.pose
    
    # Compute target cell (1 cell in facing direction)
    dx, dy = 0, 0
    if θ == 0  # East
        dx = 1
    elseif θ == 1  # South
        dy = 1
    elseif θ == 2  # West
        dx = -1
    else  # North (θ == 3)
        dy = -1
    end
    
    target_pos = MOSPos2D(x + dx, y + dy)
    
    # Check bounds
    if target_pos[1] < 1 || target_pos[1] > pomdp.map_size[1] ||
       target_pos[2] < 1 || target_pos[2] > pomdp.map_size[2]
        return false
    end
    
    # Check for obstacles
    for obs in s.obstacle_states
        if obs.pose == target_pos
            return false
        end
    end
    
    # Check for other objects (excluding held ones)
    # Note: held objects are at robot position, not at target
    for obj in s.object_states
        # Skip held objects completely - they're with the robot
        if obj.objid in s.robot_state.held_objects
            continue
        end
        # Check if any non-held object is at target position
        if obj.pose == target_pos
            return false
        end
    end
    
    return true
end

"""
Simplified FOV check for action filtering.
"""
function in_fov_simple(pomdp::RearrangePOMDP, robot_state::RearrangeRobotState, target_pos::MOSPos2D)
    robot_pos = MOSPos2D(robot_state.pose[1], robot_state.pose[2])
    
    # Check adjacent positions based on orientation
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    θ = robot_state.pose[3]
    
    # Simple cardinal direction check
    if θ == 0 && dx == 1 && dy == 0  # East
        return true
    elseif θ == 1 && dx == 0 && dy == 1  # South
        return true
    elseif θ == 2 && dx == -1 && dy == 0  # West
        return true
    elseif θ == 3 && dx == 0 && dy == -1  # North
        return true
    end
    
    return false
end

"""
Get action name for debugging.
"""
function action_name(a::Int, max_capacity::Int)
    if a == MOVE_NORTH
        return "MOVE_NORTH"
    elseif a == MOVE_SOUTH
        return "MOVE_SOUTH"
    elseif a == MOVE_EAST
        return "MOVE_EAST"
    elseif a == MOVE_WEST
        return "MOVE_WEST"
    elseif a == LOOK
        return "LOOK"
    elseif a == ROTATE_LEFT
        return "ROTATE_LEFT"
    elseif a == ROTATE_RIGHT
        return "ROTATE_RIGHT"
    elseif a == PICK
        return "PICK"
    elseif a >= 9 && a <= 8 + max_capacity
        return "PLACE_$(a - 8)"
    else
        return "UNKNOWN"
    end
end

"""
Get action cost for planning.
"""
function action_cost(pomdp::RearrangePOMDP, a::Int)
    if a in [MOVE_NORTH, MOVE_SOUTH, MOVE_EAST, MOVE_WEST]
        return pomdp.move_cost
    elseif a in [ROTATE_LEFT, ROTATE_RIGHT]
        return pomdp.rotate_cost
    elseif a == LOOK
        return pomdp.look_cost
    elseif a == PICK
        return pomdp.pick_cost
    elseif a >= 9 && a <= 8 + pomdp.max_capacity
        return pomdp.place_cost
    else
        return 0.0
    end
end