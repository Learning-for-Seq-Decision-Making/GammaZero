# ============================================================================
# src/transition.jl - Improved State Transitions (No Camera Dependency)
# ============================================================================

function POMDPs.transition(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}, a::Int) where K
    if isterminal(pomdp, s)
        return Deterministic(s)
    end
    
    new_state = s  # Default to no change
    
    if a in [MOVE_NORTH, MOVE_SOUTH, MOVE_EAST, MOVE_WEST]
        new_state = handle_movement(pomdp, s, a)
    elseif a in [ROTATE_LEFT, ROTATE_RIGHT]
        new_state = handle_rotation(pomdp, s, a)
    elseif a == LOOK
        # Look action - set camera direction for observations
        new_robot = RearrangeRobotState(
            s.robot_state.robot_id,
            s.robot_state.pose,
            s.robot_state.held_objects,
            :look  # Set camera to look mode for observation
        )
        new_state = RearrangeState(new_robot, s.object_states, s.obstacle_states)
    elseif a == PICK
        new_state = handle_pick(pomdp, s)
    elseif a >= 9 && a <= 8 + pomdp.max_capacity
        slot = a - 8
        new_state = handle_place(pomdp, s, slot)
    end
    
    return Deterministic(new_state)
end

function handle_movement(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}, a::Int) where K
    x, y, θ = s.robot_state.pose
    
    # Compute new position
    new_x, new_y = x, y
    new_θ = θ
    
    if a == MOVE_NORTH
        new_y = new_y - 1  # North is -y direction
        new_θ = 3  # North orientation
    elseif a == MOVE_SOUTH
        new_y = new_y + 1  # South is +y direction  
        new_θ = 1  # South orientation
    elseif a == MOVE_EAST
        new_x = new_x + 1
        new_θ = 0  # East orientation
    elseif a == MOVE_WEST
        new_x = new_x - 1
        new_θ = 2  # West orientation
    end
    
    # Check if new position is valid (only obstacles block)
    new_pos_2d = MOSPos2D(new_x, new_y)
    if is_valid_position(pomdp, new_pos_2d, s)
        new_pose = MOSPos(new_x, new_y, new_θ)
    else
        # Blocked - stay in place but update orientation
        new_pose = MOSPos(x, y, new_θ)
    end
    
    # Create new robot state (clear camera after movement)
    new_robot = RearrangeRobotState(
        s.robot_state.robot_id,
        new_pose,
        s.robot_state.held_objects,
        nothing  # Clear camera after movement
    )
    
    # Update held object positions to follow robot
    new_objects = SVector{K}([
        if obj.objid in s.robot_state.held_objects
            RearrangeObjectState(obj.objid, obj.objclass, 
                                MOSPos2D(new_pose[1], new_pose[2]), obj.goal_pose)
        else
            obj
        end
        for obj in s.object_states
    ]...)
    
    return RearrangeState(new_robot, new_objects, s.obstacle_states)
end

function handle_rotation(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}, a::Int) where K
    x, y, θ = s.robot_state.pose
    
    # Compute new orientation
    if a == ROTATE_LEFT
        new_θ = mod(θ - 1, pomdp.n_orientations)
    else  # ROTATE_RIGHT
        new_θ = mod(θ + 1, pomdp.n_orientations)
    end
    
    new_robot = RearrangeRobotState(
        s.robot_state.robot_id,
        MOSPos(x, y, new_θ),
        s.robot_state.held_objects,
        nothing  # Clear camera after rotation
    )
    
    return RearrangeState(new_robot, s.object_states, s.obstacle_states)
end

function handle_pick(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}) where K
    # Check capacity
    if length(s.robot_state.held_objects) >= pomdp.max_capacity
        return s  # Cannot pick - at capacity
    end
    
    # REMOVED: Camera requirement check
    # Now we can pick without looking first!
    
    # Find pickable objects
    pickable = find_pickable_objects(pomdp, s)
    
    if isempty(pickable)
        return s  # Nothing to pick
    end
    
    # Pick closest object
    robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
    closest_obj = pickable[1]
    min_dist = norm(closest_obj.pose - robot_pos)
    
    for obj in pickable[2:end]
        dist = norm(obj.pose - robot_pos)
        if dist < min_dist
            min_dist = dist
            closest_obj = obj
        end
    end
    
    # Add to held objects
    new_held = vcat(s.robot_state.held_objects, [closest_obj.objid])
    new_robot = RearrangeRobotState(
        s.robot_state.robot_id,
        s.robot_state.pose,
        new_held,
        nothing  # Clear camera
    )
    
    # Update object position to robot's position
    new_objects = SVector{K}([
        if obj.objid == closest_obj.objid
            RearrangeObjectState(obj.objid, obj.objclass, robot_pos, obj.goal_pose)
        else
            obj
        end
        for obj in s.object_states
    ]...)
    
    return RearrangeState(new_robot, new_objects, s.obstacle_states)
end

function handle_place(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}, slot::Int) where K
    # Check if slot has object
    if slot > length(s.robot_state.held_objects)
        return s  # No object in slot
    end
    
    # REMOVED: Camera requirement check
    # Now we can place without looking first!
    
    obj_id = s.robot_state.held_objects[slot]
    
    # Find placement cell
    placement_pos = find_placement_cell(pomdp, s)
    
    if placement_pos === nothing
        return s  # No valid placement
    end
    
    # Remove from held objects
    new_held = deleteat!(copy(s.robot_state.held_objects), slot)
    new_robot = RearrangeRobotState(
        s.robot_state.robot_id,
        s.robot_state.pose,
        new_held,
        nothing  # Clear camera
    )
    
    # Update object position
    new_objects = SVector{K}([
        if obj.objid == obj_id
            RearrangeObjectState(obj.objid, obj.objclass, placement_pos, obj.goal_pose)
        else
            obj
        end
        for obj in s.object_states
    ]...)
    
    return RearrangeState(new_robot, new_objects, s.obstacle_states)
end

function find_pickable_objects(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}) where K
    pickable = RearrangeObjectState[]
    robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
    
    for obj in s.object_states
        # Skip if already held
        if obj.objid in s.robot_state.held_objects
            continue
        end
        
        # Check range (must be adjacent, not at same position)
        dist = abs(obj.pose[1] - robot_pos[1]) + abs(obj.pose[2] - robot_pos[2])
        if dist != 1  # Must be exactly 1 cell away
            continue
        end
        
        # For directional sensors, check FOV
        if pomdp.sensor_type != :proximity && !in_fov(pomdp, s.robot_state, obj.pose)
            continue
        end
        
        push!(pickable, obj)
    end
    
    return pickable
end

function find_placement_cell(pomdp::RearrangePOMDP{K}, s::RearrangeState{K}) where K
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
    
    # Check if valid placement
    if !is_valid_placement(pomdp, target_pos, s)
        return nothing
    end
    
    return target_pos
end

function is_valid_position(pomdp::RearrangePOMDP, pos::MOSPos2D, state::RearrangeState)
    # Check bounds
    if pos[1] < 1 || pos[1] > pomdp.map_size[1] ||
       pos[2] < 1 || pos[2] > pomdp.map_size[2]
        return false
    end
    
    # Check obstacles (only obstacles block movement)
    for obs in state.obstacle_states
        if obs.pose == pos
            return false
        end
    end
    
    return true
end

function is_valid_placement(pomdp::RearrangePOMDP, pos::MOSPos2D, state::RearrangeState)
    # Check bounds first
    if !is_valid_position(pomdp, pos, state)
        return false
    end
    
    # Check no other object at position (excluding held objects)
    for obj in state.object_states
        if obj.pose == pos && !(obj.objid in state.robot_state.held_objects)
            return false  # Another object already there
        end
    end
    
    return true
end

function in_fov(pomdp::RearrangePOMDP, robot_state::RearrangeRobotState, target_pos::MOSPos2D)
    robot_pos = MOSPos2D(robot_state.pose[1], robot_state.pose[2])
    
    # Robot's own cell is NOT in FOV
    if robot_pos == target_pos
        return false
    end
    
    if pomdp.sensor_type == :proximity
        return true  # Omnidirectional
    end
    
    # For simplicity, use cardinal direction check for laser
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    θ = robot_state.pose[3]
    
    # Check if target is in the direction robot is facing
    if θ == 0 && dx > 0 && abs(dy) <= dx  # East
        return true
    elseif θ == 1 && dy > 0 && abs(dx) <= dy  # South
        return true
    elseif θ == 2 && dx < 0 && abs(dy) <= -dx  # West
        return true
    elseif θ == 3 && dy < 0 && abs(dx) <= -dy  # North
        return true
    end
    
    return false
end