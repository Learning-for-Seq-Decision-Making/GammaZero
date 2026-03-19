# ============================================================================
# src/visualization.jl - Visualization
# ============================================================================

function POMDPTools.render(pomdp::RearrangePOMDP{K}, step; 
                           viz_sensor_range=true) where K
    nx, ny = pomdp.map_size[1], pomdp.map_size[2]
    cells = []
    
    # Draw grid cells
    for x in 1:nx, y in 1:ny
        ctx = cell_ctx((x, y), (nx, ny))
        cell = compose(ctx, rectangle(), fill("white"), stroke("gray"))
        push!(cells, cell)
    end
    grid = compose(context(), linewidth(0.5mm), cells...)
    outline = compose(context(), linewidth(1mm), rectangle(), stroke("black"))
    
    # Get current state
    s = get(step, :s, nothing)
    
    if s === nothing
        return compose(context(), grid, outline)
    end
    
    # Draw goal positions (faded green)
    goal_graphics = []
    for obj in pomdp.target_objects
        ctx = cell_ctx((obj.goal_pose[1], obj.goal_pose[2]), (nx, ny))
        goal = compose(ctx, rectangle(), fill("lightgreen"), fillopacity(0.3), stroke("green"))
        push!(goal_graphics, goal)
    end
    goals_layer = compose(context(), goal_graphics...)
    
    # Draw obstacles
    obstacle_graphics = []
    for obs in pomdp.obstacles
        ctx = cell_ctx((obs.pose[1], obs.pose[2]), (nx, ny))
        obstacle = compose(ctx, rectangle(), fill("gray"), stroke("black"))
        push!(obstacle_graphics, obstacle)
    end
    obstacles_layer = compose(context(), obstacle_graphics...)
    
    # Draw objects (not held)
    object_graphics = []
    for obj in s.object_states
        if !(obj.objid in s.robot_state.held_objects)
            ctx = cell_ctx((obj.pose[1], obj.pose[2]), (nx, ny))
            if obj.pose == obj.goal_pose
                # At goal - green
                object = compose(ctx, circle(0.5, 0.5, 0.3), fill("green"), stroke("darkgreen"))
            else
                # Not at goal - orange
                object = compose(ctx, circle(0.5, 0.5, 0.3), fill("orange"), stroke("darkorange"))
            end
            push!(object_graphics, object)
        end
    end
    objects_layer = compose(context(), object_graphics...)
    
    # Draw robot
    robot_pose = s.robot_state.pose
    robot_ctx = cell_ctx((robot_pose[1], robot_pose[2]), (nx, ny))
    
    # Triangle pointing in orientation
    triangle_points = if robot_pose[3] == 0  # East
        [(0.7, 0.5), (0.3, 0.3), (0.3, 0.7)]
    elseif robot_pose[3] == 1  # South
        [(0.5, 0.7), (0.3, 0.3), (0.7, 0.3)]
    elseif robot_pose[3] == 2  # West
        [(0.3, 0.5), (0.7, 0.3), (0.7, 0.7)]
    else  # North
        [(0.5, 0.3), (0.3, 0.7), (0.7, 0.7)]
    end
    
    robot_shape = compose(robot_ctx, polygon(triangle_points), fill("blue"), stroke("darkblue"))
    
    # Draw held objects as small yellow circles on robot
    held_graphics = []
    for (i, held_id) in enumerate(s.robot_state.held_objects)
        offset = 0.1 * i
        held = compose(robot_ctx, circle(0.5 + offset, 0.5, 0.1), fill("yellow"), stroke("gold"))
        push!(held_graphics, held)
    end
    held_layer = compose(context(), held_graphics...)
    
    # Compose all layers
    return compose(
        context(),
        grid,
        goals_layer,
        obstacles_layer,
        objects_layer,
        robot_shape,
        held_layer,
        outline
    )
end

function cell_ctx(xy, size)
    nx, ny = size
    x, y = xy
    return context((x - 1) / nx, (ny - y) / ny, 1 / nx, 1 / ny)
end