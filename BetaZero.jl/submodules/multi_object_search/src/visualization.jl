# Visualization for MultiObjectSearch

using Compose
using LinearAlgebra

# Export visualization functions
export show_state

function POMDPTools.render(pomdp::MOSPOMDP{K}, step;
    viz_sensor_range=true,
    viz_belief=false
) where K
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
    
    # Get current state if available
    s = get(step, :s, nothing)
    
    # Draw obstacles
    obstacles_graphics = []
    for obs in pomdp.obstacles
        ctx = cell_ctx((obs.pose[1], obs.pose[2]), (nx, ny))
        obstacle = compose(ctx, rectangle(), fill("gray"), stroke("black"))
        push!(obstacles_graphics, obstacle)
    end
    obstacles_layer = compose(context(), obstacles_graphics...)
    
    # Draw targets
    targets_graphics = []
    for obj in pomdp.target_objects
        ctx = cell_ctx((obj.pose[1], obj.pose[2]), (nx, ny))
        if s !== nothing && is_object_found(s, obj.objid)
            # Found target - green
            target = compose(ctx, circle(0.5, 0.5, 0.3), fill("green"), stroke("darkgreen"))
        else
            # Unfound target - orange
            target = compose(ctx, circle(0.5, 0.5, 0.3), fill("orange"), stroke("darkorange"))
        end
        push!(targets_graphics, target)
    end
    targets_layer = compose(context(), targets_graphics...)
    
    # Draw robot and sensor range
    robot_layer = nothing
    sensor_layer = nothing
    if s !== nothing
        robot_pose = s.robot_state.pose
        if robot_pose[1] > 0  # Not in terminal state
            ctx = cell_ctx((robot_pose[1], robot_pose[2]), (nx, ny))
            
            # Draw robot as a triangle pointing in its orientation
            robot = render_robot(ctx, robot_pose[3])
            robot_layer = robot
            
            # Draw sensor range if looking
            if viz_sensor_range && s.robot_state.camera_direction === :look
                sensor_ctx = cell_ctx((robot_pose[1], robot_pose[2]), (nx, ny))
                sensor = render_sensor_range(sensor_ctx, pomdp.sensor_range, pomdp.sensor_type)
                sensor_layer = sensor
            end
        end
    end
    
    # Draw action text
    action_text_layer = nothing
    if get(step, :a, nothing) !== nothing
        action_text_layer = render_action_text(pomdp, step)
    end
    
    # Compose all layers
    return compose(
        context(),
        grid,
        obstacles_layer,
        targets_layer,
        sensor_layer === nothing ? nothing : sensor_layer,
        robot_layer === nothing ? nothing : robot_layer,
        action_text_layer === nothing ? nothing : action_text_layer,
        outline
    )
end

function cell_ctx(xy, size)
    nx, ny = size
    x, y = xy
    return context((x - 1) / nx, (ny - y) / ny, 1 / nx, 1 / ny)
end

function render_robot(ctx, orientation)
    # Triangle pointing in direction of orientation
    # Orientation: 0=East, 1=South, 2=West, 3=North
    triangle_points = if orientation == 0  # East
        [(0.7, 0.5), (0.3, 0.3), (0.3, 0.7)]
    elseif orientation == 1  # South
        [(0.5, 0.7), (0.3, 0.3), (0.7, 0.3)]
    elseif orientation == 2  # West
        [(0.3, 0.5), (0.7, 0.3), (0.7, 0.7)]
    else  # North (3)
        [(0.5, 0.3), (0.3, 0.7), (0.7, 0.7)]
    end
    
    robot_shape = compose(ctx, 
        polygon(triangle_points),
        fill("blue"), 
        stroke("darkblue")
    )
    return robot_shape
end

function render_sensor_range(ctx, range, sensor_type)
    # Scale range for visualization (grid units)
    visual_range = range / 10.0
    
    if sensor_type == :proximity
        # Circular sensor range
        return compose(ctx,
            circle(0.5, 0.5, visual_range),
            fill("lightblue"), 
            fillopacity(0.3),
            stroke("blue"),
            strokeopacity(0.5),
            linewidth(0.5mm)
        )
    else
        # Laser sensor (cone) - simplified as circle for now
        return compose(ctx,
            circle(0.5, 0.5, visual_range),
            fill("lightyellow"), 
            fillopacity(0.3),
            stroke("gold"),
            strokeopacity(0.5),
            linewidth(0.5mm)
        )
    end
end

function render_action_text(pomdp::MOSPOMDP, step)
    action_text = "No Action"
    
    if get(step, :a, nothing) !== nothing
        a = step[:a]
        action_text = action_name(a)
    end
    
    _, ny = pomdp.map_size
    ctx = context(0, 0, 1, 0.05)
    txt = compose(ctx, 
        text(0.5, 0.5, action_text, hcenter, vcenter),
        stroke("black"),
        fill("black"),
        fontsize(12pt)
    )
    return compose(ctx, rectangle(), fill("lightgray"), txt)
end

# Text-based visualization for debugging
function show_state(io::IO, pomdp::MOSPOMDP{K}, s::MOSState{K}) where K
    println(io, "Multi-Object Search State:")
    println(io, "  Robot position: (", s.robot_state.pose[1], ", ", s.robot_state.pose[2], ")")
    println(io, "  Robot orientation: ", s.robot_state.pose[3] * 90, "°")
    println(io, "  Camera active: ", s.robot_state.camera_direction !== nothing)
    println(io, "  Objects found: ", collect(s.robot_state.objects_found))
    println(io, "  Grid:")
    
    grid = fill('.', pomdp.map_size[2], pomdp.map_size[1])
    
    # Place obstacles
    for obs in pomdp.obstacles
        grid[obs.pose[2], obs.pose[1]] = 'X'
    end
    
    # Place targets
    for obj in pomdp.target_objects
        if is_object_found(s, obj.objid)
            grid[obj.pose[2], obj.pose[1]] = '✓'
        else
            grid[obj.pose[2], obj.pose[1]] = 'T'
        end
    end
    
    # Place robot
    robot_pos = s.robot_state.pose
    if robot_pos[1] > 0 && robot_pos[2] > 0
        robot_char = if s.robot_state.pose[3] == 0
            '→'
        elseif s.robot_state.pose[3] == 1
            '↓'
        elseif s.robot_state.pose[3] == 2
            '←'
        else
            '↑'
        end
        grid[robot_pos[2], robot_pos[1]] = robot_char
    end
    
    # Print grid
    for row in eachrow(grid)
        println(io, "  ", join(row, ' '))
    end
end

# Convenience function
show_state(pomdp::MOSPOMDP{K}, s::MOSState{K}) where K = show_state(stdout, pomdp, s)