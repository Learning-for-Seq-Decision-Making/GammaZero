# Simplified Action space for MultiObjectSearch with boundary checking
# Robot state is fully observable - no uncertainty

using LinearAlgebra

# Export action constants and functions
export MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH, LOOK, FIND, 
       ACTION_NAMES, MOTION_ACTIONS, action_name, is_valid_action

# Action types
const MOVE_EAST = 1
const MOVE_WEST = 2
const MOVE_NORTH = 3
const MOVE_SOUTH = 4
const LOOK = 5
const FIND = 6

const ACTION_NAMES = Dict(
    MOVE_EAST => "move-east",
    MOVE_WEST => "move-west",
    MOVE_NORTH => "move-north",
    MOVE_SOUTH => "move-south",
    LOOK => "look",
    FIND => "find"
)

const MOTION_ACTIONS = [MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH]

# Default action space (all actions)
POMDPs.actions(pomdp::MOSPOMDP) = 1:6
POMDPs.actionindex(pomdp::MOSPOMDP, a::Int) = a

# State-dependent actions with boundary checking
function POMDPs.actions(pomdp::MOSPOMDP, s::MOSState)
    available_actions = Int[]
    
    # Get robot position (fully observable)
    x = s.robot_state.pose[1]
    y = s.robot_state.pose[2]
    grid_x, grid_y = pomdp.map_size
    
    # Check movement actions based on boundaries
    if x < grid_x
        push!(available_actions, MOVE_EAST)
    end
    if x > 1
        push!(available_actions, MOVE_WEST)
    end
    if y < grid_y
        push!(available_actions, MOVE_NORTH)
    end
    if y > 1
        push!(available_actions, MOVE_SOUTH)
    end
    
    # LOOK is available if we haven't just looked
    if s.robot_state.camera_direction !== :look
        push!(available_actions, LOOK)
    end
    
    # FIND is available only after LOOK
    if s.robot_state.camera_direction === :look
        # Always include FIND after LOOK (let reward handle whether it's good or bad)
        push!(available_actions, FIND)
    end
    
    # Should never be empty with proper boundary checks
    @assert !isempty(available_actions) "No available actions - this shouldn't happen!"
    
    return available_actions
end

# Belief-dependent actions - simplified since robot state is certain
function POMDPs.actions(pomdp::MOSPOMDP, b)
    # Get any particle - robot state is the same in all particles
    particles = try
        ParticleFilters.particles(b)
    catch
        nothing
    end
    
    if isnothing(particles) || isempty(particles)
        return 1:6  # Return all actions if we can't access particles
    end
    
    # Just use first particle since robot state is fully observable
    robot_state = particles[1].robot_state
    x = robot_state.pose[1]
    y = robot_state.pose[2]
    camera_state = robot_state.camera_direction
    grid_x, grid_y = pomdp.map_size
    
    available_actions = Int[]
    
    # Check movement actions based on boundaries
    if x < grid_x
        push!(available_actions, MOVE_EAST)
    end
    if x > 1
        push!(available_actions, MOVE_WEST)
    end
    if y < grid_y
        push!(available_actions, MOVE_NORTH)
    end
    if y > 1
        push!(available_actions, MOVE_SOUTH)
    end
    
    # LOOK is available if we haven't just looked
    if camera_state !== :look
        push!(available_actions, LOOK)
    end
    
    # FIND is available only after LOOK
    if camera_state === :look
        # Check if any particle has unfound objects potentially in sensor range
        # This helps with action selection but isn't strictly necessary
        has_potential_target = false
        robot_pos = MOSPos2D(x, y)
        
        # Sample a few particles to check if targets might be in range
        for (i, p) in enumerate(particles)
            if i > 100  # Check at most 100 particles
                break
            end
            
            for obj in p.object_states
                if obj.objid ∉ robot_state.objects_found
                    dist = manhattan_distance(robot_pos, obj.pose)
                    if dist <= pomdp.sensor_range
                        has_potential_target = true
                        break
                    end
                end
            end
            
            if has_potential_target
                break
            end
        end
        
        # Only add FIND if there's a reasonable chance of success
        # This helps avoid obvious -1000 penalties
        if has_potential_target
            push!(available_actions, FIND)
        else
            # If no targets likely in range, don't offer FIND
            # This prevents wasting actions on guaranteed failures
        end
    end
    
    # Should always have at least movement options
    @assert !isempty(available_actions) "No available actions in belief!"
    
    return available_actions
end

# Check if an action is valid in a given state
function is_valid_action(pomdp::MOSPOMDP, s::MOSState, a::Int)
    return a in actions(pomdp, s)
end

# Get action name for display
function action_name(a::Int)
    return get(ACTION_NAMES, a, "unknown")
end

# Helper function for manhattan distance
function manhattan_distance(pos1::MOSPos2D, pos2::MOSPos2D)
    return abs(pos1[1] - pos2[1]) + abs(pos1[2] - pos2[2])
end
