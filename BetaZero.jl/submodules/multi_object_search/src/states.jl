# State space functions for MultiObjectSearch

using LinearAlgebra

# Export state-related functions
export robot_position_2d, object_position, is_object_found, all_objects_found, StateIterator

# ============================================================================
# STATE SPACE ENUMERATION AND INDEXING (for SARSOP and other discrete solvers)
# ============================================================================

# For SARSOP, we need proper enumeration of ALL states
# State space for K targets:
# - Robot position: map_size[1] * map_size[2] positions
# - Robot orientation: 4 orientations (0, 1, 2, 3)
# - Objects found: 2^K combinations (each object found or not)
# Total: map_size[1] * map_size[2] * 4 * 2^K

function POMDPs.states(pomdp::MOSPOMDP{K}) where K
    return StateIterator(pomdp)
end

#=
struct StateIterator{K}
    pomdp::MOSPOMDP{K}
    n_states::Int
    
    function StateIterator(pomdp::MOSPOMDP{K}) where K
        # Calculate total number of states
        n_positions = prod(pomdp.map_size)
        n_orientations = 4
        n_found_combinations = 2^K
        n = n_positions * n_orientations * n_found_combinations
        new{K}(pomdp, n)
    end
end

function Base.length(iter::StateIterator)
    return iter.n_states
end

function Base.iterate(iter::StateIterator{K}, state_idx::Int=1) where K
    if state_idx > iter.n_states
        return nothing
    end
    
    # Decode state_idx into state components
    # Layout: idx = x + y*nx + theta*nx*ny + found_mask*nx*ny*4
    
    nx, ny = iter.pomdp.map_size
    idx = state_idx - 1  # Convert to 0-based
    
    # Extract components
    x = mod(idx, nx) + 1
    idx = div(idx, nx)
    
    y = mod(idx, ny) + 1
    idx = div(idx, ny)
    
    theta = mod(idx, 4)
    idx = div(idx, 4)
    
    found_mask = idx
    
    # Create objects_found set from bitmask
    objects_found = Set{Int}()
    for i in 1:K
        if (found_mask & (1 << (i-1))) != 0
            push!(objects_found, i)
        end
    end
    
    # Create the state
    robot_state = RobotState(
        -1,
        MOSPos(x, y, theta),
        objects_found,
        nothing
    )
    
    s = MOSState(
        robot_state,
        iter.pomdp.target_objects,
        iter.pomdp.obstacles
    )
    
    return (s, state_idx + 1)
end
=#

#=
# Proper state indexing - bijective mapping between states and indices
function POMDPs.stateindex(pomdp::MOSPOMDP{K}, s::MOSState{K}) where K
    # Encode state into unique index
    # Layout: idx = x + y*nx + theta*nx*ny + found_mask*nx*ny*4
    
    nx, ny = pomdp.map_size
    x = s.robot_state.pose[1]
    y = s.robot_state.pose[2]
    theta = s.robot_state.pose[3]
    
    # Create found bitmask
    found_mask = 0
    for objid in s.robot_state.objects_found
        found_mask |= (1 << (objid - 1))
    end
    
    # Calculate index (1-based)
    idx = (x - 1) + (y - 1) * nx + theta * nx * ny + found_mask * nx * ny * 4
    
    return idx + 1  # Convert to 1-based
end
=#
struct StateIterator{K}
    pomdp::MOSPOMDP{K}
    n_states::Int
    
    function StateIterator(pomdp::MOSPOMDP{K}) where K
        # Calculate total number of states
        n_positions = prod(pomdp.map_size)
        n_orientations = 4
        n_found_combinations = 2^K
        n_camera_states = 2  # nothing or :look
        n = n_positions * n_orientations * n_found_combinations * n_camera_states
        new{K}(pomdp, n)
    end
end

function Base.iterate(iter::StateIterator{K}, state_idx::Int=1) where K
    if state_idx > iter.n_states
        return nothing
    end
    
    # Decode state_idx into state components
    # Layout: idx = x + y*nx + theta*nx*ny + found_mask*nx*ny*4 + cam*nx*ny*4*2^K
    
    nx, ny = iter.pomdp.map_size
    idx = state_idx - 1  # Convert to 0-based
    
    # Extract components
    x = mod(idx, nx) + 1
    idx = div(idx, nx)
    
    y = mod(idx, ny) + 1
    idx = div(idx, ny)
    
    theta = mod(idx, 4)
    idx = div(idx, 4)
    
    found_mask = mod(idx, 2^K)
    idx = div(idx, 2^K)
    
    cam_state = idx  # 0 or 1
    
    # Create objects_found set from bitmask
    objects_found = Set{Int}()
    for i in 1:K
        if (found_mask & (1 << (i-1))) != 0
            push!(objects_found, i)
        end
    end
    
    # Create camera_direction
    camera_direction = cam_state == 1 ? :look : nothing
    
    # Create the state
    robot_state = RobotState(
        -1,
        MOSPos(x, y, theta),
        objects_found,
        camera_direction
    )
    
    s = MOSState(
        robot_state,
        iter.pomdp.target_objects,
        iter.pomdp.obstacles
    )
    
    return (s, state_idx + 1)
end

Base.length(iter::StateIterator) = iter.n_states

function POMDPs.stateindex(pomdp::MOSPOMDP{K}, s::MOSState{K}) where K
    nx, ny = pomdp.map_size
    x = s.robot_state.pose[1]
    y = s.robot_state.pose[2]
    theta = s.robot_state.pose[3]
    
    # Found mask
    found_mask = 0
    for objid in s.robot_state.objects_found
        found_mask |= (1 << (objid - 1))
    end
    
    # Camera direction (0 = nothing, 1 = :look)
    cam = s.robot_state.camera_direction === :look ? 1 : 0
    
    # Layout: idx = x + y*nx + theta*nx*ny + found_mask*nx*ny*4 + cam*nx*ny*4*2^K
    n_positions = nx * ny * 4  # positions × orientations
    n_found_states = 2^K
    
    idx = (x - 1) + (y - 1) * nx + theta * nx * ny + found_mask * n_positions + cam * n_positions * n_found_states
    
    return idx + 1
end


# ============================================================================
# INITIAL STATE DISTRIBUTION
# ============================================================================

function POMDPs.initialstate(pomdp::MOSPOMDP{K}) where K
    # The initial state has the robot at its starting position
    # with no objects found
    init_state = MOSState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    #return Deterministic(init_state)
    return SparseCat([init_state], [1.0])
end

# ============================================================================
# HELPER FUNCTIONS FOR STATE MANIPULATION
# ============================================================================

function robot_position_2d(s::MOSState)
    return MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
end

function object_position(s::MOSState, objid::Int)
    for obj in s.object_states
        if obj.objid == objid
            return obj.pose
        end
    end
    for obs in s.obstacle_states
        if obs.objid == objid
            return obs.pose
        end
    end
    return nothing
end

function is_object_found(s::MOSState, objid::Int)
    return objid in s.robot_state.objects_found
end

function all_objects_found(s::MOSState{K}) where K
    return length(s.robot_state.objects_found) == K
end

# ============================================================================
# STATE CONVERSION (for some solvers)
# ============================================================================

# Convert state to/from vector representation
function POMDPs.convert_s(::Type{<:AbstractVector}, s::MOSState{K}, pomdp::MOSPOMDP{K}) where K
    v = Float64[]
    
    # Robot pose
    append!(v, Float64.(collect(s.robot_state.pose)))
    
    # Objects found (binary vector)
    for i in 1:K
        push!(v, Float64(i in s.robot_state.objects_found))
    end
    
    # Camera direction (encoded as number)
    cam_dir = s.robot_state.camera_direction === nothing ? 0.0 : 1.0
    push!(v, cam_dir)
    
    return v
end

function POMDPs.convert_s(::Type{MOSState}, v::AbstractVector, pomdp::MOSPOMDP{K}) where K
    idx = 1
    
    # Robot pose
    robot_pose = MOSPos(Int(v[idx]), Int(v[idx+1]), Int(v[idx+2]))
    idx += 3
    
    # Objects found
    objects_found = Set{Int}()
    for i in 1:K
        if v[idx] > 0.5
            push!(objects_found, i)
        end
        idx += 1
    end
    
    # Camera direction
    camera_direction = v[idx] > 0.5 ? :look : nothing
    
    robot_state = RobotState(-1, robot_pose, objects_found, camera_direction)
    
    return MOSState(
        robot_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
end