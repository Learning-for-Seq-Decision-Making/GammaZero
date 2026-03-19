# ============================================================================
# src/types.jl - Type Definitions
# ============================================================================

"""
    RearrangeRobotState
Robot state for rearrangement task with manipulation capabilities.
"""
struct RearrangeRobotState
    robot_id::Int
    pose::MOSPos  # (x, y, orientation)
    held_objects::Vector{Int}  # List of held object IDs
    camera_direction::Union{Nothing, Symbol}
end

"""
    RearrangeObjectState
Object state with dynamic position and goal location.
"""
struct RearrangeObjectState
    objid::Int
    objclass::Symbol
    pose::MOSPos2D  # Dynamic position
    goal_pose::MOSPos2D  # Target position
end

"""
    RearrangeState{K}
Complete state representation for rearrangement task.
"""
struct RearrangeState{K}
    robot_state::RearrangeRobotState
    object_states::SVector{K, RearrangeObjectState}
    obstacle_states::Vector{RearrangeObjectState}
end

"""
    RearrangeObservation
Observation mapping object IDs to detected positions.
"""
struct RearrangeObservation
    objposes::Dict{Int, Union{Nothing, MOSPos2D}}
end

RearrangeObservation() = RearrangeObservation(Dict{Int, Union{Nothing, MOSPos2D}}())

"""
    RearrangePOMDP{K}
POMDP formulation for multi-object rearrangement.
"""
struct RearrangePOMDP{K} <: POMDP{RearrangeState{K}, Int, RearrangeObservation}
    # Environment
    map_size::Tuple{Int, Int}
    robot_init_state::RearrangeRobotState
    target_objects::SVector{K, RearrangeObjectState}
    obstacles::Vector{RearrangeObjectState}
    
    # Sensor parameters (from MOS)
    sensor_type::Symbol  # :proximity or :laser
    sensor_range::Float64
    sensor_fov::Float64
    sigma::Float64
    epsilon::Float64
    
    # Manipulation parameters
    n_orientations::Int
    max_capacity::Int
    pick_range::Float64
    place_range::Float64
    
    # Reward parameters
    move_cost::Float64
    rotate_cost::Float64
    look_cost::Float64
    pick_cost::Float64
    place_cost::Float64
    goal_reward::Float64
    terminal_bonus::Float64
    
    discount_factor::Float64
end

function RearrangePOMDP(;
    map_size::Tuple{Int, Int} = (10, 10),
    robot_init_pos::MOSPos2D = MOSPos2D(1, 1),
    robot_init_theta::Int = 0,
    target_positions::Vector{MOSPos2D},
    goal_positions::Vector{MOSPos2D},
    obstacle_positions::Vector{MOSPos2D} = MOSPos2D[],
    sensor_type::Symbol = :laser,
    sensor_range::Float64 = 3.0,
    sensor_fov::Float64 = π/2,
    sigma::Float64 = 0.01,
    epsilon::Float64 = 1.0,
    n_orientations::Int = 4,
    max_capacity::Int = 1,
    pick_range::Float64 = 1.0,
    place_range::Float64 = 1.0,
    move_cost::Float64 = -1.0,
    rotate_cost::Float64 = -1.0,
    look_cost::Float64 = -1.0,
    pick_cost::Float64 = -5.0,
    place_cost::Float64 = -5.0,
    goal_reward::Float64 = 100.0,
    terminal_bonus::Float64 = 500.0,
    discount_factor::Float64 = 0.95
)
    K = length(target_positions)
    @assert K == length(goal_positions) "Number of targets must match number of goals"
    
    # Validate no overlaps
    all_positions = vcat(target_positions, goal_positions, obstacle_positions, [robot_init_pos])
    for i in 1:length(all_positions)
        for j in i+1:length(all_positions)
            if all_positions[i] == all_positions[j]
                error("Position overlap detected at $(all_positions[i])")
            end
        end
    end
    
    # Create initial robot state
    robot_init_state = RearrangeRobotState(
        -1,  # Robot ID
        MOSPos(robot_init_pos[1], robot_init_pos[2], robot_init_theta),
        Int[],  # Empty held objects
        nothing
    )
    
    # Create target objects
    target_objects = SVector{K, RearrangeObjectState}([
        RearrangeObjectState(i, :target, target_positions[i], goal_positions[i])
        for i in 1:K
    ])
    
    # Create obstacles
    obstacles = [
        RearrangeObjectState(1000 + i, :obstacle, pos, pos)
        for (i, pos) in enumerate(obstacle_positions)
    ]
    
    return RearrangePOMDP{K}(
        map_size, robot_init_state, target_objects, obstacles,
        sensor_type, sensor_range, sensor_fov, sigma, epsilon,
        n_orientations, max_capacity, pick_range, place_range,
        move_cost, rotate_cost, look_cost, pick_cost, place_cost,
        goal_reward, terminal_bonus, discount_factor
    )
end

"""
    RearrangeBelief{K}
Factored belief representation for rearrangement.
"""
struct RearrangeBelief{K}
    robot_state::RearrangeRobotState  # Fully observable
    object_beliefs::Dict{Int, Dict{MOSPos2D, Float64}}  # Factored per object
end

# Equality and hashing
Base.:(==)(r1::RearrangeRobotState, r2::RearrangeRobotState) = 
    r1.pose == r2.pose && r1.held_objects == r2.held_objects && 
    r1.camera_direction == r2.camera_direction

Base.hash(r::RearrangeRobotState, h::UInt) = 
    hash(r.pose, hash(r.held_objects, hash(r.camera_direction, h)))

Base.:(==)(o1::RearrangeObjectState, o2::RearrangeObjectState) = 
    o1.objid == o2.objid && o1.objclass == o2.objclass && 
    o1.pose == o2.pose && o1.goal_pose == o2.goal_pose

Base.hash(o::RearrangeObjectState, h::UInt) = 
    hash(o.objid, hash(o.objclass, hash(o.pose, hash(o.goal_pose, h))))

Base.:(==)(s1::RearrangeState{K}, s2::RearrangeState{K}) where K = 
    s1.robot_state == s2.robot_state && s1.object_states == s2.object_states && 
    s1.obstacle_states == s2.obstacle_states

Base.hash(s::RearrangeState{K}, h::UInt) where K = 
    hash(s.robot_state, hash(s.object_states, hash(s.obstacle_states, h)))

Base.:(==)(o1::RearrangeObservation, o2::RearrangeObservation) = o1.objposes == o2.objposes
Base.hash(o::RearrangeObservation, h::UInt) = hash(o.objposes, h)