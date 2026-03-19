module MultiObjectSearch

using LinearAlgebra
using POMDPs
using POMDPTools
using StaticArrays
using Random
using Compose
using DiscreteValueIteration
using ParticleFilters

export
    MOSPos,
    MOSPos2D,
    ObjectState,
    RobotState,
    MOSState,
    MOSPOMDP,
    MOSObservation,
    MOSGreedySolver,
    MOSGreedyPolicy,
    MOSRandomPolicy,
    MOSParticleFilter,
    initialize_belief,
    update_belief,
    # Action constants
    MOVE_EAST,
    MOVE_WEST,
    MOVE_NORTH,
    MOVE_SOUTH,
    LOOK,
    FIND,
    action_name,
    # Helper functions
    robot_position_2d,
    is_object_found,
    all_objects_found,
    in_sensor_range,
    show_state

# Type definitions
const MOSPos2D = SVector{2, Int}  # x, y position
const MOSPos = SVector{3, Int}    # x, y, theta (orientation in multiples of π/2: 0,1,2,3)

# Default reward parameters
const DEFAULT_FIND_REWARD = 1000.0
const DEFAULT_FALSE_FIND_PENALTY = -1000.0
const DEFAULT_MOVE_COST = -1.0
const DEFAULT_LOOK_COST = -1.0
const DEFAULT_DISCOUNT_FACTOR = 0.95

"""
    ObjectState
Represents the state of a target object or obstacle
"""
struct ObjectState
    objid::Int
    objclass::Symbol  # :target or :obstacle
    pose::MOSPos2D
end

"""
    RobotState  
Represents the state of the robot
"""
struct RobotState
    robot_id::Int
    pose::MOSPos        # x, y, theta
    objects_found::Set{Int}  # Set of found object IDs
    camera_direction::Union{Nothing, Symbol}  # Nothing unless looking
end

"""
    MOSState{K}
Complete state representation for Multi-Object Search
K is the number of target objects
"""
struct MOSState{K}
    robot_state::RobotState
    object_states::SVector{K, ObjectState}  # Target objects only
    obstacle_states::Vector{ObjectState}    # Obstacles (static, known)
end

# Make state iterable for compatibility
Base.iterate(s::MOSState) = (s, nothing)
Base.iterate(s::MOSState, ::Nothing) = nothing

"""
    MOSObservation
Observation is a mapping from object ID to observed pose (or nothing if not observed)
"""
struct MOSObservation
    objposes::Dict{Int, Union{Nothing, MOSPos2D}}
end

# Empty observation constructor
MOSObservation() = MOSObservation(Dict{Int, Union{Nothing, MOSPos2D}}())

struct MOSPOMDP{K} <: POMDP{MOSState{K}, Int, MOSObservation}
    map_size::Tuple{Int, Int}
    robot_init_state::RobotState
    target_objects::SVector{K, ObjectState}
    obstacles::Vector{ObjectState}
    
    # Sensor parameters
    sensor_type::Symbol  # :proximity or :laser
    sensor_range::Float64
    sensor_fov::Float64  # for laser sensor (in radians)
    sigma::Float64       # Gaussian noise parameter for observations
    epsilon::Float64     # Observation model parameter
    
    # Reward parameters
    find_reward::Float64
    false_find_penalty::Float64
    move_cost::Float64
    look_cost::Float64
    
    discount_factor::Float64
end

# Main constructor
function MOSPOMDP(;
    map_size::Tuple{Int, Int} = (10, 10),
    robot_init_pos::MOSPos2D = MOSPos2D(1, 1),
    robot_init_theta::Int = 0,
    target_positions::Vector{MOSPos2D},
    obstacle_positions::Vector{MOSPos2D} = MOSPos2D[],
    sensor_type::Symbol = :proximity,
    sensor_range::Float64 = 3.0,
    sensor_fov::Float64 = π/2,
    sigma::Float64 = 0.01,
    epsilon::Float64 = 1.0,
    find_reward::Float64 = DEFAULT_FIND_REWARD,
    false_find_penalty::Float64 = DEFAULT_FALSE_FIND_PENALTY,
    move_cost::Float64 = DEFAULT_MOVE_COST,
    look_cost::Float64 = DEFAULT_LOOK_COST,
    discount_factor::Float64 = DEFAULT_DISCOUNT_FACTOR
)
    K = length(target_positions)
    
    # Create initial robot state
    robot_init_state = RobotState(
        -1,  # Robot ID (negative to distinguish from objects)
        MOSPos(robot_init_pos[1], robot_init_pos[2], robot_init_theta),
        Set{Int}(),  # No objects found initially
        nothing      # Not looking initially
    )
    
    # Create target objects
    target_objects = SVector{K, ObjectState}([
        ObjectState(i, :target, pos) for (i, pos) in enumerate(target_positions)
    ])
    
    # Create obstacles
    obstacles = [
        ObjectState(1000 + i, :obstacle, pos) for (i, pos) in enumerate(obstacle_positions)
    ]
    
    return MOSPOMDP{K}(
        map_size,
        robot_init_state,
        target_objects,
        obstacles,
        sensor_type,
        sensor_range,
        sensor_fov,
        sigma,
        epsilon,
        find_reward,
        false_find_penalty,
        move_cost,
        look_cost,
        discount_factor
    )
end

# Convenience constructor with explicit type parameter
function MOSPOMDP{K}(;kwargs...) where K
    return MOSPOMDP(;kwargs...)
end

# Random problem generator
function MOSPOMDP(map_size::Tuple{Int,Int}, n_targets::Int, n_obstacles::Int=0, rng::AbstractRNG=Random.GLOBAL_RNG)
    positions = Set{Tuple{Int,Int}}()
    
    # Place robot
    robot_x, robot_y = rand(rng, 1:map_size[1]), rand(rng, 1:map_size[2])
    push!(positions, (robot_x, robot_y))
    
    # Place targets
    target_positions = MOSPos2D[]
    for _ in 1:n_targets
        while true
            x, y = rand(rng, 1:map_size[1]), rand(rng, 1:map_size[2])
            if !((x, y) in positions)
                push!(positions, (x, y))
                push!(target_positions, MOSPos2D(x, y))
                break
            end
        end
    end
    
    # Place obstacles
    obstacle_positions = MOSPos2D[]
    for _ in 1:n_obstacles
        while true
            x, y = rand(rng, 1:map_size[1]), rand(rng, 1:map_size[2])
            if !((x, y) in positions)
                push!(positions, (x, y))
                push!(obstacle_positions, MOSPos2D(x, y))
                break
            end
        end
    end
    
    return MOSPOMDP(
        map_size=map_size,
        robot_init_pos=MOSPos2D(robot_x, robot_y),
        target_positions=target_positions,
        obstacle_positions=obstacle_positions
    )
end

# POMDPs interface
POMDPs.isterminal(pomdp::MOSPOMDP{K}, s::MOSState{K}) where K = length(s.robot_state.objects_found) == K
POMDPs.discount(pomdp::MOSPOMDP) = pomdp.discount_factor

# RobotState equality
function Base.:(==)(r1::RobotState, r2::RobotState)
    return r1.pose == r2.pose && 
           r1.objects_found == r2.objects_found &&
           r1.camera_direction == r2.camera_direction
end

function Base.hash(r::RobotState, h::UInt)
    h = hash(r.pose, h)
    h = hash(r.objects_found, h)
    h = hash(r.camera_direction, h)
    return h
end

# ObjectState equality
function Base.:(==)(o1::ObjectState, o2::ObjectState)
    return o1.objid == o2.objid && 
           o1.objclass == o2.objclass && 
           o1.pose == o2.pose
end

function Base.hash(o::ObjectState, h::UInt)
    h = hash(o.objid, h)
    h = hash(o.objclass, h)
    h = hash(o.pose, h)
    return h
end

# MOSState equality
function Base.:(==)(s1::MOSState{K}, s2::MOSState{K}) where K
    return s1.robot_state == s2.robot_state &&
           s1.object_states == s2.object_states &&
           s1.obstacle_states == s2.obstacle_states
end

function Base.hash(s::MOSState{K}, h::UInt) where K
    h = hash(s.robot_state, h)
    h = hash(s.object_states, h)
    h = hash(s.obstacle_states, h)
    return h
end

# MOSObservation equality
function Base.:(==)(o1::MOSObservation, o2::MOSObservation)
    return o1.objposes == o2.objposes
end

function Base.hash(o::MOSObservation, h::UInt)
    return hash(o.objposes, h)
end

# Include component files
include("states.jl")
include("actions.jl")
include("transition.jl")
include("observations.jl")
include("reward.jl")
include("belief.jl")
include("heuristics.jl")
include("visualization.jl")

end # module