# Heuristic solvers and policies for MultiObjectSearch

using POMDPTools
using Random
using LinearAlgebra
using Statistics

# Export the types defined in this file
export MOSGreedySolver, MOSGreedyPolicy, GreedyStateUpdater, MOSRandomPolicy

# Simple greedy policy that searches systematically
struct MOSGreedySolver <: Solver end

struct MOSGreedyPolicy{K} <: Policy
    pomdp::MOSPOMDP{K}
end

# Custom updater for greedy policy that tracks the state
struct GreedyStateUpdater{K} <: Updater 
    pomdp::MOSPOMDP{K}
end

# Constructor
GreedyStateUpdater(policy::MOSGreedyPolicy{K}) where K = GreedyStateUpdater(policy.pomdp)

# Solve returns a policy
POMDPs.solve(::MOSGreedySolver, m::MOSPOMDP{K}) where K = MOSGreedyPolicy{K}(m)

# Updater for the policy
POMDPs.updater(policy::MOSGreedyPolicy{K}) where K = GreedyStateUpdater(policy.pomdp)

# Initialize belief
function POMDPs.initialize_belief(up::GreedyStateUpdater{K}, dist) where K
    return rand(dist)
end

# Update belief (just track the true state for greedy policy)
function POMDPs.update(up::GreedyStateUpdater{K}, b::MOSState{K}, a::Int, o::MOSObservation) where K
    # For greedy policy, we just transition to next state
    sp_dist = transition(up.pomdp, b, a)
    return rand(sp_dist)
end

# Also handle case where belief is nothing initially
function POMDPs.update(up::GreedyStateUpdater{K}, b::Nothing, a::Int, o::MOSObservation) where K
    # Initialize with starting state
    return rand(initialstate(up.pomdp))
end

# Action selection for greedy policy
function POMDPs.action(p::MOSGreedyPolicy{K}, s::MOSState{K}) where K
    # Simple strategy:
    # 1. If just looked and objects are in range, FIND
    # 2. If near unfound objects, LOOK
    # 3. Otherwise, move towards nearest unfound object
    
    if s.robot_state.camera_direction === :look
        # Just looked - try to find if anything is in range
        for obj in p.pomdp.target_objects
            if !is_object_found(s, obj.objid)
                if in_sensor_range(p.pomdp, s.robot_state.pose, obj.pose)
                    return FIND
                end
            end
        end
        # Nothing to find, move on
    end
    
    robot_pos_2d = robot_position_2d(s)
    
    # Find nearest unfound target
    min_dist = Inf
    nearest_target = nothing
    for obj in p.pomdp.target_objects
        if !is_object_found(s, obj.objid)
            dist = norm(robot_pos_2d - obj.pose)
            if dist < min_dist
                min_dist = dist
                nearest_target = obj
            end
        end
    end
    
    # If no unfound targets, we're done
    if nearest_target === nothing
        return LOOK  # Default action
    end
    
    # If within sensor range of nearest target, look
    if min_dist <= p.pomdp.sensor_range
        return LOOK
    end
    
    # Otherwise, move towards nearest target
    target_pos = nearest_target.pose
    dx = target_pos[1] - robot_pos_2d[1]
    dy = target_pos[2] - robot_pos_2d[2]
    
    # Choose movement direction
    if abs(dx) > abs(dy)
        if dx > 0
            return MOVE_EAST
        else
            return MOVE_WEST
        end
    else
        if dy > 0
            return MOVE_SOUTH
        else
            return MOVE_NORTH
        end
    end
end

# Action for belief states
function POMDPs.action(p::MOSGreedyPolicy{K}, b) where K
    if b === nothing
        # Initialize with starting state
        s = rand(initialstate(p.pomdp))
        return action(p, s)
    elseif isa(b, MOSState)
        # Direct state
        return action(p, b)
    else
        # Sample from belief
        s = rand(b)
        return action(p, s)
    end
end

# Value estimation for greedy policy
function POMDPs.value(p::MOSGreedyPolicy{K}, s::MOSState{K}) where K
    # Estimate value based on remaining targets
    n_found = length(s.robot_state.objects_found)
    n_total = K
    return p.pomdp.find_reward * (n_total - n_found)
end

# Random policy for baseline comparison
struct MOSRandomPolicy{K} <: Policy
    pomdp::MOSPOMDP{K}
    rng::AbstractRNG
end

MOSRandomPolicy(pomdp::MOSPOMDP{K}; rng=Random.GLOBAL_RNG) where K = MOSRandomPolicy{K}(pomdp, rng)

function POMDPs.action(p::MOSRandomPolicy, s)
    return rand(p.rng, actions(p.pomdp))
end

POMDPs.updater(p::MOSRandomPolicy) = NothingUpdater()
POMDPs.value(p::MOSRandomPolicy, s) = 0.0