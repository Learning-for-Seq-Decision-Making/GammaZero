# ============================================================================
# src/guided_rollout.jl - Intelligent Rollout Policy for POMCP
# ============================================================================

using POMDPs
using POMDPTools  # For NothingUpdater
using Random
using StatsBase
using ParticleFilters

# Import action constants that are already available in the module
# MOVE_EAST=1, MOVE_WEST=2, MOVE_NORTH=3, MOVE_SOUTH=4, LOOK=5
# ROTATE_LEFT=6, ROTATE_RIGHT=7, PICK=8, PLACE_ACTION(i)=8+i
"""
Helper function to calculate Manhattan distance.
"""
function manhattan_distance(p1::MOSPos2D, p2::MOSPos2D)
    return abs(p1[1] - p2[1]) + abs(p1[2] - p2[2])
end

"""
Check if robot is facing a specific position.
"""
function is_facing_position(robot_state::RearrangeRobotState, target_pos::MOSPos2D)
    x, y, θ = robot_state.pose
    robot_pos = MOSPos2D(x, y)
    
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    # Check if facing the target
    if θ == 0 && dx > 0 && dy == 0  # East
        return true
    elseif θ == 1 && dy > 0 && dx == 0  # South
        return true
    elseif θ == 2 && dx < 0 && dy == 0  # West
        return true
    elseif θ == 3 && dy < 0 && dx == 0  # North
        return true
    end
    
    return false
end

"""
Guided rollout policy that makes intelligent decisions based on current state.
This dramatically improves POMCP performance compared to random rollouts.
"""
struct GuidedRolloutPolicy <: Policy
    pomdp::RearrangePOMDP
    rng::AbstractRNG
    exploration_prob::Float64  # Probability of taking random action
end

GuidedRolloutPolicy(pomdp::RearrangePOMDP; rng=Random.GLOBAL_RNG, exploration_prob=0.1) = 
    GuidedRolloutPolicy(pomdp, rng, exploration_prob)

# Required for POMCP - return a simple updater
POMDPs.updater(policy::GuidedRolloutPolicy) = NothingUpdater()

function POMDPs.action(policy::GuidedRolloutPolicy, s::RearrangeState)
    # With small probability, take random action for exploration
    if rand(policy.rng) < policy.exploration_prob
        valid_actions = actions(policy.pomdp, s)
        return rand(policy.rng, valid_actions)
    end
    
    # Otherwise, use guided heuristics
    return guided_action(policy.pomdp, s, policy.rng)
end

# Also handle belief-based action selection
function POMDPs.action(policy::GuidedRolloutPolicy, b)
    # For particle beliefs, use most likely state
    if typeof(b) <: ParticleCollection
        particles_vec = particles(b)
        if !isempty(particles_vec)
            # Use mode of particle distribution
            state_counts = Dict{eltype(particles_vec), Int}()
            for p in particles_vec
                state_counts[p] = get(state_counts, p, 0) + 1
            end
            s = argmax(state_counts)
            return action(policy, s)
        end
    end
    
    # Fallback to random
    return rand(policy.rng, actions(policy.pomdp))
end

"""
Select action using domain-specific heuristics.
"""
function guided_action(pomdp::RearrangePOMDP, s::RearrangeState, rng::AbstractRNG)
    robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
    robot_orient = s.robot_state.pose[3]
    
    # Get valid actions for this state
    valid_actions = actions(pomdp, s)
    
    # Priority 1: If holding object, navigate toward its goal
    if !isempty(s.robot_state.held_objects)
        held_id = s.robot_state.held_objects[1]
        
        # Find goal position for held object
        goal_pos = nothing
        for obj in s.object_states
            if obj.objid == held_id
                goal_pos = obj.goal_pose
                break
            end
        end
        
        if goal_pos !== nothing
            # If adjacent to goal, place
            dist_to_goal = manhattan_distance(robot_pos, goal_pos)
            
            if dist_to_goal == 1
                # Check if facing goal - use the existing function from reward.jl
                if is_facing_position(s.robot_state, goal_pos)
                    # Try to place
                    place_action = 9  # PLACE_ACTION(1)
                    if place_action in valid_actions
                        return place_action
                    end
                else
                    # Need to rotate to face goal
                    rotation = get_rotation_to_face(robot_pos, robot_orient, goal_pos, pomdp.n_orientations)
                    if rotation !== nothing && rotation in valid_actions
                        return rotation
                    end
                end
            else
                # Navigate toward goal
                move = get_move_toward(robot_pos, goal_pos)
                if move in valid_actions
                    return move
                end
            end
        end
    else
        # Priority 2: If not holding, find nearest unpicked object
        nearest_obj = nothing
        min_dist = typemax(Int)
        
        for obj in s.object_states
            if obj.pose != obj.goal_pose && !(obj.objid in s.robot_state.held_objects)
                dist = manhattan_distance(robot_pos, obj.pose)
                if dist < min_dist
                    min_dist = dist
                    nearest_obj = obj
                end
            end
        end
        
        if nearest_obj !== nothing
            # If adjacent to object, pick it
            if min_dist == 1
                # Check if facing object (for directional sensors)
                if pomdp.sensor_type == :proximity || is_facing_position(s.robot_state, nearest_obj.pose)
                    if 8 in valid_actions  # PICK = 8
                        return 8
                    end
                else
                    # Need to rotate to face object
                    rotation = get_rotation_to_face(robot_pos, robot_orient, nearest_obj.pose, pomdp.n_orientations)
                    if rotation !== nothing && rotation in valid_actions
                        return rotation
                    end
                end
            else
                # Navigate toward nearest object
                move = get_move_toward(robot_pos, nearest_obj.pose)
                if move in valid_actions
                    return move
                end
            end
        end
    end
    
    # Priority 3: Look for information if nothing else to do
    if 5 in valid_actions && rand(rng) < 0.3  # LOOK = 5
        return 5
    end
    
    # Fallback: Take any valid action (prefer movement)
    movement_actions = filter(a -> a in [1, 2, 3, 4], valid_actions)  # MOVE actions
    if !isempty(movement_actions)
        return rand(rng, movement_actions)
    end
    
    # Last resort: random valid action
    return rand(rng, valid_actions)
end

"""
Get movement action to move toward target position.
"""
function get_move_toward(current_pos::MOSPos2D, target_pos::MOSPos2D)
    dx = target_pos[1] - current_pos[1]
    dy = target_pos[2] - current_pos[2]
    
    # Prefer to reduce larger distance first
    if abs(dx) >= abs(dy)
        if dx > 0
            return 1  # MOVE_EAST
        elseif dx < 0
            return 2  # MOVE_WEST
        end
    end
    
    if dy > 0
        return 4  # MOVE_SOUTH
    elseif dy < 0
        return 3  # MOVE_NORTH
    end
    
    # Already at target
    return 3  # Default MOVE_NORTH
end

"""
Get rotation action to face target position.
"""
function get_rotation_to_face(current_pos::MOSPos2D, current_orient::Int, 
                              target_pos::MOSPos2D, n_orientations::Int)
    dx = target_pos[1] - current_pos[1]
    dy = target_pos[2] - current_pos[2]
    
    # Determine desired orientation
    desired_orient = nothing
    if dx > 0 && dy == 0
        desired_orient = 0  # East
    elseif dx < 0 && dy == 0
        desired_orient = 2  # West
    elseif dy > 0 && dx == 0
        desired_orient = 1  # South
    elseif dy < 0 && dx == 0
        desired_orient = 3  # North
    else
        return nothing  # Not adjacent in cardinal direction
    end
    
    if desired_orient === nothing || desired_orient == current_orient
        return nothing
    end
    
    # Determine shortest rotation
    left_dist = mod(current_orient - desired_orient, n_orientations)
    right_dist = mod(desired_orient - current_orient, n_orientations)
    
    if left_dist <= right_dist
        return 6  # ROTATE_LEFT
    else
        return 7  # ROTATE_RIGHT
    end
end

# Note: manhattan_distance and is_facing_position are already defined in reward.jl
# We'll use those existing functions instead of redefining them here

"""
Create a POMCP solver with guided rollouts.
"""
function create_guided_pomcp_solver(pomdp::RearrangePOMDP; 
                                    tree_queries=5000,
                                    c=50.0,
                                    max_depth=30,
                                    seed=42)
    rng = MersenneTwister(seed)
    rollout_policy = GuidedRolloutPolicy(pomdp, rng=rng, exploration_prob=0.1)
    
    return POMCPSolver(
        tree_queries = tree_queries,
        c = c,
        max_depth = max_depth,
        rng = rng,
        estimate_value = RolloutEstimator(rollout_policy)  # Use guided rollouts!
    )
end

"""
Weighted random policy that biases toward useful actions.
"""
struct WeightedRandomPolicy <: Policy
    pomdp::RearrangePOMDP
    rng::AbstractRNG
end

# Required for POMCP
POMDPs.updater(policy::WeightedRandomPolicy) = NothingUpdater()

function POMDPs.action(policy::WeightedRandomPolicy, s::RearrangeState)
    valid_actions = actions(policy.pomdp, s)
    
    # Assign weights based on situation
    weights = Float64[]
    for a in valid_actions
        w = 1.0  # Base weight
        
        # Increase weight for potentially useful actions
        if !isempty(s.robot_state.held_objects)
            # Holding object: prefer place and movement
            if a >= 9  # PLACE actions
                w = 5.0
            elseif a in [1, 2, 3, 4]  # MOVE actions
                w = 3.0
            end
        else
            # Not holding: prefer pick and movement
            if a == 8  # PICK
                w = 5.0
            elseif a in [1, 2, 3, 4]  # MOVE actions
                w = 3.0
            elseif a == 5  # LOOK
                w = 2.0
            end
        end
        
        push!(weights, w)
    end
    
    # Sample action according to weights
    return sample(policy.rng, valid_actions, Weights(weights))
end