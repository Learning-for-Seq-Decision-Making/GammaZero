# Factored Belief Updater for OO-POMCP
# Uses the MOSBelief structure with independent object distributions

using MultiObjectSearch
using POMDPs
using Random
using LinearAlgebra
using StaticArrays

export FactoredBeliefUpdater, initialize_factored_belief

"""
    FactoredBeliefUpdater{K}
    
Updater that maintains factored beliefs (one distribution per object).
This avoids particle decay by updating each object's belief independently.
"""
struct FactoredBeliefUpdater{K} <: Updater
    pomdp::MOSPOMDP{K}
end

"""
    POMDPs.initialize_belief(up::FactoredBeliefUpdater, dist)
    
Initialize belief with uniform distribution over all positions for each object.
"""
function POMDPs.initialize_belief(up::FactoredBeliefUpdater{K}, dist) where K
    return initialize_belief(up.pomdp)
end

"""
    initialize_belief(pomdp::MOSPOMDP{K})
    
Create initial MOSBelief with uniform distributions.
"""
function initialize_belief(pomdp::MOSPOMDP{K}) where K
    robot_state = pomdp.robot_init_state
    
    # Initialize object beliefs with uniform distribution
    object_beliefs = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        uniform_dist = Dict{MOSPos2D, Float64}()
        
        # Uniform over all non-obstacle positions
        for x in 1:pomdp.map_size[1]
            for y in 1:pomdp.map_size[2]
                pos = MOSPos2D(x, y)
                
                # Check if position is not an obstacle
                is_obstacle = false
                for obs in pomdp.obstacles
                    if obs.pose == pos
                        is_obstacle = true
                        break
                    end
                end
                
                if !is_obstacle
                    uniform_dist[pos] = 1.0
                end
            end
        end
        
        # Normalize
        total = sum(values(uniform_dist))
        if total > 0
            for pos in keys(uniform_dist)
                uniform_dist[pos] /= total
            end
        end
        
        object_beliefs[obj.objid] = uniform_dist
    end
    
    return MOSBelief{K}(robot_state, object_beliefs)
    #=
    b = MOSBelief{K}(robot_state, object_beliefs)
    
    # ✅ DEBUG: Check if belief is actually uniform
    for obj in pomdp.target_objects
        belief_dist = b.object_beliefs[obj.objid]
        probs = collect(values(belief_dist))
        
        println("  [Init Belief] Object $(obj.objid):")
        println("    Total positions: $(length(belief_dist))")
        println("    Min prob: $(minimum(probs))")
        println("    Max prob: $(maximum(probs))")
        println("    Should be uniform: $(minimum(probs) ≈ maximum(probs))")
        
        # Show top 5 positions
        sorted_beliefs = sort(collect(belief_dist), by=x->x[2], rev=true)
        println("    Top 5 positions:")
        for i in 1:min(5, length(sorted_beliefs))
            println("      $(sorted_beliefs[i][1]): $(sorted_beliefs[i][2])")
        end
    end
    
    return b
    exit()
    =#
end

"""
    POMDPs.update(up::FactoredBeliefUpdater, b::MOSBelief, a::Int, o::MOSObservation)
    
Update factored belief using independent per-object updates.
This is the KEY advantage of OO-POMCP - no particle decay!
"""
function POMDPs.update(up::FactoredBeliefUpdater{K}, b::MOSBelief{K}, a::Int, o::MOSObservation) where K
    pomdp = up.pomdp

    println("  [Belief Update] Action: $(action_name(a))")
    println("    Observation has $(length(o.objposes)) objects")
    for (objid, obs_pos) in o.objposes
        if obs_pos === nothing
            println("      Object $objid: NULL (not detected)")
        else
            println("      Object $objid: detected at $obs_pos")
        end
    end
    
    # Get next robot state (deterministic transition)
    trans = transition(pomdp, create_state_from_belief(pomdp, b), a)
    sp = rand(trans)  # Deterministic, so this just extracts the state
    new_robot_state = sp.robot_state
    
    # Update each object belief independently
    new_object_beliefs = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        objid = obj.objid
        
        if is_object_found(sp, objid)
            # Object found - belief becomes deterministic
            new_object_beliefs[objid] = Dict(obj.pose => 1.0)
        elseif a == LOOK && haskey(o.objposes, objid)
            # Object observed during LOOK action
            obs_pos = o.objposes[objid]
            
            if obs_pos !== nothing
                # Object detected at specific position
                new_object_beliefs[objid] = update_object_belief_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state, obs_pos
                )
            else
                # Object not detected (NULL observation)
                new_object_beliefs[objid] = update_object_belief_not_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state
                )
            end
        else
            # No observation for this object - belief unchanged
            new_object_beliefs[objid] = b.object_beliefs[objid]
        end
    end
    
    return MOSBelief{K}(new_robot_state, new_object_beliefs)
end

"""
    update_object_belief_detected(pomdp, belief, robot_state, detected_pos)
    
Update belief when object IS detected at a specific position.
"""
function update_object_belief_detected(pomdp::MOSPOMDP, 
                                       old_belief::Dict{MOSPos2D, Float64},
                                       robot_state::RobotState,
                                       detected_pos::MOSPos2D)
    new_belief = Dict{MOSPos2D, Float64}()
    
    for (pos, prior_prob) in old_belief
        in_range = in_sensor_range(pomdp, robot_state.pose, pos)
        α, β, γ = compute_sensor_params(pomdp, in_range)
        
        # Likelihood of detecting at detected_pos given true position is pos
        if pos == detected_pos
            # True position matches detection - high probability
            likelihood = α + β / length(old_belief)
        else
            # False positive detection
            likelihood = β / length(old_belief)
        end
        
        new_belief[pos] = prior_prob * likelihood
    end
    
    # Normalize
    total = sum(values(new_belief))
    if total > 0
        for pos in keys(new_belief)
            new_belief[pos] /= total
        end
    else
        # Fallback to old belief if normalization fails
        new_belief = old_belief
    end
    
    return new_belief
end

"""
    update_object_belief_not_detected(pomdp, belief, robot_state)
    
Update belief when object is NOT detected (NULL observation).
"""
function update_object_belief_not_detected(pomdp::MOSPOMDP,
                                           old_belief::Dict{MOSPos2D, Float64},
                                           robot_state::RobotState)
    new_belief = Dict{MOSPos2D, Float64}()
    
    for (pos, prior_prob) in old_belief
        in_range = in_sensor_range(pomdp, robot_state.pose, pos)
        α, β, γ = compute_sensor_params(pomdp, in_range)
        
        # Likelihood of NULL observation given object at pos
        likelihood = γ
        
        new_belief[pos] = prior_prob * likelihood
    end
    
    # Normalize
    total = sum(values(new_belief))
    if total > 0
        for pos in keys(new_belief)
            new_belief[pos] /= total
        end
    else
        # Fallback to old belief
        new_belief = old_belief
    end
    
    return new_belief
end

"""
    create_state_from_belief(pomdp, b::MOSBelief)
    
Create a state from factored belief (for deterministic transitions).
Robot state is known, object positions sampled from distributions.
"""
function create_state_from_belief(pomdp::MOSPOMDP{K}, b::MOSBelief{K}) where K
    # Robot state is fully observable
    robot_state = b.robot_state
    
    # Sample object positions from their distributions
    object_states = SVector{K, ObjectState}([
        ObjectState(obj.objid, obj.objclass, sample_from_distribution(b.object_beliefs[obj.objid]))
        for obj in pomdp.target_objects
    ])
    
    return MOSState(robot_state, object_states, pomdp.obstacles)
end

"""
    sample_from_distribution(dist::Dict{MOSPos2D, Float64})
    
Sample a position from a probability distribution.
"""
function sample_from_distribution(dist::Dict{MOSPos2D, Float64})
    positions = collect(keys(dist))
    probabilities = [dist[pos] for pos in positions]
    
    # Normalize (just in case)
    probabilities ./= sum(probabilities)
    
    # Sample
    cumsum_probs = cumsum(probabilities)
    r = rand()
    
    for (i, cum_prob) in enumerate(cumsum_probs)
        if r <= cum_prob
            return positions[i]
        end
    end
    
    # Fallback
    return positions[end]
end

"""
    sample_n_states(b::MOSBelief, n::Int)
    
Sample n states from factored belief (for POMCP tree search).
"""
function sample_n_states(pomdp::MOSPOMDP{K}, b::MOSBelief{K}, n::Int) where K
    states = MOSState{K}[]
    
    for _ in 1:n
        s = create_state_from_belief(pomdp, b)
        push!(states, s)
    end
    
    return states
end

# Add this function to factored_belief_updater.jl

"""
    update_belief_for_found_object(pomdp, objid)
    
When object is found, belief becomes deterministic at true location.
"""
function update_belief_for_found_object(pomdp::MOSPOMDP, objid::Int)
    # Find the true object
    true_obj = nothing
    for obj in pomdp.target_objects
        if obj.objid == objid
            true_obj = obj
            break
        end
    end
    
    if true_obj === nothing
        error("Object $objid not found in POMDP")
    end
    
    # Return deterministic belief
    return Dict(true_obj.pose => 1.0)
end

#=
# Modify the update function (around line 80):
function POMDPs.update(up::FactoredBeliefUpdater{K}, b::MOSBelief{K}, a::Int, o::MOSObservation) where K
    pomdp = up.pomdp
    
    # Get next robot state
    trans = transition(pomdp, create_state_from_belief(pomdp, b), a)
    sp = rand(trans)
    new_robot_state = sp.robot_state
    
    # Update each object belief
    new_object_beliefs = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        objid = obj.objid
        
        if is_object_found(sp, objid)
            # ✓ FIX: Object found - deterministic belief at true location
            new_object_beliefs[objid] = update_belief_for_found_object(pomdp, objid)
        elseif a == LOOK && haskey(o.objposes, objid)
            # Object observed during LOOK
            obs_pos = o.objposes[objid]
            
            if obs_pos !== nothing
                new_object_beliefs[objid] = update_object_belief_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state, obs_pos
                )
            else
                new_object_beliefs[objid] = update_object_belief_not_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state
                )
            end
        else
            # No observation - belief unchanged
            new_object_beliefs[objid] = b.object_beliefs[objid]
        end
    end
    
    return MOSBelief{K}(new_robot_state, new_object_beliefs)
end
=#

function POMDPs.update(up::FactoredBeliefUpdater{K}, b::MOSBelief{K}, a::Int, o::MOSObservation) where K
    pomdp = up.pomdp
    
    # Create state with TRUE positions for transition
    s = MOSState(b.robot_state, pomdp.target_objects, pomdp.obstacles)
    
    # Use transition to get next robot state
    sp = rand(transition(pomdp, s, a))
    new_robot_state = sp.robot_state
    
    # Update each object belief independently
    new_object_beliefs = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        objid = obj.objid
        
        if objid in new_robot_state.objects_found
            # Object found - deterministic belief
            new_object_beliefs[objid] = Dict(obj.pose => 1.0)
        elseif a == LOOK && haskey(o.objposes, objid)
            # Got observation for this object
            obs_pos = o.objposes[objid]
            
            if obs_pos !== nothing
                # Detected at position
                new_object_beliefs[objid] = update_object_belief_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state, obs_pos
                )
            else
                # NULL observation (not detected)
                new_object_beliefs[objid] = update_object_belief_not_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state
                )
            end
        else
            # No observation - unchanged
            new_object_beliefs[objid] = b.object_beliefs[objid]
        end
    end
    
    return MOSBelief{K}(new_robot_state, new_object_beliefs)
end

#=
function POMDPs.update(up::FactoredBeliefUpdater{K}, b::MOSBelief{K}, a::Int, o::MOSObservation) where K
    pomdp = up.pomdp
    
    #println("  [Belief Update] Action: $(action_name(a)), Observation: $(length(o.objposes)) objects")
    
    # Compute next robot state DIRECTLY without using transition
    new_robot_state = compute_next_robot_state(pomdp, b.robot_state, a)
    
    # Update each object belief
    new_object_beliefs = Dict{Int, Dict{MOSPos2D, Float64}}()
    
    for obj in pomdp.target_objects
        objid = obj.objid
        
        if objid in new_robot_state.objects_found
            # Object was just found or already found
            new_object_beliefs[objid] = Dict(obj.pose => 1.0)
            #println("    Object $objid: FOUND at $(obj.pose)")
        elseif a == LOOK && haskey(o.objposes, objid)
            # Observation exists for this object
            obs_pos = o.objposes[objid]
            
            if obs_pos !== nothing
                new_object_beliefs[objid] = update_object_belief_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state, obs_pos
                )
                #println("    Object $objid: DETECTED at $obs_pos")
            else
                new_object_beliefs[objid] = update_object_belief_not_detected(
                    pomdp, b.object_beliefs[objid], new_robot_state
                )
                #println("    Object $objid: NOT detected (NULL)")
            end
        else
            # No observation - belief unchanged
            new_object_beliefs[objid] = b.object_beliefs[objid]
            #println("    Object $objid: NO observation (belief unchanged)")
        end
    end
    
    return MOSBelief{K}(new_robot_state, new_object_beliefs)
end

"""
Compute next robot state directly from action (deterministic).
"""
function compute_next_robot_state(pomdp::MOSPOMDP{K}, robot_state::RobotState, a::Int) where K
    if a == FIND
        # FIND action - check which object to add to found set
        robot_pos = MOSPos2D(robot_state.pose[1], robot_state.pose[2])
        new_found = copy(robot_state.objects_found)
        
        # Check if robot is at any object location
        if robot_state.camera_direction == :look
            for obj in pomdp.target_objects
                if obj.objid ∉ robot_state.objects_found
                    if in_sensor_range(pomdp, robot_state.pose, obj.pose)
                        # Found this object!
                        push!(new_found, obj.objid)
                        break  # Only find one object per FIND action
                    end
                end
            end
        end
        
        return RobotState(
            robot_state.robot_id,  # ✓ Fixed: robot_id not objid
            robot_state.pose,
            new_found,
            nothing  # Clear camera state
        )
        
    elseif a == LOOK
        # LOOK action - set camera state
        return RobotState(
            robot_state.robot_id,  # ✓ Fixed
            robot_state.pose,
            robot_state.objects_found,
            :look
        )
        
    elseif a in MOTION_ACTIONS
        # Movement action - update position
        new_pose = compute_next_position(pomdp, robot_state.pose, a)
        
        return RobotState(
            robot_state.robot_id,  # ✓ Fixed
            new_pose,
            robot_state.objects_found,
            nothing
        )
    else
        # Unknown action - no change
        return robot_state
    end
end

"""
Compute next position from motion action.
"""
function compute_next_position(pomdp::MOSPOMDP, pose::MOSPos, a::Int)
    x, y, θ = pose
    
    if a == MOVE_NORTH
        new_y = min(y + 1, pomdp.map_size[2])
        return MOSPos(x, new_y, 3)
    elseif a == MOVE_SOUTH
        new_y = max(y - 1, 1)
        return MOSPos(x, new_y, 1)
    elseif a == MOVE_EAST
        new_x = min(x + 1, pomdp.map_size[1])
        return MOSPos(new_x, y, 0)
    elseif a == MOVE_WEST
        new_x = max(x - 1, 1)
        return MOSPos(new_x, y, 2)
    else
        return pose  # No movement
    end
end
=#