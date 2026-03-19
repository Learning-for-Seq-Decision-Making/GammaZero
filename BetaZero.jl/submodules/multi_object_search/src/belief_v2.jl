# belief.jl
# Belief representation and update for MultiObjectSearch

# --- ALL `using` STATEMENTS MUST GO AT THE TOP ---
using POMDPs
using POMDPTools
using ParticleFilters
using Random
using LinearAlgebra
using StatsBase: Weights, sample
using BetaZero: BootstrapFilter # <-- THIS IS THE CRITICAL FIX
# --- END OF `using` STATEMENTS ---


# Export the types and functions from this file
export MOSBelief, MOSParticleFilter, initialize_belief, update_belief

"""
    MOSBelief
Object-oriented belief representation for MOS
Maintains separate beliefs over each object's location
"""
struct MOSBelief{K}
    robot_state::RobotState  # Known robot state
    object_beliefs::Dict{Int, Any}  # objid -> belief distribution over positions
end

# Initialize belief for the FACTORED (MOSBelief) type
# This is NOT used by the particle filters but is part of your original file
function initialize_belief(pomdp::MOSPOMDP{K}; 
                          prior::Union{Nothing, Dict{Int, Dict{MOSPos2D, Float64}}}=nothing,
                         num_particles::Int=100) where K
    
    # Robot state is fully observable
    robot_state = pomdp.robot_init_state
    
    # Initialize object beliefs
    object_beliefs = Dict{Int, Any}()
    
    for obj in pomdp.target_objects
        if prior !== nothing && haskey(prior, obj.objid)
            
# Use provided prior
            object_beliefs[obj.objid] = prior[obj.objid]
        else
            # Uniform prior over all positions
            uniform_dist = Dict{MOSPos2D, Float64}()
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
    end
    
    return MOSBelief{K}(robot_state, object_beliefs)
end

# Belief update for the FACTORED (MOSBelief) type
function update_belief(pomdp::MOSPOMDP{K}, b::MOSBelief{K}, a::Int, o::MOSObservation, sp::MOSState{K}) where K
    # Update robot state (fully observable)
    new_robot_state = sp.robot_state
    
    # Update object beliefs based on observation
    new_object_beliefs  = Dict{Int, Any}()
    
    if a == LOOK && !isempty(o.objposes)
        # Got observations - update beliefs
        for obj in pomdp.target_objects
            if is_object_found(sp, obj.objid)
                # Object already found - no uncertainty
                new_object_beliefs[obj.objid] = Dict(obj.pose => 1.0)
       elseif haskey(o.objposes, obj.objid) && o.objposes[obj.objid] !== nothing
                # Object observed at specific position
                obs_pos = o.objposes[obj.objid]
                new_object_beliefs[obj.objid] = Dict(obs_pos => 1.0)
            else
                
# Object not observed - update belief based on sensor model
                old_belief = b.object_beliefs[obj.objid]
                new_belief = Dict{MOSPos2D, Float64}()
                
                for (pos, prob) in old_belief
   # Compute likelihood of not observing object at this position
                    in_range = in_sensor_range(pomdp, new_robot_state.pose, pos)
                    alpha, beta, gamma = compute_sensor_params(pomdp, in_range)
                    
                   
 # Probability of not observing given position
                    likelihood = gamma  # Probability of NULL observation
                    new_belief[pos] = prob * likelihood
                end
                
         
       # Normalize
                total = sum(values(new_belief))
                if total > 0
                    for pos in keys(new_belief)
                        new_belief[pos] /= total
              end
                else
                    # Fall back to uniform if normalization fails
                    new_belief = b.object_beliefs[obj.objid]
                end
           
                new_object_beliefs[obj.objid] = new_belief
            end
        end
    else
        # No observation update - just propagate beliefs
        for obj in pomdp.target_objects
            if is_object_found(sp, obj.objid)
         new_object_beliefs[obj.objid] = Dict(obj.pose => 1.0)
            else
                new_object_beliefs[obj.objid] = b.object_beliefs[obj.objid]
            end
        end
    end
    
    return MOSBelief{K}(new_robot_state, new_object_beliefs)
end

# -------------------------------------------------------------------
# --- PARTICLE FILTER SECTION ---
# -------------------------------------------------------------------

# Create a particle filter updater for MOS
struct MOSParticleFilter{K} <: Updater
    pomdp::MOSPOMDP{K}
    n_particles::Int
    rng::AbstractRNG
end

function 
MOSParticleFilter(pomdp::MOSPOMDP{K}, n_particles::Int=1000; rng=Random.GLOBAL_RNG) where K
    return MOSParticleFilter{K}(pomdp, n_particles, rng)
end

# ---
# FIX 1: Corrected initialize_belief for YOUR MOSParticleFilter
# This fixes `compare_pomcp_oo_pomcp.jl`
# ---
"""
Creates an initial UNCERTAIN particle belief for the MOSParticleFilter.
It IGNORES the `dist` (the deterministic true state) and creates
its own distribution of random particles.
"""
function POMDPs.initialize_belief(up::MOSParticleFilter{K}, dist) where K
    particles = MOSState{K}[]

    # --- Find all valid spawn locations ---
    valid_positions = MOSPos2D[]
    robot_start_pos = MOSPos2D(up.pomdp.robot_init_state.pose[1], up.pomdp.robot_init_state.pose[2])
    obstacle_poses = Set(obs.pose for obs in up.pomdp.obstacles)
    
    for x in 1:up.pomdp.map_size[1], y in 1:up.pomdp.map_size[2]
        pos = MOSPos2D(x, y)
        if pos != robot_start_pos && !(pos in obstacle_poses)
            push!(valid_positions, pos)
        end
    end
    if isempty(valid_positions)
        error("No valid positions for objects to spawn in!")
    end
    # --- [End find valid locations] ---

    # Sample N particles, each with a random state
    for _ in 1:up.n_particles
        # Robot state is known
        robot_state = up.pomdp.robot_init_state

        # Each target object is placed at a random valid location
        target_states = SVector{K, ObjectState}([
            ObjectState(obj.objid, obj.objclass, rand(up.rng, valid_positions))
            for obj in up.pomdp.target_objects
        ])
        
        s = MOSState(robot_state, target_states, up.pomdp.obstacles)
        push!(particles, s)
    end
    
    return ParticleCollection(particles)
end


# ---
# FIX 2: NEW function to teach the GENERIC BootstrapFilter
# This fixes `gammazero_utils.jl` for the `mos_2d` domain
# ---
"""
    ParticleFilters.initialize_belief(pf::BootstrapFilter, pomdp::MOSPOMDP{K}, dist)

This "teaches" the generic BootstrapFilter how to create an UNCERTAIN
belief for the MOS domain, without affecting other domains.
It IGNORES the 'dist' (the deterministic true state) and creates
its own uniform distribution of particles.
"""
function ParticleFilters.initialize_belief(
    pf::BootstrapFilter, 
    pomdp::MOSPOMDP{K}, 
    dist # We ignore this, as it's the deterministic initial state
) where K
    
    particles = MOSState{K}[]

    # --- Find all valid spawn locations ---
    valid_positions = MOSPos2D[]
    robot_start_pos = MOSPos2D(pomdp.robot_init_state.pose[1], pomdp.robot_init_state.pose[2])
    obstacle_poses = Set(obs.pose for obs in pomdp.obstacles)
    
    for x in 1:pomdp.map_size[1], y in 1:pomdp.map_size[2]
        pos = MOSPos2D(x, y)
        if pos != robot_start_pos && !(pos in obstacle_poses)
            push!(valid_positions, pos)
        end
    end
    if isempty(valid_positions)
        error("No valid positions for objects to spawn in!")
    end
    # --- [End find valid locations] ---

    # Sample N particles, each with a random state
    for _ in 1:n_particles(pf)
        # Robot state is known
        robot_state = pomdp.robot_init_state

        # Each target object is placed at a random valid location
        target_states = SVector{K, ObjectState}([
            ObjectState(obj.objid, obj.objclass, rand(pf.rng, valid_positions))
            for obj in pomdp.target_objects
        ])
        
        s = MOSState(robot_state, target_states, pomdp.obstacles)
        push!(particles, s)
    end
    
    return ParticleCollection(particles)
end


# Update belief for particle filter
function POMDPs.update(up::MOSParticleFilter{K}, b::ParticleCollection{MOSState{K}}, a::Int, o::MOSObservation) where K
    # Standard particle filter update
    
new_particles = MOSState{K}[]
    weights = Float64[]
    
    for s in particles(b)
        # Transition
        sp_dist = transition(up.pomdp, s, a)
        sp = rand(up.rng, sp_dist)
        
        # Weight by observation likelihood
        obs_dist = observation(up.pomdp, a, sp)
        w = pdf(obs_dist, o)
  
        push!(new_particles, sp)
        push!(weights, w)
    end
    
    # Normalize weights
    total_weight = sum(weights)
    if total_weight > 0
        weights ./= total_weight
    else
        # Uniform weights if all zero
        weights .= 1.0 / length(weights)
    end
    
    # Resample
   resampled = MOSState{K}[]
    for _ in 1:up.n_particles
        idx = sample(up.rng, 1:length(new_particles), Weights(weights))
        push!(resampled, new_particles[idx])
    end
    
    return ParticleCollection(resampled)
end