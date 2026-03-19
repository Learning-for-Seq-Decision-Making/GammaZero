# oo_pomcp_solver_fixed.jl
# CORRECT implementation: Wrap existing POMCP solver with factored belief updater

using MultiObjectSearch
using POMDPs
using POMDPTools
using BasicPOMCP
using Random
using Statistics
using ParticleFilters

include("factored_belief_updater.jl")

export OO_POMCP_Solver, solve_oo_pomcp

"""
    OO_POMCP_Solver
    
Wrapper that uses standard POMCP with factored belief updates.
"""
struct OO_POMCP_Solver
    tree_queries::Int
    c::Float64
    max_depth::Int
    rng::AbstractRNG
    
    function OO_POMCP_Solver(;
        tree_queries::Int = 1000,
        c::Float64 = 100.0,
        max_depth::Int = 50,
        rng::AbstractRNG = Random.GLOBAL_RNG
    )
        return new(tree_queries, c, max_depth, rng)
    end
end

"""
    solve_oo_pomcp(pomdp::MOSPOMDP; kwargs...)
    
Create OO-POMCP policy using BasicPOMCP with factored beliefs.
"""
function solve_oo_pomcp(pomdp::MOSPOMDP{K}; 
                        tree_queries::Int = 1000,
                        c::Float64 = 100.0,
                        max_depth::Int = 50,
                        rng::AbstractRNG = Random.GLOBAL_RNG) where K
    
    # Create standard POMCP solver
    pomcp_solver = POMCPSolver(
        tree_queries = tree_queries,
        c = c,
        max_depth = max_depth,
        rng = rng
    )
    
    # Solve to get policy
    pomcp_policy = solve(pomcp_solver, pomdp)
    
    # Wrap with factored belief updater
    return OO_POMCP_Policy{K}(pomcp_policy, pomdp)
end

"""
    OO_POMCP_Policy
    
Policy wrapper that uses factored belief updates.
"""
struct OO_POMCP_Policy{K} <: Policy
    pomcp_policy::Policy
    pomdp::MOSPOMDP{K}
    factored_updater::FactoredBeliefUpdater{K}
    
    function OO_POMCP_Policy{K}(pomcp_policy::Policy, pomdp::MOSPOMDP{K}) where K
        updater = FactoredBeliefUpdater{K}(pomdp)
        return new{K}(pomcp_policy, pomdp, updater)
    end
end

"""
    POMDPs.action(policy::OO_POMCP_Policy, b::MOSBelief)
    
Select action using POMCP tree search, sampling from factored belief.
"""
#=
function POMDPs.action(policy::OO_POMCP_Policy{K}, b::MOSBelief{K}) where K
    # Check if terminal (all objects found)
    if length(b.robot_state.objects_found) == K
        # Terminal state - return dummy action (won't be used)
        return MOVE_NORTH
    end
    
    # Convert factored belief to particle collection for POMCP
    particles = sample_particles_from_factored_belief(policy.pomdp, b, 1000)
    
    # Let POMCP policy select action based on these particles
    return action(policy.pomcp_policy, particles)
end
=#


function POMDPs.action(policy::OO_POMCP_Policy{K}, b::MOSBelief{K}) where K
    # Check if terminal
    if length(b.robot_state.objects_found) == K
        return MOVE_NORTH
    end
    
    # ✅ DEBUG: Print belief entropy
    #println("  [OO-POMCP Action Selection]")
    #=
    for obj in policy.pomdp.target_objects
        if obj.objid ∉ b.robot_state.objects_found
            entropy = -sum(p * log(p) for p in values(b.object_beliefs[obj.objid]) if p > 0)
            println("    Object $(obj.objid) entropy: $(round(entropy, digits=3))")
        end
    end
    =#
    for obj in policy.pomdp.target_objects
        if obj.objid ∉ b.robot_state.objects_found
            entropy = -sum(p * log(p) for p in values(b.object_beliefs[obj.objid]) if p > 0)
            
            # Find most likely position
            max_prob = maximum(values(b.object_beliefs[obj.objid]))
            likely_pos = first([pos for (pos, prob) in b.object_beliefs[obj.objid] if prob == max_prob])
            distance = norm([b.robot_state.pose[1], b.robot_state.pose[2]] - likely_pos)
            
            #println("    Object $(obj.objid) entropy: $(round(entropy, digits=3)), likely at $likely_pos (dist: $(round(distance, digits=1)))")
        end
    end
    
    # Convert factored belief to particles
    particles = sample_particles_from_factored_belief(policy.pomdp, b, 1000)
    
    # Let POMCP select action
    action_selected = action(policy.pomcp_policy, particles)
    #println("    Selected action: $(action_name(action_selected))")
    
    return action_selected
end

"""
    POMDPs.updater(policy::OO_POMCP_Policy)
"""
function POMDPs.updater(policy::OO_POMCP_Policy)
    return policy.factored_updater
end

"""
    sample_particles_from_factored_belief(pomdp, b, n)
    
Convert factored belief to particle collection for POMCP.
CRITICAL FIX: Respect which objects have been found!
"""
function sample_particles_from_factored_belief(pomdp::MOSPOMDP{K}, b::MOSBelief{K}, n::Int) where K
    particles = MOSState{K}[]
    
    # Get which objects have been found
    found_objects = b.robot_state.objects_found
    
    for _ in 1:n
        # Robot state is deterministic and known
        robot_state = b.robot_state
        
        # Sample object positions
        sampled_objects = ObjectState[]
        
        for obj in pomdp.target_objects
            if obj.objid in found_objects
                # Object already found - use TRUE position from POMDP
                push!(sampled_objects, obj)
            else
                # Object not found - sample from belief distribution
                sampled_pos = sample_from_distribution(b.object_beliefs[obj.objid])
                push!(sampled_objects, ObjectState(obj.objid, obj.objclass, sampled_pos))
            end
        end
        
        # Create consistent state
        s = MOSState(robot_state, SVector{K}(sampled_objects...), pomdp.obstacles)
        push!(particles, s)
    end
    
    return ParticleCollection(particles)
end

"""
    sample_from_distribution(dist::Dict{MOSPos2D, Float64})
    
Sample a position from a probability distribution.
"""
function sample_from_distribution(dist::Dict{MOSPos2D, Float64})
    if isempty(dist)
        error("Cannot sample from empty distribution")
    end
    
    positions = collect(keys(dist))
    probabilities = [dist[pos] for pos in positions]
    
    # Normalize
    total = sum(probabilities)
    if total ≈ 0.0
        # Uniform fallback
        return rand(positions)
    end
    
    probabilities ./= total
    
    # Sample using cumulative distribution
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
POMDPs.solve for OO_POMCP_Solver
"""
function POMDPs.solve(solver::OO_POMCP_Solver, pomdp::MOSPOMDP{K}) where K
    return solve_oo_pomcp(pomdp; 
                         tree_queries=solver.tree_queries,
                         c=solver.c,
                         max_depth=solver.max_depth,
                         rng=solver.rng)
end

#=
# Support for RearrangePOMDP
function POMDPs.solve(solver::OO_POMCP_Solver, pomdp::RearrangePOMDP)
    # Create standard POMCP solver
    pomcp_solver = POMCPSolver(
        tree_queries = solver.tree_queries,
        c = solver.c,
        max_depth = solver.max_depth,
        rng = solver.rng
    )
    
    # Solve to get policy
    pomcp_policy = solve(pomcp_solver, pomdp)
    
    # Return wrapper policy for Rearrangement domain
    return RearrangementOOPOMCPPolicy(pomcp_policy, pomdp)
end

struct RearrangementOOPOMCPPolicy <: Policy
    pomcp_policy::Policy
    pomdp::RearrangePOMDP
end

function POMDPs.action(policy::RearrangementOOPOMCPPolicy, belief)
    return POMDPs.action(policy.pomcp_policy, belief)
end

function POMDPs.updater(policy::RearrangementOOPOMCPPolicy)
    # Use standard particle filter for now
    return BootstrapFilter(policy.pomdp, 1000)
end
=#