# scripts/train_lightdark_graph_seq.jl
# Main training functions for GammaZero on LightDark problem

using POMDPs
using POMDPTools
using ParticleFilters
using ParticleBeliefs 
using Random
using Statistics
using ProgressMeter
using Plots
using BSON
using JLD2
using StatsBase

# Import evaluation modes
#using ..GammaZeroEvaluation: EvalMode, VALUE_ONLY, POLICY_ONLY, VALUE_AND_POLICY, RAW_POLICY, RAW_VALUE

# MCTS data collector using BetaZero's BeliefMDP
mutable struct LightDarkMCTSCollector
    mcts_solver
    bmdp::BeliefMDP
    pomdp::LightDarkPOMDP
    updater
end

"""
    create_mcts_collector(pomdp, updater; kwargs...)

Create an MCTS collector for generating training data.
"""
function create_mcts_collector(pomdp::LightDarkPOMDP, updater;
                              n_iterations::Int=100,
                              exploration_constant::Float64=1.0,
                              k_action::Float64=2.0,
                              alpha_action::Float64=0.25)
    
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    
    mcts_solver = BetaZero.DPWSolver(
        n_iterations=n_iterations,
        depth=50,
        exploration_constant=exploration_constant,
        k_action=k_action,
        alpha_action=alpha_action,
        k_state=2.0,
        alpha_state=0.1,
        tree_in_info=true,
        show_progress=false,
        estimate_value=(bmdp, b, d) -> 0.0
    )
    
    return LightDarkMCTSCollector(mcts_solver, bmdp, pomdp, updater)
end

# Override GammaZero functions for MCTS integration
function GammaZero.solve_for_action_value(collector::EvaluationFramework.GeneralMCTSCollector, belief)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    a = POMDPs.action(planner, belief)
    
    value = 0.0
    try
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            if hasproperty(tree, :q) && !isempty(tree.q)
                root_idx = tree.s_lookup[belief]
                if haskey(tree.q, (root_idx, a))
                    value = tree.q[(root_idx, a)]
                end
            elseif hasproperty(tree, :v) && !isempty(tree.v)
                value = tree.v[1]
            end
        end
    catch e
        @debug "Could not extract value from tree: $e"
    end
    
    return a, value
end

function GammaZero.compute_policy_vector(collector::EvaluationFramework.GeneralMCTSCollector, belief, pomdp::LightDarkPOMDP)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    
    action_space = POMDPs.actions(pomdp)
    policy_vec = zeros(Float32, length(action_space))
    
    try
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            
            if hasproperty(tree, :n) && hasproperty(tree, :s_lookup)
                root_idx = get(tree.s_lookup, belief, 0)
                
                if root_idx > 0
                    total_visits = 0
                    
                    for (i, a) in enumerate(action_space)
                        key = (root_idx, a)
                        if haskey(tree.n, key)
                            n = tree.n[key]
                            policy_vec[i] = n
                            total_visits += n
                        end
                    end
                    
                    if total_visits > 0
                        policy_vec ./= total_visits
                    else
                        policy_vec .= 1.0 / length(action_space)
                    end
                else
                    policy_vec .= 1.0 / length(action_space)
                end
            else
                policy_vec .= 1.0 / length(action_space)
            end
        else
            policy_vec .= 1.0 / length(action_space)
        end
    catch e
        @debug "Could not extract policy from tree: $e"
        policy_vec .= 1.0 / length(action_space)
    end
    
    # Add exploration noise
    ε = 0.1
    policy_vec = (1 - ε) * policy_vec .+ ε / length(action_space)
    
    return policy_vec
end

"""
    collect_lightdark_graph_data_sequential(pomdp, collector, updater; kwargs...)

Domain-specific data collection for LightDark.
This is kept for backward compatibility but now uses GammaZero's collect_graph_data internally.
"""
function collect_lightdark_graph_data_sequential(pomdp::LightDarkPOMDP, 
                                                collector::EvaluationFramework.GeneralMCTSCollector,
                                                updater;
                                                n_episodes::Int=1000,
                                                max_steps::Int=100)
    
    all_graph_data = GammaZero.GraphData[]
    
    progress = Progress(n_episodes, desc="Collecting data (sequential): ")
    
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        
        s0 = rand(POMDPs.initialstate(pomdp))
        b0 = initialize_belief(updater, POMDPs.initialstate(pomdp))
        
        s = s0
        b = b0
        
        for t in 1:max_steps
            # Convert belief to graph
            particles = ParticleFilters.particles(b)
            weights = ones(length(particles)) / length(particles)
            
            ld_particles = [LightDarkBeliefParticle(p.y, w) 
                          for (p, w) in zip(particles, weights)]
            ld_belief = LightDarkBelief(ld_particles)
            
            # First convert to intermediate graph representation
            graph = lightdark_belief_to_hetero_graph(ld_belief, 20)
            
            # CRITICAL: Convert to GNNHeteroGraph that the GNN can process
            gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
           
            # Get optimal action and value from MCTS
            a, v = GammaZero.solve_for_action_value(collector, b)
            π = GammaZero.compute_policy_vector(collector, b, pomdp)
            
            # Store graph data with the GNNHeteroGraph
            graph_data = GammaZero.GraphData(
                gnn_graph,  # Use the GNNHeteroGraph
                Float32(v), 
                Float32.(π),
                Dict(:timestep => t, :action => a, :episode => ep)
            )
            push!(all_graph_data, graph_data)
            
            # Step environment
            sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
            bp = POMDPs.update(updater, b, a, o)
            
            # Check terminal
            if POMDPs.isterminal(pomdp, sp)
                break
            end
            
            s = sp
            b = bp
        end
        
        ProgressMeter.next!(progress)
    end
    
    return all_graph_data
end

# Helper function for belief initialization
function initialize_belief(updater::ParticleHistoryBeliefUpdater, dist)
    particles = [rand(dist) for _ in 1:updater.pf.n_init]
    particle_collection = ParticleCollection(particles)
    return ParticleHistoryBelief(particle_collection, [], [])
end

# Also define in GammaZeroEvaluation module
function GammaZeroEvaluation.initialize_belief(updater::ParticleHistoryBeliefUpdater, dist)
    initialize_belief(updater, dist)
end

# Override GammaZero's initialize_belief for LightDark domain
function GammaZero.initialize_belief(updater::ParticleHistoryBeliefUpdater, dist)
    initialize_belief(updater, dist)
end

# Export functions
export create_mcts_collector
export collect_lightdark_graph_data_sequential
export initialize_belief