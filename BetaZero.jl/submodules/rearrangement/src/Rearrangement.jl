# ============================================================================
# src/Rearrangement.jl - Main Module
# ============================================================================

module Rearrangement

using MultiObjectSearch
using MultiObjectSearch: MOSPos, MOSPos2D, in_sensor_range, 
                         compute_sensor_params,
                         MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH, LOOK

using POMDPs
using POMDPTools
using StaticArrays
using LinearAlgebra
using Random
using Compose
import Random


include("types.jl")
include("actions.jl")
include("transition.jl")
include("observations.jl")
include("reward.jl")
include("belief.jl")
include("heuristics.jl")
include("guided_rollout.jl")
include("visualization.jl")

Base.rand(rng::Random.AbstractRNG, d::Deterministic{<:RearrangeState}) = d.val

function POMDPs.initialstate(pomdp::RearrangePOMDP)
    return Deterministic(RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    ))
end

export
    RearrangePOMDP, RearrangeState, RearrangeRobotState,
    RearrangeObjectState, RearrangeObservation, RearrangeBelief,
    MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH, LOOK,
    ROTATE_LEFT, ROTATE_RIGHT, PICK,
    initialize_belief, update_belief, action_name,
    RearrangeGreedyPolicy, RearrangeRandomPolicy,
    GuidedRolloutPolicy, create_guided_pomcp_solver

end