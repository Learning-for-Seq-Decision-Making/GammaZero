# Action space for MultiObjectSearch

using LinearAlgebra

# Export action constants and functions
export MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH, LOOK, FIND, 
       ACTION_NAMES, MOTION_ACTIONS, action_name, is_valid_action

# Action types
const MOVE_EAST = 1
const MOVE_WEST = 2
const MOVE_NORTH = 3
const MOVE_SOUTH = 4
const LOOK = 5
const FIND = 6

const ACTION_NAMES = Dict(
    MOVE_EAST => "move-east",
    MOVE_WEST => "move-west",
    MOVE_NORTH => "move-north",
    MOVE_SOUTH => "move-south",
    LOOK => "look",
    FIND => "find"
)


const MOTION_ACTIONS = [MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH]

# Action space is always the same for MOS
POMDPs.actions(pomdp::MOSPOMDP) = 1:6
POMDPs.actionindex(pomdp::MOSPOMDP, a::Int) = a

#=
# State-dependent actions (optional, for smarter policies)
function POMDPs.actions(pomdp::MOSPOMDP, s::MOSState)
    # All actions always available, but some may have penalties
    return 1:6
end
=#

function POMDPs.actions(pomdp::MOSPOMDP, s::MOSState)
    # If we just looked, LOOK is not available
    if s.robot_state.camera_direction === :look
        return [MOVE_EAST, MOVE_WEST, MOVE_NORTH, MOVE_SOUTH, FIND]  # 5 actions
    else
        return 1:6  # All 6 actions available
    end
end

# Belief-dependent actions
function POMDPs.actions(pomdp::MOSPOMDP, b)
    # For belief states, return all possible actions
    return 1:6
end

# Check if an action is valid in a given state
function is_valid_action(pomdp::MOSPOMDP, s::MOSState, a::Int)
    if a in MOTION_ACTIONS
        # Check if movement is possible
        new_pose = move_robot(pomdp, s.robot_state.pose, a, s)
        return new_pose != s.robot_state.pose  # Movement succeeded
    elseif a == LOOK
        # Look is always valid
        return true
    elseif a == FIND
        # Find is only meaningful after Look
        return s.robot_state.camera_direction === :look
    end
    return false
end

# Get action name for display
function action_name(a::Int)
    return get(ACTION_NAMES, a, "unknown")
end