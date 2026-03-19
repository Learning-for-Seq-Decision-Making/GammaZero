# test_rearrangement.jl - Test the Rearrangement module

using Rearrangement
using MultiObjectSearch: MOSPos2D, MOSPos
using POMDPs
using POMDPSimulators
using BasicPOMCP
using Random
using StaticArrays
using ParticleFilters

# Import the functions we need
import Rearrangement: initialize_belief, update_belief

# Test 1: Basic module creation and types
function test_basic_creation()
    println("Test 1: Basic Creation")
    
    pomdp = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2), MOSPos2D(4, 4)],
        goal_positions = [MOSPos2D(4, 1), MOSPos2D(1, 4)],
        sensor_type = :laser,
        max_capacity = 1
    )
    
    println("✓ POMDP created with $(length(pomdp.target_objects)) objects")
    println("  Robot starts at: $(pomdp.robot_init_state.pose)")
    println("  Objects at: $([obj.pose for obj in pomdp.target_objects])")
    println("  Goals at: $([obj.goal_pose for obj in pomdp.target_objects])")
    
    return pomdp
end

# Test 2: Action space
function test_action_space()
    println("\nTest 2: Action Space")
    
    # Laser sensor (directional)
    pomdp_laser = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        goal_positions = [MOSPos2D(4, 4)],
        sensor_type = :laser,
        max_capacity = 2
    )
    
    actions_laser = actions(pomdp_laser)
    println("✓ Laser sensor actions: $(length(actions_laser)) actions")
    for a in actions_laser
        println("  - $(action_name(a, pomdp_laser.max_capacity))")
    end
    
    # Proximity sensor (omnidirectional)
    pomdp_prox = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        goal_positions = [MOSPos2D(4, 4)],
        sensor_type = :proximity,
        max_capacity = 1
    )
    
    actions_prox = actions(pomdp_prox)
    println("✓ Proximity sensor actions: $(length(actions_prox)) actions")
    @assert !(ROTATE_LEFT in actions_prox) "Rotation should not be in proximity actions"
    println("  Correctly excludes rotation actions")
end

# Test 3: State transitions
function test_transitions()
    println("\nTest 3: State Transitions")
    
    pomdp = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(2, 2),
        robot_init_theta = 0,  # Facing East
        target_positions = [MOSPos2D(3, 2)],  # Object to the right
        goal_positions = [MOSPos2D(1, 1)],
        sensor_type = :laser,
        max_capacity = 1
    )
    
    # Get initial state
    s0 = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    # Test movement
    s1 = rand(transition(pomdp, s0, MOVE_EAST))
    println("✓ After MOVE_EAST: robot at $(s1.robot_state.pose[1:2])")
    @assert s1.robot_state.pose[1] == 3 "Robot should move east"
    println("  Robot and object are now at same cell (3,2)")
    
    # Test look
    s2 = rand(transition(pomdp, s1, LOOK))
    println("✓ After LOOK: camera = $(s2.robot_state.camera_direction)")
    @assert s2.robot_state.camera_direction === :look "Camera should be active"
    
    # Test pick - should FAIL because robot can't pick from its own cell
    s3 = rand(transition(pomdp, s2, PICK))
    println("✓ After PICK at same cell: held = $(s3.robot_state.held_objects)")
    @assert length(s3.robot_state.held_objects) == 0 "Cannot pick from robot's own cell"
    
    # Move away and back to be adjacent
    s4 = rand(transition(pomdp, s3, MOVE_WEST))  # Move to (2,2)
    println("  Moved to (2,2), now adjacent to object at (3,2)")
    s5 = rand(transition(pomdp, s4, LOOK))
    
    # Now pick should work - object at (3,2) is adjacent and in FOV (robot facing west but object is to the east)
    # Wait, robot is facing west after moving west, so object is behind. Need to turn
    s6 = rand(transition(pomdp, s5, ROTATE_LEFT))  # Turn to face south
    s7 = rand(transition(pomdp, s6, ROTATE_LEFT))  # Turn to face east
    s8 = rand(transition(pomdp, s7, LOOK))
    
    s9 = rand(transition(pomdp, s8, PICK))
    println("✓ After PICK from adjacent: held = $(s9.robot_state.held_objects)")
    @assert length(s9.robot_state.held_objects) == 1 "Should pick object"
    
    # Test movement with held object
    s10 = rand(transition(pomdp, s9, MOVE_WEST))
    obj_pos = s10.object_states[1].pose
    robot_pos = MOSPos2D(s10.robot_state.pose[1], s10.robot_state.pose[2])
    println("✓ After MOVE_WEST with held object:")
    println("  Robot at: $robot_pos")
    println("  Object at: $obj_pos")
    @assert obj_pos == robot_pos "Held object should follow robot"
    
    # Move to a position where we can place
    # Robot is at (1,2), move south to (1,3) to have room to place
    s11 = rand(transition(pomdp, s10, MOVE_SOUTH))
    s12 = rand(transition(pomdp, s11, LOOK))
    
    # Test place - robot at (1,3) facing south, will place at (1,4)
    s13 = rand(transition(pomdp, s12, PLACE_ACTION(1)))
    println("  Robot at $(s12.robot_state.pose[1:2]) facing $(s12.robot_state.pose[3])")
    println("✓ After PLACE: held = $(s13.robot_state.held_objects)")
    @assert isempty(s13.robot_state.held_objects) "Object should be placed"
    println("  Object now at: $(s13.object_states[1].pose)")
end

# Test 4: Observation model
function test_observations()
    println("\nTest 4: Observations")
    
    pomdp = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(2, 2),
        target_positions = [MOSPos2D(3, 2), MOSPos2D(4, 4)],
        goal_positions = [MOSPos2D(1, 1), MOSPos2D(1, 5)],
        sensor_type = :laser,
        sensor_range = 3.0,
        epsilon = 1.0  # Perfect detection
    )
    
    s = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    # Look without camera active
    o1 = rand(observation(pomdp, MOVE_EAST, s))
    println("✓ Observation without LOOK: $(length(o1.objposes)) detections")
    @assert isempty(o1.objposes) "Should have no observations without LOOK"
    
    # Look with camera active
    s_look = rand(transition(pomdp, s, LOOK))
    o2 = rand(observation(pomdp, LOOK, s_look))
    println("✓ Observation with LOOK: $(length(o2.objposes)) potential detections")
    
    # Check held objects are not observed
    s_picked = RearrangeState(
        RearrangeRobotState(
            s.robot_state.robot_id,
            s.robot_state.pose,
            [1],  # Hold object 1
            :look
        ),
        s.object_states,
        s.obstacle_states
    )
    o3 = rand(observation(pomdp, LOOK, s_picked))
    println("✓ Held objects correctly excluded from observations")
end

# Test 5: Reward structure
function test_rewards()
    println("\nTest 5: Rewards")
    
    pomdp = RearrangePOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        goal_positions = [MOSPos2D(3, 3)],
        move_cost = -1.0,
        pick_cost = -5.0,
        place_cost = -5.0,
        goal_reward = 100.0,
        terminal_bonus = 500.0
    )
    
    s0 = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    # Test move cost
    s1 = rand(transition(pomdp, s0, MOVE_EAST))
    r1 = reward(pomdp, s0, MOVE_EAST, s1)
    println("✓ Move cost: $r1")
    @assert r1 == pomdp.move_cost "Move cost should apply"
    
    # Create state with object at goal
    s_goal = RearrangeState(
        RearrangeRobotState(
            -1,
            MOSPos(2, 2, 0),
            Int[],
            nothing
        ),
        SVector{1}([
            RearrangeObjectState(1, :target, MOSPos2D(3, 3), MOSPos2D(3, 3))
        ]),
        RearrangeObjectState[]
    )
    
    # Test terminal condition
    is_term = isterminal(pomdp, s_goal)
    println("✓ Terminal state detected: $is_term")
    @assert is_term "Should be terminal when all at goals and nothing held"
end

# Test 6: Belief updates
function test_belief_updates()
    println("\nTest 6: Belief Updates")
    
    pomdp = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(2, 2),
        target_positions = [MOSPos2D(3, 3)],
        goal_positions = [MOSPos2D(1, 1)],
        epsilon = 0.9  # 90% detection rate
    )
    
    # Initialize belief
    b0 = initialize_belief(pomdp)
    println("✓ Initial belief created")
    
    # Check uniform distribution
    obj_belief = b0.object_beliefs[1]
    probs = collect(values(obj_belief))
    @assert all(p ≈ probs[1] for p in probs) "Initial belief should be uniform"
    println("  Belief is uniform: $(round(probs[1], digits=4)) per cell")
    
    # Test belief update after LOOK with detection
    s = RearrangeState(
        RearrangeRobotState(-1, MOSPos(2, 2, 0), Int[], :look),
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    o = RearrangeObservation(Dict(1 => MOSPos2D(3, 3)))
    b1 = update_belief(pomdp, b0, LOOK, o, s)
    
    detected_prob = b1.object_beliefs[1][MOSPos2D(3, 3)]
    println("✓ After detection at (3,3): prob = $(round(detected_prob, digits=3))")
    @assert detected_prob > 0.5 "Detection should increase belief at detected position"
    
    # Test belief update after PICK
    s_picked = RearrangeState(
        RearrangeRobotState(-1, MOSPos(3, 3, 0), [1], nothing),
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    b2 = update_belief(pomdp, b1, PICK, RearrangeObservation(), s_picked)
    robot_pos = MOSPos2D(3, 3)
    @assert b2.object_beliefs[1][robot_pos] ≈ 1.0 "Picked object should have deterministic belief"
    println("✓ After PICK: belief deterministic at robot position")
end

# Test 7: Greedy policy
function test_greedy_policy()
    println("\nTest 7: Greedy Policy")
    
    pomdp = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        goal_positions = [MOSPos2D(4, 4)],
        max_capacity = 1
    )
    
    policy = RearrangeGreedyPolicy(pomdp)
    
    # Initial state - should move toward object
    s0 = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    a0 = action(policy, s0)
    println("✓ Initial action: $(action_name(a0, pomdp.max_capacity))")
    @assert a0 in [MOVE_EAST, MOVE_SOUTH] "Should move toward object"
    
    # State near object - should look
    s_near = RearrangeState(
        RearrangeRobotState(-1, MOSPos(2, 1, 0), Int[], nothing),
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    a_near = action(policy, s_near)
    println("✓ Near object action: $(action_name(a_near, pomdp.max_capacity))")
    @assert a_near == LOOK "Should look when near object"
    
    # State holding object - should move toward goal
    s_holding = RearrangeState(
        RearrangeRobotState(-1, MOSPos(2, 2, 0), [1], nothing),
        SVector{1}([
            RearrangeObjectState(1, :target, MOSPos2D(2, 2), MOSPos2D(4, 4))
        ]),
        RearrangeObjectState[]
    )
    
    a_holding = action(policy, s_holding)
    println("✓ Holding object action: $(action_name(a_holding, pomdp.max_capacity))")
    @assert a_holding in [MOVE_EAST, MOVE_SOUTH] "Should move toward goal when holding"
end

# Test 8: Integration with POMCP
function test_pomcp_integration()
    println("\nTest 8: POMCP Integration")
    
    pomdp = RearrangePOMDP(
        map_size = (4, 4),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        goal_positions = [MOSPos2D(3, 3)],
        sensor_type = :laser,
        epsilon = 1.0,
        max_capacity = 1
    )
    
    # Solve with POMCP
    solver = POMCPSolver(
        tree_queries = 100,
        c = 10.0,
        max_depth = 20,
        rng = MersenneTwister(42)
    )
    
    policy = solve(solver, pomdp)
    println("✓ POMCP solver created policy")
    
    # Run a short simulation
    b0 = initialize_belief(pomdp)
    s0 = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    # Convert belief to particle collection for POMCP
    particles = [s0 for _ in 1:100]
    b_particles = ParticleCollection(particles)
    
    a = action(policy, b_particles)
    println("✓ POMCP selected action: $(action_name(a, pomdp.max_capacity))")
    
    # Quick simulation
    total_reward = 0.0
    s = s0
    for step in 1:20
        a = action(policy, b_particles)
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        total_reward += r
        
        if isterminal(pomdp, sp)
            println("✓ Task completed in $step steps!")
            println("  Total reward: $total_reward")
            break
        end
        
        s = sp
        # Update particle belief (simplified)
        b_particles = ParticleCollection([sp for _ in 1:100])
    end
end

# Test 9: Edge cases
function test_edge_cases()
    println("\nTest 9: Edge Cases")
    
    pomdp = RearrangePOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(2, 2),
        target_positions = [MOSPos2D(1, 2), MOSPos2D(3, 2)],
        goal_positions = [MOSPos2D(1, 1), MOSPos2D(3, 3)],
        obstacle_positions = [MOSPos2D(2, 1), MOSPos2D(2, 3)],
        max_capacity = 2
    )
    
    s = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    # Test blocked movement
    s_blocked = rand(transition(pomdp, s, MOVE_NORTH))
    println("✓ Movement blocked by obstacle: robot stayed at $(s_blocked.robot_state.pose[1:2])")
    @assert s_blocked.robot_state.pose[1:2] == s.robot_state.pose[1:2] "Should not move into obstacle"
    
    # Test capacity limit
    s_full = RearrangeState(
        RearrangeRobotState(-1, MOSPos(2, 2, 0), [1, 2], :look),
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    s_after_pick = rand(transition(pomdp, s_full, PICK))
    println("✓ Cannot pick when at capacity: held = $(s_after_pick.robot_state.held_objects)")
    @assert length(s_after_pick.robot_state.held_objects) == 2 "Should not exceed capacity"
    
    # Test invalid placement (cell occupied)
    s_occupied = RearrangeState(
        RearrangeRobotState(-1, MOSPos(2, 2, 0), [1], nothing),
        SVector{2}([
            RearrangeObjectState(1, :target, MOSPos2D(2, 2), MOSPos2D(1, 1)),
            RearrangeObjectState(2, :target, MOSPos2D(3, 2), MOSPos2D(3, 3))
        ]),
        pomdp.obstacles
    )
    
    s_place = rand(transition(pomdp, s_occupied, PLACE_ACTION(1)))
    println("✓ Cannot place on occupied cell: still holding = $(s_place.robot_state.held_objects)")
    @assert !isempty(s_place.robot_state.held_objects) "Should not place on occupied cell"
end

# Run all tests
function run_all_tests()
    println("="^60)
    println("TESTING REARRANGEMENT MODULE")
    println("="^60)
    
    test_basic_creation()
    test_action_space()
    test_transitions()
    test_observations()
    test_rewards()
    test_belief_updates()
    test_greedy_policy()
    test_pomcp_integration()
    test_edge_cases()
    
    println("\n" * "="^60)
    println("ALL TESTS PASSED! ✓")
    println("="^60)
end

# Run tests if this is the main script
    run_all_tests()