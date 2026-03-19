# Comprehensive debugging checklist for Multi-Object Search

using MultiObjectSearch
using POMDPs
using POMDPSimulators
using Random

"""
Test 1: Verify basic LOOK-FIND sequence gives correct rewards
"""
function test_look_find_sequence()
    println("\n=== Test 1: LOOK-FIND Sequence ===")
    
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(2, 2),
        target_positions = [MOSPos2D(2, 2)],  # Object at robot position
        sensor_range = 3.0,
        epsilon = 1.0,  # Perfect sensor
        find_reward = 100.0,
        false_find_penalty = -100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    
    s0 = rand(initialstate(pomdp))
    println("Initial state: robot at $(s0.robot_state.pose), object at $(pomdp.target_objects[1].pose)")
    println("Objects found: $(collect(s0.robot_state.objects_found))")
    
    # Step 1: LOOK
    s1 = rand(transition(pomdp, s0, LOOK))
    r1 = reward(pomdp, s0, LOOK, s1)
    println("\nAfter LOOK:")
    println("  Camera direction: $(s1.robot_state.camera_direction)")
    println("  Reward: $r1 (expected: $(pomdp.look_cost))")
    @assert s1.robot_state.camera_direction === :look "Camera should be active"
    @assert r1 == pomdp.look_cost "LOOK should only cost look_cost"
    
    # Step 2: FIND (should succeed)
    s2 = rand(transition(pomdp, s1, FIND))
    r2 = reward(pomdp, s1, FIND, s2)
    println("\nAfter FIND:")
    println("  Objects found: $(collect(s2.robot_state.objects_found))")
    println("  Camera direction: $(s2.robot_state.camera_direction)")
    println("  Reward: $r2 (expected: $(pomdp.find_reward))")
    @assert length(s2.robot_state.objects_found) == 1 "Object should be found"
    @assert s2.robot_state.camera_direction === nothing "Camera should be cleared"
    @assert r2 == pomdp.find_reward "Should get full find reward"
    
    # Step 3: Try FIND without LOOK (should fail)
    s3 = rand(transition(pomdp, s2, FIND))
    r3 = reward(pomdp, s2, FIND, s3)
    println("\nAfter FIND without LOOK:")
    println("  Reward: $r3 (expected: $(pomdp.false_find_penalty))")
    @assert r3 == pomdp.false_find_penalty "Should get penalty for FIND without LOOK"
    
    println("\n✓ Test 1 PASSED\n")
end

"""
Test 2: Verify objects out of range are NOT found
"""
function test_range_checking()
    println("\n=== Test 2: Range Checking ===")
    
    pomdp = MOSPOMDP(
        map_size = (10, 10),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(1, 1), MOSPos2D(10, 10)],  # One near, one far
        sensor_range = 2.0,
        epsilon = 1.0
    )
    
    s0 = rand(initialstate(pomdp))
    
    # LOOK then FIND
    s1 = rand(transition(pomdp, s0, LOOK))
    s2 = rand(transition(pomdp, s1, FIND))
    
    println("Robot at: $(s2.robot_state.pose)")
    println("Object 1 at: $(pomdp.target_objects[1].pose)")
    println("Object 2 at: $(pomdp.target_objects[2].pose)")
    println("Objects found: $(collect(s2.robot_state.objects_found))")
    
    # Should only find object 1 (at robot position)
    @assert 1 in s2.robot_state.objects_found "Object 1 should be found"
    @assert !(2 in s2.robot_state.objects_found) "Object 2 should NOT be found (out of range)"
    
    println("\n✓ Test 2 PASSED\n")
end

"""
Test 3: Verify consecutive LOOK is penalized
"""
function test_consecutive_look()
    println("\n=== Test 3: Consecutive LOOK Penalty ===")
    
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3)],
        sensor_range = 3.0,
        false_find_penalty = -100.0,
        look_cost = -1.0
    )
    
    s0 = rand(initialstate(pomdp))
    
    # First LOOK
    s1 = rand(transition(pomdp, s0, LOOK))
    r1 = reward(pomdp, s0, LOOK, s1)
    println("First LOOK reward: $r1 (expected: $(pomdp.look_cost))")
    @assert r1 == pomdp.look_cost
    
    # Second consecutive LOOK
    s2 = rand(transition(pomdp, s1, LOOK))
    r2 = reward(pomdp, s1, LOOK, s2)
    println("Second LOOK reward: $r2 (expected: $(pomdp.false_find_penalty))")
    @assert r2 == pomdp.false_find_penalty "Consecutive LOOK should be heavily penalized"
    
    println("\n✓ Test 3 PASSED\n")
end

"""
Test 4: Verify false FIND is penalized
"""
function test_false_find()
    println("\n=== Test 4: False FIND Penalty ===")
    
    pomdp = MOSPOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(5, 5)],  # Far away
        sensor_range = 2.0,
        epsilon = 1.0,
        false_find_penalty = -100.0
    )
    
    s0 = rand(initialstate(pomdp))
    
    # LOOK at position with no objects nearby
    s1 = rand(transition(pomdp, s0, LOOK))
    
    # Try to FIND (should fail - nothing in range)
    s2 = rand(transition(pomdp, s1, FIND))
    r2 = reward(pomdp, s1, FIND, s2)
    
    println("FIND reward when nothing in range: $r2 (expected: $(pomdp.false_find_penalty))")
    @assert length(s2.robot_state.objects_found) == 0 "No objects should be found"
    @assert r2 == pomdp.false_find_penalty "Should get false find penalty"
    
    println("\n✓ Test 4 PASSED\n")
end

"""
Test 5: Full episode sanity check
"""
function test_full_episode()
    println("\n=== Test 5: Full Episode ===")
    
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3)],
        sensor_range = 3.0,
        epsilon = 1.0,
        find_reward = 100.0,
        false_find_penalty = -100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    
    # Manual optimal sequence: EAST, EAST, SOUTH, SOUTH, LOOK, FIND
    s = rand(initialstate(pomdp))
    total_reward = 0.0
    
    for (i, action) in enumerate([MOVE_EAST, MOVE_EAST, MOVE_SOUTH, MOVE_SOUTH, LOOK, FIND])
        sp = rand(transition(pomdp, s, action))
        r = reward(pomdp, s, action, sp)
        total_reward += r
        
        println("Step $i: $(action_name(action))")
        println("  Position: $(sp.robot_state.pose)")
        println("  Reward: $r")
        println("  Found: $(collect(sp.robot_state.objects_found))")
        
        s = sp
    end
    
    println("\nTotal reward: $total_reward")
    println("Expected: $(4 * pomdp.move_cost + pomdp.look_cost + pomdp.find_reward)")
    
    @assert length(s.robot_state.objects_found) == 1 "Object should be found"
    @assert total_reward == (4 * pomdp.move_cost + pomdp.look_cost + pomdp.find_reward)
    
    println("\n✓ Test 5 PASSED\n")
end

# Run all tests
function run_all_debug_tests()
    println("="^60)
    println("RUNNING DEBUG TEST SUITE")
    println("="^60)
    
    test_look_find_sequence()
    test_range_checking()
    test_consecutive_look()
    test_false_find()
    test_full_episode()
    
    println("="^60)
    println("ALL DEBUG TESTS PASSED!")
    println("="^60)
end

# Run the tests
run_all_debug_tests()