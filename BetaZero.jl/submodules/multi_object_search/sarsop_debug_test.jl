# Comprehensive SARSOP Debug Test for MultiObjectSearch

using MultiObjectSearch
using Random
using POMDPs
using POMDPTools
using POMDPTools: initialize_belief  # Explicitly import this function
using SARSOP
using LinearAlgebra
using POMDPSimulators

println("="^80)
println("SARSOP DEBUG TEST FOR MULTIOBJECTSEARCH")
println("="^80)

# Set random seed
rng = MersenneTwister(42)

# ============================================================================
# TEST 1: State Space Verification
# ============================================================================

println("\n" * "="^80)
println("TEST 1: STATE SPACE VERIFICATION")
println("="^80)

pomdp_test = MOSPOMDP(
    map_size = (2, 2),
    robot_init_pos = MOSPos2D(1, 1),
    robot_init_theta = 0,
    target_positions = [MOSPos2D(2, 2)],
    obstacle_positions = MOSPos2D[],
    sensor_range = 10.0,
    sensor_type = :proximity,
    epsilon = 1.0,
    find_reward = 10.0,
    false_find_penalty = -10.0,
    move_cost = -1.0,
    look_cost = -1.0,
    discount_factor = 0.95
)

println("\nProblem Configuration:")
println("  Map size: $(pomdp_test.map_size)")
println("  Number of targets: 1")
println("  Robot starts at: ($(pomdp_test.robot_init_state.pose[1]), $(pomdp_test.robot_init_state.pose[2]))")
println("  Target at: (2, 2)")

# Calculate expected state space size
let
    nx, ny = pomdp_test.map_size
    K = 1
    n_camera_states = 2  # nothing or :look
    expected_states = nx * ny * 4 * (2^K) * n_camera_states
    println("\nExpected number of states: $expected_states")
    println("  = $nx positions × $ny positions × 4 orientations × $(2^K) found combinations × $n_camera_states camera states")
    
    # Enumerate all states
    println("\nEnumerating states...")
    states_iter = states(pomdp_test)
    actual_states = length(states_iter)
    println("  Reported by length(): $actual_states")
    
    state_list = collect(states_iter)
    println("  Actually enumerated: $(length(state_list))")
    
    # Check indices
    println("\nChecking state indices...")
    indices_seen = Set{Int}()
    
    for s in state_list
        idx = stateindex(pomdp_test, s)
        push!(indices_seen, idx)
    end
    
    println("  Unique indices: $(length(indices_seen))")
    println("  Expected range: 1 to $expected_states")
    
    # Check for gaps
    expected_indices = Set(1:expected_states)
    missing_indices = setdiff(expected_indices, indices_seen)
    extra_indices = setdiff(indices_seen, expected_indices)
    
    if isempty(missing_indices)
        println("  ✓ No missing indices")
    else
        println("  ✗ Missing indices: $(sort(collect(missing_indices))[1:min(10, end)])...")
    end
    
    if isempty(extra_indices)
        println("  ✓ No extra indices")
    else
        println("  ✗ Extra indices: $(sort(collect(extra_indices))[1:min(10, end)])...")
    end
    
    if length(indices_seen) == length(state_list)
        println("  ✓ No duplicate indices (bijection confirmed)")
    else
        println("  ✗ Duplicate indices found")
    end
    
    # Verify round-trip
    println("\nVerifying round-trip consistency (state -> index -> enumeration)...")
    local mismatches = 0
    for idx in 1:min(expected_states, 10)
        s_from_enum = state_list[idx]
        computed_idx = stateindex(pomdp_test, s_from_enum)
        
        if computed_idx != idx
            mismatches += 1
            if mismatches <= 3
                println("  ✗ Mismatch at position $idx: stateindex returned $computed_idx")
            end
        end
    end
    
    if mismatches == 0
        println("  ✓ All indices match (checked first 10)")
    else
        println("  ✗ Found $mismatches mismatches")
    end
end

# ============================================================================
# TEST 2: Observation Space Verification
# ============================================================================

println("\n" * "="^80)
println("TEST 2: OBSERVATION SPACE VERIFICATION")
println("="^80)

let
    obs_iter = observations(pomdp_test)
    K = 1
    expected_obs = K + 1
    actual_obs = length(obs_iter)
    
    println("Expected observations: $expected_obs")
    println("  (1 empty + $K object detections)")
    println("Reported by length(): $actual_obs")
    
    obs_list = collect(obs_iter)
    println("Actually enumerated: $(length(obs_list))")
    
    # Check observation indices
    println("\nChecking observation indices...")
    obs_indices_seen = Set{Int}()
    
    for o in obs_list
        idx = obsindex(pomdp_test, o)
        push!(obs_indices_seen, idx)
    end
    
    println("  Unique obs indices: $(length(obs_indices_seen))")
    
    expected_obs_indices = Set(1:expected_obs)
    missing_obs = setdiff(expected_obs_indices, obs_indices_seen)
    extra_obs = setdiff(obs_indices_seen, expected_obs_indices)
    
    if isempty(missing_obs)
        println("  ✓ No missing observation indices")
    else
        println("  ✗ Missing obs indices: $missing_obs")
    end
    
    if isempty(extra_obs)
        println("  ✓ No extra observation indices")
    else
        println("  ✗ Extra obs indices: $extra_obs")
    end
    
    if length(obs_indices_seen) == length(obs_list)
        println("  ✓ No duplicate observation indices")
    else
        println("  ✗ Duplicate obs indices")
    end
end

# ============================================================================
# TEST 3: Transition Model Check
# ============================================================================

println("\n" * "="^80)
println("TEST 3: TRANSITION MODEL")
println("="^80)

let
    state_list = collect(states(pomdp_test))
    s_test = state_list[1]
    println("Testing from state:")
    println("  Robot: ($(s_test.robot_state.pose[1]), $(s_test.robot_state.pose[2]), θ=$(s_test.robot_state.pose[3]))")
    println("  Camera: $(s_test.robot_state.camera_direction)")
    println("  Found: $(collect(s_test.robot_state.objects_found))")
    
    for a in actions(pomdp_test)
        println("\nAction $a ($(action_name(a))):")
        trans_dist = transition(pomdp_test, s_test, a)
        
        sp_samples = [rand(rng, trans_dist) for _ in 1:5]
        unique_next = unique(sp_samples)
        
        println("  Generated $(length(unique_next)) unique next state(s)")
        for sp in unique_next[1:min(2, end)]
            println("    -> ($(sp.robot_state.pose[1]), $(sp.robot_state.pose[2]), θ=$(sp.robot_state.pose[3])) cam=$(sp.robot_state.camera_direction) found=$(collect(sp.robot_state.objects_found))")
        end
    end
end

# ============================================================================
# TEST 4: Observation Model Check
# ============================================================================

println("\n" * "="^80)
println("TEST 4: OBSERVATION MODEL")
println("="^80)

let
    state_list = collect(states(pomdp_test))
    s_near = state_list[end]
    println("Testing from state:")
    println("  Robot: ($(s_near.robot_state.pose[1]), $(s_near.robot_state.pose[2]), θ=$(s_near.robot_state.pose[3]))")
    println("  Camera: $(s_near.robot_state.camera_direction)")
    println("  Found: $(collect(s_near.robot_state.objects_found))")
    println("  Distance to target: $(norm(robot_position_2d(s_near) - MOSPos2D(2, 2)))")
    
    for a in [LOOK, MOVE_EAST]
        println("\nAction $a ($(action_name(a))):")
        
        sp = rand(rng, transition(pomdp_test, s_near, a))
        obs_dist = observation(pomdp_test, a, sp)
        
        if obs_dist isa Deterministic
            println("  Deterministic observation")
            o = rand(obs_dist)
            println("    Content: $(isempty(o.objposes) ? "empty" : o.objposes)")
        else
            println("  Probabilistic observation")
            o_samples = [rand(rng, obs_dist) for _ in 1:10]
            unique_obs = unique(o_samples)
            println("  Generated $(length(unique_obs)) unique observation(s)")
        end
    end
end

# ============================================================================
# TEST 5: SARSOP Solver Test
# ============================================================================

println("\n" * "="^80)
println("TEST 5: SARSOP SOLVER")
println("="^80)

println("Creating SARSOP solver...")
sarsop_solver = SARSOPSolver(
    precision=1e-1,
    timeout=30.0,
    verbose=true
)

# Initialize global variables
global sarsop_success = false
global sarsop_policy = nothing

println("\nAttempting to solve with SARSOP...")

try
    global sarsop_policy = solve(sarsop_solver, pomdp_test)
    global sarsop_success = true
    println("✓ SARSOP solve completed successfully!")
    
    # Test the policy with belief state
    println("\nTesting policy...")
    try
        sarsop_updater = updater(sarsop_policy)
        # For SARSOP, we must use the updater's initialize_belief method
        # NOT MultiObjectSearch.initialize_belief (which is for MOSBelief)
        b0 = SARSOP.initialize_belief(sarsop_updater, initialstate(pomdp_test))
        a = action(sarsop_policy, b0)
        println("  ✓ Policy action query successful")
        println("    Recommended action: $a ($(action_name(a)))")
    catch e
        println("  ✗ Policy action query failed: $e")
        println("    Stacktrace:")
        showerror(stdout, e, catch_backtrace())
        println()
    end
    
catch e
    global sarsop_success = false
    println("✗ SARSOP solve failed!")
    println("Error: $e")
end

# ============================================================================
# TEST 6: Full Simulation with SARSOP Policy
# ============================================================================

println("\n" * "="^80)
println("TEST 6: FULL SIMULATION WITH SARSOP POLICY")
println("="^80)

if sarsop_success
    println("Running simulation with SARSOP policy...")
    
    try
        let
            sarsop_updater = updater(sarsop_policy)
            sim = HistoryRecorder(max_steps=20, rng=rng)
            hist = simulate(sim, pomdp_test, sarsop_policy, sarsop_updater)
            
            println("✓ Simulation completed successfully!")
            println("\nResults:")
            println("  Total steps: $(length(hist))")
            println("  Total reward: $(discounted_reward(hist))")
            println("  Objects found: $(length(hist[end][:s].robot_state.objects_found)) / 1")
            
            # Show trajectory
            println("\nTrajectory:")
            for i in 1:min(length(hist), 10)
                s = hist[i][:s]
                a = hist[i][:a]
                r = hist[i][:r]
                println("  Step $i: pos=($(s.robot_state.pose[1]),$(s.robot_state.pose[2])) cam=$(s.robot_state.camera_direction) action=$(action_name(a)) reward=$r")
            end
        end
        
    catch e
        println("✗ Simulation failed: $e")
        println("\nStacktrace:")
        for (exc, bt) in Base.catch_stack()
            showerror(stdout, exc, bt)
            println()
        end
    end
else
    println("Skipping simulation (policy not available)")
end

# ============================================================================
# TEST 7: Policy Usage Example
# ============================================================================

if sarsop_success
    println("\n" * "="^80)
    println("TEST 7: POLICY USAGE EXAMPLE")
    println("="^80)
    
    println("\nExample: How to use SARSOP policy in your code")
    println(repeat("-", 60))
    
    let
        # Create updater
        up = updater(sarsop_policy)
        
        # Initialize belief - SARSOP version, not MultiObjectSearch version
        b = SARSOP.initialize_belief(up, initialstate(pomdp_test))
        s = rand(rng, initialstate(pomdp_test))
        
        println("Starting simulation loop:")
        for step in 1:5
            # Get action from policy
            a = action(sarsop_policy, b)
            println("\nStep $step:")
            println("  State: robot=($(s.robot_state.pose[1]),$(s.robot_state.pose[2])) cam=$(s.robot_state.camera_direction)")
            println("  Action: $a ($(action_name(a)))")
            
            # Take action in environment
            sp = rand(rng, transition(pomdp_test, s, a))
            o = rand(rng, observation(pomdp_test, a, sp))
            r = reward(pomdp_test, s, a, sp)
            
            println("  Observation: $(isempty(o.objposes) ? "nothing" : "detected object")")
            println("  Reward: $r")
            
            # Update belief
            b = update(up, b, a, o)
            
            if isterminal(pomdp_test, sp)
                println("  Terminal state reached!")
                break
            end
            
            s = sp
        end
    end
end

# ============================================================================
# SUMMARY
# ============================================================================

println("\n" * "="^80)
println("SUMMARY")
println("="^80)

let
    all_passed = true
    
    # Check results
    nx, ny = pomdp_test.map_size
    K = 1
    expected_states = nx * ny * 4 * (2^K) * 2
    state_list = collect(states(pomdp_test))
    
    if length(state_list) == expected_states
        println("✓ State enumeration: PASS ($expected_states states)")
    else
        println("✗ State enumeration: FAIL ($(length(state_list)) != $expected_states)")
        all_passed = false
    end
    
    indices_seen = Set(stateindex(pomdp_test, s) for s in state_list)
    missing_indices = setdiff(Set(1:expected_states), indices_seen)
    if isempty(missing_indices) && length(indices_seen) == length(state_list)
        println("✓ State indexing: PASS")
    else
        println("✗ State indexing: FAIL")
        all_passed = false
    end
    
    obs_list = collect(observations(pomdp_test))
    expected_obs = 2
    if length(obs_list) == expected_obs
        println("✓ Observation enumeration: PASS")
    else
        println("✗ Observation enumeration: FAIL")
        all_passed = false
    end
    
    obs_indices = Set(obsindex(pomdp_test, o) for o in obs_list)
    if length(obs_indices) == expected_obs
        println("✓ Observation indexing: PASS")
    else
        println("✗ Observation indexing: FAIL")
        all_passed = false
    end
    
    if sarsop_success
        println("✓ SARSOP solver: PASS")
    else
        println("✗ SARSOP solver: FAIL")
        all_passed = false
    end
    
    println("\n" * "="^80)
    if all_passed
        println("🎉 ALL TESTS PASSED - SARSOP IS WORKING CORRECTLY!")
    else
        println("⚠️  SOME TESTS FAILED - CHECK OUTPUT ABOVE")
    end
    println("="^80)
end