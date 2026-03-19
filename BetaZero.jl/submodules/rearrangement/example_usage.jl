# example_usage.jl - Example usage of the Rearrangement module

using Rearrangement
using MultiObjectSearch: MOSPos2D
using POMDPs
using POMDPSimulators
using BasicPOMCP
using Random

# ============================================================================
# Example 1: Simple task with greedy policy
# ============================================================================

function simple_greedy_example()
    println("\n" * "="^60)
    println("EXAMPLE 1: Simple Task with Greedy Policy")
    println("="^60)
    
    # Create a simple 5x5 problem with 1 object
    pomdp = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        robot_init_theta = 0,  # Facing East
        target_positions = [MOSPos2D(3, 3)],
        goal_positions = [MOSPos2D(5, 5)],
        sensor_type = :laser,
        sensor_range = 3.0,
        epsilon = 1.0,  # Perfect detection
        max_capacity = 1
    )
    
    println("Problem setup:")
    println("  Map: 5×5")
    println("  Robot starts at: (1, 1)")
    println("  Object at: (3, 3)")
    println("  Goal at: (5, 5)")
    
    # Create greedy policy
    policy = RearrangeGreedyPolicy(pomdp)
    
    # Run simulation
    s = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    total_reward = 0.0
    steps = 0
    max_steps = 30
    
    println("\nSimulation:")
    while steps < max_steps && !isterminal(pomdp, s)
        steps += 1
        
        # Get action
        a = action(policy, s)
        
        # Execute action
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        total_reward += r
        
        # Print step info
        robot_pos = sp.robot_state.pose[1:2]
        held = sp.robot_state.held_objects
        obj_pos = sp.object_states[1].pose
        
        println("  Step $steps: $(action_name(a, pomdp.max_capacity))")
        println("    Robot: $robot_pos, Holding: $held")
        println("    Object at: $obj_pos, Reward: $r")
        
        s = sp
    end
    
    if isterminal(pomdp, s)
        println("\n✓ Task completed in $steps steps!")
        println("  Total reward: $total_reward")
    else
        println("\n✗ Max steps reached without completion")
    end
end

# ============================================================================
# Example 2: Multi-object task with POMCP
# ============================================================================

function multi_object_pomcp_example()
    println("\n" * "="^60)
    println("EXAMPLE 2: Multi-Object Task with POMCP")
    println("="^60)
    
    # Create a more complex problem
    pomdp = RearrangePOMDP(
        map_size = (7, 7),
        robot_init_pos = MOSPos2D(4, 4),
        target_positions = [
            MOSPos2D(2, 2),
            MOSPos2D(6, 2),
            MOSPos2D(2, 6)
        ],
        goal_positions = [
            MOSPos2D(1, 1),
            MOSPos2D(7, 1),
            MOSPos2D(1, 7)
        ],
        obstacle_positions = [
            MOSPos2D(4, 2),
            MOSPos2D(4, 6)
        ],
        sensor_type = :laser,
        sensor_range = 3.0,
        sensor_fov = π/2,
        epsilon = 0.9,  # 90% detection accuracy
        max_capacity = 1,
        move_cost = -1.0,
        pick_cost = -5.0,
        place_cost = -5.0,
        goal_reward = 100.0,
        terminal_bonus = 500.0,
        discount_factor = 0.95
    )
    
    println("Problem setup:")
    println("  Map: 7×7 with 2 obstacles")
    println("  3 objects to rearrange")
    println("  90% detection accuracy")
    println("  Max capacity: 1 object")
    
    # Solve with POMCP
    println("\nSolving with POMCP...")
    solver = POMCPSolver(
        tree_queries = 1000,
        c = 100.0,
        max_depth = 30,
        rng = MersenneTwister(42)
    )
    
    policy = solve(solver, pomdp)
    println("✓ POMCP policy created")
    
    # Initialize belief with particles
    s0 = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    # Create particle belief
    particles = [s0 for _ in 1:500]
    b = ParticleCollection(particles)
    
    # Run simulation
    println("\nRunning simulation...")
    sim = StepSimulator(max_steps=50, rng=MersenneTwister(123))
    
    s = s0
    total_reward = 0.0
    steps = 0
    
    for (sp, r) in stepthrough(sim, pomdp, policy, b, s, "sp,r")
        steps += 1
        total_reward += r * pomdp.discount_factor^(steps-1)
        
        # Count objects at goals
        at_goals = sum(obj.pose == obj.goal_pose for obj in sp.object_states)
        
        if steps % 5 == 0 || isterminal(pomdp, sp)
            println("  Step $steps: Objects at goals: $at_goals/3, Reward: $(round(total_reward, digits=1))")
        end
        
        if isterminal(pomdp, sp)
            println("\n✓ All objects placed successfully!")
            println("  Total steps: $steps")
            println("  Total discounted reward: $(round(total_reward, digits=1))")
            break
        end
        
        s = sp
        # Simplified belief update (in practice, use proper updater)
        b = ParticleCollection([sp for _ in 1:500])
    end
end

# ============================================================================
# Example 3: Noisy sensor with belief tracking
# ============================================================================

function noisy_sensor_example()
    println("\n" * "="^60)
    println("EXAMPLE 3: Noisy Sensor with Belief Tracking")
    println("="^60)
    
    # Create problem with noisy sensor
    pomdp = RearrangePOMDP(
        map_size = (6, 6),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(5, 5)],
        goal_positions = [MOSPos2D(3, 3)],
        sensor_type = :laser,
        sensor_range = 2.0,  # Short range
        sensor_fov = π/3,     # Narrow FOV
        epsilon = 0.7,        # 70% detection (noisy!)
        max_capacity = 1
    )
    
    println("Problem setup:")
    println("  Map: 6×6")
    println("  Sensor: range=2.0, FOV=60°, accuracy=70%")
    println("  Object at: (5, 5) → Goal: (3, 3)")
    
    # Initialize factored belief
    b = initialize_belief(pomdp)
    
    # Create initial state
    s = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    println("\nInitial belief entropy: $(compute_entropy(b.object_beliefs[1]))")
    
    # Simulate exploration with belief updates
    println("\nExploration phase:")
    
    # Move and look around
    search_actions = [
        MOVE_EAST, MOVE_EAST, LOOK,
        MOVE_SOUTH, MOVE_SOUTH, LOOK,
        MOVE_EAST, MOVE_EAST, LOOK
    ]
    
    for (i, a) in enumerate(search_actions)
        # Execute action
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        
        # Update belief
        b = update_belief(pomdp, b, a, o, sp)
        
        if a == LOOK
            entropy = compute_entropy(b.object_beliefs[1])
            most_likely = find_most_likely_position(b.object_beliefs[1])
            
            println("  After LOOK at $(sp.robot_state.pose[1:2]):")
            println("    Detection: $(o.objposes[1] !== nothing ? o.objposes[1] : "NULL")")
            println("    Entropy: $(round(entropy, digits=3))")
            println("    Most likely position: $most_likely")
        end
        
        s = sp
    end
    
    # Find most likely position and attempt pick
    most_likely = find_most_likely_position(b.object_beliefs[1])
    println("\nMoving to most likely position: $most_likely")
    
    # (In a real implementation, you'd plan a path to the most likely position)
end

# ============================================================================
# Helper functions
# ============================================================================

function compute_entropy(belief::Dict{MOSPos2D, Float64})
    entropy = 0.0
    for p in values(belief)
        if p > 0
            entropy -= p * log(p)
        end
    end
    return entropy
end

function find_most_likely_position(belief::Dict{MOSPos2D, Float64})
    max_prob = 0.0
    best_pos = nothing
    for (pos, prob) in belief
        if prob > max_prob
            max_prob = prob
            best_pos = pos
        end
    end
    return best_pos
end

# ============================================================================
# Example 4: Capacity demonstration
# ============================================================================

function capacity_demonstration()
    println("\n" * "="^60)
    println("EXAMPLE 4: Multi-Capacity Demonstration")
    println("="^60)
    
    # Create problem where robot can carry 2 objects
    pomdp = RearrangePOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(3, 3),
        target_positions = [
            MOSPos2D(2, 3),  # Left of robot
            MOSPos2D(4, 3),  # Right of robot
            MOSPos2D(3, 2)   # Above robot
        ],
        goal_positions = [
            MOSPos2D(1, 1),
            MOSPos2D(5, 1),
            MOSPos2D(3, 5)
        ],
        sensor_type = :proximity,  # Omnidirectional
        max_capacity = 2,  # Can carry 2 objects!
        epsilon = 1.0
    )
    
    println("Setup: Robot can carry 2 objects at once")
    println("  3 objects surrounding robot at start")
    println("  Using omnidirectional sensor (no rotation needed)")
    
    # Manual demonstration
    s = RearrangeState(
        pomdp.robot_init_state,
        pomdp.target_objects,
        pomdp.obstacles
    )
    
    # Pick up two objects
    println("\nPicking up multiple objects:")
    
    # Look and pick first object
    s = rand(transition(pomdp, s, LOOK))
    s = rand(transition(pomdp, s, PICK))
    println("  Picked object 1, holding: $(s.robot_state.held_objects)")
    
    # Pick second object (still room!)
    s = rand(transition(pomdp, s, LOOK))
    s = rand(transition(pomdp, s, PICK))
    println("  Picked object 2, holding: $(s.robot_state.held_objects)")
    
    # Try to pick third (should fail - at capacity)
    s_before = s
    s = rand(transition(pomdp, s, LOOK))
    s = rand(transition(pomdp, s, PICK))
    println("  Tried to pick object 3, holding: $(s.robot_state.held_objects)")
    @assert length(s.robot_state.held_objects) == 2 "Should not exceed capacity"
    
    # Move to first goal and place
    println("\nDelivering objects:")
    s = rand(transition(pomdp, s, MOVE_WEST))
    s = rand(transition(pomdp, s, MOVE_WEST))
    s = rand(transition(pomdp, s, MOVE_NORTH))
    s = rand(transition(pomdp, s, MOVE_NORTH))
    
    println("  At position $(s.robot_state.pose[1:2]), near goal (1,1)")
    
    # Place first object
    s = rand(transition(pomdp, s, LOOK))
    s = rand(transition(pomdp, s, PLACE_ACTION(1)))
    println("  Placed object 1, still holding: $(s.robot_state.held_objects)")
    
    # Move to second goal
    s = rand(transition(pomdp, s, MOVE_EAST))
    s = rand(transition(pomdp, s, MOVE_EAST))
    s = rand(transition(pomdp, s, MOVE_EAST))
    s = rand(transition(pomdp, s, MOVE_EAST))
    
    # Place second object
    s = rand(transition(pomdp, s, LOOK))
    s = rand(transition(pomdp, s, PLACE_ACTION(1)))  # Now slot 1 has the second object
    println("  Placed object 2, holding: $(s.robot_state.held_objects)")
    
    println("\n✓ Demonstrated multi-capacity pick and place!")
end

# ============================================================================
# Main execution
# ============================================================================

function main()
    println("REARRANGEMENT MODULE - USAGE EXAMPLES")
    
    # Run examples
    simple_greedy_example()
    multi_object_pomcp_example()
    noisy_sensor_example()
    capacity_demonstration()
    
    println("\n" * "="^60)
    println("ALL EXAMPLES COMPLETED")
    println("="^60)
end

# Run if this is the main script
main()