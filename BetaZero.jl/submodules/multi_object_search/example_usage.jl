# Example usage of MultiObjectSearch with various solvers

using MultiObjectSearch
using Random
using POMDPs
using POMDPTools
using POMDPSimulators
using POMCPOW
using BasicPOMCP
using ParticleFilters
using LinearAlgebra
# Helper functions for statistics
using Statistics: mean, std

# Set random seed for reproducibility
rng = MersenneTwister(42)

# Example 1: Simple 5x5 grid with 2 targets
println("=== Example 1: Small Grid (5x5) with 2 Targets ===")
pomdp_small = MOSPOMDP(
    map_size = (5, 5),
    robot_init_pos = MOSPos2D(1, 1),
    robot_init_theta = 0,
    target_positions = [MOSPos2D(3, 3), MOSPos2D(4, 2)],
    obstacle_positions = [MOSPos2D(2, 2)],
    sensor_range = 2.0,
    sensor_type = :proximity,
    find_reward = 100.0,
    false_find_penalty = -100.0,
    move_cost = -1.0,
    look_cost = -1.0,
    discount_factor = 0.95
)

# Solve with greedy policy
println("Solving with Greedy Policy...")
greedy_solver = MOSGreedySolver()
greedy_policy = solve(greedy_solver, pomdp_small)

# Simulate with greedy policy
println("Simulating greedy policy...")
greedy_updater = updater(greedy_policy)
sim = HistoryRecorder(max_steps=30, rng=rng)
hist = simulate(sim, pomdp_small, greedy_policy, greedy_updater)
println("Total reward: ", discounted_reward(hist))
println("Number of steps: ", length(hist))
println("Objects found: ", length(hist[end][:s].robot_state.objects_found), " out of 2")

# Example 2: Medium difficulty - 10x10 grid with 5 targets
println("\n=== Example 2: Medium Grid (10x10) with 5 Targets ===")
pomdp_medium = MOSPOMDP((10, 10), 5, 8, rng)

# Use POMCP solver
println("Solving with POMCP...")
pomcp = POMCPSolver(
    tree_queries=1000,
    c=100.0,
    max_depth=20,
    rng=rng
)
pomcp_policy = solve(pomcp, pomdp_medium)

# Use particle filter for belief update
pomcp_updater = MOSParticleFilter(pomdp_medium, 100, rng=rng)

# Simulate with POMCP
println("Simulating POMCP policy...")
sim_pomcp = HistoryRecorder(max_steps=50, rng=rng)
hist_pomcp = simulate(sim_pomcp, pomdp_medium, pomcp_policy, pomcp_updater)
println("Total reward: ", discounted_reward(hist_pomcp))
println("Number of steps: ", length(hist_pomcp))
println("Objects found: ", length(hist_pomcp[end][:s].robot_state.objects_found), " out of 5")

#=
println("\n=== POMCP Multiple Trials ===")
pomcp_rewards = Float64[]
for trial in 1:10
    sim_pomcp_v2 = HistoryRecorder(max_steps=50, rng=MersenneTwister(trial))
    hist_pomcp_v2 = simulate(sim_pomcp_v2, pomdp_medium, pomcp_policy, pomcp_updater)
    push!(pomcp_rewards, discounted_reward(hist_pomcp_v2))
end
println("POMCP - Mean reward: $(mean(pomcp_rewards)) ± $(std(pomcp_rewards))")
=#

# Example 3: Using POMCPOW for better performance
println("\n=== Example 3: Large Grid (15x15) with 10 Targets ===")
pomdp_large = MOSPOMDP(
    map_size = (15, 15),
    robot_init_pos = MOSPos2D(1, 1),
    robot_init_theta = 0,
    target_positions = [
        MOSPos2D(3, 3), MOSPos2D(5, 8), MOSPos2D(10, 2),
        MOSPos2D(12, 12), MOSPos2D(7, 10), MOSPos2D(14, 5),
        MOSPos2D(2, 14), MOSPos2D(9, 7), MOSPos2D(13, 9),
        MOSPos2D(6, 4)
    ],
    obstacle_positions = [
        MOSPos2D(4, 4), MOSPos2D(8, 8), MOSPos2D(11, 3),
        MOSPos2D(6, 11), MOSPos2D(13, 7), MOSPos2D(2, 9)
    ],
    sensor_range = 3.0,
    sensor_type = :laser,
    sensor_fov = π/2,
    find_reward = 100.0,
    false_find_penalty = -100.0,
    move_cost = -1.0,
    look_cost = -1.0,
    discount_factor = 0.95
)

println("Solving with POMCPOW...")
pomcpow = POMCPOWSolver(
    tree_queries=2000,
    criterion=MaxUCB(100.0),
    max_depth=30,
    rng=rng
)
pomcpow_policy = solve(pomcpow, pomdp_large)

# Use particle filter updater
pomcpow_updater = MOSParticleFilter(pomdp_large, 1000, rng=rng)

println("Simulating POMCPOW policy...")
sim_pomcpow = HistoryRecorder(max_steps=100, rng=rng)
hist_pomcpow = simulate(sim_pomcpow, pomdp_large, pomcpow_policy, pomcpow_updater)
println("Total reward: ", discounted_reward(hist_pomcpow))
println("Number of steps: ", length(hist_pomcpow))
println("Objects found: ", length(hist_pomcpow[end][:s].robot_state.objects_found), " out of 10")

# Example 4: Compare Random vs Greedy policies
println("\n=== Example 4: Policy Comparison ===")
pomdp_compare = MOSPOMDP((7, 7), 3, 5, rng)

# Random policy
random_policy = MOSRandomPolicy(pomdp_compare, rng=rng)
random_updater = NothingUpdater()

# Greedy policy
greedy_policy = solve(MOSGreedySolver(), pomdp_compare)
greedy_updater = updater(greedy_policy)

# Run multiple simulations for comparison
println("Running 10 simulations for each policy...")
random_rewards = Float64[]
greedy_rewards = Float64[]

for i in 1:10
    # Random policy simulation
    sim_rand = HistoryRecorder(max_steps=50, rng=MersenneTwister(i))
    hist_rand = simulate(sim_rand, pomdp_compare, random_policy, random_updater)
    push!(random_rewards, discounted_reward(hist_rand))
    
    # Greedy policy simulation
    sim_greedy = HistoryRecorder(max_steps=50, rng=MersenneTwister(i))
    hist_greedy = simulate(sim_greedy, pomdp_compare, greedy_policy, greedy_updater)
    push!(greedy_rewards, discounted_reward(hist_greedy))
end

println("Random Policy - Mean reward: ", mean(random_rewards), " ± ", std(random_rewards))
println("Greedy Policy - Mean reward: ", mean(greedy_rewards), " ± ", std(greedy_rewards))


# Example 5: Using custom belief tracking
println("\n=== Example 5: Custom Belief Tracking ===")
pomdp_belief = MOSPOMDP(
    map_size = (6, 6),
    robot_init_pos = MOSPos2D(1, 1),
    target_positions = [MOSPos2D(3, 3), MOSPos2D(5, 5)],
    obstacle_positions = [MOSPos2D(3, 2), MOSPos2D(4, 4)],
    sensor_range = 2.0,
    epsilon = 0.9,  # Noisy sensor
    sigma = 0.1
)

# Initialize custom belief
initial_belief = MultiObjectSearch.initialize_belief(pomdp_belief)
println("Initial belief initialized with uniform priors")

# Function to run the simulation
function run_belief_simulation(pomdp, initial_belief)
    state = rand(initialstate(pomdp))
    policy = solve(MOSGreedySolver(), pomdp)
    belief = initial_belief
    
    println("Manual simulation with belief updates:")
    
    for step in 1:10
        # Get action
        a = action(policy, state)
        println("Step $step: Action = $(action_name(a))")
        
        # Transition
        sp = rand(transition(pomdp, state, a))
        
        # Get observation
        o = rand(observation(pomdp, a, sp))
        
        # Update belief
        belief = update_belief(pomdp, belief, a, o, sp)
        
        # Get reward
        r = reward(pomdp, state, a, sp)
        println("  Reward: $r")
        println("  Objects found: ", length(sp.robot_state.objects_found))
        
        if isterminal(pomdp, sp)
            println("  Terminal state reached!")
            break
        end
        
        state = sp
    end
end

run_belief_simulation(pomdp_belief, initial_belief)

#include("sarsop_debug_test.jl")
#=
pomdp = MOSPOMDP(
    map_size = (2, 2),
    robot_init_pos = MOSPos2D(1, 1),
    robot_init_theta = 0,
    target_positions = [MOSPos2D(2, 2)],
    sensor_range = 10.0,
    epsilon = 1.0
)

println("SARSOP INTERFACE TEST")
println("="^60)

let
    all_states = collect(states(pomdp))
    all_actions = collect(actions(pomdp))
    all_obs = collect(observations(pomdp))
    
    println("Problem dimensions:")
    println("  States: $(length(all_states))")
    println("  Actions: $(length(all_actions))")
    println("  Observations: $(length(all_obs))")
    println()
    
    # Test 1: Check transition probabilities sum correctly
    println("Test 1: Transition probability sums")
    issues = 0
    for s in all_states[1:min(5, end)]
        for a in all_actions
            trans = transition(pomdp, s, a)
            
            if trans isa SparseCat
                prob_sum = sum(trans.probs)
                if abs(prob_sum - 1.0) > 1e-6
                    println("  ✗ s$(stateindex(pomdp,s)) a$a: probs sum to $prob_sum")
                    issues += 1
                end
            end
        end
    end
    if issues == 0
        println("  ✓ All checked (first 5 states)")
    end
    println()
    
    # Test 2: Check observation probabilities
    println("Test 2: Observation probability sums")
    issues = 0
    for s in all_states[1:min(5, end)]
        for a in all_actions
            obs_dist = observation(pomdp, a, s)
            
            if obs_dist isa SparseCat
                prob_sum = sum(obs_dist.probs)
                if abs(prob_sum - 1.0) > 1e-6
                    println("  ✗ s$(stateindex(pomdp,s)) a$a: obs probs sum to $prob_sum")
                    issues += 1
                end
            end
        end
    end
    if issues == 0
        println("  ✓ All checked (first 5 states)")
    end
    println()
    
    # Test 3: Check that transition returns states in state space
    println("Test 3: Next states are valid")
    issues = 0
    state_indices = Set(stateindex(pomdp, s) for s in all_states)
    
    for s in all_states[1:min(5, end)]
        for a in all_actions
            trans = transition(pomdp, s, a)
            
            if trans isa Deterministic
                sp = trans.val
                sp_idx = stateindex(pomdp, sp)
                if !(sp_idx in state_indices)
                    println("  ✗ s$(stateindex(pomdp,s)) a$a → invalid state index $sp_idx")
                    issues += 1
                end
            elseif trans isa SparseCat
                for sp in trans.vals
                    sp_idx = stateindex(pomdp, sp)
                    if !(sp_idx in state_indices)
                        println("  ✗ s$(stateindex(pomdp,s)) a$a → invalid state index $sp_idx")
                        issues += 1
                        break
                    end
                end
            end
        end
    end
    if issues == 0
        println("  ✓ All checked (first 5 states)")
    end
    println()
    
    # Test 4: Check reward function
    println("Test 4: Reward function")
    issues = 0
    for s in all_states[1:min(5, end)]
        for a in all_actions
            trans = transition(pomdp, s, a)
            sp = rand(trans)
            
            try
                r = reward(pomdp, s, a, sp)
                if !isfinite(r)
                    println("  ✗ s$(stateindex(pomdp,s)) a$a → non-finite reward $r")
                    issues += 1
                end
            catch e
                println("  ✗ s$(stateindex(pomdp,s)) a$a → reward error: $e")
                issues += 1
            end
        end
    end
    if issues == 0
        println("  ✓ All checked (first 5 states)")
    end
    println()
    
    # Test 5: Specific problem case from SARSOP error
    println("Test 5: Checking specific error case (a4 s0)")
    s0 = all_states[1]
    a4 = all_actions[4]  # Action 4 (likely move-south)
    
    println("  State 0: robot=($(s0.robot_state.pose[1]),$(s0.robot_state.pose[2]),θ=$(s0.robot_state.pose[3]))")
    println("  Action 4: $(action_name(a4))")
    
    trans = transition(pomdp, s0, a4)
    println("  Transition type: $(typeof(trans))")
    
    if trans isa Deterministic
        sp = trans.val
        println("  Next state: ($(sp.robot_state.pose[1]),$(sp.robot_state.pose[2]),θ=$(sp.robot_state.pose[3]))")
        println("  Next state index: $(stateindex(pomdp, sp))")
        println("  ✓ Has valid transition")
    elseif trans isa SparseCat
        println("  Number of next states: $(length(trans.vals))")
        println("  Probabilities: $(trans.probs)")
        println("  Sum of probs: $(sum(trans.probs))")
        if isempty(trans.vals)
            println("  ✗ ERROR: Empty transition!")
        else
            println("  ✓ Has valid transition")
        end
    end
    println()
    
    # Test 6: Check observations from all states
    println("Test 6: Observation distributions")
    issues = 0
    for s in all_states[1:min(5, end)]
        for a in all_actions
            obs_dist = observation(pomdp, a, s)
            
            # SARSOP needs observation to work from next state, not current
            trans = transition(pomdp, s, a)
            sp = rand(trans)
            obs_dist_from_sp = observation(pomdp, a, sp)
            
            if obs_dist_from_sp isa Deterministic
                # OK
                continue
            elseif obs_dist_from_sp isa SparseCat
                if isempty(obs_dist_from_sp.vals)
                    println("  ✗ s$(stateindex(pomdp,s)) a$a → empty observation")
                    issues += 1
                end
            end
        end
    end
    if issues == 0
        println("  ✓ All checked (first 5 states)")
    end
    
    println()
    println("="^60)
    println("All interface tests completed")
end
=#

exit()

println("QUICK SARSOP CHECK")
println("="^60)

# Minimal problem
pomdp = MOSPOMDP(
    map_size = (2, 2),
    robot_init_pos = MOSPos2D(1, 1),
    robot_init_theta = 0,
    target_positions = [MOSPos2D(2, 2)],
    sensor_range = 10.0,
    epsilon = 1.0
)

# Check 1: State space
println("\n1. Checking state space...")
states_iter = states(pomdp)
n_states = length(states_iter)
state_list = collect(states_iter)

expected = 2 * 2 * 4 * 2  # 32 states
println("   Expected: $expected states")
println("   Got: $(length(state_list)) states")
println("   $(length(state_list) == expected ? "✓ PASS" : "✗ FAIL")")

# Check 2: Index bijection
println("\n2. Checking state indices...")
indices = [stateindex(pomdp, s) for s in state_list]
unique_indices = length(unique(indices))
println("   Unique indices: $unique_indices")
println("   Expected: $expected")
println("   $(unique_indices == expected ? "✓ PASS" : "✗ FAIL")")

# Check 3: No gaps
println("\n3. Checking for gaps in indices...")
has_gaps = !isempty(setdiff(Set(1:expected), Set(indices)))
println("   $(has_gaps ? "✗ FAIL - gaps found" : "✓ PASS - no gaps")")

# Check 4: Observation space
println("\n4. Checking observation space...")
obs_iter = observations(pomdp)
n_obs = length(obs_iter)
obs_list = collect(obs_iter)
println("   Expected: 2 observations")
println("   Got: $(length(obs_list)) observations")
println("   $(length(obs_list) == 2 ? "✓ PASS" : "✗ FAIL")")

# Check 5: SARSOP solve
println("\n5. Attempting SARSOP solve (this may take 10-30 seconds)...")
try
    solver = SARSOPSolver(precision=0.1, timeout=30.0, verbose=false)
    policy = solve(solver, pomdp)
    println("   ✓ PASS - SARSOP solved successfully!")
    
    # Try to query the policy
    s0 = rand(initialstate(pomdp))
    a = action(policy, s0)
    println("   ✓ Policy query successful (action = $a)")
    
    println("\n" * "="^60)
    println("🎉 ALL CHECKS PASSED - SARSOP IS WORKING!")
    println("="^60)
    
catch e
    println("   ✗ FAIL - SARSOP error: $e")
    println("\n" * "="^60)
    println("⚠️  SARSOP FAILED - Check detailed debug output")
    println("="^60)
end