using DataFrames
using Statistics
using MultiObjectSearch
using POMDPSimulators
using Random
using POMDPs           
using POMCPOW          
using BasicPOMCP       
using ParticleBeliefs
using ParticleFilters
#using BootstrapFilter
#using BetaZero: BeliefMDP, BootstrapFilter
using POMDPTools
using LinearAlgebra
# Helper functions for statistics
using Statistics: mean, std

# Add this function after test_rewards() and before the EpisodeMetrics struct
function test_greedy_behavior()
    println("\n=== Testing Greedy Policy Behavior ===")
    
    # Simple scenario: object right next to robot
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 1)],  # Adjacent
        sensor_range = 2.0,
        epsilon = 1.0
    )
    
    policy = solve(MOSGreedySolver(), pomdp)
    s = rand(initialstate(pomdp))
    
    # Should LOOK when next to object
    a = action(policy, s)
    println("Action when next to object: $(action_name(a))")
    
    # After looking, should FIND
    s_looking = MOSState(
        RobotState(-1, s.robot_state.pose, Set{Int}(), :look),
        pomdp.target_objects,
        pomdp.obstacles
    )
    a = action(policy, s_looking)
    println("Action after LOOK: $(action_name(a))")
    @assert a == FIND "Should FIND after LOOK when object in range"
    
    println("✓ Greedy behavior tests passed")
end

function test_pomcp_simple()
    println("\n=== Testing POMCP on Simple Problem ===")
    
    # Tiny problem: 2x2, 1 object, perfect sensor
    pomdp = MOSPOMDP(
        map_size = (2, 2),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        sensor_range = 1.5,
        epsilon = 1.0,
        find_reward = 100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    
    println("Initial state check:")
    s0 = rand(initialstate(pomdp))
    println("  Robot at: ($(s0.robot_state.pose[1]), $(s0.robot_state.pose[2]))")
    println("  Object at: ($(pomdp.target_objects[1].pose[1]), $(pomdp.target_objects[1].pose[2]))")
    println("  Is terminal: $(isterminal(pomdp, s0))")
    
    solver = POMCPSolver(
        tree_queries = 1000,
        c = 100.0,
        max_depth = 10,
        rng = MersenneTwister(42)
    )
    
    policy = solve(solver, pomdp)
    updater = MOSParticleFilter(pomdp, 100, rng=MersenneTwister(42))
    
    # Debug single trial in detail
    println("\nDetailed trial 1:")
    sim = HistoryRecorder(max_steps=20, rng=MersenneTwister(1))
    hist = simulate(sim, pomdp, policy, updater)
    
    for i in 1:length(hist)
        s = hist[i][:s]   # State BEFORE action
        sp = hist[i][:sp] # State AFTER action (CORRECTED)
        a = hist[i][:a]
        r = hist[i][:r]
        println("  Step $i: $(action_name(a))")
        println("    Before: Robot=($(s.robot_state.pose[1]), $(s.robot_state.pose[2]), θ=$(s.robot_state.pose[3])), Camera=$(s.robot_state.camera_direction), Found=$(collect(s.robot_state.objects_found))")
        println("    After:  Robot=($(sp.robot_state.pose[1]), $(sp.robot_state.pose[2]), θ=$(sp.robot_state.pose[3])), Camera=$(sp.robot_state.camera_direction), Found=$(collect(sp.robot_state.objects_found))")
        println("    Reward: $r")
        println("    Terminal: $(isterminal(pomdp, sp))")
    end
    
    final_sp = hist[end][:sp]  # CORRECTED: use :sp instead of :s
    println("\nFinal state:")
    println("  Objects found: $(length(final_sp.robot_state.objects_found))/1")
    println("  Total reward: $(discounted_reward(hist))")
    println("  Steps taken: $(length(hist))")
    println("  Episode ended because: $(isterminal(pomdp, final_sp) ? "terminal state" : "max steps")")
    
    # Run multiple trials
    println("\nRunning 5 trials...")
    rewards = Float64[]
    found_counts = Int[]
    steps_counts = Int[]
    
    for trial in 1:5
        sim = HistoryRecorder(max_steps=20, rng=MersenneTwister(trial))
        hist = simulate(sim, pomdp, policy, updater)
        push!(rewards, discounted_reward(hist))
        
        final_sp = hist[end][:sp]  # CORRECTED: use :sp instead of :s
        found = length(final_sp.robot_state.objects_found)
        push!(found_counts, found)
        push!(steps_counts, length(hist))
        
        println("  Trial $trial: reward=$(round(discounted_reward(hist), digits=2)), found=$found, steps=$(length(hist))")
    end
    
    avg_reward = mean(rewards)
    success_rate = count(x -> x == 1, found_counts) / length(found_counts)
    
    println("\nSummary:")
    println("  Average reward: $avg_reward")
    println("  Average steps: $(mean(steps_counts))")
    println("  Success rate: $(success_rate * 100)% ($(count(x -> x == 1, found_counts))/5)")
    
    if success_rate < 0.6
        @warn "POMCP success rate is low: $(success_rate * 100)%"
        println("  This might indicate an issue with the implementation")
    else
        println("✓ POMCP simple tests passed")
    end
end

# Test state space enumeration
function test_state_space()
    println("\n=== Testing State Space ===")
    pomdp = MOSPOMDP(
        map_size = (2, 2),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        sensor_range = 10.0,
        epsilon = 1.0
    )
    
    # Check state space size
    all_states = collect(states(pomdp))
    K = 1  # number of targets
    expected = 2 * 2 * 4 * 2^K * 2  # x * y * theta * found_combinations * camera_states
    
    println("Expected states: $expected")
    println("Actual states: $(length(all_states))")
    @assert length(all_states) == expected "State space size mismatch!"
    
    # Check bijection of state indices
    indices = [stateindex(pomdp, s) for s in all_states]
    unique_indices = length(unique(indices))
    @assert unique_indices == expected "State indices not unique!"
    
    # Check no gaps in indices
    @assert Set(indices) == Set(1:expected) "Gaps in state indices!"
    
    println("✓ State space tests passed")
end

# Test transition model
function test_transitions()
    println("\n=== Testing Transition Model ===")
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(2, 2),
        target_positions = [MOSPos2D(1, 1)],
        sensor_range = 2.0
    )
    
    s0 = rand(initialstate(pomdp))
    
    # Test deterministic transitions
    for a in actions(pomdp)
        trans = transition(pomdp, s0, a)
        @assert trans isa Deterministic "Transitions should be deterministic"
        
        # Verify next state is valid
        sp = rand(trans)
        @assert sp in states(pomdp) "Next state not in state space"
        
        # Test movement constraints
        if a in MOTION_ACTIONS
            old_pos = s0.robot_state.pose
            new_pos = sp.robot_state.pose
            
            # Movement should change position or stay same (if blocked)
            dist = norm([new_pos[1] - old_pos[1], new_pos[2] - old_pos[2]])
            @assert dist <= 1.0 "Movement too large: $dist"
        end
    end
    
    println("✓ Transition tests passed")
end

# Test observation model
function test_observations()
    println("\n=== Testing Observation Model ===")
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(2, 2),
        target_positions = [MOSPos2D(2, 2), MOSPos2D(1, 1)],
        sensor_range = 2.0,
        epsilon = 1.0  # Perfect sensor for testing
    )
    
    s = rand(initialstate(pomdp))
    
    # Test LOOK action observations
    obs_dist = observation(pomdp, LOOK, s)
    
    # Sample observations and check validity
    for _ in 1:10
        o = rand(obs_dist)
        @assert o isa MOSObservation
        
        # Check observed positions are valid
        for (objid, pos) in o.objposes
            if pos !== nothing
                @assert 1 <= pos[1] <= 3 && 1 <= pos[2] <= 3
            end
        end
    end
    
    # Test observation probability sums to 1
    if obs_dist isa SparseCat
        @assert abs(sum(obs_dist.probs) - 1.0) < 1e-6 "Observation probs don't sum to 1"
    end
    
    println("✓ Observation tests passed")
end

# Test reward function
function test_rewards()
    println("\n=== Testing Reward Function ===")
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        sensor_range = 2.0,
        epsilon = 1.0
    )
    
    s = rand(initialstate(pomdp))
    
    # Test movement costs
    for a in MOTION_ACTIONS
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        @assert r <= 0 "Movement should have negative reward"
    end
    
    # Test FIND without LOOK penalty
    sp = rand(transition(pomdp, s, FIND))
    r = reward(pomdp, s, FIND, sp)
    @assert r < 0 "FIND without LOOK should be penalized"
    
    # Test consecutive LOOK penalty
    s_looking = MOSState(
        RobotState(-1, s.robot_state.pose, Set{Int}(), :look),
        pomdp.target_objects,
        pomdp.obstacles
    )
    r = reward(pomdp, s_looking, LOOK, s_looking)
    @assert r <= -100.0 "Consecutive LOOK should be heavily penalized"
    
    println("✓ Reward tests passed")
end



struct EpisodeMetrics
    total_reward::Float64
    discounted_reward::Float64
    num_steps::Int
    num_looks::Int
    num_finds::Int
    num_movements::Int
    objects_found::Int
    success_rate::Float64
    avg_step_time::Float64
    wasted_looks::Int  # LOOKs without subsequent FIND
    redundant_searches::Int  # Searching same location twice
end

# CORRECTED TEST FUNCTIONS - Replace these in test_all_components.jl

# Fix 1: analyze_episode - uses hist[end][:s] which is WRONG
function analyze_episode(hist, pomdp)
    total_reward = sum(hist[:r])
    disc_reward = discounted_reward(hist)
    num_steps = length(hist)
    
    actions = [hist[i][:a] for i in 1:num_steps]
    num_looks = count(a -> a == LOOK, actions)
    num_finds = count(a -> a == FIND, actions)
    num_movements = count(a -> a in MOTION_ACTIONS, actions)
    
    # CORRECTED: Use :sp for final state after last action
    final_state = hist[end][:sp]
    objects_found = length(final_state.robot_state.objects_found)
    K = length(pomdp.target_objects)
    success_rate = objects_found / K
    
    # Calculate wasted looks
    wasted_looks = 0
    for i in 1:(num_steps-1)
        if actions[i] == LOOK && actions[i+1] != FIND
            wasted_looks += 1
        end
    end
    
    # Track visited locations
    visited_for_look = Set{Tuple{Int,Int}}()
    redundant_searches = 0
    for i in 1:num_steps
        if actions[i] == LOOK
            s = hist[i][:s]
            pos = (s.robot_state.pose[1], s.robot_state.pose[2])
            if pos in visited_for_look
                redundant_searches += 1
            else
                push!(visited_for_look, pos)
            end
        end
    end
    
    return EpisodeMetrics(
        total_reward,
        disc_reward,
        num_steps,
        num_looks,
        num_finds,
        num_movements,
        objects_found,
        success_rate,
        0.0,  # timing would need instrumentation
        wasted_looks,
        redundant_searches
    )
end

# Fix 2: test_pomcp_convergence - uses hist[end][:s] which is WRONG
function test_pomcp_convergence()
    println("\n=== Testing POMCP Convergence ===")
    
    # Simple 3x3 problem
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3)],
        sensor_range = 5.0,
        epsilon = 1.0,  # Perfect sensor
        find_reward = 100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    
    # Test with increasing computational budget
    for tree_queries in [100, 500, 1000]
        println("\n--- Tree queries: $tree_queries ---")
        
        solver = POMCPSolver(
            tree_queries = tree_queries,
            c = 100.0,
            max_depth = 15,
            rng = MersenneTwister(42)
        )
        
        policy = solve(solver, pomdp)
        updater = MOSParticleFilter(pomdp, 100, rng=MersenneTwister(42))
        
        rewards = Float64[]
        steps_list = Int[]
        success_count = 0
        
        for trial in 1:10
            sim = HistoryRecorder(max_steps=20, rng=MersenneTwister(trial))
            hist = simulate(sim, pomdp, policy, updater)
            
            r = discounted_reward(hist)
            push!(rewards, r)
            push!(steps_list, length(hist))
            
            # CORRECTED: Use :sp for final state
            final_sp = hist[end][:sp]
            if length(final_sp.robot_state.objects_found) == 1
                success_count += 1
            end
        end
        
        println("  Mean reward: $(round(mean(rewards), digits=2)) ± $(round(std(rewards), digits=2))")
        println("  Mean steps: $(round(mean(steps_list), digits=2))")
        println("  Success rate: $(success_count)/10")
    end
    
    println("\n✓ POMCP convergence test complete")
end

# Fix 3: test_full_pipeline - uses hist[end][:s] which is WRONG
function test_full_pipeline()
    println("\n=== Testing Full Pipeline ===")
    
    pomdp = MOSPOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3), MOSPos2D(5, 5)],
        sensor_range = 3.0,
        epsilon = 0.95
    )
    
    println("Testing Greedy Policy...")
    greedy_policy = solve(MOSGreedySolver(), pomdp)
    greedy_updater = updater(greedy_policy)
    
    sim = HistoryRecorder(max_steps=30, rng=MersenneTwister(42))
    hist = simulate(sim, pomdp, greedy_policy, greedy_updater)
    
    # CORRECTED: Use :sp for final state
    final_sp_greedy = hist[end][:sp]
    
    println("  Reward: $(discounted_reward(hist))")
    println("  Steps: $(length(hist))")
    println("  Found: $(length(final_sp_greedy.robot_state.objects_found))/2")
    
    println("\nTesting POMCP...")
    pomcp = POMCPSolver(
        tree_queries=500,
        c=100.0,
        max_depth=20,
        rng=MersenneTwister(42)
    )
    pomcp_policy = solve(pomcp, pomdp)
    pomcp_updater = MOSParticleFilter(pomdp, 100, rng=MersenneTwister(42))
    
    sim = HistoryRecorder(max_steps=30, rng=MersenneTwister(42))
    hist = simulate(sim, pomdp, pomcp_policy, pomcp_updater)
    
    # CORRECTED: Use :sp for final state
    final_sp_pomcp = hist[end][:sp]
    
    println("  Reward: $(discounted_reward(hist))")
    println("  Steps: $(length(hist))")
    println("  Found: $(length(final_sp_pomcp.robot_state.objects_found))/2")
    
    println("\n✓ Full pipeline test complete")
end

# Fix 4: analyze_belief_quality - checking is_object_found on wrong state
function analyze_belief_quality(pomdp, policy, updater; n_trials=10)
    println("\n=== Analyzing Belief Quality ===")
    
    belief_errors = Float64[]
    entropy_over_time = Vector{Float64}[]
    
    for trial in 1:n_trials
        rng = MersenneTwister(trial)
        s = rand(rng, initialstate(pomdp))
        b = initialize_belief(updater, initialstate(pomdp))
        
        entropies = Float64[]
        
        for step in 1:50
            # Calculate belief entropy for each object
            if b isa MOSBelief
                total_entropy = 0.0
                for (objid, obj_belief) in b.object_beliefs
                    probs = collect(values(obj_belief))
                    probs = probs[probs .> 0]
                    if !isempty(probs)
                        total_entropy += -sum(probs .* log.(probs))
                    end
                end
                push!(entropies, total_entropy)
            end
            
            # Take action
            a = action(policy, b)
            
            # Generate next state, observation, and reward
            sp = rand(rng, transition(pomdp, s, a))
            o = rand(rng, observation(pomdp, a, sp))
            r = reward(pomdp, s, a, sp)
            
            # Calculate belief error (negative log-likelihood)
            # CORRECTED: Check is_object_found on current state s, not sp
            if b isa MOSBelief
                for obj in pomdp.target_objects
                    if !is_object_found(s, obj.objid)  # Check current state
                        true_pos = obj.pose
                        belief_dist = b.object_beliefs[obj.objid]
                        
                        if haskey(belief_dist, true_pos)
                            prob_at_true = belief_dist[true_pos]
                            if prob_at_true > 0
                                push!(belief_errors, -log(prob_at_true))
                            end
                        end
                    end
                end
            end
            
            # Update belief
            b = update(updater, b, a, o)
            s = sp  # Move to next state
            
            # CORRECTED: Check terminal on current state s (which is now sp)
            if isterminal(pomdp, s)
                break
            end
        end
        
        push!(entropy_over_time, entropies)
    end
    
    if !isempty(belief_errors)
        println("Mean belief error (negative log-likelihood): $(mean(belief_errors))")
    end
    
    if !isempty(entropy_over_time) && any(length(e) > 1 for e in entropy_over_time)
        println("Tracking entropy over time...")
    end
    
    return belief_errors, entropy_over_time
end

# Fix 5: debug_episode - already mostly correct, just ensure consistency
function debug_episode(pomdp, policy, updater; max_steps=20)
    println("\n=== DEBUGGING SINGLE EPISODE ===")
    
    rng = MersenneTwister(42)
    s = rand(rng, initialstate(pomdp))
    
    if updater isa GreedyStateUpdater
        b = s  # For greedy, belief is just the state
    else
        b = POMDPs.initialize_belief(updater, initialstate(pomdp))
    end
    
    println("\nInitial state:")
    show_state(pomdp, s)
    println("\nTarget objects:")
    for obj in pomdp.target_objects
        println("  Object $(obj.objid) at position $(obj.pose)")
    end
    
    total_reward = 0.0
    
    for step in 1:max_steps
        println("\n" * "="^50)
        println("Step $step")
        println("="^50)
        
        # Show current state (state BEFORE action)
        println("Robot at: ($(s.robot_state.pose[1]), $(s.robot_state.pose[2]), θ=$(s.robot_state.pose[3]))")
        println("Camera state: $(s.robot_state.camera_direction)")
        println("Objects found: $(collect(s.robot_state.objects_found))")
        
        # Show current belief
        if b isa MOSBelief
            println("\nBelief summary:")
            for (objid, obj_belief) in b.object_beliefs
                if !is_object_found(s, objid)
                    max_prob_pos = argmax(obj_belief)
                    max_prob = obj_belief[max_prob_pos]
                    entropy = -sum(p * log(p) for p in values(obj_belief) if p > 0)
                    println("  Object $objid:")
                    println("    Max prob: $(round(max_prob, digits=3)) at $max_prob_pos")
                    println("    Entropy: $(round(entropy, digits=2))")
                    
                    # Show top 3 likely positions
                    sorted_beliefs = sort(collect(obj_belief), by=x->x[2], rev=true)
                    println("    Top 3 positions:")
                    for i in 1:min(3, length(sorted_beliefs))
                        pos, prob = sorted_beliefs[i]
                        println("      $pos: $(round(prob, digits=3))")
                    end
                end
            end
        elseif b isa ParticleCollection
            println("\nParticle filter belief: $(length(particles(b))) particles")
        end
        
        # Get action
        a = action(policy, b)
        println("\nSelected action: $(action_name(a))")
        
        # Execute action (sp is state AFTER action)
        sp = rand(rng, transition(pomdp, s, a))
        o = rand(rng, observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        total_reward += r
        
        println("Observation: ")
        if isempty(o.objposes)
            println("  (empty)")
        else
            for (objid, pos) in o.objposes
                if pos !== nothing
                    println("  Object $objid observed at $pos")
                else
                    println("  Object $objid: NULL")
                end
            end
        end
        
        println("Reward: $r")
        println("Cumulative reward: $total_reward")
        
        # Show what changed from s to sp
        println("New objects found: $(setdiff(sp.robot_state.objects_found, s.robot_state.objects_found))")
        println("State after action: robot at ($(sp.robot_state.pose[1]), $(sp.robot_state.pose[2]))")
        
        # Update belief and move to next state
        b = update(updater, b, a, o)
        s = sp  # IMPORTANT: Move to next state
        
        # Check terminal on NEW state (sp/s)
        if isterminal(pomdp, s)
            println("\n" * "="^50)
            println("TERMINAL STATE REACHED!")
            println("="^50)
            println("Final objects found: $(length(s.robot_state.objects_found))/$(length(pomdp.target_objects))")
            println("Total reward: $total_reward")
            break
        end
    end
    
    return s, b, total_reward
end

function run_comprehensive_evaluation(pomdp, solver, solver_name; n_trials=20)
    println("\n=== Evaluating $solver_name ===")
    
    policy = solve(solver, pomdp)
    updater = MOSParticleFilter(pomdp, 1000, rng=Random.GLOBAL_RNG)
    #updater = POMDPTools.BootstrapFilter(pomdp, 1000, rng=Random.GLOBAL_RNG)
    
    metrics_list = EpisodeMetrics[]
    
    for trial in 1:n_trials
        sim = HistoryRecorder(max_steps=100, rng=MersenneTwister(trial))
        hist = simulate(sim, pomdp, policy, updater)
        
        metrics = analyze_episode(hist, pomdp)
        push!(metrics_list, metrics)
        
        if trial <= 3  # Show first few trials
            println("Trial $trial:")
            println("  Reward: $(metrics.discounted_reward)")
            println("  Steps: $(metrics.num_steps)")
            println("  Found: $(metrics.objects_found)/$(length(pomdp.target_objects))")
            println("  Wasted LOOKs: $(metrics.wasted_looks)")
            println("  Redundant searches: $(metrics.redundant_searches)")
        end
    end
    
    # Aggregate statistics
    df = DataFrame(metrics_list)
    println("\n$solver_name Summary Statistics:")
    println("  Mean reward: $(mean(df.discounted_reward)) ± $(std(df.discounted_reward))")
    println("  Mean steps: $(mean(df.num_steps)) ± $(std(df.num_steps))")
    println("  Success rate: $(mean(df.success_rate) * 100)%")
    println("  Mean wasted LOOKs: $(mean(df.wasted_looks))")
    println("  Mean redundant searches: $(mean(df.redundant_searches))")
    
    return df
end

function compare_solvers()
    println("\n" * "="^60)
    println("SOLVER COMPARISON")
    println("="^60)
    
    # Test on problems of increasing difficulty
    test_configs = [
        (map_size=(5,5), n_objs=2, name="Small"),
        (map_size=(10,10), n_objs=5, name="Medium"),
        (map_size=(15,15), n_objs=8, name="Large"),
    ]
    
    results = Dict()
    
    for config in test_configs
        println("\n### $(config.name) Problem: $(config.map_size) grid, $(config.n_objs) objects ###")
        
        pomdp = MOSPOMDP(
            config.map_size, 
            config.n_objs, 
            Int(floor(config.n_objs * 1.5)),  # Some obstacles
            MersenneTwister(42)
        )
        
        # Test Greedy
        greedy_solver = MOSGreedySolver()
        greedy_df = run_comprehensive_evaluation(pomdp, greedy_solver, "Greedy", n_trials=10)
        
        # Test POMCP
        pomcp_solver = POMCPSolver(
            tree_queries=1000,
            c=100.0,
            max_depth=30,
            rng=MersenneTwister(42)
        )
        pomcp_df = run_comprehensive_evaluation(pomdp, pomcp_solver, "POMCP", n_trials=10)
        
        # Test POMCPOW
        pomcpow_solver = POMCPOWSolver(
            tree_queries=2000,
            criterion=MaxUCB(100.0),
            max_depth=30,
            rng=MersenneTwister(42)
        )
        pomcpow_df = run_comprehensive_evaluation(pomdp, pomcpow_solver, "POMCPOW", n_trials=10)
        
        results[config.name] = Dict(
            "Greedy" => greedy_df,
            "POMCP" => pomcp_df,
            "POMCPOW" => pomcpow_df
        )
    end
    
    return results
end


function analyze_belief_quality(pomdp, policy, updater; n_trials=10)
    println("\n=== Analyzing Belief Quality ===")
    
    belief_errors = Float64[]
    entropy_over_time = Vector{Float64}[]
    
    for trial in 1:n_trials
        rng = MersenneTwister(trial)
        s = rand(rng, initialstate(pomdp))
        b = initialize_belief(updater, initialstate(pomdp))
        
        entropies = Float64[]
        
        for step in 1:50
            # Calculate belief entropy for each object
            if b isa MOSBelief
                total_entropy = 0.0
                for (objid, obj_belief) in b.object_beliefs
                    probs = collect(values(obj_belief))
                    probs = probs[probs .> 0]
                    if !isempty(probs)
                        total_entropy += -sum(probs .* log.(probs))
                    end
                end
                push!(entropies, total_entropy)
            end
            
            # Take action
            a = action(policy, b)
            
            # Generate next state, observation, and reward
            sp = rand(rng, transition(pomdp, s, a))
            o = rand(rng, observation(pomdp, a, sp))
            r = reward(pomdp, s, a, sp)
            
            # Calculate belief error (negative log-likelihood)
            if b isa MOSBelief
                for obj in pomdp.target_objects
                    if !is_object_found(s, obj.objid)  # Only for unfound objects
                        true_pos = obj.pose
                        belief_dist = b.object_beliefs[obj.objid]
                        
                        if haskey(belief_dist, true_pos)
                            prob_at_true = belief_dist[true_pos]
                            if prob_at_true > 0
                                push!(belief_errors, -log(prob_at_true))
                            end
                        end
                    end
                end
            end
            
            # Update belief
            b = update(updater, b, a, o)
            s = sp
            
            if isterminal(pomdp, s)
                break
            end
        end
        
        push!(entropy_over_time, entropies)
    end
    
    if !isempty(belief_errors)
        println("Mean belief error (negative log-likelihood): $(mean(belief_errors))")
    end
    
    if !isempty(entropy_over_time) && any(length(e) > 1 for e in entropy_over_time)
        println("Tracking entropy over time...")
    end
    
    return belief_errors, entropy_over_time
end


function reproduce_paper_experiments()
    println("\n" * "="^60)
    println("REPRODUCING PAPER EXPERIMENTS")
    println("="^60)
    
    # Paper setup: 30x30 grid, 8 objects
    # Target performance: ~7500 reward for OO-POMCP
    
    pomdp = MOSPOMDP(
        map_size = (30, 30),
        robot_init_pos = MOSPos2D(1, 1),
        robot_init_theta = 0,
        target_positions = [
            MOSPos2D(25, 5), MOSPos2D(8, 12), MOSPos2D(20, 20),
            MOSPos2D(5, 25), MOSPos2D(15, 8), MOSPos2D(28, 15),
            MOSPos2D(10, 22), MOSPos2D(22, 10)
        ],
        obstacle_positions = [
            MOSPos2D(15, 15), MOSPos2D(10, 10), MOSPos2D(20, 10),
            MOSPos2D(10, 20), MOSPos2D(20, 20)
        ],
        sensor_range = 3.0,
        sensor_type = :proximity,
        epsilon = 0.95,  # Paper uses noisy sensor
        sigma = 0.5,
        find_reward = 1000.0,
        false_find_penalty = -1000.0,
        move_cost = -1.0,
        look_cost = -1.0,
        discount_factor = 0.95
    )
    
    println("\nProblem Statistics:")
    println("  State space size: ~$(2^8 * 30 * 30 * 4 * 2)")
    println("  Observation space size: ~$(2^8)")
    println("  Action space size: $(length(actions(pomdp)))")
    
    # Test with increasing tree_queries
    for queries in [1000, 5000, 10000]
        println("\n--- Testing POMCPOW with $queries tree queries ---")
        
        solver = POMCPOWSolver(
            tree_queries=queries,
            criterion=MaxUCB(100.0),
            max_depth=50,
            k_observation=3.0,
            alpha_observation=0.5,
            rng=MersenneTwister(42)
        )
        
        df = run_comprehensive_evaluation(pomdp, solver, "POMCPOW-$queries", n_trials=20)
        
        println("\nComparison to paper (target ~7500 reward):")
        println("  Our result: $(mean(df.discounted_reward))")
        println("  Difference: $(mean(df.discounted_reward) - 7500)")
    end
end

# Visualize a single episode in detail
function debug_episode(pomdp, policy, updater; max_steps=20)
    println("\n=== DEBUGGING SINGLE EPISODE ===")
    
    rng = MersenneTwister(42)
    s = rand(rng, initialstate(pomdp))
    #b = initialize_belief(updater, initialstate(pomdp))
    if updater isa GreedyStateUpdater
        b = s  # For greedy, belief is just the state
    else
        b = POMDPs.initialize_belief(updater, initialstate(pomdp))
    end
    
    println("\nInitial state:")
    show_state(pomdp, s)
    println("\nTarget objects:")
    for obj in pomdp.target_objects
        println("  Object $(obj.objid) at position $(obj.pose)")
    end
    
    total_reward = 0.0
    
    for step in 1:max_steps
        println("\n" * "="^50)
        println("Step $step")
        println("="^50)
        
        # Show current state
        println("Robot at: ($(s.robot_state.pose[1]), $(s.robot_state.pose[2]), θ=$(s.robot_state.pose[3]))")
        println("Camera state: $(s.robot_state.camera_direction)")
        println("Objects found: $(collect(s.robot_state.objects_found))")
        
        # Show current belief
        if b isa MOSBelief
            println("\nBelief summary:")
            for (objid, obj_belief) in b.object_beliefs
                if !is_object_found(s, objid)
                    max_prob_pos = argmax(obj_belief)
                    max_prob = obj_belief[max_prob_pos]
                    entropy = -sum(p * log(p) for p in values(obj_belief) if p > 0)
                    println("  Object $objid:")
                    println("    Max prob: $(round(max_prob, digits=3)) at $max_prob_pos")
                    println("    Entropy: $(round(entropy, digits=2))")
                    
                    # Show top 3 likely positions
                    sorted_beliefs = sort(collect(obj_belief), by=x->x[2], rev=true)
                    println("    Top 3 positions:")
                    for i in 1:min(3, length(sorted_beliefs))
                        pos, prob = sorted_beliefs[i]
                        println("      $pos: $(round(prob, digits=3))")
                    end
                end
            end
        elseif b isa ParticleCollection
            println("\nParticle filter belief: $(length(particles(b))) particles")
        end
        
        # Get action
        a = action(policy, b)
        println("\nSelected action: $(action_name(a))")
        
        # Execute action
        sp = rand(rng, transition(pomdp, s, a))
        o = rand(rng, observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        total_reward += r
        
        println("Observation: ")
        if isempty(o.objposes)
            println("  (empty)")
        else
            for (objid, pos) in o.objposes
                if pos !== nothing
                    println("  Object $objid observed at $pos")
                else
                    println("  Object $objid: NULL")
                end
            end
        end
        
        println("Reward: $r")
        println("Cumulative reward: $total_reward")
        println("New objects found: $(setdiff(sp.robot_state.objects_found, s.robot_state.objects_found))")
        
        # Update belief
        b = update(updater, b, a, o)
        s = sp
        
        if isterminal(pomdp, s)
            println("\n" * "="^50)
            println("TERMINAL STATE REACHED!")
            println("="^50)
            println("Final objects found: $(length(s.robot_state.objects_found))/$(length(pomdp.target_objects))")
            println("Total reward: $total_reward")
            break
        end
    end
    
    return s, b, total_reward
end

function test_pomcp_convergence()
    println("\n=== Testing POMCP Convergence ===")
    
    # Simple 3x3 problem
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3)],
        sensor_range = 5.0,
        epsilon = 1.0,  # Perfect sensor
        find_reward = 100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    
    # Test with increasing computational budget
    for tree_queries in [100, 500, 1000]
        println("\n--- Tree queries: $tree_queries ---")
        
        solver = POMCPSolver(
            tree_queries = tree_queries,
            c = 100.0,
            max_depth = 15,
            rng = MersenneTwister(42)
        )
        
        policy = solve(solver, pomdp)
        updater = MOSParticleFilter(pomdp, 100, rng=MersenneTwister(42))
        
        rewards = Float64[]
        steps_list = Int[]
        success_count = 0
        
        for trial in 1:10
            sim = HistoryRecorder(max_steps=20, rng=MersenneTwister(trial))
            hist = simulate(sim, pomdp, policy, updater)
            
            r = discounted_reward(hist)
            push!(rewards, r)
            push!(steps_list, length(hist))
            
            # CORRECTED: Use :sp for final state
            final_sp = hist[end][:sp]
            if length(final_sp.robot_state.objects_found) == 1
                success_count += 1
            end
        end
        
        println("  Mean reward: $(round(mean(rewards), digits=2)) ± $(round(std(rewards), digits=2))")
        println("  Mean steps: $(round(mean(steps_list), digits=2))")
        println("  Success rate: $(success_count)/10")
    end
    
    println("\n✓ POMCP convergence test complete")
end

function test_full_pipeline()
    println("\n=== Testing Full Pipeline ===")
    
    pomdp = MOSPOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3), MOSPos2D(5, 5)],
        sensor_range = 3.0,
        epsilon = 0.95
    )
    
    println("Testing Greedy Policy...")
    greedy_policy = solve(MOSGreedySolver(), pomdp)
    greedy_updater = updater(greedy_policy)
    
    sim = HistoryRecorder(max_steps=30, rng=MersenneTwister(42))
    hist = simulate(sim, pomdp, greedy_policy, greedy_updater)
    
    # CORRECTED: Use :sp for final state
    final_sp_greedy = hist[end][:sp]
    
    println("  Reward: $(discounted_reward(hist))")
    println("  Steps: $(length(hist))")
    println("  Found: $(length(final_sp_greedy.robot_state.objects_found))/2")
    
    println("\nTesting POMCP...")
    pomcp = POMCPSolver(
        tree_queries=500,
        c=100.0,
        max_depth=20,
        rng=MersenneTwister(42)
    )
    pomcp_policy = solve(pomcp, pomdp)
    pomcp_updater = MOSParticleFilter(pomdp, 100, rng=MersenneTwister(42))
    
    sim = HistoryRecorder(max_steps=30, rng=MersenneTwister(42))
    hist = simulate(sim, pomdp, pomcp_policy, pomcp_updater)
    
    # CORRECTED: Use :sp for final state
    final_sp_pomcp = hist[end][:sp]
    
    println("  Reward: $(discounted_reward(hist))")
    println("  Steps: $(length(hist))")
    println("  Found: $(length(final_sp_pomcp.robot_state.objects_found))/2")
    
    println("\n✓ Full pipeline test complete")
end

# Main test runner
function run_validation_suite()
    println("="^60)
    println("MULTI-OBJECT SEARCH - VALIDATION SUITE")
    println("="^60)
    
    # Basic correctness tests
    test_state_space()
    test_transitions()
    test_observations()
    test_rewards()
    test_greedy_behavior()
    
    # Convergence tests
    test_pomcp_simple()
    test_pomcp_convergence()
    
    # Integration test
    test_full_pipeline()
    
    println("\n" * "="^60)
    println("VALIDATION SUITE COMPLETE")
    println("="^60)
end


function random_tests()
    pomdp = MOSPOMDP(
        map_size = (2, 2),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        sensor_range = 1.5,
        epsilon = 1.0,
        find_reward = 100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    s0 = rand(initialstate(pomdp))
    println("s0 robot pos: ", s0.robot_state.pose)

    s1 = rand(transition(pomdp, s0, MOVE_EAST))
    println("s1 robot pos after MOVE_EAST: ", s1.robot_state.pose)

    exit()
end

function test_history_structure()
    println("\n=== Testing History Structure ===")
    
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3)],
        sensor_range = 5.0,
        epsilon = 1.0,
        find_reward = 100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    
    # Use greedy policy for predictable behavior
    policy = solve(MOSGreedySolver(), pomdp)
    history_updater = updater(policy)
    
    # Manually trace what SHOULD happen
    println("Manual trace of first few steps:")
    s = rand(initialstate(pomdp))
    println("Initial state: robot at ", s.robot_state.pose)
    
    for step in 1:3
        a = action(policy, s)
        println("\nStep $step: Taking action $(action_name(a))")
        
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        println("  Before: robot at ", s.robot_state.pose)
        println("  After:  robot at ", sp.robot_state.pose)
        println("  Reward: $r")
        
        s = sp
    end
    
    println("\n" * "="^50)
    println("Now running simulator and checking history:")
    println("="^50)
    
    sim = HistoryRecorder(max_steps=5, rng=MersenneTwister(42))
    hist = simulate(sim, pomdp, policy, history_updater)
    
    println("\nHistory length: $(length(hist))")
    println("History keys for step 1: $(keys(hist[1]))")
    
    for i in 1:min(5, length(hist))
        println("\n--- History Step $i ---")
        
        # Check all available fields
        if haskey(hist[i], :s)
            println("  :s (state) = robot at ", hist[i][:s].robot_state.pose)
        end
        if haskey(hist[i], :sp)
            println("  :sp (next state) = robot at ", hist[i][:sp].robot_state.pose)
        end
        if haskey(hist[i], :a)
            println("  :a (action) = ", action_name(hist[i][:a]))
        end
        if haskey(hist[i], :r)
            println("  :r (reward) = ", hist[i][:r])
        end
        if haskey(hist[i], :o)
            println("  :o (observation) = ", hist[i][:o])
        end
        if haskey(hist[i], :b)
            println("  :b (belief) exists")
        end
        
        # Verify consistency
        if haskey(hist[i], :s) && haskey(hist[i], :sp) && haskey(hist[i], :a)
            s_hist = hist[i][:s]
            sp_hist = hist[i][:sp]
            a_hist = hist[i][:a]
            
            # Manually compute what sp should be
            sp_expected = rand(transition(pomdp, s_hist, a_hist))
            
            println("\n  Verification:")
            println("    Expected sp: ", sp_expected.robot_state.pose)
            println("    Actual sp:   ", sp_hist.robot_state.pose)
            
            if sp_expected.robot_state.pose == sp_hist.robot_state.pose
                println("    ✓ Consistent")
            else
                println("    ✗ MISMATCH!")
            end
        end
    end
    
    # Also check: does hist[i+1][:s] == hist[i][:sp]?
    println("\n" * "="^50)
    println("Checking state continuity:")
    for i in 1:(length(hist)-1)
        if haskey(hist[i], :sp) && haskey(hist[i+1], :s)
            sp_i = hist[i][:sp].robot_state.pose
            s_i1 = hist[i+1][:s].robot_state.pose
            
            match = (sp_i == s_i1)
            println("Step $i :sp -> Step $(i+1) :s : $(match ? "✓" : "✗ MISMATCH")")
            if !match
                println("  hist[$i][:sp] = $sp_i")
                println("  hist[$(i+1)][:s] = $s_i1")
            end
        end
    end
end

function test_find_mechanics()
    println("\n=== Testing FIND Mechanics ===")
    
    pomdp = MOSPOMDP(
        map_size = (5, 5),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3)],  # Object at (3,3)
        sensor_range = 2.0,  # Range of 2
        epsilon = 1.0
    )
    
    println("Setup:")
    println("  Robot at: (1, 1)")
    println("  Object at: (3, 3)")
    println("  Sensor range: 2.0")
    println("  Distance: $(norm([3-1, 3-1])) = 2.83")
    println("  In range? $(norm([3-1, 3-1]) <= 2.0)")
    
    s0 = rand(initialstate(pomdp))
    
    # LOOK
    s1 = rand(transition(pomdp, s0, LOOK))
    println("\nAfter LOOK:")
    println("  Camera: $(s1.robot_state.camera_direction)")
    println("  Found: $(collect(s1.robot_state.objects_found))")
    
    # Check if object is in range
    println("\nChecking in_sensor_range:")
    obj = pomdp.target_objects[1]
    in_range = in_sensor_range(pomdp, s1.robot_state.pose, obj.pose)
    println("  Object 1 in range? $in_range")
    
    # FIND
    s2 = rand(transition(pomdp, s1, FIND))
    r2 = reward(pomdp, s1, FIND, s2)
    
    println("\nAfter FIND:")
    println("  Found: $(collect(s2.robot_state.objects_found))")
    println("  Reward: $r2")
    println("  Expected: $(in_range ? 100.0 : -100.0)")
    
    # Now move closer and try again
    println("\n" * "="^50)
    println("Moving robot closer...")
    
    s3 = rand(transition(pomdp, s0, MOVE_EAST))
    s4 = rand(transition(pomdp, s3, MOVE_EAST))
    s5 = rand(transition(pomdp, s4, MOVE_SOUTH))
    s6 = rand(transition(pomdp, s5, MOVE_SOUTH))
    
    println("Robot now at: $(s6.robot_state.pose)")
    println("Distance to object: $(norm([3-s6.robot_state.pose[1], 3-s6.robot_state.pose[2]]))")
    
    s7 = rand(transition(pomdp, s6, LOOK))
    
    in_range2 = in_sensor_range(pomdp, s7.robot_state.pose, obj.pose)
    println("In range now? $in_range2")
    
    s8 = rand(transition(pomdp, s7, FIND))
    r8 = reward(pomdp, s7, FIND, s8)
    
    println("After FIND at close range:")
    println("  Found: $(collect(s8.robot_state.objects_found))")
    println("  Reward: $r8")
end

function test_greedy_updater()
    println("\n=== Testing Greedy Updater State Tracking ===")
    
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(3, 3)],
        sensor_range = 5.0,
        epsilon = 1.0
    )
    
    policy = solve(MOSGreedySolver(), pomdp)
    up = updater(policy)
    
    # Initialize belief
    b = POMDPs.initialize_belief(up, initialstate(pomdp))
    println("Initial belief state: robot at $(b.robot_state.pose), found=$(collect(b.robot_state.objects_found))")
    
    # Take actions and update
    for i in 1:5
        a = action(policy, b)
        println("\nStep $i:")
        println("  Action: $(action_name(a))")
        println("  Belief before: robot at $(b.robot_state.pose), found=$(collect(b.robot_state.objects_found))")
        
        # Simulate the action
        sp = rand(transition(pomdp, b, a))
        o = rand(observation(pomdp, a, sp))
        
        println("  True next state: robot at $(sp.robot_state.pose), found=$(collect(sp.robot_state.objects_found))")
        
        # Update belief
        b = update(up, b, a, o)
        println("  Belief after: robot at $(b.robot_state.pose), found=$(collect(b.robot_state.objects_found))")
        
        if isterminal(pomdp, b)
            println("  Terminal!")
            break
        end
    end
end

function test_pomcp_multiple_trials()
    println("\n=== POMCP Multiple Trials (Corrected) ===")
    
    pomdp = MOSPOMDP(
        map_size = (2, 2),
        robot_init_pos = MOSPos2D(1, 1),
        target_positions = [MOSPos2D(2, 2)],
        sensor_range = 5.0,
        epsilon = 1.0,
        find_reward = 100.0,
        false_find_penalty = -100.0,
        move_cost = -1.0,
        look_cost = -1.0
    )
    
    solver = POMCPSolver(
        tree_queries = 1000,
        c = 100.0,
        max_depth = 10,
        rng = MersenneTwister(42)
    )
    
    policy = solve(solver, pomdp)
    updater = MOSParticleFilter(pomdp, 100, rng=MersenneTwister(42))
    
    successes = 0
    rewards = Float64[]
    steps_list = Int[]
    
    for trial in 1:10
        sim = HistoryRecorder(max_steps=20, rng=MersenneTwister(trial))
        hist = simulate(sim, pomdp, policy, updater)
        
        # Use :sp for final state
        final_sp = hist[end][:sp]
        found = length(final_sp.robot_state.objects_found)
        
        r = discounted_reward(hist)
        push!(rewards, r)
        push!(steps_list, length(hist))
        
        if found == 1
            successes += 1
        end
        
        println("Trial $trial: reward=$(round(r, digits=2)), found=$found/1, steps=$(length(hist))")
    end
    
    println("\nSummary:")
    println("  Success rate: $successes/10 ($(successes*10)%)")
    println("  Average reward: $(round(mean(rewards), digits=2))")
    println("  Average steps: $(round(mean(steps_list), digits=2))")
end

#=
#test_pomcp_multiple_trials()

#test_find_mechanics()
#test_greedy_updater()

#test_history_structure()

#random_tests()

# Run individual tests
test_state_space()
test_pomcp_convergence()

# Debug a specific episode
pomdp = MOSPOMDP((5,5), 2, 1, MersenneTwister(42))
policy = solve(MOSGreedySolver(), pomdp)
greedy_updater = updater(policy)
debug_episode(pomdp, policy, greedy_updater, max_steps=15)

# Run full validation
run_validation_suite()

# Detailed performance analysis
pomdp = MOSPOMDP((10,10), 5, 3, MersenneTwister(42))
pomcp = POMCPSolver(tree_queries=1000, c=100.0, max_depth=30)
df = run_comprehensive_evaluation(pomdp, pomcp, "POMCP", n_trials=20)
=#