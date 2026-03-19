# mos_deep_diagnostics.jl
# Deep diagnostic functions specifically for Multi-Object Search domain

using MultiObjectSearch
using ParticleFilters
using Statistics
using LinearAlgebra
using Random
using POMDPs
using Printf

"""
Run complete MOS diagnostic suite
"""
function run_all_mos_diagnostics(solver; verbose::Bool=true)
    println("\n\n")
    println("█" ^ 80)
    println("█" ^ 80)
    println("  MOS (MULTI-OBJECT SEARCH) COMPLETE DIAGNOSTIC SUITE")
    println("█" ^ 80)
    println("█" ^ 80)

    # Test rollout directly
    test_mos_rollout_directly(solver)
    
    # 1. Most Critical: MCTS Performance
    deep_mos_mcts_diagnosis(solver; n_episodes=3)
    
    # 2. Rollout quality
    diagnose_mos_rollout_quality(solver; n_tests=10)
    
    # 3. Feature engineering
    comprehensive_mos_feature_analysis(solver; n_samples=20)
    
    # 4. State-action relationship
    analyze_mos_action_state_dependence(solver)
    
    # 5. Belief representation quality
    analyze_mos_belief_quality(solver)
    
    # 6. Search strategy patterns
    analyze_mos_search_strategies(solver)
    
    println("\n\n")
    println("█" ^ 80)
    println("  MOS DIAGNOSIS COMPLETE - Check output above for issues")
    println("█" ^ 80)
end

"""
Deep MCTS diagnosis for MOS
"""
function deep_mos_mcts_diagnosis(solver::GammaZeroSolver; n_episodes::Int=3)
    println("\n" * "="^80)
    println("DEEP MOS MCTS DIAGNOSIS")
    println("="^80)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    K = length(pomdp.target_objects)
    
    # Check MCTS configuration
    println("\nMCTS Configuration for MOS:")
    println("  Collector type: $(typeof(collector))")
    println("  Number of target objects: $K")
    println("  Grid size: $(pomdp.map_size)")
    println("  Sensor range: $(pomdp.sensor_range)")
    
    if hasproperty(collector, :mcts_solver)
        mcts_solver = collector.mcts_solver
        println("\n  MCTS Solver Details:")
        
        if hasproperty(mcts_solver, :n_iterations)
            println("    Iterations: $(mcts_solver.n_iterations)")
            if mcts_solver.n_iterations < 100
                println("    ⚠️ Low iteration count for multi-object search!")
            end
        end
        
        if hasproperty(mcts_solver, :exploration_constant)
            println("    Exploration: $(mcts_solver.exploration_constant)")
        end
        
        if hasproperty(mcts_solver, :depth)
            println("    Max depth: $(mcts_solver.depth)")
            expected_depth = K * 10  # Rough estimate
            if mcts_solver.depth < expected_depth
                println("    ⚠️ Depth may be too shallow for finding $K objects")
            end
        end
    end
    
    # Run detailed episode tracking
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        println("\n" * "="^60)
        println("Episode $ep Detailed Trace")
        println("="^60)
        
        initial_robot_pos = s0.robot_state.pose
        println("Start position: $initial_robot_pos")
        println("Objects to find: $K")
        
        # Show initial object positions
        for (i, obj) in enumerate(s0.object_states)
            dist = manhattan_distance(initial_robot_pos, obj.pose)
            println("  Object $i at $(obj.pose), distance: $dist")
        end
        
        s, b = s0, b0
        total_reward = 0.0
        objects_found = Set{Int}()
        look_count = 0
        find_count = 0
        move_count = 0
        
        for t in 1:100
            # Call MCTS
            a, v = GammaZero.solve_for_action_value(collector, b)
            π = GammaZero.compute_policy_vector(collector, b, pomdp)
            
            action_names = ["North", "South", "East", "West", "Look", "Find"]
            
            # Track action types
            if a <= 4
                move_count += 1
            elseif a == 5
                look_count += 1
            elseif a == 6
                find_count += 1
            end
            
            if t <= 5 || (t % 10 == 0)  # Show first 5 and every 10th step
                println("\nStep $t:")
                println("  Robot at: $(s.robot_state.pose)")
                println("  Camera: $(s.robot_state.camera_direction)")
                println("  Objects found: $(length(s.robot_state.objects_found)) / $K")
                println("  MCTS value: $(round(v, digits=2))")
                println("  Selected: $(action_names[a])")
                
                # Show policy distribution if interesting
                if maximum(π) < 0.9  # Some uncertainty
                    println("  Policy:")
                    for (i, p) in enumerate(π)
                        if p > 0.01
                            println("    $(action_names[i]): $(round(p*100, digits=1))%")
                        end
                    end
                end
                
                # Check if should be looking/finding
                if s.robot_state.camera_direction == :look
                    if π[6] < 0.5  # Find action
                        println("  ⚠️ Camera is looking but Find has low probability!")
                    end
                elseif any_objects_nearby(s, pomdp.sensor_range)
                    if π[5] < 0.3  # Look action
                        println("  ⚠️ Objects nearby but Look has low probability!")
                    end
                end
            end
            
            # Step environment
            sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
            total_reward += r
            
            # Track objects found
            newly_found = setdiff(sp.robot_state.objects_found, s.robot_state.objects_found)
            if !isempty(newly_found)
                for obj_id in newly_found
                    push!(objects_found, obj_id)
                    println("\n  ✓ FOUND OBJECT $obj_id at step $t ($(length(objects_found))/$K found)")
                end
            end
            
            if isterminal(pomdp, sp)
                println("\n  Terminal at step $t")
                break
            end
            
            bp = update(updater, b, a, o)
            s, b = sp, bp
        end
        
        println("\n" * "-"^60)
        println("Episode $ep Summary:")
        println("  Objects found: $(length(objects_found)) / $K")
        println("  Total reward: $(round(total_reward, digits=2))")
        println("  Actions: Move=$move_count, Look=$look_count, Find=$find_count")
        println("  Efficiency: $(round(length(objects_found)/(move_count+0.001), digits=3)) objects/move")
        
        if length(objects_found) == 0
            println("  ❌ CRITICAL: MCTS found NO objects!")
            println("     Possible issues:")
            println("     - Value estimate doesn't reward finding objects")
            println("     - Not exploring Look/Find actions")
            println("     - Belief update not working")
        elseif length(objects_found) < K/2
            println("  ⚠️ Poor performance - found less than half the objects")
        end
        
        if look_count == 0
            println("  ❌ NEVER LOOKED - MCTS not learning observation strategy!")
        end
        
        if find_count == 0 && look_count > 0
            println("  ❌ Looked but never tried Find - action sequencing broken!")
        end
    end
    
    println("\n" * "="^80)
end

"""
Test MOS rollout quality
"""
function diagnose_mos_rollout_quality(solver::GammaZeroSolver; n_tests::Int=10)
    println("\n" * "="^80)
    println("MOS ROLLOUT QUALITY DIAGNOSIS")
    println("="^80)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    K = length(pomdp.target_objects)
    
    println("\nTesting rollout/value estimation strategies...")
    println("Number of objects: $K")
    
    mcts_values = []
    random_rewards = []
    smart_rewards = []
    systematic_rewards = []
    
    # Access MCTS solver
    mcts_solver = collector.mcts_solver
    bmdp = collector.bmdp
    
    for i in 1:n_tests
        Random.seed!(i + 5000)
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        
        # Count objects within sensor range from start
        nearby_objects = count_nearby_objects(s0, pomdp.sensor_range)
        
        # Get MCTS value estimate
        if hasproperty(mcts_solver, :estimate_value)
            mcts_value = mcts_solver.estimate_value(bmdp, b0, 0)
            push!(mcts_values, mcts_value)
        end
        
        # Test different rollout strategies
        random_val = run_mos_random_rollout(pomdp, updater, b0, s0, 50)
        push!(random_rewards, random_val)
        
        smart_val = run_mos_smart_rollout(pomdp, updater, b0, s0, 50)
        push!(smart_rewards, smart_val)
        
        systematic_val = run_mos_systematic_rollout(pomdp, updater, b0, s0, 50)
        push!(systematic_rewards, systematic_val)
        
        if i <= 3
            println("\nTest $i (nearby objects: $nearby_objects/$K):")
            if !isempty(mcts_values)
                println("  MCTS estimate: $(round(mcts_values[end], digits=2))")
            end
            println("  Random rollout: $(round(random_val, digits=2))")
            println("  Smart rollout: $(round(smart_val, digits=2))")
            println("  Systematic: $(round(systematic_val, digits=2))")
        end
    end
    
    println("\n" * "-"^60)
    println("ROLLOUT STATISTICS:")
    
    if !isempty(mcts_values)
        println("\nMCTS Value Estimates:")
        println("  Mean: $(round(mean(mcts_values), digits=2))")
        println("  Std: $(round(std(mcts_values), digits=2))")
        println("  Range: [$(round(minimum(mcts_values), digits=2)), $(round(maximum(mcts_values), digits=2))]")
    end
    
    println("\nRandom Rollout:")
    analyze_rollout_results(random_rewards, K, "random")
    
    println("\nSmart Rollout:")
    analyze_rollout_results(smart_rewards, K, "smart")
    
    println("\nSystematic Rollout:")
    analyze_rollout_results(systematic_rewards, K, "systematic")
    
    println("\n" * "-"^60)
    println("DIAGNOSIS:")
    
    if !isempty(mcts_values) && mean(mcts_values) < -10
        println("❌ MCTS expects failure - will not explore properly")
    end
    
    if mean(systematic_rewards) > mean(random_rewards) * 2
        println("✓ Systematic search much better than random")
        println("  → Use systematic as default_action in MCTS")
    end
    
    best_strategy = argmax([mean(random_rewards), mean(smart_rewards), mean(systematic_rewards)])
    strategies = ["random", "smart", "systematic"]
    println("\nBest strategy: $(strategies[best_strategy])")
    println("Recommendation: Use $(strategies[best_strategy]) rollout for MCTS")
    
    println("\n" * "="^80)
end

"""
Comprehensive MOS feature analysis
"""
function comprehensive_mos_feature_analysis(solver; n_samples::Int=20)
    println("\n" * "="^80)
    println("COMPREHENSIVE MOS FEATURE ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    if isempty(dataset.data)
        println("No data!")
        return
    end
    
    # Analyze multiple graphs
    println("\nAnalyzing $n_samples MOS graphs...")
    
    all_node_features = []
    all_edge_features = []
    
    for i in 1:min(n_samples, length(dataset.data))
        graph = dataset.data[i].graph
        push!(all_node_features, graph.ndata[:regular].x)
        
        # Collect edge features
        for edge_type in keys(graph.edata)
            if haskey(graph.edata[edge_type], :features)
                push!(all_edge_features, graph.edata[edge_type].features)
            end
        end
    end
    
    # Aggregate features
    all_nodes = hcat(all_node_features...)
    
    println("\n" * "="^60)
    println("MOS NODE FEATURES (120 dimensions)")
    println("="^60)
    
    # MOS-specific feature groups
    feature_groups = [
        ("Node Type", 1:6, "action/object/predicate/location/goal/obstacle"),
        ("Action Type", 7:13, "north/south/east/west/look/find/generic"),
        ("Object Type", 14:17, "robot/target/obstacle/unknown"),
        ("Predicate Type", 18:20, "domain predicates"),
        ("Location", 21:21, "location indicator"),
        ("Goal Type", 22:23, "goal indicators"),
        ("Position", 24:25, "x,y coordinates"),
        ("Belief", 26:27, "probability and entropy"),
        ("Visibility", 28:28, "is visible"),
        ("Found Status", 29:29, "object found"),
        ("Sensor Coverage", 30:31, "sensor range info"),
        ("Observation Quality", 32:35, "observation metrics"),
        ("Movement Features", 36:45, "movement-specific"),
        ("Look Features", 46:55, "observation actions"),
        ("Find Features", 56:65, "collection actions"),
        ("Action Validity", 66:70, "validity checks"),
        ("Action Progress", 71:75, "progress toward goals"),
        ("Action Value", 76:80, "value estimates"),
        ("Action Comparison", 81:85, "relative comparisons"),
        ("Predicate Instance", 86:90, "predicate instantiation"),
        ("Belief Discretization", 91:95, "discretized beliefs"),
        ("Particle Support", 96:100, "particle filter support"),
        ("MOS Specific", 101:110, "domain-specific features"),
        ("Temporal", 111:115, "temporal features"),
        ("Reserved", 116:120, "reserved features")
    ]
    
    critical_features = Dict{String, Float64}()
    
    for (name, range, description) in feature_groups
        features = all_nodes[range, :]
        
        n_total = length(features)
        n_nonzero = sum(abs.(features) .> 1e-6)
        pct_nonzero = n_nonzero / n_total * 100
        
        mean_val = n_nonzero > 0 ? mean(abs.(features[abs.(features) .> 1e-6])) : 0.0
        std_val = std(features)
        
        # Store critical features
        critical_features[name] = pct_nonzero
        
        # Determine status
        status = if pct_nonzero < 1
            "❌ DEAD"
        elseif pct_nonzero < 10
            "⚠️ SPARSE"
        elseif std_val < 0.01
            "⚠️ CONSTANT"
        else
            "✓ ACTIVE"
        end
        
        println("\n$status $name [$(first(range)):$(last(range))]")
        println("  Description: $description")
        println("  Non-zero: $(round(pct_nonzero, digits=1))% ($n_nonzero/$n_total)")
        
        if n_nonzero > 0
            println("  Mean(|x|): $(round(mean_val, digits=4))")
            println("  Std: $(round(std_val, digits=4))")
        end
        
        # MOS-specific checks
        if name == "Look Features" && pct_nonzero > 10
            analyze_look_action_features(all_nodes[46:55, :])
        end
        
        if name == "Found Status" && pct_nonzero > 0
            n_found = sum(all_nodes[29, :] .> 0.5)
            println("  → Objects marked found: $n_found / $(size(all_nodes, 2))")
        end
        
        if name == "Sensor Coverage" && pct_nonzero < 10
            println("  ⚠️ Sensor coverage not being encoded!")
        end
    end
    
    # Critical feature check for MOS
    println("\n" * "="^60)
    println("MOS CRITICAL FEATURES CHECK")
    println("="^60)
    
    if critical_features["Look Features"] < 5
        println("❌ Look features inactive - can't learn observation strategy!")
    end
    
    if critical_features["Found Status"] < 1
        println("❌ Found status never set - can't track progress!")
    end
    
    if critical_features["Belief"] < 5
        println("⚠️ Belief features sparse - uncertainty not represented")
    end
    
    # Action diversity analysis
    analyze_mos_action_diversity(all_nodes)
    
    println("\n" * "="^80)
end

"""
Analyze MOS action-state dependence
"""
function analyze_mos_action_state_dependence(solver)
    println("\n" * "="^80)
    println("MOS ACTION-STATE DEPENDENCE ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    
    # Group by action type
    action_groups = Dict{Int, Vector{Int}}()
    for (idx, data) in enumerate(dataset.data)
        optimal_action = argmax(data.policy)
        if !haskey(action_groups, optimal_action)
            action_groups[optimal_action] = []
        end
        push!(action_groups[optimal_action], idx)
    end
    
    action_names = ["North", "South", "East", "West", "Look", "Find"]
    
    for (action_idx, data_indices) in sort(collect(action_groups))
        if length(data_indices) < 5
            continue
        end
        
        println("\n" * "="^60)
        println("$(action_names[action_idx]) Action Analysis")
        println("="^60)
        println("Occurrences: $(length(data_indices))")
        
        # Analyze when this action is chosen
        analyze_action_context(dataset, data_indices, action_idx, action_names[action_idx])
    end
    
    println("\n" * "="^80)
end

"""
Analyze belief quality in MOS
"""
function analyze_mos_belief_quality(solver)
    println("\n" * "="^80)
    println("MOS BELIEF REPRESENTATION QUALITY")
    println("="^80)
    
    dataset = solver.dataset
    pomdp = solver.pomdp
    K = length(pomdp.target_objects)
    
    if isempty(dataset.data)
        println("No data available!")
        return
    end
    
    # Sample beliefs from dataset
    n_samples = min(10, length(dataset.data))
    
    belief_entropies = []
    belief_supports = []
    objects_tracked = []
    
    for i in 1:n_samples
        graph = dataset.data[i].graph
        node_features = graph.ndata[:regular].x
        
        # Extract belief features (indices 26-27)
        belief_probs = node_features[26, :]
        belief_entropy = node_features[27, :]
        
        # Extract particle support (indices 96-100)
        particle_features = node_features[96:100, :]
        
        # Count non-zero beliefs
        n_active_beliefs = sum(belief_probs .> 1e-6)
        mean_entropy = mean(belief_entropy[belief_entropy .> 1e-6])
        mean_support = mean(particle_features[particle_features .> 1e-6])
        
        push!(belief_entropies, mean_entropy)
        push!(belief_supports, mean_support)
        push!(objects_tracked, n_active_beliefs)
        
        if i <= 3
            println("\nSample $i:")
            println("  Active belief nodes: $n_active_beliefs")
            println("  Mean entropy: $(round(mean_entropy, digits=3))")
            println("  Mean particle support: $(round(mean_support, digits=3))")
        end
    end
    
    println("\n" * "-"^60)
    println("BELIEF STATISTICS:")
    #println("  Mean objects tracked: $(round(mean(objects_tracked), digits=1))")
    #println("  Mean belief entropy: $(round(mean(filter(!isnan, belief_entropies)), digits=3))")
    #println("  Mean particle support: $(round(mean(filter(!isnan, belief_supports)), digits=3))")
    println("BELIEF STATISTICS:")
    println("  Mean objects tracked: $(isempty(objects_tracked) ? 0.0 : round(mean(objects_tracked), digits=1))")
    
    valid_entropies = filter(!isnan, belief_entropies)
    println("  Mean belief entropy: $(isempty(valid_entropies) ? 0.0 : round(mean(valid_entropies), digits=3))")
    
    valid_supports = filter(!isnan, belief_supports)
    println("  Mean particle support: $(isempty(valid_supports) ? 0.0 : round(mean(valid_supports), digits=3))")
    
    if mean(objects_tracked) < K / 2
        println("\n⚠️ Tracking fewer than half the objects on average")
    end
    
    if all(isnan.(belief_entropies)) || mean(filter(!isnan, belief_entropies)) < 0.01
        println("\n❌ CRITICAL: No belief uncertainty represented!")
    end
end

"""
Analyze MOS search strategies
"""
function analyze_mos_search_strategies(solver)
    println("\n" * "="^80)
    println("MOS SEARCH STRATEGY ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    
    if length(dataset.data) < 10
        println("Insufficient data for strategy analysis")
        return
    end
    
    # Analyze action sequences
    look_find_pairs = 0
    move_look_pairs = 0
    find_move_pairs = 0
    consecutive_moves = 0
    consecutive_looks = 0
    
    for i in 2:length(dataset.data)
        prev_action = argmax(dataset.data[i-1].policy)
        curr_action = argmax(dataset.data[i].policy)
        
        # Look (5) → Find (6)
        if prev_action == 5 && curr_action == 6
            look_find_pairs += 1
        end
        
        # Move (1-4) → Look (5)
        if prev_action <= 4 && curr_action == 5
            move_look_pairs += 1
        end
        
        # Find (6) → Move (1-4)
        if prev_action == 6 && curr_action <= 4
            find_move_pairs += 1
        end
        
        # Consecutive moves
        if prev_action <= 4 && curr_action <= 4
            consecutive_moves += 1
        end
        
        # Consecutive looks (shouldn't happen)
        if prev_action == 5 && curr_action == 5
            consecutive_looks += 1
        end
    end
    
    n_transitions = length(dataset.data) - 1
    
    println("\nAction Sequence Patterns:")
    println("  Look→Find: $(look_find_pairs) ($(round(look_find_pairs/n_transitions*100, digits=1))%)")
    println("  Move→Look: $(move_look_pairs) ($(round(move_look_pairs/n_transitions*100, digits=1))%)")
    println("  Find→Move: $(find_move_pairs) ($(round(find_move_pairs/n_transitions*100, digits=1))%)")
    println("  Move→Move: $(consecutive_moves) ($(round(consecutive_moves/n_transitions*100, digits=1))%)")
    println("  Look→Look: $(consecutive_looks) ($(round(consecutive_looks/n_transitions*100, digits=1))%)")
    
    println("\n" * "-"^60)
    println("STRATEGY ASSESSMENT:")
    
    if look_find_pairs < n_transitions * 0.05
        println("❌ Rare Look→Find sequences - not learning observation pattern!")
    else
        println("✓ Look→Find pattern present")
    end
    
    if move_look_pairs < n_transitions * 0.1
        println("⚠️ Infrequent Move→Look - may not be exploring efficiently")
    else
        println("✓ Move→Look exploration pattern present")
    end
    
    if consecutive_looks > 0
        println("⚠️ Consecutive Look actions detected - inefficient!")
    end
    
    if consecutive_moves > n_transitions * 0.7
        println("⚠️ Mostly movement - not enough observation actions")
    end
    
    # Analyze efficiency
    total_looks = count(argmax(d.policy) == 5 for d in dataset.data)
    total_finds = count(argmax(d.policy) == 6 for d in dataset.data)
    
    if total_looks > 0
        find_look_ratio = total_finds / total_looks
        println("\nFind/Look ratio: $(round(find_look_ratio, digits=2))")
        
        if find_look_ratio < 0.5
            println("  ⚠️ Many Looks without Finds - observation not leading to collection")
        elseif find_look_ratio > 0.8
            println("  ✓ Good observation-to-collection efficiency")
        end
    end
end

# ========================= HELPER FUNCTIONS =========================

"""
Test MOS rollout directly
"""
function test_mos_rollout_directly(solver::GammaZeroSolver; n_tests::Int=5)
    println("\n=== TESTING MOS ROLLOUT VALUE ===")
    
    pomdp = solver.pomdp
    belief_updater = solver.belief_updater
    
    K = length(pomdp.target_objects)
    
    println("Testing rollout with $K objects to find")
    println("Grid size: $(pomdp.map_size)")
    
    for test in 1:n_tests
        Random.seed!(test + 1000)
        
        # Create initial state
        s0 = rand(initialstate(pomdp))
        b0 = GammaZeroUtils.initialize_belief(belief_updater, initialstate(pomdp))
        
        println("\nTest $test:")
        println("  Robot at: $(s0.robot_state.pose)")
        
        # Create belief MDP
        belief_reward = (pomdp, b, a, bp) -> mean(pomdp.reward(pomdp, s, a) 
                                                  for s in ParticleFilters.particles(b))
        bmdp = BeliefMDP(pomdp, belief_updater, belief_reward)
        
        # Test simple rollout
        rollout_value = mos_rollout(bmdp, b0, 50)
        println("  Rollout value: $(round(rollout_value, digits=2))")
        
        if abs(rollout_value) < 0.1
            println("  ❌ Rollout returning near zero!")
        elseif rollout_value < -10
            println("  ⚠️ Very negative rollout value")
        else
            println("  ✓ Rollout value reasonable")
        end
    end
end

"""
Check if any objects are nearby
"""
function any_objects_nearby(state, sensor_range)
    robot_pos = state.robot_state.pose
    
    for obj in state.object_states
        if obj.objid ∉ state.robot_state.objects_found
            dist = manhattan_distance(robot_pos, obj.pose)
            if dist <= sensor_range
                return true
            end
        end
    end
    return false
end

"""
Count objects within sensor range
"""
function count_nearby_objects(state, sensor_range)
    robot_pos = state.robot_state.pose
    count = 0
    
    for obj in state.object_states
        if obj.objid ∉ state.robot_state.objects_found
            dist = manhattan_distance(robot_pos, obj.pose)
            if dist <= sensor_range
                count += 1
            end
        end
    end
    return count
end

"""
Manhattan distance calculation
"""
function manhattan_distance(pos1, pos2)
    return abs(pos1[1] - pos2[1]) + abs(pos1[2] - pos2[2])
end

"""
Run random rollout for MOS
"""
function run_mos_random_rollout(pomdp, updater, b0, s0, max_steps)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    
    for t in 1:max_steps
        a = rand(1:6)  # Random action
        
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = update(updater, b, a, o)
        s, b = sp, bp
    end
    
    return total_reward
end

"""
Run smart rollout for MOS - move toward unexplored areas, look when near objects
"""
function run_mos_smart_rollout(pomdp, updater, b0, s0, max_steps)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    
    for t in 1:max_steps
        robot_pos = s.robot_state.pose
        camera_on = s.robot_state.camera_direction == :look
        
        # Decision logic
        if camera_on
            a = 6  # Find
        elseif any_unfound_objects_nearby(s, pomdp.sensor_range)
            a = 5  # Look
        else
            # Move toward nearest unfound object
            a = move_toward_nearest_unfound(s, pomdp)
        end
        
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = update(updater, b, a, o)
        s, b = sp, bp
    end
    
    return total_reward
end

"""
Run systematic grid search rollout for MOS
"""
function run_mos_systematic_rollout(pomdp, updater, b0, s0, max_steps)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    
    # Simple systematic search: scan grid methodically
    grid_x, grid_y = pomdp.map_size
    search_direction = 1  # 1=right, -1=left
    
    for t in 1:max_steps
        robot_pos = s.robot_state.pose
        camera_on = s.robot_state.camera_direction == :look
        
        if camera_on
            a = 6  # Find
        elseif t % 5 == 0  # Look periodically
            a = 5
        else
            # Systematic movement
            x, y = robot_pos
            
            if search_direction == 1 && x < grid_x
                a = 3  # East
            elseif search_direction == -1 && x > 1
                a = 4  # West
            elseif y < grid_y
                a = 1  # North
                search_direction *= -1  # Reverse direction
            else
                a = 2  # South
            end
        end
        
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        bp = update(updater, b, a, o)
        s, b = sp, bp
    end
    
    return total_reward
end

"""
Check if unfound objects are nearby
"""
function any_unfound_objects_nearby(state, sensor_range)
    robot_pos = state.robot_state.pose
    
    for obj in state.object_states
        if obj.objid ∉ state.robot_state.objects_found
            dist = manhattan_distance(robot_pos, obj.pose)
            if dist <= sensor_range
                return true
            end
        end
    end
    return false
end

"""
Move toward nearest unfound object
"""
function move_toward_nearest_unfound(state, pomdp)
    robot_pos = state.robot_state.pose
    min_dist = Inf
    target_pos = nothing
    
    for obj in state.object_states
        if obj.objid ∉ state.robot_state.objects_found
            dist = manhattan_distance(robot_pos, obj.pose)
            if dist < min_dist
                min_dist = dist
                target_pos = obj.pose
            end
        end
    end
    
    if isnothing(target_pos)
        return rand(1:4)  # Random move
    end
    
    # Move toward target
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    if abs(dx) > abs(dy)
        return dx > 0 ? 3 : 4  # East or West
    else
        return dy > 0 ? 1 : 2  # North or South
    end
end

"""
Analyze rollout results for MOS
"""
function analyze_rollout_results(rewards, K, strategy_name)
    mean_reward = mean(rewards)
    std_reward = std(rewards)
    
    println("  Mean: $(round(mean_reward, digits=2))")
    println("  Std: $(round(std_reward, digits=2))")
    println("  Range: [$(round(minimum(rewards), digits=2)), $(round(maximum(rewards), digits=2))]")
    
    # Success is finding at least one object
    success_rate = sum(rewards .> -10) / length(rewards) * 100
    println("  Success rate: $(round(success_rate, digits=1))%")
    
    # Estimate objects found (rough heuristic based on reward)
    estimated_objects = [max(0, min(K, round((r + 20) / 10))) for r in rewards]
    println("  Est. objects found: $(round(mean(estimated_objects), digits=1)) / $K")
end

"""
Analyze Look action features specifically
"""
function analyze_look_action_features(look_features)
    n_features, n_samples = size(look_features)
    
    # Check variance
    feature_variance = var(look_features, dims=2)
    high_variance_count = sum(feature_variance .> 1e-3)
    
    println("  → Look feature variance: $(round(mean(feature_variance), digits=6))")
    println("  → High variance features: $high_variance_count / $n_features")
    
    if high_variance_count < 3
        println("    ⚠️ Look actions have uniform features!")
    end
end

"""
Analyze MOS action diversity
"""
function analyze_mos_action_diversity(all_nodes)
    println("\n" * "="^60)
    println("MOS ACTION NODE DIVERSITY")
    println("="^60)
    
    # Find action nodes
    action_mask = all_nodes[1, :] .== 1.0
    
    if !any(action_mask)
        println("❌ No action nodes found!")
        return
    end
    
    action_features = all_nodes[:, action_mask]
    n_action_nodes = sum(action_mask)
    
    println("Total action nodes: $n_action_nodes")
    
    # Analyze each action type
    action_types = [
        ("North", 7),
        ("South", 8),
        ("East", 9),
        ("West", 10),
        ("Look", 11),
        ("Find", 12)
    ]
    
    for (name, idx) in action_types
        type_mask = action_mask .& (all_nodes[idx, :] .== 1.0)
        
        if any(type_mask)
            type_features = all_nodes[:, type_mask]
            n_samples = sum(type_mask)
            
            # Check variance
            feature_variance = var(type_features, dims=2)
            mean_variance = mean(feature_variance)
            n_varying = sum(feature_variance .> 1e-4)
            
            println("\n$name action:")
            println("  Samples: $n_samples")
            println("  Mean variance: $(round(mean_variance, digits=6))")
            println("  Varying features: $n_varying / 120")
            
            if mean_variance < 1e-5
                println("  ❌ All $name actions identical!")
            elseif n_varying < 10
                println("  ⚠️ Low feature diversity")
            end
        end
    end
end

"""
Analyze when specific actions are chosen
"""
function analyze_action_context(dataset, data_indices, action_idx, action_name)
    # Sample contexts where this action was optimal
    sample_size = min(20, length(data_indices))
    sampled = data_indices[1:sample_size]
    
    contexts = Dict{String, Int}()
    
    for idx in sampled
        graph = dataset.data[idx].graph
        node_features = graph.ndata[:regular].x
        
        # Analyze context
        camera_on = any(node_features[11, :] .> 0.5)  # Look indicator
        objects_nearby = any(node_features[28, :] .> 0.5)  # Visibility
        
        if action_name == "Look"
            if objects_nearby
                contexts["objects_nearby"] = get(contexts, "objects_nearby", 0) + 1
            else
                contexts["exploring"] = get(contexts, "exploring", 0) + 1
            end
        elseif action_name == "Find"
            if camera_on
                contexts["after_look"] = get(contexts, "after_look", 0) + 1
            else
                contexts["direct_find"] = get(contexts, "direct_find", 0) + 1
            end
        elseif action_idx <= 4  # Movement
            if camera_on
                contexts["moving_while_looking"] = get(contexts, "moving_while_looking", 0) + 1
            else
                contexts["normal_movement"] = get(contexts, "normal_movement", 0) + 1
            end
        end
    end
    
    println("\nAction contexts:")
    for (context, count) in sort(collect(contexts), by=x->x[2], rev=true)
        pct = count / sample_size * 100
        println("  $context: $(round(pct, digits=1))%")
    end
    
    # Specific checks
    if action_name == "Find" && get(contexts, "after_look", 0) < sample_size * 0.8
        println("  ⚠️ Find not always after Look - may have sequencing issues")
    end
    
    if action_name == "Look" && get(contexts, "objects_nearby", 0) < sample_size * 0.3
        println("  ⚠️ Look rarely used when objects nearby - poor observation strategy")
    end
end

"""
Simple MOS rollout for MCTS
"""
function mos_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    
    # Sample state from belief
    #particles = ParticleFilters.particles(b)
    #if isempty(particles)
    #    return 0.0
    #end
    
    s = rand(b)
    value = 0.0
    γ = pomdp.discount_factor
    
    for step in 1:min(d, 50)
        # Simple heuristic
        if s.robot_state.camera_direction == :look
            a = 6  # Find
        elseif rand() < 0.3
            a = 5  # Look
        else
            a = rand(1:4)  # Move
        end
        
        sp, r = @gen(:sp, :r)(pomdp, s, a)
        value += (γ ^ (step - 1)) * r
        
        if POMDPs.isterminal(pomdp, sp)
            break
        end
        
        s = sp
    end
    
    return value
end

# Export main function
export run_all_mos_diagnostics