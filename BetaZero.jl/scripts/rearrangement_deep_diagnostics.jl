# rearrangement_deep_diagnostics.jl
# Deep diagnostic functions specifically for Rearrangement domain

using Rearrangement
using MultiObjectSearch: MOSPos, MOSPos2D
using ParticleFilters
using Statistics
using LinearAlgebra
using Random
using POMDPs
using Printf

# Import action constants
const MOVE_NORTH = 3
const MOVE_SOUTH = 4
const MOVE_EAST = 1
const MOVE_WEST = 2
const LOOK = 5
const ROTATE_LEFT = 6
const ROTATE_RIGHT = 7
const PICK = 8
PLACE_ACTION(i::Int) = 8 + i

"""
Run complete Rearrangement diagnostic suite
"""
function run_all_rearrange_diagnostics(solver; verbose::Bool=true)
    println("\n\n")
    println("█" ^ 80)
    println("█" ^ 80)
    println("  REARRANGEMENT COMPLETE DIAGNOSTIC SUITE")
    println("█" ^ 80)
    println("█" ^ 80)

    # Test rollout directly
    test_rearrange_rollout_directly(solver)
    
    # 1. Most Critical: MCTS Performance
    deep_rearrange_mcts_diagnosis(solver; n_episodes=3)
    
    # 2. Rollout quality
    diagnose_rearrange_rollout_quality(solver; n_tests=10)
    
    # 3. Feature engineering
    comprehensive_rearrange_feature_analysis(solver; n_samples=20)
    
    # 4. State-action relationship
    analyze_rearrange_action_state_dependence(solver)
    
    # 5. Belief representation quality
    analyze_rearrange_belief_quality(solver)
    
    # 6. Manipulation strategy patterns
    analyze_rearrange_manipulation_strategies(solver)
    
    # 7. Pick-Place sequence analysis
    analyze_pick_place_sequences(solver)
    
    println("\n\n")
    println("█" ^ 80)
    println("  REARRANGEMENT DIAGNOSIS COMPLETE - Check output above for issues")
    println("█" ^ 80)
end

"""
Test rearrangement rollout directly
"""
function test_rearrange_rollout_directly(solver)
    println("\n" * "="^80)
    println("DIRECT REARRANGEMENT ROLLOUT TEST")
    println("="^80)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    
    K = length(pomdp.target_objects)
    
    println("\nTesting greedy rollout on fresh state...")
    
    Random.seed!(12345)
    s0 = rand(initialstate(pomdp))
    
    println("Initial state:")
    println("  Robot at: $(s0.robot_state.pose)")
    println("  Robot orientation: $(s0.robot_state.pose[3])")
    println("  Held objects: $(s0.robot_state.held_objects)")
    
    for (i, obj) in enumerate(s0.object_states)
        goal = nothing
        for target in pomdp.target_objects
            if target.objid == obj.objid
                goal = target.goal_pose
                break
            end
        end
        at_goal = obj.pose == goal
        println("  Object $(obj.objid) at $(obj.pose), goal: $goal, at_goal: $at_goal")
    end
    
    # Run greedy rollout
    s = s0
    total_reward = 0.0
    objects_placed = 0
    
    action_names = get_action_names(pomdp)
    
    for step in 1:100
        a = greedy_rearrange_action(pomdp, s)
        
        if step <= 10 || step % 20 == 0
            println("\nStep $step:")
            println("  Robot at: $(s.robot_state.pose)")
            println("  Held: $(s.robot_state.held_objects)")
            println("  Action: $(get(action_names, a, "Action $a"))")
        end
        
        sp, r = @gen(:sp, :r)(pomdp, s, a)
        total_reward += r
        
        # Check for successful placements
        for (obj_s, obj_sp) in zip(s.object_states, sp.object_states)
            for target in pomdp.target_objects
                if target.objid == obj_s.objid
                    if obj_s.pose != target.goal_pose && obj_sp.pose == target.goal_pose
                        objects_placed += 1
                        println("  ✓ PLACED OBJECT $(obj_s.objid) at goal!")
                    end
                    break
                end
            end
        end
        
        if isterminal(pomdp, sp)
            println("\nTerminal reached at step $step!")
            break
        end
        
        s = sp
    end
    
    println("\n" * "-"^60)
    println("Greedy Rollout Summary:")
    println("  Objects placed at goals: $objects_placed / $K")
    println("  Total reward: $(round(total_reward, digits=2))")
    
    if objects_placed == K
        println("  ✓ Complete success!")
    elseif objects_placed > 0
        println("  ⚠️ Partial success")
    else
        println("  ❌ Failed to place any objects!")
    end
    
    println("\n" * "="^80)
end

"""
Deep MCTS diagnosis for Rearrangement
"""
function deep_rearrange_mcts_diagnosis(solver; n_episodes::Int=3)
    println("\n" * "="^80)
    println("DEEP REARRANGEMENT MCTS DIAGNOSIS")
    println("="^80)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    K = length(pomdp.target_objects)
    
    # Check MCTS configuration
    println("\nMCTS Configuration for Rearrangement:")
    println("  Collector type: $(typeof(collector))")
    println("  Number of target objects: $K")
    println("  Grid size: $(pomdp.map_size)")
    println("  Sensor range: $(pomdp.sensor_range)")
    println("  Max capacity: $(pomdp.max_capacity)")
    
    if hasproperty(collector, :mcts_solver)
        mcts_solver = collector.mcts_solver
        println("\n  MCTS Solver Details:")
        
        if hasproperty(mcts_solver, :n_iterations)
            println("    Iterations: $(mcts_solver.n_iterations)")
            if mcts_solver.n_iterations < 100
                println("    ⚠️ Low iteration count for rearrangement!")
            end
        end
        
        if hasproperty(mcts_solver, :exploration_constant)
            println("    Exploration: $(mcts_solver.exploration_constant)")
        end
        
        if hasproperty(mcts_solver, :depth)
            println("    Max depth: $(mcts_solver.depth)")
            expected_depth = K * 15  # Pick + move + place per object
            if mcts_solver.depth < expected_depth
                println("    ⚠️ Depth may be too shallow for rearranging $K objects")
            end
        end
    end
    
    action_names = get_action_names(pomdp)
    
    # Run detailed episode tracking
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        s0 = rand(initialstate(pomdp))
        b0 = try
            GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        catch
            initialize_belief(pomdp)
        end
        
        println("\n" * "="^60)
        println("Episode $ep Detailed Trace")
        println("="^60)
        
        initial_robot_pos = s0.robot_state.pose
        println("Start position: $initial_robot_pos")
        println("Objects to rearrange: $K")
        
        # Show initial object positions and goals
        for (i, obj) in enumerate(s0.object_states)
            goal = nothing
            for target in pomdp.target_objects
                if target.objid == obj.objid
                    goal = target.goal_pose
                    break
                end
            end
            dist_to_goal = goal !== nothing ? manhattan_distance(obj.pose, goal) : 0
            println("  Object $(obj.objid) at $(obj.pose), goal: $goal, dist: $dist_to_goal")
        end
        
        s, b = s0, b0
        total_reward = 0.0
        objects_placed = Set{Int}()
        pick_count = 0
        place_count = 0
        move_count = 0
        look_count = 0
        rotate_count = 0
        
        for t in 1:100
            # Call MCTS
            a, v = try
                GammaZero.solve_for_action_value(collector, b)
            catch
                (greedy_rearrange_action(pomdp, s), 0.0)
            end
            
            π = try
                GammaZero.compute_policy_vector(collector, b, pomdp)
            catch
                zeros(length(actions(pomdp)))
            end
            
            # Track action types
            if a <= 4
                move_count += 1
            elseif a == 5
                look_count += 1
            elseif a in [6, 7]
                rotate_count += 1
            elseif a == 8
                pick_count += 1
            elseif a >= 9
                place_count += 1
            end
            
            if t <= 5 || (t % 10 == 0)  # Show first 5 and every 10th step
                println("\nStep $t:")
                println("  Robot at: $(s.robot_state.pose)")
                println("  Held objects: $(s.robot_state.held_objects)")
                println("  Objects at goals: $(count_objects_at_goal(s, pomdp)) / $K")
                println("  MCTS value: $(round(v, digits=2))")
                println("  Selected: $(get(action_names, a, "Action $a"))")
                
                # Show policy distribution if interesting
                if length(π) > 0 && maximum(π) < 0.9
                    println("  Policy:")
                    for (i, p) in enumerate(π)
                        if p > 0.01
                            println("    $(get(action_names, i, "Action $i")): $(round(p*100, digits=1))%")
                        end
                    end
                end
                
                # Check for potential issues
                check_action_appropriateness(s, pomdp, a, π)
            end
            
            # Step environment
            sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
            total_reward += r
            
            # Track objects placed at goals
            for (obj_s, obj_sp) in zip(s.object_states, sp.object_states)
                for target in pomdp.target_objects
                    if target.objid == obj_s.objid
                        if obj_s.pose != target.goal_pose && obj_sp.pose == target.goal_pose
                            push!(objects_placed, obj_s.objid)
                            println("\n  ✓ PLACED OBJECT $(obj_s.objid) at goal ($(length(objects_placed))/$K)")
                        end
                        break
                    end
                end
            end
            
            if isterminal(pomdp, sp)
                println("\n  Terminal at step $t")
                break
            end
            
            bp = try
                update(updater, b, a, o)
            catch
                b  # Keep same belief if update fails
            end
            s, b = sp, bp
        end
        
        println("\n" * "-"^60)
        println("Episode $ep Summary:")
        println("  Objects placed: $(length(objects_placed)) / $K")
        println("  Total reward: $(round(total_reward, digits=2))")
        println("  Actions: Move=$move_count, Look=$look_count, Rotate=$rotate_count, Pick=$pick_count, Place=$place_count")
        
        if pick_count > 0
            println("  Pick success rate: $(round(length(objects_placed)/pick_count * 100, digits=1))% (rough estimate)")
        end
        
        # Diagnose issues
        diagnose_episode_issues(objects_placed, K, move_count, look_count, pick_count, place_count)
    end
    
    println("\n" * "="^80)
end

"""
Check if action choice is appropriate for current state
"""
function check_action_appropriateness(s, pomdp, a, π)
    robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
    held_objects = s.robot_state.held_objects
    
    # Check if holding object but not moving toward goal
    if !isempty(held_objects)
        held_id = held_objects[1]
        goal_pos = nothing
        for target in pomdp.target_objects
            if target.objid == held_id
                goal_pos = target.goal_pose
                break
            end
        end
        
        if goal_pos !== nothing
            dist = manhattan_distance(robot_pos, goal_pos)
            if dist == 1 && a <= 4  # Adjacent to goal but moving
                println("  ⚠️ Adjacent to goal but chose movement instead of place!")
            end
        end
    else
        # Check if near pickable object but not picking
        for obj in s.object_states
            if obj.objid ∉ held_objects
                dist = manhattan_distance(robot_pos, obj.pose)
                if dist == 1 && a <= 4  # Adjacent to object but moving
                    println("  ⚠️ Adjacent to object but chose movement instead of pick!")
                end
            end
        end
    end
end

"""
Diagnose episode issues
"""
function diagnose_episode_issues(objects_placed, K, move_count, look_count, pick_count, place_count)
    if length(objects_placed) == 0
        println("  ❌ CRITICAL: No objects placed at goals!")
        println("     Possible issues:")
        if pick_count == 0
            println("     - Never picked any objects")
        end
        if place_count == 0 && pick_count > 0
            println("     - Picked but never placed")
        end
        println("     - May need better exploration or value function")
    elseif length(objects_placed) < K/2
        println("  ⚠️ Poor performance - placed less than half the objects")
    end
    
    if pick_count == 0
        println("  ❌ NEVER PICKED - MCTS not learning manipulation!")
    end
    
    if place_count == 0 && pick_count > 0
        println("  ❌ Picked but never placed - action sequencing broken!")
    end
    
    total_manipulation = pick_count + place_count
    total_actions = move_count + look_count + pick_count + place_count
    if total_actions > 0 && total_manipulation / total_actions < 0.1
        println("  ⚠️ Very low manipulation action ratio - mostly moving")
    end
end

"""
Test Rearrangement rollout quality
"""
function diagnose_rearrange_rollout_quality(solver; n_tests::Int=10)
    println("\n" * "="^80)
    println("REARRANGEMENT ROLLOUT QUALITY DIAGNOSIS")
    println("="^80)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    K = length(pomdp.target_objects)
    
    println("\nTesting rollout/value estimation strategies...")
    println("Number of objects: $K")
    
    mcts_values = Float64[]
    random_rewards = Float64[]
    greedy_rewards = Float64[]
    systematic_rewards = Float64[]
    
    # Access MCTS solver if available
    mcts_solver = hasproperty(collector, :mcts_solver) ? collector.mcts_solver : nothing
    bmdp = hasproperty(collector, :bmdp) ? collector.bmdp : nothing
    
    for i in 1:n_tests
        Random.seed!(i + 5000)
        s0 = rand(initialstate(pomdp))
        b0 = try
            GammaZeroUtils.initialize_belief(updater, initialstate(pomdp))
        catch
            initialize_belief(pomdp)
        end
        
        # Get MCTS value estimate if available
        if mcts_solver !== nothing && bmdp !== nothing
            if hasproperty(mcts_solver, :estimate_value)
                mcts_value = mcts_solver.estimate_value(bmdp, b0, 0)
                push!(mcts_values, mcts_value)
            end
        end
        
        # Test different rollout strategies
        random_val = run_rearrange_random_rollout(pomdp, updater, b0, s0, 50)
        push!(random_rewards, random_val)
        
        greedy_val = run_rearrange_greedy_rollout(pomdp, updater, b0, s0, 50)
        push!(greedy_rewards, greedy_val)
        
        systematic_val = run_rearrange_systematic_rollout(pomdp, updater, b0, s0, 50)
        push!(systematic_rewards, systematic_val)
        
        if i <= 3
            println("\nTest $i:")
            if !isempty(mcts_values)
                println("  MCTS estimate: $(round(mcts_values[end], digits=2))")
            end
            println("  Random rollout: $(round(random_val, digits=2))")
            println("  Greedy rollout: $(round(greedy_val, digits=2))")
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
    
    println("\nGreedy Rollout:")
    analyze_rollout_results(greedy_rewards, K, "greedy")
    
    println("\nSystematic Rollout:")
    analyze_rollout_results(systematic_rewards, K, "systematic")
    
    println("\n" * "-"^60)
    println("DIAGNOSIS:")
    
    if !isempty(mcts_values) && mean(mcts_values) < -50
        println("❌ MCTS expects failure - will not explore properly")
    end
    
    if mean(greedy_rewards) > mean(random_rewards) * 1.5
        println("✓ Greedy search much better than random")
        println("  → Use greedy as default_action in MCTS")
    end
    
    best_strategy = argmax([mean(random_rewards), mean(greedy_rewards), mean(systematic_rewards)])
    strategies = ["random", "greedy", "systematic"]
    println("\nBest strategy: $(strategies[best_strategy])")
    println("Recommendation: Use $(strategies[best_strategy]) rollout for MCTS")
    
    println("\n" * "="^80)
end

"""
Random rollout for rearrangement
"""
function run_rearrange_random_rollout(pomdp, updater, b, s, max_steps)
    total_reward = 0.0
    γ = pomdp.discount_factor
    
    for t in 1:max_steps
        a = rand(actions(pomdp, s))
        sp, r = @gen(:sp, :r)(pomdp, s, a)
        total_reward += γ^(t-1) * r
        
        if isterminal(pomdp, sp)
            break
        end
        s = sp
    end
    
    return total_reward
end

"""
Greedy rollout for rearrangement
"""
function run_rearrange_greedy_rollout(pomdp, updater, b, s, max_steps)
    total_reward = 0.0
    γ = pomdp.discount_factor
    
    for t in 1:max_steps
        a = greedy_rearrange_action(pomdp, s)
        sp, r = @gen(:sp, :r)(pomdp, s, a)
        total_reward += γ^(t-1) * r
        
        if isterminal(pomdp, sp)
            break
        end
        s = sp
    end
    
    return total_reward
end

"""
Systematic rollout for rearrangement
"""
function run_rearrange_systematic_rollout(pomdp, updater, b, s, max_steps)
    total_reward = 0.0
    γ = pomdp.discount_factor
    
    for t in 1:max_steps
        a = systematic_rearrange_action(pomdp, s)
        sp, r = @gen(:sp, :r)(pomdp, s, a)
        total_reward += γ^(t-1) * r
        
        if isterminal(pomdp, sp)
            break
        end
        s = sp
    end
    
    return total_reward
end

"""
Greedy action selection for rearrangement
"""
function greedy_rearrange_action(pomdp, s)
    robot_pos = MOSPos2D(s.robot_state.pose[1], s.robot_state.pose[2])
    robot_orientation = s.robot_state.pose[3]
    held_objects = s.robot_state.held_objects
    grid_x, grid_y = pomdp.map_size
    
    if !isempty(held_objects)
        # Holding object - move toward goal and place
        held_id = held_objects[1]
        goal_pos = nothing
        for target in pomdp.target_objects
            if target.objid == held_id
                goal_pos = target.goal_pose
                break
            end
        end
        
        if goal_pos !== nothing
            dist = manhattan_distance(robot_pos, goal_pos)
            if dist == 1
                # Check if facing goal
                if is_facing(robot_pos, robot_orientation, goal_pos)
                    return PLACE_ACTION(1)
                else
                    return rotate_toward(robot_pos, robot_orientation, goal_pos, pomdp.n_orientations)
                end
            else
                return move_toward(robot_pos, goal_pos, grid_x, grid_y)
            end
        end
    else
        # Not holding - find nearest unpicked object not at goal
        min_dist = Inf
        nearest_obj = nothing
        
        for obj in s.object_states
            at_goal = false
            for target in pomdp.target_objects
                if target.objid == obj.objid && obj.pose == target.goal_pose
                    at_goal = true
                    break
                end
            end
            
            if !at_goal && obj.objid ∉ held_objects
                dist = manhattan_distance(robot_pos, obj.pose)
                if dist < min_dist
                    min_dist = dist
                    nearest_obj = obj
                end
            end
        end
        
        if nearest_obj !== nothing
            if min_dist == 1
                # Check if facing object
                if is_facing(robot_pos, robot_orientation, nearest_obj.pose)
                    return PICK
                else
                    return rotate_toward(robot_pos, robot_orientation, nearest_obj.pose, pomdp.n_orientations)
                end
            else
                return move_toward(robot_pos, nearest_obj.pose, grid_x, grid_y)
            end
        end
    end
    
    return LOOK  # Default
end

"""
Systematic action selection (prioritizes completion)
"""
function systematic_rearrange_action(pomdp, s)
    # Same as greedy but with explicit priority ordering
    return greedy_rearrange_action(pomdp, s)
end

"""
Check if robot is facing a position
"""
function is_facing(robot_pos::MOSPos2D, orientation::Int, target_pos::MOSPos2D)
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    if orientation == 0 && dx == 1 && dy == 0  # East
        return true
    elseif orientation == 1 && dx == 0 && dy == 1  # South
        return true
    elseif orientation == 2 && dx == -1 && dy == 0  # West
        return true
    elseif orientation == 3 && dx == 0 && dy == -1  # North
        return true
    end
    return false
end

"""
Rotate toward target position
"""
function rotate_toward(robot_pos::MOSPos2D, orientation::Int, target_pos::MOSPos2D, n_orientations::Int)
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    # Determine target orientation
    target_orientation = if abs(dx) >= abs(dy)
        dx > 0 ? 0 : 2  # East or West
    else
        dy > 0 ? 1 : 3  # South or North
    end
    
    # Determine shortest rotation direction
    diff = mod(target_orientation - orientation, n_orientations)
    if diff == 0
        return LOOK  # Already facing
    elseif diff <= n_orientations / 2
        return ROTATE_RIGHT
    else
        return ROTATE_LEFT
    end
end

"""
Move toward target position
"""
function move_toward(robot_pos::MOSPos2D, target_pos::MOSPos2D, grid_x::Int, grid_y::Int)
    dx = target_pos[1] - robot_pos[1]
    dy = target_pos[2] - robot_pos[2]
    
    if abs(dx) >= abs(dy)
        if dx > 0 && robot_pos[1] < grid_x
            return MOVE_EAST
        elseif dx < 0 && robot_pos[1] > 1
            return MOVE_WEST
        end
    end
    
    if dy > 0 && robot_pos[2] < grid_y
        return MOVE_SOUTH
    elseif dy < 0 && robot_pos[2] > 1
        return MOVE_NORTH
    end
    
    # Try any valid move
    if robot_pos[1] < grid_x
        return MOVE_EAST
    elseif robot_pos[1] > 1
        return MOVE_WEST
    elseif robot_pos[2] < grid_y
        return MOVE_SOUTH
    elseif robot_pos[2] > 1
        return MOVE_NORTH
    end
    
    return LOOK
end

"""
Comprehensive Rearrangement feature analysis
"""
function comprehensive_rearrange_feature_analysis(solver; n_samples::Int=20)
    println("\n" * "="^80)
    println("COMPREHENSIVE REARRANGEMENT FEATURE ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    if isempty(dataset.data)
        println("No data!")
        return
    end
    
    println("\nAnalyzing $n_samples Rearrangement graphs...")
    
    all_node_features = []
    all_edge_features = []
    
    for i in 1:min(n_samples, length(dataset.data))
        graph = dataset.data[i].graph
        push!(all_node_features, graph.ndata[:regular].x)
        
        for edge_type in keys(graph.edata)
            if haskey(graph.edata[edge_type], :features)
                push!(all_edge_features, graph.edata[edge_type].features)
            end
        end
    end
    
    all_nodes = hcat(all_node_features...)
    
    println("\n" * "="^60)
    println("REARRANGEMENT NODE FEATURES (140 dimensions)")
    println("="^60)
    
    # Rearrangement-specific feature groups
    feature_groups = [
        ("Node Type", 1:7, "action/object/predicate/location/goal/obstacle/held"),
        ("Action Type", 8:17, "north/south/east/west/look/pick/place/rotate_l/rotate_r/generic"),
        ("Object Type", 18:22, "robot/target/obstacle/held/goal_marker"),
        ("Predicate Type", 23:27, "at_location/at_robot/at_goal/is_held/is_placed"),
        ("Location Indicator", 28:28, "location indicator"),
        ("Goal Type", 29:30, "goal indicators"),
        ("Position", 31:32, "x,y coordinates"),
        ("Belief", 33:34, "probability and entropy"),
        ("Visibility", 35:35, "is visible"),
        ("Found Status", 36:36, "object found"),
        ("Held Status", 37:37, "object held"),
        ("Goal Status", 38:38, "at goal"),
        ("Sensor Coverage", 39:40, "sensor range info"),
        ("Observation Quality", 41:44, "observation metrics"),
        ("Movement Features", 45:54, "movement-specific"),
        ("Look Features", 55:64, "observation actions"),
        ("Pick Features", 65:74, "pick manipulation"),
        ("Place Features", 75:84, "place manipulation"),
        ("Rotate Features", 85:90, "rotation actions"),
        ("Action Validity", 91:95, "validity checks"),
        ("Action Progress", 96:100, "progress toward goals"),
        ("Action Value", 101:105, "value estimates"),
        ("Action Comparison", 106:110, "relative comparisons"),
        ("Predicate Instance", 111:115, "predicate instantiation"),
        ("Belief Discretization", 116:120, "discretized beliefs"),
        ("Particle Support", 121:125, "particle filter support"),
        ("Rearrange Specific", 126:135, "domain-specific features"),
        ("Temporal", 136:140, "temporal features")
    ]
    
    critical_features = Dict{String, Float64}()
    
    for (name, range, description) in feature_groups
        if last(range) > size(all_nodes, 1)
            continue
        end
        
        features = all_nodes[range, :]
        
        n_total = length(features)
        n_nonzero = sum(abs.(features) .> 1e-6)
        pct_nonzero = n_nonzero / n_total * 100
        
        mean_val = n_nonzero > 0 ? mean(abs.(features[abs.(features) .> 1e-6])) : 0.0
        std_val = std(features)
        
        critical_features[name] = pct_nonzero
        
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
    end
    
    # Critical feature check for Rearrangement
    println("\n" * "="^60)
    println("REARRANGEMENT CRITICAL FEATURES CHECK")
    println("="^60)
    
    if get(critical_features, "Pick Features", 0.0) < 5
        println("❌ Pick features inactive - can't learn manipulation!")
    end
    
    if get(critical_features, "Place Features", 0.0) < 5
        println("❌ Place features inactive - can't learn goal completion!")
    end
    
    if get(critical_features, "Held Status", 0.0) < 1
        println("❌ Held status never set - can't track object carrying!")
    end
    
    if get(critical_features, "Goal Status", 0.0) < 1
        println("⚠️ Goal status sparse - goal completion may not be tracked")
    end
    
    if get(critical_features, "Belief", 0.0) < 5
        println("⚠️ Belief features sparse - uncertainty not represented")
    end
    
    # Action diversity analysis
    analyze_rearrange_action_diversity(all_nodes)
    
    println("\n" * "="^80)
end

"""
Analyze Rearrangement action diversity
"""
function analyze_rearrange_action_diversity(all_nodes)
    println("\n" * "="^60)
    println("REARRANGEMENT ACTION NODE DIVERSITY")
    println("="^60)
    
    # Find action nodes (node_type == action at index 1)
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
        ("North", 8),
        ("South", 9),
        ("East", 10),
        ("West", 11),
        ("Look", 12),
        ("Pick", 13),
        ("Place", 14),
        ("Rotate Left", 15),
        ("Rotate Right", 16)
    ]
    
    for (name, idx) in action_types
        if idx > size(all_nodes, 1)
            continue
        end
        
        type_mask = action_mask .& (all_nodes[idx, :] .== 1.0)
        
        if any(type_mask)
            type_features = all_nodes[:, type_mask]
            n_samples = sum(type_mask)
            
            feature_variance = var(type_features, dims=2)
            mean_variance = mean(feature_variance)
            n_varying = sum(feature_variance .> 1e-4)
            
            println("\n$name action:")
            println("  Samples: $n_samples")
            println("  Mean variance: $(round(mean_variance, digits=6))")
            println("  Varying features: $n_varying / $(size(type_features, 1))")
            
            if mean_variance < 1e-5
                println("  ❌ All $name actions identical!")
            elseif n_varying < 10
                println("  ⚠️ Low feature diversity")
            end
        end
    end
end

"""
Analyze Rearrangement action-state dependence
"""
function analyze_rearrange_action_state_dependence(solver)
    println("\n" * "="^80)
    println("REARRANGEMENT ACTION-STATE DEPENDENCE ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    
    if isempty(dataset.data)
        println("No data available!")
        return
    end
    
    # Group by action type
    action_groups = Dict{Int, Vector{Int}}()
    for (idx, data) in enumerate(dataset.data)
        optimal_action = argmax(data.policy)
        if !haskey(action_groups, optimal_action)
            action_groups[optimal_action] = []
        end
        push!(action_groups[optimal_action], idx)
    end
    
    action_names = ["North", "South", "East", "West", "Look", "Rotate_L", "Rotate_R", "Pick", "Place_1"]
    
    for (action_idx, data_indices) in sort(collect(action_groups))
        if length(data_indices) < 5
            continue
        end
        
        action_name = action_idx <= length(action_names) ? action_names[action_idx] : "Action_$action_idx"
        
        println("\n" * "="^60)
        println("$action_name Action Analysis")
        println("="^60)
        println("Occurrences: $(length(data_indices))")
        
        # Analyze contexts
        analyze_rearrange_action_context(dataset, data_indices, action_idx, action_name)
    end
    
    println("\n" * "="^80)
end

"""
Analyze context when specific action is chosen
"""
function analyze_rearrange_action_context(dataset, data_indices, action_idx, action_name)
    sample_size = min(20, length(data_indices))
    sampled = data_indices[1:sample_size]
    
    contexts = Dict{String, Int}()
    
    for idx in sampled
        graph = dataset.data[idx].graph
        node_features = graph.ndata[:regular].x
        
        # Analyze context based on features
        has_held = any(node_features[37, :] .> 0.5)  # Held status
        has_goal_reached = any(node_features[38, :] .> 0.5)  # Goal status
        
        if action_name == "Pick"
            if !has_held
                contexts["not_holding"] = get(contexts, "not_holding", 0) + 1
            else
                contexts["already_holding"] = get(contexts, "already_holding", 0) + 1
            end
        elseif startswith(action_name, "Place")
            if has_held
                contexts["holding_object"] = get(contexts, "holding_object", 0) + 1
            else
                contexts["not_holding"] = get(contexts, "not_holding", 0) + 1
            end
        elseif action_idx <= 4  # Movement
            if has_held
                contexts["moving_with_object"] = get(contexts, "moving_with_object", 0) + 1
            else
                contexts["moving_empty"] = get(contexts, "moving_empty", 0) + 1
            end
        end
    end
    
    println("\nAction contexts:")
    for (context, count) in sort(collect(contexts), by=x->x[2], rev=true)
        pct = count / sample_size * 100
        println("  $context: $(round(pct, digits=1))%")
    end
    
    # Specific checks
    if action_name == "Pick" && get(contexts, "already_holding", 0) > sample_size * 0.1
        println("  ⚠️ Pick attempted while already holding - precondition issue")
    end
    
    if startswith(action_name, "Place") && get(contexts, "not_holding", 0) > sample_size * 0.1
        println("  ⚠️ Place attempted while not holding - precondition issue")
    end
end

"""
Analyze belief quality in Rearrangement
"""
function analyze_rearrange_belief_quality(solver)
    println("\n" * "="^80)
    println("REARRANGEMENT BELIEF REPRESENTATION QUALITY")
    println("="^80)
    
    dataset = solver.dataset
    pomdp = solver.pomdp
    K = length(pomdp.target_objects)
    
    if isempty(dataset.data)
        println("No data available!")
        return
    end
    
    n_samples = min(10, length(dataset.data))
    
    belief_entropies = Float64[]
    belief_supports = Float64[]
    objects_tracked = Int[]
    held_tracked = Int[]
    
    for i in 1:n_samples
        graph = dataset.data[i].graph
        node_features = graph.ndata[:regular].x
        
        # Extract belief features (indices 33-34)
        belief_probs = node_features[33, :]
        belief_entropy = node_features[34, :]
        
        # Extract held status (index 37)
        held_status = node_features[37, :]
        
        n_active_beliefs = sum(belief_probs .> 1e-6)
        n_held = sum(held_status .> 0.5)
        
        valid_entropy = belief_entropy[belief_entropy .> 1e-6]
        mean_entropy = isempty(valid_entropy) ? 0.0 : mean(valid_entropy)
        
        push!(belief_entropies, mean_entropy)
        push!(objects_tracked, n_active_beliefs)
        push!(held_tracked, n_held)
        
        if i <= 3
            println("\nSample $i:")
            println("  Active belief nodes: $n_active_beliefs")
            println("  Objects held: $n_held")
            println("  Mean entropy: $(round(mean_entropy, digits=3))")
        end
    end
    
    println("\n" * "-"^60)
    println("BELIEF STATISTICS:")
    println("  Mean objects tracked: $(round(mean(objects_tracked), digits=1))")
    println("  Mean objects held: $(round(mean(held_tracked), digits=2))")
    
    valid_entropies = filter(!isnan, belief_entropies)
    if !isempty(valid_entropies)
        println("  Mean belief entropy: $(round(mean(valid_entropies), digits=3))")
    end
    
    if mean(objects_tracked) < K / 2
        println("\n⚠️ Tracking fewer than half the objects on average")
    end
    
    if all(isnan.(belief_entropies)) || mean(filter(!isnan, belief_entropies)) < 0.01
        println("\n❌ CRITICAL: No belief uncertainty represented!")
    end
end

"""
Analyze Rearrangement manipulation strategies
"""
function analyze_rearrange_manipulation_strategies(solver)
    println("\n" * "="^80)
    println("REARRANGEMENT MANIPULATION STRATEGY ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    
    if length(dataset.data) < 10
        println("Insufficient data for strategy analysis")
        return
    end
    
    # Analyze action sequences
    pick_place_sequences = 0
    move_pick_sequences = 0
    place_move_sequences = 0
    consecutive_picks = 0
    consecutive_places = 0
    
    for i in 2:length(dataset.data)
        prev_action = argmax(dataset.data[i-1].policy)
        curr_action = argmax(dataset.data[i].policy)
        
        # Pick (8) → Place (9+)
        if prev_action == 8 && curr_action >= 9
            pick_place_sequences += 1
        end
        
        # Move (1-4) → Pick (8)
        if prev_action <= 4 && curr_action == 8
            move_pick_sequences += 1
        end
        
        # Place (9+) → Move (1-4)
        if prev_action >= 9 && curr_action <= 4
            place_move_sequences += 1
        end
        
        # Consecutive picks
        if prev_action == 8 && curr_action == 8
            consecutive_picks += 1
        end
        
        # Consecutive places
        if prev_action >= 9 && curr_action >= 9
            consecutive_places += 1
        end
    end
    
    total_transitions = length(dataset.data) - 1
    
    println("\nManipulation Sequence Analysis:")
    println("  Pick → Place: $pick_place_sequences ($(round(pick_place_sequences/total_transitions*100, digits=1))%)")
    println("  Move → Pick: $move_pick_sequences ($(round(move_pick_sequences/total_transitions*100, digits=1))%)")
    println("  Place → Move: $place_move_sequences ($(round(place_move_sequences/total_transitions*100, digits=1))%)")
    println("  Consecutive Picks: $consecutive_picks")
    println("  Consecutive Places: $consecutive_places")
    
    if pick_place_sequences < total_transitions * 0.05
        println("\n⚠️ Very few Pick→Place sequences - may not be learning manipulation")
    end
    
    if consecutive_picks > pick_place_sequences
        println("\n⚠️ More consecutive picks than pick-place - capacity issue?")
    end
    
    println("\n" * "="^80)
end

"""
Analyze pick-place sequences in detail
"""
function analyze_pick_place_sequences(solver)
    println("\n" * "="^80)
    println("PICK-PLACE SEQUENCE DETAILED ANALYSIS")
    println("="^80)
    
    dataset = solver.dataset
    pomdp = solver.pomdp
    
    if length(dataset.data) < 20
        println("Insufficient data for sequence analysis")
        return
    end
    
    # Track action sequences
    sequence_lengths = Int[]
    current_sequence = []
    
    for i in 1:length(dataset.data)
        action = argmax(dataset.data[i].policy)
        push!(current_sequence, action)
        
        # Check for complete pick-move*-place sequence
        if action >= 9  # Place action
            pick_idx = findlast(x -> x == 8, current_sequence)
            if pick_idx !== nothing
                push!(sequence_lengths, length(current_sequence) - pick_idx + 1)
            end
            current_sequence = []
        end
    end
    
    if !isempty(sequence_lengths)
        println("\nPick-to-Place Sequence Statistics:")
        println("  Total sequences: $(length(sequence_lengths))")
        println("  Mean length: $(round(mean(sequence_lengths), digits=1)) actions")
        println("  Min length: $(minimum(sequence_lengths))")
        println("  Max length: $(maximum(sequence_lengths))")
        
        if mean(sequence_lengths) > 20
            println("\n⚠️ Long sequences may indicate inefficient pathfinding")
        end
    else
        println("\n❌ No complete pick-place sequences found!")
    end
    
    println("\n" * "="^80)
end

"""
Analyze rollout results
"""
function analyze_rollout_results(rewards, K, strategy_name)
    mean_reward = mean(rewards)
    std_reward = std(rewards)
    
    println("  Mean: $(round(mean_reward, digits=2))")
    println("  Std: $(round(std_reward, digits=2))")
    println("  Range: [$(round(minimum(rewards), digits=2)), $(round(maximum(rewards), digits=2))]")
    
    success_rate = sum(rewards .> 0) / length(rewards) * 100
    println("  Positive reward rate: $(round(success_rate, digits=1))%")
end

"""
Helper: Get action names for POMDP
"""
function get_action_names(pomdp)
    names = Dict{Int, String}()
    names[1] = "MOVE_EAST"
    names[2] = "MOVE_WEST"
    names[3] = "MOVE_NORTH"
    names[4] = "MOVE_SOUTH"
    names[5] = "LOOK"
    names[6] = "ROTATE_LEFT"
    names[7] = "ROTATE_RIGHT"
    names[8] = "PICK"
    for i in 1:pomdp.max_capacity
        names[8+i] = "PLACE_$i"
    end
    return names
end

"""
Helper: Manhattan distance
"""
function manhattan_distance(p1::MOSPos2D, p2::MOSPos2D)
    return abs(p1[1] - p2[1]) + abs(p1[2] - p2[2])
end

function manhattan_distance(p1::MOSPos, p2::MOSPos2D)
    return abs(p1[1] - p2[1]) + abs(p1[2] - p2[2])
end

"""
Helper: Count objects at goal
"""
function count_objects_at_goal(s, pomdp)
    count = 0
    for obj in s.object_states
        for target in pomdp.target_objects
            if target.objid == obj.objid && obj.pose == target.goal_pose
                count += 1
                break
            end
        end
    end
    return count
end

"""
Simple rearrangement rollout for MCTS
"""
function rearrange_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    
    s = rand(b)
    value = 0.0
    γ = pomdp.discount_factor
    
    for step in 1:min(d, 50)
        a = greedy_rearrange_action(pomdp, s)
        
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
export run_all_rearrange_diagnostics, rearrange_rollout
export test_rearrange_rollout_directly, deep_rearrange_mcts_diagnosis
export diagnose_rearrange_rollout_quality, comprehensive_rearrange_feature_analysis
export analyze_rearrange_action_state_dependence, analyze_rearrange_belief_quality
export analyze_rearrange_manipulation_strategies, analyze_pick_place_sequences