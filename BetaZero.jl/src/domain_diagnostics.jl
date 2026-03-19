# domain_diagnostics.jl
# Comprehensive diagnostic suite for GammaZero domains
# Works with LaserTag, MOS (Multi-Object Search), RockSample, and can be extended to other domains

using Statistics
using LinearAlgebra
using StatsBase
using Random
using POMDPs
using ParticleFilters
using POMDPTools  # For SparseCat
using Printf

# ========================= DOMAIN-AGNOSTIC DIAGNOSTICS =========================

"""
Main entry point for comprehensive domain diagnostics.
Automatically detects the domain type and runs appropriate tests.
"""
function run_comprehensive_diagnostics(solver; verbose::Bool=true, n_samples::Int=10)
    println("\n" * "█"^80)
    println("█ COMPREHENSIVE DOMAIN DIAGNOSTICS")
    println("█"^80)
    
    # Detect domain type
    domain_type = detect_domain_type(solver.pomdp)
    println("\nDetected domain: $domain_type")
    println("="^80)
    
    # Run general diagnostics
    diagnose_training_data(solver, domain_type)
    diagnose_feature_coverage(solver, domain_type, n_samples)
    diagnose_mcts_collection(solver, domain_type)
    diagnose_rollout_quality(solver, domain_type)
    analyze_state_action_coupling(solver, domain_type, n_samples)
    
    # Run domain-specific diagnostics
    if domain_type == :lasertag
        run_lasertag_specific_diagnostics(solver)
    elseif domain_type == :mos
        run_mos_specific_diagnostics(solver)
    elseif domain_type == :rocksample
        run_rocksample_specific_diagnostics(solver)
    else
        println("⚠️ No domain-specific diagnostics available for $domain_type")
    end
    
    # Generate summary report
    generate_diagnostic_summary(solver, domain_type)
    
    println("\n" * "█"^80)
    println("█ DIAGNOSTICS COMPLETE")
    println("█"^80)
end

"""
Detect the domain type based on the POMDP structure
"""
function detect_domain_type(pomdp)
    type_str = string(typeof(pomdp))
    
    if occursin("LaserTag", type_str)
        return :lasertag
    elseif occursin("MOSPOMDP", type_str) || occursin("MultiObjectSearch", type_str)
        return :mos
    elseif occursin("RockSample", type_str)
        return :rocksample
    elseif occursin("VDPTagPOMDP", type_str)
        return :vdptag
    else
        return :unknown
    end
end

# ========================= GENERAL DATA DIAGNOSTICS =========================

"""
Diagnose training data quality - domain agnostic version
"""
function diagnose_training_data(solver, domain_type::Symbol)
    println("\n" * "="^60)
    println("TRAINING DATA DIAGNOSTICS - $domain_type")
    println("="^60)
    
    dataset = solver.dataset
    
    if isempty(dataset.data)
        println("❌ CRITICAL: No training data available!")
        return
    end
    
    # Basic statistics
    n_samples = length(dataset.data)
    println("\nDataset Statistics:")
    println("  Total samples: $n_samples")
    
    # Analyze action distribution
    n_actions = get_n_actions(solver.pomdp)
    action_counts = zeros(Int, n_actions)
    
    for data in dataset.data
        optimal_action = argmax(data.policy)
        action_counts[optimal_action] += 1
    end
    
    println("\nAction Distribution:")
    action_names = get_action_names(solver.pomdp, domain_type)
    
    for (i, name) in enumerate(action_names)
        pct = action_counts[i] / n_samples * 100
        bar = "█" ^ Int(round(pct / 2))
        status = pct < 5 ? "⚠️" : "✓"
        println("  $status $name: $(action_counts[i]) ($(round(pct, digits=1))%) $bar")
    end
    
    # Check for action imbalance
    min_pct = minimum(action_counts) / n_samples * 100
    max_pct = maximum(action_counts) / n_samples * 100
    imbalance = max_pct / (min_pct + 0.001)
    
    if imbalance > 20
        println("\n⚠️ WARNING: Severe action imbalance (ratio: $(round(imbalance, digits=1)))")
        println("   Some actions have <$(round(min_pct, digits=1))% representation")
    end
    
    # Analyze value distribution
    values = [data.value for data in dataset.data]
    println("\nValue Distribution:")
    println("  Mean: $(round(mean(values), digits=3))")
    println("  Std: $(round(std(values), digits=3))")
    println("  Min: $(round(minimum(values), digits=3))")
    println("  Max: $(round(maximum(values), digits=3))")
    println("  Skewness: $(round(skewness(values), digits=3))")
    
    # Check for value issues
    if std(values) < 0.01
        println("  ❌ CRITICAL: Values have no variance - model can't learn!")
    elseif std(values) < 0.1
        println("  ⚠️ WARNING: Low value variance may limit learning")
    end
    
    # Check state diversity
    unique_states = length(unique([hash(d.graph) for d in dataset.data]))
    diversity_ratio = unique_states / n_samples
    
    println("\nState Diversity:")
    println("  Unique states: $unique_states / $n_samples")
    println("  Diversity ratio: $(round(diversity_ratio, digits=3))")
    
    if diversity_ratio < 0.5
        println("  ⚠️ WARNING: Low state diversity - many duplicate states")
    end
    
    # Sample some extreme cases
    println("\nExtreme Value Examples:")
    sorted_indices = sortperm(values)
    
    # Show worst cases
    println("  Worst values:")
    for i in 1:min(3, length(values))
        idx = sorted_indices[i]
        val = values[idx]
        act = action_names[argmax(dataset.data[idx].policy)]
        println("    Sample $idx: value=$(round(val, digits=3)), action=$act")
    end
    
    # Show best cases  
    println("  Best values:")
    for i in max(1, length(values)-2):length(values)
        idx = sorted_indices[i]
        val = values[idx]
        act = action_names[argmax(dataset.data[idx].policy)]
        println("    Sample $idx: value=$(round(val, digits=3)), action=$act")
    end
end

# ========================= FEATURE COVERAGE ANALYSIS =========================

"""
Comprehensive feature coverage analysis - domain agnostic
"""
function diagnose_feature_coverage(solver, domain_type::Symbol, n_samples::Int=10)
    println("\n" * "="^60)
    println("FEATURE COVERAGE ANALYSIS - $domain_type")
    println("="^60)
    
    dataset = solver.dataset
    if isempty(dataset.data)
        println("❌ No data available!")
        return
    end
    
    # Collect feature samples
    samples_to_analyze = min(n_samples, length(dataset.data))
    
    all_node_features = []
    all_edge_features = []
    
    for i in 1:samples_to_analyze
        graph = dataset.data[i].graph
        
        # Get node features (works for any domain)
        if haskey(graph.ndata, :regular)
            push!(all_node_features, graph.ndata[:regular].x)
        end
        
        # Get edge features if they exist
        for edge_type in keys(graph.edata)
            if haskey(graph.edata[edge_type], :features)
                push!(all_edge_features, graph.edata[edge_type].features)
            end
        end
    end
    
    # Analyze node features
    if !isempty(all_node_features)
        analyze_feature_group(all_node_features, "NODE FEATURES", 
                             get_node_feature_groups(domain_type))
    end
    
    # Analyze edge features - handle different dimensions
    if !isempty(all_edge_features)
        # Check if all edge features have the same dimension
        edge_dims = unique([size(f, 1) for f in all_edge_features])
        
        if length(edge_dims) > 1
            println("\n" * "="^60)
            println("EDGE FEATURES - Variable Dimensions Detected")
            println("="^60)
            println("Found edge features with dimensions: $edge_dims")
            
            # Group by dimension and analyze separately
            for dim in edge_dims
                same_dim_features = filter(f -> size(f, 1) == dim, all_edge_features)
                if !isempty(same_dim_features)
                    println("\nEdge features with $dim dimensions ($(length(same_dim_features)) samples):")
                    
                    # Only analyze if we have the expected feature groups for this dimension
                    edge_groups = get_edge_feature_groups(domain_type)
                    valid_groups = filter(g -> last(g[2]) <= dim, edge_groups)
                    
                    if !isempty(valid_groups)
                        analyze_feature_group(same_dim_features, 
                                            "EDGE FEATURES ($dim dims)", 
                                            valid_groups)
                    else
                        println("  No feature groups defined for dimension $dim")
                    end
                end
            end
        else
            # All same dimension - analyze normally
            analyze_feature_group(all_edge_features, "EDGE FEATURES",
                                 get_edge_feature_groups(domain_type))
        end
    end
end

"""
Analyze a group of features with detailed statistics
"""
function analyze_feature_group(feature_arrays, group_name::String, feature_groups)
    println("\n" * "="^60)
    println(group_name)
    println("="^60)
    
    # Handle different input formats and dimensions
    processed_arrays = []
    for arr in feature_arrays
        if ndims(arr) == 1
            # Convert 1D to column vector
            push!(processed_arrays, reshape(arr, :, 1))
        elseif ndims(arr) == 2
            # Keep 2D arrays as is
            push!(processed_arrays, arr)
        else
            println("⚠️ Skipping array with $(ndims(arr)) dimensions")
        end
    end
    
    if isempty(processed_arrays)
        println("❌ No valid feature arrays to analyze")
        return
    end
    
    # Check dimension consistency
    dims_list = unique([size(arr, 1) for arr in processed_arrays])
    if length(dims_list) > 1
        println("⚠️ WARNING: Inconsistent feature dimensions: $dims_list")
        println("   Using first dimension: $(dims_list[1])")
        # Filter to only arrays with the most common dimension
        target_dim = dims_list[1]
        processed_arrays = filter(arr -> size(arr, 1) == target_dim, processed_arrays)
    end
    
    # Concatenate all features
    all_features = nothing
    try
        all_features = hcat(processed_arrays...)
    catch e
        println("❌ ERROR: Could not concatenate feature arrays")
        println("   Array shapes: $([size(arr) for arr in processed_arrays])")
        println("   Error: $e")
        return
    end
    
    if isnothing(all_features)
        println("❌ ERROR: Failed to create feature matrix")
        return
    end
    
    n_dims, n_samples = size(all_features)
    
    println("Shape: ($n_dims features, $n_samples samples)")
    
    # Analyze each feature subgroup
    for (name, range, description) in feature_groups
        if last(range) > n_dims
            continue  # Skip if range exceeds available features
        end
        
        features = all_features[range, :]
        
        # Calculate statistics
        n_total = length(features)
        n_nonzero = sum(abs.(features) .> 1e-6)
        pct_nonzero = n_nonzero / n_total * 100
        
        # Determine status
        status = if pct_nonzero < 1
            "❌ DEAD"
        elseif pct_nonzero < 10
            "⚠️ SPARSE"
        elseif std(vec(features)) < 0.01
            "⚠️ CONSTANT"
        else
            "✓ ACTIVE"
        end
        
        println("\n$status [$name] Features $(first(range))-$(last(range))")
        println("  Description: $description")
        println("  Non-zero: $(round(pct_nonzero, digits=1))% ($n_nonzero/$n_total)")
        
        if n_nonzero > 0
            nonzero_features = features[abs.(features) .> 1e-6]
            println("  Mean(|x|>0): $(round(mean(abs.(nonzero_features)), digits=4))")
            println("  Std: $(round(std(vec(features)), digits=4))")
            println("  Range: [$(round(minimum(features), digits=4)), $(round(maximum(features), digits=4))]")
            
            # Check variance across samples
            sample_variance = mean(var(features, dims=2))
            if sample_variance < 1e-4
                println("  ⚠️ Low variance across samples: $(round(sample_variance, digits=6))")
            end
        end
    end
    
    # Overall statistics
    println("\n" * "-"^60)
    println("OVERALL STATISTICS:")
    total_nonzero = sum(abs.(all_features) .> 1e-6)
    total_elements = length(all_features)
    overall_sparsity = (1 - total_nonzero / total_elements) * 100
    
    println("  Overall sparsity: $(round(overall_sparsity, digits=1))%")
    
    # Fix: properly count active/dead dimensions
    active_dims = 0
    dead_dims = 0
    for i in 1:n_dims
        if any(abs.(all_features[i, :]) .> 1e-6)
            active_dims += 1
        else
            dead_dims += 1
        end
    end
    
    println("  Active dimensions: $active_dims / $n_dims")
    println("  Dead dimensions: $dead_dims / $n_dims")
    
    if overall_sparsity > 90
        println("\n❌ CRITICAL: Features are >90% sparse - model will struggle to learn!")
    elseif overall_sparsity > 70
        println("\n⚠️ WARNING: High feature sparsity may limit learning capacity")
    end
end

# ========================= MCTS COLLECTION DIAGNOSTICS =========================

"""
Diagnose MCTS data collection quality
"""
function diagnose_mcts_collection(solver, domain_type::Symbol; n_episodes::Int=5)
    println("\n" * "="^60)
    println("MCTS COLLECTION DIAGNOSTICS - $domain_type")
    println("="^60)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    collector = solver.base_solver
    
    # Check MCTS configuration
    println("\nMCTS Configuration:")
    analyze_mcts_config(collector)
    
    # Run test episodes
    episode_rewards = []
    episode_lengths = []
    action_distributions = zeros(Int, get_n_actions(pomdp))
    
    for ep in 1:n_episodes
        Random.seed!(ep + 1000)
        
        # Initialize episode
        s0 = rand(initialstate(pomdp))
        b0 = initialize_belief_for_domain(updater, pomdp, domain_type)
        
        println("\nEpisode $ep:")
        
        # Run episode
        rewards, actions = run_mcts_episode(pomdp, collector, updater, b0, s0, 
                                           domain_type, debug=(ep <= 2))
        
        push!(episode_rewards, sum(rewards))
        push!(episode_lengths, length(actions))
        
        for a in actions
            action_distributions[a] += 1
        end
    end
    
    # Analyze results
    println("\n" * "-"^60)
    println("MCTS PERFORMANCE SUMMARY:")
    println("  Mean reward: $(round(mean(episode_rewards), digits=2))")
    println("  Std reward: $(round(std(episode_rewards), digits=2))")
    println("  Mean episode length: $(round(mean(episode_lengths), digits=1))")
    
    # Check for issues
    if mean(episode_rewards) < get_failure_threshold(domain_type)
        println("\n❌ CRITICAL: MCTS performing poorly!")
        println("   Possible causes:")
        println("   - Value estimation function is poor")
        println("   - Not enough MCTS iterations")
        println("   - Exploration constant misconfigured")
    end
    
    # Check action diversity
    println("\nAction usage in MCTS:")
    action_names = get_action_names(pomdp, domain_type)
    total_actions = sum(action_distributions)
    
    for (i, count) in enumerate(action_distributions)
        pct = count / total_actions * 100
        println("  $(action_names[i]): $(round(pct, digits=1))%")
    end
    
    if minimum(action_distributions) == 0
        println("\n⚠️ WARNING: Some actions never selected by MCTS!")
    end
end

"""
Analyze MCTS configuration
"""
function analyze_mcts_config(collector)
    # Try to access MCTS solver through various common patterns
    mcts_solver = nothing
    
    if hasproperty(collector, :mcts_solver)
        mcts_solver = collector.mcts_solver
    elseif hasproperty(collector, :solver)
        mcts_solver = collector.solver
    elseif hasproperty(collector, :base_solver)
        mcts_solver = collector.base_solver
    end
    
    if isnothing(mcts_solver)
        println("  ⚠️ Cannot access MCTS solver configuration")
        return
    end
    
    # Print available configuration
    if hasproperty(mcts_solver, :n_iterations)
        println("  Iterations: $(mcts_solver.n_iterations)")
    end
    
    if hasproperty(mcts_solver, :exploration_constant)
        println("  Exploration constant: $(mcts_solver.exploration_constant)")
    end
    
    if hasproperty(mcts_solver, :depth)
        println("  Max depth: $(mcts_solver.depth)")
    end
    
    if hasproperty(mcts_solver, :estimate_value)
        println("  Has custom value estimator: Yes")
    else
        println("  Has custom value estimator: No (using default)")
    end
    
    if hasproperty(mcts_solver, :default_action)
        println("  Has default action policy: Yes")
    else
        println("  Has default action policy: No (using random)")
    end
end

# ========================= ROLLOUT QUALITY DIAGNOSTICS =========================

"""
Diagnose rollout/value estimation quality
"""
function diagnose_rollout_quality(solver, domain_type::Symbol; n_tests::Int=10)
    println("\n" * "="^60)
    println("ROLLOUT QUALITY DIAGNOSTICS - $domain_type")
    println("="^60)
    
    pomdp = solver.pomdp
    updater = solver.belief_updater
    
    # Test different rollout strategies
    random_values = []
    heuristic_values = []
    mcts_values = []
    
    for i in 1:n_tests
        Random.seed!(i + 5000)
        
        # Get initial state and belief
        s0 = rand(initialstate(pomdp))
        b0 = initialize_belief_for_domain(updater, pomdp, domain_type)
        
        # Test random rollout
        random_val = test_random_rollout(pomdp, updater, b0, s0, domain_type)
        push!(random_values, random_val)
        
        # Test heuristic rollout
        heuristic_val = test_heuristic_rollout(pomdp, updater, b0, s0, domain_type)
        push!(heuristic_values, heuristic_val)
        
        # Test MCTS value estimate if available
        if hasproperty(solver.base_solver, :mcts_solver)
            mcts_val = test_mcts_value_estimate(solver.base_solver, b0)
            push!(mcts_values, mcts_val)
        end
        
        if i <= 3
            println("\nTest $i:")
            println("  Random rollout: $(round(random_val, digits=2))")
            println("  Heuristic: $(round(heuristic_val, digits=2))")
            if !isempty(mcts_values)
                println("  MCTS estimate: $(round(mcts_values[end], digits=2))")
            end
        end
    end
    
    # Analyze results
    println("\n" * "-"^60)
    println("ROLLOUT STATISTICS:")
    
    println("\nRandom Rollout:")
    print_value_statistics(random_values, domain_type)
    
    println("\nHeuristic Rollout:")
    print_value_statistics(heuristic_values, domain_type)
    
    if !isempty(mcts_values)
        println("\nMCTS Value Estimates:")
        print_value_statistics(mcts_values, domain_type)
    end
    
    # Diagnose issues
    println("\n" * "-"^60)
    println("DIAGNOSIS:")
    
    failure_threshold = get_failure_threshold(domain_type)
    
    if mean(random_values) < failure_threshold
        println("❌ Random rollout very poor - MCTS will struggle without good default policy")
    end
    
    if mean(heuristic_values) > mean(random_values) + abs(failure_threshold) * 0.5
        println("✓ Heuristic significantly better than random")
        println("  → Recommendation: Use heuristic as default_action in MCTS")
    end
    
    if !isempty(mcts_values) && mean(mcts_values) < failure_threshold
        println("❌ MCTS value estimates very negative")
        println("  → MCTS expects failure and won't explore properly")
    end
end

"""
Print value statistics with domain-specific interpretation
"""
function print_value_statistics(values, domain_type)
    println("  Mean: $(round(mean(values), digits=2))")
    println("  Std: $(round(std(values), digits=2))")
    println("  Min/Max: [$(round(minimum(values), digits=2)), $(round(maximum(values), digits=2))]")
    
    # Success rate (domain-specific)
    success_threshold = get_success_threshold(domain_type)
    success_rate = sum(values .> success_threshold) / length(values) * 100
    println("  Success rate: $(round(success_rate, digits=1))%")
end

# ========================= STATE-ACTION COUPLING ANALYSIS =========================

"""
Analyze how action features depend on state
"""
function analyze_state_action_coupling(solver, domain_type::Symbol, n_samples::Int)
    println("\n" * "="^60)
    println("STATE-ACTION COUPLING ANALYSIS - $domain_type")
    println("="^60)
    
    dataset = solver.dataset
    
    # Group data by optimal action
    action_groups = Dict{Int, Vector{Int}}()
    
    for (idx, data) in enumerate(dataset.data)
        optimal_action = argmax(data.policy)
        if !haskey(action_groups, optimal_action)
            action_groups[optimal_action] = []
        end
        push!(action_groups[optimal_action], idx)
    end
    
    action_names = get_action_names(solver.pomdp, domain_type)
    
    for (action_idx, data_indices) in sort(collect(action_groups))
        if length(data_indices) < 2
            continue
        end
        
        println("\n" * "-"^60)
        println("$(action_names[action_idx]) - $(length(data_indices)) occurrences")
        
        # Extract features for this action across different states
        analyze_action_features_variance(dataset, data_indices, action_idx, domain_type)
    end
end

"""
Analyze variance in action features across different states
"""
function analyze_action_features_variance(dataset, data_indices, action_idx, domain_type)
    # Sample subset of data points
    sample_size = min(50, length(data_indices))
    sampled_indices = data_indices[1:sample_size]
    
    action_features = []
    values = []
    
    for idx in sampled_indices
        graph = dataset.data[idx].graph
        node_features = graph.ndata[:regular].x
        
        # Find action nodes
        action_node_features = find_action_node_features(node_features, action_idx, domain_type)
        
        if !isnothing(action_node_features)
            push!(action_features, action_node_features)
            push!(values, dataset.data[idx].value)
        end
    end
    
    if isempty(action_features)
        println("  ⚠️ Could not find action node features")
        return
    end
    
    # Convert to matrix
    feature_matrix = hcat(action_features...)
    n_features, n_samples = size(feature_matrix)
    
    # Calculate variance
    feature_variance = var(feature_matrix, dims=2)
    high_variance_count = sum(feature_variance .> 1e-3)
    
    println("  Feature variance analysis:")
    println("    Features with variance > 1e-3: $high_variance_count / $n_features")
    println("    Mean variance: $(round(mean(feature_variance), digits=6))")
    println("    Max variance: $(round(maximum(feature_variance), digits=6))")
    
    if high_variance_count < 10
        println("    ❌ CRITICAL: Action features don't vary with state!")
        println("       Model cannot learn state-dependent behavior")
    end
    
    # Correlation with value - handle potential NaN
    if length(values) > 1 && std(values) > 1e-6
        value_correlations = Float64[]
        for i in 1:n_features
            if std(feature_matrix[i, :]) > 1e-6
                push!(value_correlations, cor(feature_matrix[i, :], values))
            else
                push!(value_correlations, 0.0)
            end
        end
        
        # Handle NaN values
        value_correlations[isnan.(value_correlations)] .= 0.0
        
        strong_correlations = sum(abs.(value_correlations) .> 0.3)
        
        println("  Value correlation:")
        println("    Features with |r| > 0.3: $strong_correlations")
        
        if strong_correlations == 0
            println("    ⚠️ No features correlate with value")
        end
    end
end

# ========================= DOMAIN-SPECIFIC HELPERS =========================

# Helper functions that need domain-specific implementation

function get_n_actions(pomdp)
    return length(POMDPs.actions(pomdp))
end

function get_action_names(pomdp, domain_type::Symbol)
    if domain_type == :lasertag
        return ["North", "East", "South", "West", "Tag"]
    elseif domain_type == :mos
        return ["North", "South", "East", "West", "Look", "Find"]
    elseif domain_type == :rocksample
        n_rocks = get_n_rocks(pomdp)
        base = ["North", "South", "East", "West", "Sample"]
        checks = ["Check_$i" for i in 1:n_rocks]
        return vcat(base, checks)
    else
        n_actions = get_n_actions(pomdp)
        return ["Action_$i" for i in 1:n_actions]
    end
end

function get_n_rocks(pomdp)
    # Try to extract number of rocks from RockSample POMDP
    if hasproperty(pomdp, :n_rocks)
        return pomdp.n_rocks
    elseif hasproperty(pomdp, :config) && hasproperty(pomdp.config, :n)
        return pomdp.config.n
    else
        return 8  # Default assumption
    end
end

function get_node_feature_groups(domain_type::Symbol)
    if domain_type == :lasertag
        return [
            ("Node Type", 1:5, "action/object/location/obstacle/goal"),
            ("Action Type", 6:10, "movement directions and tag"),
            ("Position", 13:14, "x,y coordinates"),
            ("Belief", 15:16, "probability and entropy"),
            ("Action Validity", 21:25, "validity checks"),
            ("Action Progress", 26:35, "progress metrics"),
            ("Action Value", 36:45, "value estimates"),
            ("Action Context", 46:55, "contextual info"),
            ("Action Comparison", 56:65, "relative comparisons"),
            ("Action Uncertainty", 66:75, "uncertainty metrics"),
            ("Other", 76:120, "domain-specific and reserved")
        ]
    elseif domain_type == :mos
        return [
            ("Node Type", 1:6, "action/object/predicate/location/goal/obstacle"),
            ("Action Type", 7:13, "movements/look/find"),
            ("Object Type", 14:17, "robot/target/obstacle/unknown"),
            ("Position", 24:25, "x,y coordinates"),
            ("Belief", 26:27, "probability and entropy"),
            ("Found Status", 29:29, "object found indicator"),
            ("Movement Features", 36:45, "movement-specific"),
            ("Look Features", 46:55, "observation features"),
            ("Find Features", 56:65, "collection features"),
            ("Action Validity", 66:70, "validity checks"),
            ("Action Progress", 71:75, "progress metrics"),
            ("Action Value", 76:80, "value estimates"),
            ("Other", 81:120, "domain-specific and reserved")
        ]
    elseif domain_type == :rocksample
        return [
            ("Node Type", 1:5, "action/rock/location/exit/goal"),
            ("Action Type", 6:15, "move/sample/check"),
            ("Rock Features", 16:20, "rock properties"),
            ("Position", 21:22, "x,y coordinates"),
            ("Belief", 23:24, "probability and entropy"),
            ("Rock Quality", 25:26, "good/bad probability"),
            ("Observation", 27:30, "observation features"),
            ("Movement Features", 31:40, "movement-specific"),
            ("Sampling Features", 41:50, "sample-specific"),
            ("Check Features", 51:60, "check-specific"),
            ("Action Validity", 61:65, "validity checks"),
            ("Action Progress", 66:70, "progress metrics"),
            ("Action Value", 71:75, "value estimates"),
            ("Other", 76:120, "domain-specific and reserved")
        ]
    else
        # Generic feature groups
        return [
            ("Node Type", 1:10, "node type indicators"),
            ("Action Type", 11:20, "action type indicators"),
            ("State Features", 21:40, "state representation"),
            ("Belief Features", 41:50, "belief/uncertainty"),
            ("Action Features", 51:80, "action-specific"),
            ("Context Features", 81:100, "contextual information"),
            ("Reserved", 101:120, "reserved features")
        ]
    end
end

function get_edge_feature_groups(domain_type::Symbol)
    if domain_type == :lasertag
        return [
            ("Edge Type", 1:10, "connection types"),
            ("Argument Position", 11:12, "arg1/arg2"),
            ("Edge Weight", 13:13, "connection strength"),
            ("Spatial", 14:20, "distance/visibility"),
            ("Semantic", 21:30, "semantic relationships"),
            ("Particle Support", 31:35, "belief support"),
            ("Precondition", 36:40, "preconditions"),
            ("Global Context", 41:45, "global info"),
            ("Reserved", 46:50, "reserved")
        ]
    elseif domain_type == :mos
        return [
            ("Edge Type", 1:10, "connection types"),
            ("Argument Position", 11:12, "arg positions"),
            ("Edge Weight", 13:13, "connection weight"),
            ("Spatial Distance", 14:14, "spatial distance"),
            ("Visibility", 15:15, "visibility status"),
            ("Action-Object", 16:25, "action-object relations"),
            ("Predicate", 26:35, "predicate relations"),
            ("Particle Support", 36:40, "belief support"),
            ("Precondition", 41:45, "preconditions"),
            ("Global Context", 46:50, "global context")
        ]
    elseif domain_type == :rocksample
        return [
            ("Edge Type", 1:10, "connection types"),
            ("Argument Position", 11:12, "arg positions"),
            ("Edge Weight", 13:13, "connection weight"),
            ("Check Features", 14:23, "check-rock relations"),
            ("Movement", 19:23, "movement relations"),
            ("Sample Features", 24:26, "sampling relations"),
            ("Spatial", 27:30, "spatial relations"),
            ("Belief Support", 31:35, "belief support"),
            ("Reserved", 36:40, "reserved")
        ]
    else
        # Generic edge groups
        return [
            ("Edge Type", 1:10, "connection types"),
            ("Edge Properties", 11:20, "edge properties"),
            ("Relationships", 21:30, "semantic relations"),
            ("Context", 31:40, "contextual info"),
            ("Reserved", 41:50, "reserved")
        ]
    end
end

#=
function initialize_belief_for_domain(updater, pomdp, domain_type::Symbol)
    # Domain-specific belief initialization
    if domain_type == :lasertag || domain_type == :mos || domain_type == :rocksample
        # These domains typically use particle filters
        if hasproperty(updater, :initialize_belief)
            return initialize_belief(updater, initialstate(pomdp))
        else
            # Fallback to creating particle belief
            return initialstate(pomdp)
        end
    else
        return initialstate(pomdp)
    end
end
=#
function initialize_belief_for_domain(updater, pomdp, domain_type::Symbol)
    if domain_type == :mos
        # For MOS, create a proper initial belief
        if hasproperty(updater, :initialize_belief)
            init_dist = initialstate(pomdp)
            return initialize_belief(updater, init_dist)
        else
            # Return the initial state distribution itself
            return initialstate(pomdp)
        end
    elseif domain_type == :lasertag || domain_type == :rocksample
        if hasproperty(updater, :initialize_belief)
            return initialize_belief(updater, initialstate(pomdp))
        else
            return initialstate(pomdp)
        end
    else
        return initialstate(pomdp)
    end
end

function get_failure_threshold(domain_type::Symbol)
    if domain_type == :lasertag
        return -30.0
    elseif domain_type == :mos
        return -20.0
    elseif domain_type == :rocksample
        return -10.0
    else
        return -50.0
    end
end

function get_success_threshold(domain_type::Symbol)
    if domain_type == :lasertag
        return 5.0  # Successful tag
    elseif domain_type == :mos
        return 0.0  # Found at least something
    elseif domain_type == :rocksample
        return 10.0  # Got good rocks
    else
        return 0.0
    end
end

function find_action_node_features(node_features, action_idx, domain_type)
    n_features, n_nodes = size(node_features)
    
    # Look for action nodes
    for node_idx in 1:n_nodes
        # Check if this is an action node
        is_action_node = false
        
        if domain_type == :lasertag
            # Node type = action (index 1)
            is_action_node = node_features[1, node_idx] == 1.0
            # Check specific action type
            if is_action_node && node_features[action_idx + 5, node_idx] == 1.0
                return node_features[:, node_idx]
            end
        elseif domain_type == :mos
            # Node type = action (index 1)
            is_action_node = node_features[1, node_idx] == 1.0
            # Check specific action type
            if is_action_node && node_features[action_idx + 6, node_idx] == 1.0
                return node_features[:, node_idx]
            end
        elseif domain_type == :rocksample
            # Node type = action (index 1)
            is_action_node = node_features[1, node_idx] == 1.0
            # Check specific action type
            if is_action_node && node_features[action_idx + 5, node_idx] == 1.0
                return node_features[:, node_idx]
            end
        else
            # Generic: just look for action nodes
            if node_features[1, node_idx] == 1.0
                return node_features[:, node_idx]
            end
        end
    end
    
    return nothing
end

# ========================= DOMAIN-SPECIFIC TEST FUNCTIONS =========================

#=
function test_random_rollout(pomdp, updater, b0, s0, domain_type)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    max_steps = 50
    
    for t in 1:max_steps
        a = rand(actions(pomdp))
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


function test_heuristic_rollout(pomdp, updater, b0, s0, domain_type)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    max_steps = 50
    
    for t in 1:max_steps
        # Domain-specific heuristic
        a = get_heuristic_action(pomdp, s, domain_type)
        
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
=#

function test_random_rollout(pomdp, updater, b0, s0, domain_type)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    max_steps = 50
    
    for t in 1:max_steps
        a = rand(actions(pomdp))
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        # Handle different belief types properly
        try
            bp = update(updater, b, a, o)
            b = bp
        catch e
            # If belief update fails, continue with same belief
            # This is just for diagnostics
            @debug "Belief update failed in diagnostics: $e"
        end
        
        s = sp
    end
    
    return total_reward
end

# Similar fix for test_heuristic_rollout
function test_heuristic_rollout(pomdp, updater, b0, s0, domain_type)
    s = s0
    b = b0
    total_reward = 0.0
    γ = discount(pomdp)
    max_steps = 50
    
    for t in 1:max_steps
        # Domain-specific heuristic
        a = get_heuristic_action(pomdp, s, domain_type)
        
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        # Handle different belief types properly
        try
            bp = update(updater, b, a, o)
            b = bp
        catch e
            # If belief update fails, continue with same belief
            @debug "Belief update failed in diagnostics: $e"
        end
        
        s = sp
    end
    
    return total_reward
end

function get_heuristic_action(pomdp, state, domain_type)
    if domain_type == :lasertag
        # Move toward opponent, tag if adjacent
        if !hasproperty(state, :robot) || !hasproperty(state, :opponent)
            return rand(1:5)
        end
        
        dist = abs(state.robot[1] - state.opponent[1]) + abs(state.robot[2] - state.opponent[2])
        
        if dist <= 1
            return 5  # Tag
        else
            dx = state.opponent[1] - state.robot[1]
            dy = state.opponent[2] - state.robot[2]
            
            if abs(dx) > abs(dy)
                return dx > 0 ? 2 : 4  # East or West
            else
                return dy > 0 ? 1 : 3  # North or South
            end
        end
        
    elseif domain_type == :mos
        # Look if not looking, Find if looking, else move randomly
        if hasproperty(state, :robot_state)
            if state.robot_state.camera_direction == :look
                return 6  # Find
            else
                return rand() < 0.3 ? 5 : rand(1:4)  # Look or move
            end
        else
            return rand(1:6)
        end
        
    elseif domain_type == :rocksample
        # Simple: move toward exit or check nearby rocks
        if hasproperty(state, :robot_pos)
            # Move east toward exit
            return 3  # East
        else
            return rand(actions(pomdp))
        end
        
    else
        return rand(actions(pomdp))
    end
end

function test_mcts_value_estimate(collector, b0)
    # Try to get value estimate from MCTS
    if hasproperty(collector, :mcts_solver)
        mcts = collector.mcts_solver
        if hasproperty(mcts, :estimate_value) && hasproperty(collector, :bmdp)
            return mcts.estimate_value(collector.bmdp, b0, 0)
        end
    end
    return 0.0
end

function run_mcts_episode(pomdp, collector, updater, b0, s0, domain_type; debug::Bool=false)
    s = s0
    b = b0
    rewards = Float64[]
    actions_taken = Int[]
    max_steps = 50
    
    for t in 1:max_steps
        # Get MCTS action and value
        a = 1  # Default action
        v = 0.0  # Default value
        
        try
            a, v = solve_for_action_value(collector, b)
        catch e
            if debug
                println("    MCTS solve failed, using random action")
            end
            a = rand(1:get_n_actions(pomdp))
            v = 0.0
        end
        
        push!(actions_taken, a)
        
        if debug && t <= 3
            action_names = get_action_names(pomdp, domain_type)
            println("    Step $t: action=$(action_names[a]), value=$(round(v, digits=2))")
        end
        
        # Step environment
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        push!(rewards, r)
        
        if isterminal(pomdp, sp)
            if debug
                println("    Terminal at step $t, total reward: $(round(sum(rewards), digits=2))")
            end
            break
        end
        
        # For diagnostics, we can skip belief update if it's problematic
        # Just track the true state evolution
        s = sp
        
        # Try to update belief, but continue even if it fails
        try
            bp = update(updater, b, a, o)
            b = bp
        catch e
            if debug && t == 1
                println("    Note: Belief updates not working, continuing with state tracking only")
            end
            # Continue with same belief or a simple heuristic
            # This is just for diagnostics, not actual training
        end
    end
    
    return rewards, actions_taken
end

# Placeholder for solve_for_action_value - implement based on your GammaZero interface
function solve_for_action_value(collector, b)
    if hasproperty(collector, :solve_for_action_value)
        return collector.solve_for_action_value(b)
    else
        # Fallback to random
        a = rand(1:5)  # Adjust based on domain
        return a, 0.0
    end
end

# ========================= DOMAIN-SPECIFIC DIAGNOSTICS =========================

function run_mos_specific_diagnostics(solver)
    println("\n" * "="^60)
    println("MOS-SPECIFIC DIAGNOSTICS")
    println("="^60)
    
    pomdp = solver.pomdp
    
    # Check MOS-specific configuration
    println("\nMOS Configuration:")
    println("  Grid size: $(pomdp.map_size)")
    println("  Number of objects: $(length(pomdp.target_objects))")
    println("  Sensor range: $(pomdp.sensor_range)")
    println("  Number of obstacles: $(length(pomdp.obstacles))")
    
    # Analyze object search patterns
    analyze_mos_search_patterns(solver)
    
    # Check belief representation
    analyze_mos_belief_representation(solver)
end

function analyze_mos_search_patterns(solver)
    println("\nSearch Pattern Analysis:")
    
    dataset = solver.dataset
    if isempty(dataset.data)
        return
    end
    
    # Count action sequences
    look_find_sequences = 0
    consecutive_moves = 0
    
    for i in 2:length(dataset.data)
        prev_action = argmax(dataset.data[i-1].policy)
        curr_action = argmax(dataset.data[i].policy)
        
        # Look (5) followed by Find (6)
        if prev_action == 5 && curr_action == 6
            look_find_sequences += 1
        end
        
        # Consecutive movement actions (1-4)
        if prev_action <= 4 && curr_action <= 4
            consecutive_moves += 1
        end
    end
    
    println("  Look→Find sequences: $look_find_sequences")
    println("  Consecutive moves: $consecutive_moves")
    
    if look_find_sequences < length(dataset.data) * 0.05
        println("  ⚠️ Few Look→Find patterns - might not be learning observation strategy")
    end
end

function analyze_mos_belief_representation(solver)
    println("\nBelief Representation Analysis:")
    
    # Sample a belief from the dataset
    if !isempty(solver.dataset.data)
        sample_graph = solver.dataset.data[1].graph
        
        # Check for belief-related features
        if haskey(sample_graph.ndata, :regular)
            node_features = sample_graph.ndata[:regular].x
            
            # Check belief features (indices 26-27 for MOS)
            belief_features = node_features[26:27, :]
            n_nonzero = sum(abs.(belief_features) .> 1e-6)
            
            println("  Belief features active: $(n_nonzero > 0 ? "Yes" : "No")")
            
            # Check found status features (index 29)
            found_features = node_features[29, :]
            n_found = sum(found_features .> 0.5)
            
            println("  Objects marked as found: $n_found")
        end
    end
end

function run_rocksample_specific_diagnostics(solver)
    println("\n" * "="^60)
    println("ROCKSAMPLE-SPECIFIC DIAGNOSTICS")
    println("="^60)
    
    pomdp = solver.pomdp
    
    # Check RockSample configuration
    println("\nRockSample Configuration:")
    if hasproperty(pomdp, :map_size)
        println("  Grid size: $(pomdp.map_size)")
    end
    
    n_rocks = get_n_rocks(pomdp)
    println("  Number of rocks: $n_rocks")
    
    # Analyze rock checking patterns
    analyze_rock_checking_patterns(solver, n_rocks)
end

function analyze_rock_checking_patterns(solver, n_rocks)
    println("\nRock Checking Analysis:")
    
    dataset = solver.dataset
    if isempty(dataset.data)
        return
    end
    
    # Count check actions vs other actions
    check_actions = 0
    sample_actions = 0
    move_actions = 0
    
    for data in dataset.data
        action = argmax(data.policy)
        
        if action <= 4
            move_actions += 1
        elseif action == 5
            sample_actions += 1
        else
            check_actions += 1
        end
    end
    
    total = length(dataset.data)
    println("  Movement actions: $(round(move_actions/total*100, digits=1))%")
    println("  Sample actions: $(round(sample_actions/total*100, digits=1))%")
    println("  Check actions: $(round(check_actions/total*100, digits=1))%")
    
    if check_actions < total * 0.1
        println("  ⚠️ Few check actions - might not be learning information gathering")
    end
end

function run_lasertag_specific_diagnostics(solver)
    # Already implemented in the provided code
    println("\n(LaserTag-specific diagnostics already available in separate functions)")
end

# ========================= SUMMARY REPORT =========================

function generate_diagnostic_summary(solver, domain_type)
    println("\n" * "█"^60)
    println("█ DIAGNOSTIC SUMMARY - $domain_type")
    println("█"^60)
    
    println("\nKey Findings:")
    
    # This would aggregate findings from all tests
    # For now, just provide a template
    
    println("  ✓ Completed comprehensive diagnostics")
    println("  → Check detailed output above for specific issues")
    
    println("\nRecommendations:")
    println("  1. Review any ❌ CRITICAL issues first")
    println("  2. Address ⚠️ WARNING issues if performance is poor")
    println("  3. Consider domain-specific optimizations")
    
    println("\nNext Steps:")
    println("  - Fix identified feature engineering issues")
    println("  - Tune MCTS parameters if collection is poor")
    println("  - Improve rollout policy if values are poor")
    println("  - Ensure sufficient state-action coupling")
end

# ========================= UTILITY FUNCTIONS =========================

"""
Safely compute skewness of a distribution
"""
function skewness(x)
    n = length(x)
    if n < 3
        return 0.0
    end
    
    m = mean(x)
    s = std(x)
    
    if s < 1e-10
        return 0.0
    end
    
    return sum(((x .- m) ./ s).^3) / n
end

# Export main entry point
export run_comprehensive_diagnostics