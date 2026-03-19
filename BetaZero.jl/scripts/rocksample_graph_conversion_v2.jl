using BetaZero
using RockSample
using ParticleFilters
using Statistics
using LinearAlgebra
using POMDPTools
using StatsBase
using RockSample
using POMDPs
using Statistics: mean
using Printf

function safe_divide(numerator, denominator, default=0.0)
    if isnan(numerator) || isnan(denominator) || denominator == 0
        return default
    end
    result = numerator / denominator
    return isnan(result) || isinf(result) ? default : result
end

function safe_zscore(value, values_array)
    if isempty(values_array)
        return 0.0
    end
    
    mean_val = mean(values_array)
    std_val = std(values_array)
    
    if std_val < 1e-6 || isnan(mean_val) || isnan(std_val)
        return 0.0
    end
    
    z_score = (value - mean_val) / std_val
    return clamp(z_score, -3.0, 3.0)
end

# NEW: Discretization support
const BELIEF_THRESHOLDS = [0.3, 0.7]
const MIN_PARTICLE_SUPPORT = 0.2

# NEW: Create predicate instance nodes based on discretized beliefs
struct PredicateInstance
    predicate_type::Symbol
    arguments::Vector{String}
    belief_level::Symbol
    particle_support::Float64
end

function debug_graph_dimensions(graph::HeteroBeliefGraph)
    println("\n=== GRAPH DIMENSION DEBUG ===")
    
    # Check node features
    println("Node feature dimensions:")
    for (i, node) in enumerate(graph.regular_nodes)
        println("  Node $i ($(node.name)): $(length(node.features)) features")
        if i == 1
            first_len = length(node.features)
        elseif length(node.features) != length(graph.regular_nodes[1].features)
            println("    ⚠️ MISMATCH! Expected $(length(graph.regular_nodes[1].features)), got $(length(node.features))")
        end
    end
    
    # Check global node
    println("Global node: $(length(graph.global_node.features)) features")
    
    # Check edge features
    println("\nEdge feature dimensions:")
    edge_lengths = Set{Int}()
    for (i, edge) in enumerate(graph.edges)
        push!(edge_lengths, length(edge.features))
        if i <= 5  # Show first few
            src_name = graph.regular_nodes[edge.source].name
            dst_name = graph.regular_nodes[edge.target].name
            println("  Edge $i ($src_name -> $dst_name): $(length(edge.features)) features")
        end
    end
    
    if length(edge_lengths) > 1
        println("  ⚠️ INCONSISTENT EDGE FEATURES! Found lengths: $edge_lengths")
        
        # Find which edges have different lengths
        for (i, edge) in enumerate(graph.edges)
            if length(edge.features) != 30  # Expected length
                src_name = graph.regular_nodes[edge.source].name
                dst_name = graph.regular_nodes[edge.target].name
                println("    Edge $i ($src_name -> $dst_name): $(length(edge.features)) features (WRONG!)")
            end
        end
    else
        println("  All edges have $(first(edge_lengths)) features")
    end
    
    println("=== END DEBUG ===\n")
end

"""
Performs a detailed audit of a single HeteroBeliefGraph instance, focusing on
the feature separation between competing action nodes and their local neighborhoods.
"""
function audit_single_graph(graph)
    println("="^60)
    println("🔍 STARTING SINGLE GRAPH AUDIT")
    println("="^60)

    # --- 1. Collect all action nodes and their features ---
    action_nodes = filter(n -> n.node_type == :action, graph.regular_nodes)
    if isempty(action_nodes)
        println("No action nodes found in the graph.")
        return
    end

    println("Found $(length(action_nodes)) action nodes.")
    action_features_matrix = hcat([node.features for node in action_nodes]...)
    action_names = [node.name for node in action_nodes]

    # --- 2. Pairwise Action Feature Distances (Crucial Metric) ---
    println("\n" * "-"^40)
    println("ACTION NODE FEATURE SEPARATION")
    println("-"^40)
    
    num_actions = length(action_nodes)
    distances = zeros(Float32, num_actions, num_actions)
    for i in 1:num_actions
        for j in i+1:num_actions
            dist = norm(action_features_matrix[:, i] - action_features_matrix[:, j])
            distances[i, j] = dist
            distances[j, i] = dist
        end
    end

    println("Pairwise Euclidean Distances between Action Node Features:")
    @printf "        "
    for name in action_names @printf "%-12s" name end
    println()
    for i in 1:num_actions
        @printf "%-8s" action_names[i]
        for j in 1:num_actions
            @printf "%-12.4f" distances[i, j]
        end
        println()
    end
    
    if mean(distances[distances .> 0]) < 0.5
        println("\n⚠️ WARNING: Overall feature separation between actions is low.")
    else
        println("\n✅ INFO: Overall feature separation seems reasonable.")
    end

    # --- 3. Deep Dive: Compare two 'check' actions ---
    check_node_1_idx = findfirst(n -> n == "check_rock_1", action_names)
    check_node_2_idx = findfirst(n -> n == "check_rock_2", action_names)

    if isnothing(check_node_1_idx) || isnothing(check_node_2_idx)
        println("\nCould not find both 'check_rock_1' and 'check_rock_2' for deep dive.")
    else
        println("\n" * "-"^40)
        println("DEEP DIVE: 'check_rock_1' vs 'check_rock_2'")
        println("-"^40)

        features1 = action_features_matrix[:, check_node_1_idx]
        features2 = action_features_matrix[:, check_node_2_idx]

        println("Feature Comparison (showing indices 25-40 where state-dependence is encoded):")
        @printf "%-10s %-15s %-15s %-10s\n" "Feat_Idx" "check_rock_1" "check_rock_2" "Diff"
        for i in 25:40
            diff = features1[i] - features2[i]
            if abs(diff) > 1e-6
                @printf "\e[31m%-10d %-15.4f %-15.4f %-10.4f\e[0m\n" i features1[i] features2[i] diff
            else
                @printf "%-10d %-15.4f %-15.4f %-10.4f\n" i features1[i] features2[i] diff
            end
        end

        # --- 4. Neighborhood & Edge Feature Comparison ---
        println("\n--- Edge Feature Comparison ---")
        
        # Find edges connecting 'check_rock_1' to 'rock_1' and 'check_rock_2' to 'rock_2'
        check1_to_rock1_edge = find_edge(graph, "check_rock_1", "rock_1")
        check2_to_rock2_edge = find_edge(graph, "check_rock_2", "rock_2")

        if isnothing(check1_to_rock1_edge) || isnothing(check2_to_rock2_edge)
            println("Could not find relevant edges for comparison.")
        else
            println("Comparing edge features for check_rock -> rock (indices 14-18 are relational):")
            @printf "%-10s %-20s %-20s %-10s\n" "Feat_Idx" "Edge(check1->rock1)" "Edge(check2->rock2)" "Diff"
            f1 = check1_to_rock1_edge.features
            f2 = check2_to_rock2_edge.features
            for i in 14:min(length(f1), length(f2))
                diff = f1[i] - f2[i]
                 if abs(diff) > 1e-6
                    @printf "\e[31m%-10d %-20.4f %-20.4f %-10.4f\e[0m\n" i f1[i] f2[i] diff
                else
                    @printf "%-10d %-20.4f %-20.4f %-10.4f\n" i f1[i] f2[i] diff
                end
            end
        end
    end
    println("\n" * "="^60)
    println("✅ AUDIT COMPLETE")
    println("="^60)
end

# Helper function to find a specific edge in the graph
function find_edge(graph::HeteroBeliefGraph, src_name::String, dst_name::String)
    src_idx = graph.node_index[src_name]
    dst_idx = graph.node_index[dst_name]
    
    for edge in graph.edges
        if edge.source == src_idx && edge.target == dst_idx
            return edge
        end
    end
    return nothing
end


# Helper function to create edge features with argument positions
function create_rocksample_edge_features(
    edge_type::Symbol, 
    weight::Float64 = 1.0,
    arg_position::Union{Int, Nothing} = nothing
)
    features = zeros(13)
    
    # Edge type encoding (indices 1-10)
    if edge_type == :action_object
        features[1] = 1.0
    elseif edge_type == :object_action
        features[2] = 1.0
    elseif edge_type == :predicate_object
        features[3] = 1.0
    elseif edge_type == :object_predicate
        features[4] = 1.0
    elseif edge_type == :predicate_location
        features[5] = 1.0
    elseif edge_type == :location_predicate
        features[6] = 1.0
    elseif edge_type == :goal_object
        features[7] = 1.0
    elseif edge_type == :object_goal
        features[8] = 1.0
    elseif edge_type == :goal_location
        features[9] = 1.0
    elseif edge_type == :location_goal
        features[10] = 1.0
    end
    
    # Argument position encoding (indices 11-12)
    if arg_position == 1
        features[11] = 1.0  # First argument
    elseif arg_position == 2
        features[12] = 1.0  # Second argument
    end
    
    # Edge weight (index 13)
    features[13] = weight
    
    return features
end

# RockSample specific structures
struct RockSampleBeliefParticle
    position::Tuple{Int, Int}  # Rover position (x, y)
    rock_beliefs::Vector{Float64}  # Belief about each rock being good (probability)
    weight::Float64
end

struct RockSampleBelief
    particles::Vector{RockSampleBeliefParticle}
    rock_positions::Vector{Tuple{Int, Int}}  # Fixed positions of rocks
    grid_size::Tuple{Int, Int}  # Grid dimensions
end

# Create a factory function that returns a converter with the POMDP captured
function create_rocksample_graph_converter(pomdp::RockSamplePOMDP)
    # Return a closure that captures the POMDP
    return function(b)
        return rocksample_graph_converter_normalized(b, pomdp)
    end
end

"""
    rocksample_graph_converter_normalized(b, pomdp::RockSamplePOMDP)
    
Convert RockSample belief to normalized graph representation with locations as nodes.
"""
function rocksample_graph_converter_normalized(b, pomdp::RockSamplePOMDP)
    # Get normalization settings
    normalize_features = TrainingConfig.get_domain_param(:normalize_features, true)
    
    # Extract belief information
    particles = ParticleFilters.particles(b)

    #=
    for particle in particles[1:3]
        println("pos : ", particle.pos)
        println("rocks : ", particle.rocks)
    end 
    =#

    weights = ones(length(particles)) / length(particles)
    
    # Get grid size for normalization
    grid_size = pomdp.map_size
    
    # Get the actual number of rocks from the particle states
    first_particle = particles[1]
    actual_n_rocks = length(first_particle.rocks)
    
    # Extract rock beliefs
    rock_beliefs_per_particle = [p.rocks for p in particles]

    avg_rock_beliefs = zeros(actual_n_rocks)
    for i in 1:actual_n_rocks
        avg_rock_beliefs[i] = mean(Float64(p[i]) for p in rock_beliefs_per_particle)
    end

    #println("aVG rock beliefs : ", avg_rock_beliefs)
    
    # Get rover position and rock positions
    rover_pos = Tuple(particles[1].pos)
    rock_positions_subset = [Tuple(pomdp.rocks_positions[i]) for i in 1:actual_n_rocks]
    
    # Create belief representation
    rs_particles = [RockSampleBeliefParticle(
        rover_pos,
        avg_rock_beliefs,
        w
    ) for w in weights]
    
    rs_belief = RockSampleBelief(
        rs_particles,
        rock_positions_subset,
        grid_size
    )
    
    # Convert to graph with normalization
    graph = rocksample_belief_to_normalized_hetero_graph(
        rs_belief, 
        normalize_features
    )
    #audit_single_graph(graph)
    #println(b)
    #exit()
    #debug_graph_dimensions(graph)
    # Validate the graph
    for node in graph.regular_nodes
        if any(isnan.(node.features)) || any(isinf.(node.features))
            #println("WARNING: NaN/Inf in node $(node.name)")
            # Replace NaNs with zeros
            for i in 1:length(node.features)
                if isnan(node.features[i]) || isinf(node.features[i])
                    node.features[i] = 0.0
                end
            end
        end
    end

    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    return gnn_graph
    #return gnn_graph, graph
end

"""
Compares the feature vector of a single action across two different graphs
to verify that its features are state-dependent.
"""
function compare_action_across_states(
    graph_A::HeteroBeliefGraph,
    graph_B::HeteroBeliefGraph,
    action_name::String;
    label_A::String="State A (Optimal)",
    label_B::String="State B (Sub-optimal)"
)
    println("="^60)
    println("🔍 COMPARING ACTION '$action_name' ACROSS TWO STATES")
    println("="^60)

    node_A = find_node_by_name(graph_A, action_name)
    node_B = find_node_by_name(graph_B, action_name)

    if isnothing(node_A) || isnothing(node_B)
        println("Could not find action '$action_name' in both graphs.")
        return
    end

    features_A = node_A.features
    features_B = node_B.features

    println("Feature Comparison (showing state-dependent features 25-40):")
    @printf "%-10s %-25s %-25s %-10s\n" "Feat_Idx" label_A label_B "Diff"
    for i in 25:40
        diff = features_A[i] - features_B[i]
        if abs(diff) > 1e-6
            # Highlight differences in red
            @printf "\e[31m%-10d %-25.4f %-25.4f %-10.4f\e[0m\n" i features_A[i] features_B[i] diff
        else
            @printf "%-10d %-25.4f %-25.4f %-10.4f\n" i features_A[i] features_B[i] diff
        end
    end
    
    distance = norm(features_A - features_B)
    println("\nEuclidean distance between the two feature vectors: ", distance)
    if distance < 0.1
        println("⚠️ CRITICAL: The action's features are nearly identical across different states!")
    else
        println("✅ GOOD: The action's features are changing with the state.")
    end

    println("\n" * "="^60)
    println("✅ COMPARISON COMPLETE")
    println("="^60)
end

# Helper to find a node by name
function find_node_by_name(graph::HeteroBeliefGraph, node_name::String)
    if haskey(graph.node_index, node_name)
        idx = graph.node_index[node_name]
        return graph.regular_nodes[idx]
    end
    return nothing
end

# Domain-general feature dimensions
const DOMAIN_GENERAL_FEATURES = Dict(
    :reachability => 3,      # proximity, line_of_sight, accessibility
    :information => 3,        # entropy, expected_info_gain, uncertainty
    :cost => 2,              # distance_cost, risk_cost  
    :compatibility => 2,      # precond_satisfied, state_support
    :temporal => 2,          # immediate_value, future_value
    :interaction => 2        # synergy_with_state, conflict_with_goals
)

"""
Compute reachability/accessibility features (domain-general)
"""
function compute_reachability_features(action_type::Symbol, ctx::NamedTuple)
    features = zeros(3)
    
    if action_type == :check && haskey(ctx, :target_idx)
        # Proximity: inverse distance normalized
        dist = compute_distance(ctx.agent_pos, ctx.target_positions[ctx.target_idx])
        features[1] = exp(-dist / ctx.normalization_constant)  # Exponential decay
        
        # Line of sight / Direct accessibility  
        features[2] = has_direct_path(ctx.agent_pos, ctx.target_positions[ctx.target_idx]) ? 1.0 : 0.0
        
        # Reachability confidence (how reliable is the action)
        features[3] = 1.0 / (1.0 + dist^2)  # Quadratic decay for reliability
        
    elseif action_type == :sample && haskey(ctx, :target_idx)
        # For sample: requires exact position match
        at_target = ctx.agent_pos == ctx.target_positions[ctx.target_idx]
        features[1] = at_target ? 1.0 : 0.0
        features[2] = at_target ? 1.0 : 0.0  
        features[3] = at_target ? 1.0 : 0.0
        
    elseif action_type in [:north, :south, :east, :west]
        # For movement: check if move is valid
        new_pos = compute_new_position(ctx.agent_pos, action_type, ctx.grid_size)
        is_valid = is_within_bounds(new_pos, ctx.grid_size)
        features[1] = is_valid ? 1.0 : 0.0
        
        # Progress toward goal
        if haskey(ctx, :goal_pos)
            current_dist = compute_distance(ctx.agent_pos, ctx.goal_pos)
            new_dist = compute_distance(new_pos, ctx.goal_pos)
            features[2] = (current_dist - new_dist) / ctx.grid_size[1]  # Normalized progress
        end
        
        features[3] = 1.0  # Movement is always reliable
    end
    
    return features
end

"""
Compute information value features (domain-general)
"""
function compute_information_features(action_type::Symbol, ctx::NamedTuple)
    features = zeros(3)
    
    if action_type == :check && haskey(ctx, :target_idx)
        belief = ctx.beliefs[ctx.target_idx]
        
        # Current entropy
        features[1] = compute_entropy(belief)
        
        # Expected information gain (distance-adjusted)
        dist = compute_distance(ctx.agent_pos, ctx.target_positions[ctx.target_idx])
        accuracy = compute_observation_accuracy(dist)
        features[2] = features[1] * accuracy  # Expected reduction
        
        # Criticality: how important is this information
        features[3] = abs(belief - 0.5) < 0.3 ? 1.0 : 0.0  # High uncertainty = critical
        
    elseif action_type == :sample && haskey(ctx, :target_idx)
        # Sample gives perfect information if at location
        at_target = ctx.agent_pos == ctx.target_positions[ctx.target_idx]
        belief = ctx.beliefs[ctx.target_idx]
        
        features[1] = at_target ? compute_entropy(belief) : 0.0
        features[2] = at_target ? belief : 0.0  # Expected reward
        features[3] = at_target ? 1.0 : 0.0  # Perfect information
        
    else
        # Non-information gathering actions
        features[1] = 0.0
        features[2] = 0.0
        features[3] = 0.0
    end
    
    return features
end

"""
Compute cost features (domain-general)
"""
function compute_cost_features(action_type::Symbol, ctx::NamedTuple)
    features = zeros(2)
    
    if action_type in [:north, :south, :east, :west]
        # Movement cost (normalized by grid size)
        features[1] = 1.0 / max(ctx.grid_size...)
        
        # Risk cost (moving away from goal)
        if haskey(ctx, :goal_pos)
            new_pos = compute_new_position(ctx.agent_pos, action_type, ctx.grid_size)
            moving_away = compute_distance(new_pos, ctx.goal_pos) > 
                         compute_distance(ctx.agent_pos, ctx.goal_pos)
            features[2] = moving_away ? 0.5 : 0.0
        end
        
    elseif action_type == :check
        # Check has minimal cost
        features[1] = 0.1
        features[2] = 0.0
        
    elseif action_type == :sample
        # Sample has opportunity cost
        features[1] = 0.2
        # Risk: sampling bad rock
        if haskey(ctx, :target_idx)
            features[2] = 1.0 - ctx.beliefs[ctx.target_idx]
        end
    end
    
    return features
end

"""
Compute relational features between nodes
"""
function compute_relational_features(source, target, ctx::NamedTuple)
    features = zeros(5)
    
    # Spatial relationship (if both have positions)
    if haskey(source, :position) && haskey(target, :position)
        dist = compute_distance(source.position, target.position)
        features[1] = exp(-dist / ctx.normalization_constant)
        features[2] = has_direct_path(source.position, target.position) ? 1.0 : 0.0
    end
    
    # Semantic compatibility
    if source.type == :action && target.type == :object
        # Does this action-object pair make semantic sense?
        features[3] = compute_semantic_compatibility(source, target, ctx)
    end
    
    # Information relationship
    if source.type == :action && target.type == :predicate
        # Will this action affect this predicate?
        features[4] = compute_effect_strength(source, target, ctx)
    end
    
    # Temporal relationship (prerequisite/effect)
    features[5] = compute_temporal_dependency(source, target, ctx)
    
    return features
end

has_direct_path(pos1, pos2) = true  # Simplified - could check obstacles
compute_observation_accuracy(dist) = exp(-0.2 * dist)  # Exponential decay model

function compute_new_position(pos, action, grid_size)
    x, y = pos
    if action == :north
        y = min(y + 1, grid_size[2])
    elseif action == :south
        y = max(y - 1, 1)
    elseif action == :east
        x = min(x + 1, grid_size[1])
    elseif action == :west
        x = max(x - 1, 1)
    end
    return (x, y)
end

is_within_bounds(pos, grid_size) = 
    1 <= pos[1] <= grid_size[1] && 1 <= pos[2] <= grid_size[2]


function rocksample_belief_to_normalized_hetero_graph(
    belief::RockSampleBelief,
    normalize::Bool
)
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()
    
    # Helper functions (keeping all your original ones)
    compute_entropy(p) = p > 0 && p < 1 ? -p*log(p) - (1-p)*log(1-p) : 0.0
    compute_distance(pos1, pos2) = sqrt((pos1[1]-pos2[1])^2 + (pos1[2]-pos2[2])^2)
    manhattan_distance(pos1, pos2) = abs(pos1[1]-pos2[1]) + abs(pos1[2]-pos2[2])
    
    function compute_new_position(pos, action, grid_size)
        x, y = pos
        if action == :north
            y = min(y + 1, grid_size[2])
        elseif action == :south
            y = max(y - 1, 1)
        elseif action == :east
            x = min(x + 1, grid_size[1])
        elseif action == :west
            x = max(x - 1, 1)
        end
        return (x, y)
    end
    
    is_within_bounds(pos, grid_size) = 
        1 <= pos[1] <= grid_size[1] && 1 <= pos[2] <= grid_size[2]
    
    # Get basic state info
    rover_pos = belief.particles[1].position
    rock_beliefs = belief.particles[1].rock_beliefs
    grid_size = belief.grid_size
    actual_rocks = length(belief.rock_positions)
    exit_pos = (grid_size[1], div(grid_size[2], 2))
    
    
    function discretize_belief(belief_val::Float64)
        if belief_val < BELIEF_THRESHOLDS[1]
            return :low
        elseif belief_val < BELIEF_THRESHOLDS[2]
            return :uncertain
        else
            return :high
        end
    end
    
    # Expanded node features (now 95 to accommodate all old + new)
    function create_node_features(
        node_type::Symbol,
        action_type::Union{Symbol, Nothing} = nothing,
        object_type::Union{Symbol, Nothing} = nothing,
        predicate_type::Union{Symbol, Nothing} = nothing,
        is_location::Bool = false,
        goal_type::Union{Symbol, Nothing} = nothing,
        position::Union{Tuple{Float64, Float64}, Nothing} = nothing,
        belief_prob::Union{Float64, Nothing} = nothing,
        belief_entropy::Union{Float64, Nothing} = nothing,
        goal_achieved::Union{Float64, Nothing} = nothing,
        # NEW parameters for discretization
        is_predicate_instance::Bool = false,
        belief_level::Union{Symbol, Nothing} = nothing,
        particle_support::Union{Float64, Nothing} = nothing
    )
        features = zeros(100)  # Expanded from 80 to 95
        
        # ORIGINAL FEATURES 1-24 (unchanged)
        # Node type indicators (indices 1-5)
        if node_type == :action
            features[1] = 1.0
        elseif node_type == :object
            features[2] = 1.0
        elseif node_type == :predicate
            features[3] = 1.0
        elseif node_type == :location
            features[4] = 1.0
        elseif node_type == :goal
            features[5] = 1.0
        end
        
        # Action type indicators (indices 6-11)
        if action_type == :north
            features[6] = 1.0
        elseif action_type == :south
            features[7] = 1.0
        elseif action_type == :east
            features[8] = 1.0
        elseif action_type == :west
            features[9] = 1.0
        elseif action_type == :sample
            features[10] = 1.0
        elseif action_type == :check
            features[11] = 1.0
        end
        
        # Object type indicators (indices 12-14)
        if object_type == :rover
            features[12] = 1.0
        elseif object_type == :exit_zone
            features[13] = 1.0
        elseif object_type == :rock
            features[14] = 1.0
        end
        
        # Predicate type indicators (indices 15-16)
        if predicate_type == :atLocation
            features[15] = 1.0
        elseif predicate_type == :isGood
            features[16] = 1.0
        end
        
        # Location indicator (index 17)
        if is_location
            features[17] = 1.0
        end
        
        # Goal type indicators (indices 18-19)
        if goal_type == :reach_exit
            features[18] = 1.0
        elseif goal_type == :collect_rocks
            features[19] = 1.0
        end
        
        # Position features (indices 20-21)
        if position !== nothing
            features[20] = position[1]
            features[21] = position[2]
        end
        
        # Belief features (indices 22-23)
        if belief_prob !== nothing
            features[22] = belief_prob
        end
        if belief_entropy !== nothing
            features[23] = belief_entropy
        end
        
        # Goal achievement status (index 24)
        if goal_achieved !== nothing
            features[24] = goal_achieved
        end
        
        # NEW FEATURES 81-95 for discretization support
        # (We'll use enhanced features 25-80 for actions later)
        
        # Feature 81: Is this a predicate instance node?
        if is_predicate_instance
            features[81] = 1.0
        end
        
        # Features 82-84: Belief level for predicate instances
        if belief_level == :low
            features[82] = 1.0
        elseif belief_level == :uncertain
            features[83] = 1.0
        elseif belief_level == :high
            features[84] = 1.0
        end
        
        # Feature 85: Particle support for predicate instances
        if particle_support !== nothing
            features[85] = particle_support
        end
        
        # Features 86-95: Reserved for future domain-general extensions
        
        return features
    end
    
    # Enhanced node features (preserving all your original features 25-80)
    function create_enhanced_node_features(
        base_features::Vector{Float64},
        action_type::Union{Symbol, Nothing},
        target_idx::Union{Int, Nothing},
        rover_pos::Tuple{Int, Int},
        rock_positions::Vector{Tuple{Int, Int}},
        rock_beliefs::Vector{Float64},
        grid_size::Tuple{Int, Int},
        exit_pos::Tuple{Int, Int},
        highest_entropy_rock_idx::Int,
        closest_uncertain_rock_idx::Int
    )
        features = copy(base_features)  # Start with base, now 95 dimensions
        
        # PRESERVING ALL YOUR ORIGINAL FEATURES 25-80
        
        # === CHECK ACTION FEATURES (25-34) ===
        if action_type == :check && target_idx !== nothing
            dist = compute_distance(rover_pos, rock_positions[target_idx])
            features[25] = exp(-0.2 * dist)  # Check proximity score
            features[26] = 1.0 / (1.0 + dist)  # Check inverse distance
            features[27] = rock_beliefs[target_idx]  # Check target belief
            features[28] = compute_entropy(rock_beliefs[target_idx])  # Check target entropy
            features[29] = Float64(target_idx) / length(rock_positions)  # Check target ID (normalized)
            features[30] = (target_idx == highest_entropy_rock_idx) ? 1.0 : 0.0  # Is highest entropy target
            features[31] = (target_idx == closest_uncertain_rock_idx) ? 1.0 : 0.0  # Is closest uncertain target
            
            # Information value for this specific check
            accuracy = exp(-0.2 * dist)
            features[32] = features[28] * accuracy  # Expected information gain
            
            # Relative value compared to best possible check
            max_possible_gain = maximum(compute_entropy(rock_beliefs[i]) * exp(-0.2 * compute_distance(rover_pos, rock_positions[i])) 
                                    for i in 1:length(rock_beliefs))
            features[33] = safe_divide(features[32], max_possible_gain, 0.0)
            features[34] = features[32] - max_possible_gain  # Check suboptimality
        end
        
        # === SAMPLE ACTION FEATURES (35-42) ===
        if action_type == :sample
            at_rock_idx = 0
            for i in 1:length(rock_positions)
                if rover_pos == rock_positions[i]
                    at_rock_idx = i
                    break
                end
            end
            
            features[35] = (at_rock_idx > 0) ? 1.0 : 0.0  # Can sample here
            features[36] = (at_rock_idx > 0) ? rock_beliefs[at_rock_idx] : 0.0  # Sample target belief
            features[37] = (at_rock_idx > 0) ? compute_entropy(rock_beliefs[at_rock_idx]) : 0.0  # Sample target entropy
            features[38] = (at_rock_idx > 0) ? Float64(at_rock_idx) / length(rock_positions) : 0.0  # Sample target ID
            
            # Expected value of sampling
            if at_rock_idx > 0
                features[39] = rock_beliefs[at_rock_idx] > 0.5 ? rock_beliefs[at_rock_idx] : -(1 - rock_beliefs[at_rock_idx])
            end
            features[40] = features[39] / 1.0  # Normalized sample value
            
            # Is this the best rock to sample among those we can reach?
            if at_rock_idx > 0
                features[41] = rock_beliefs[at_rock_idx] == maximum(rock_beliefs) ? 1.0 : 0.0
            end
            features[42] = features[35]  # Sample feasibility (duplicate for clarity)
        end
        
        # === MOVEMENT ACTION FEATURES (43-52) ===
        if action_type in [:north, :south, :east, :west]
            new_pos = compute_new_position(rover_pos, action_type, grid_size)
            is_valid = (1 <= new_pos[1] <= grid_size[1]) && (1 <= new_pos[2] <= grid_size[2])
            
            features[43] = is_valid ? 1.0 : 0.0  # Move validity
            features[44] = is_valid ? 0.0 : -1.0  # Move invalidity penalty
            
            # Progress metrics
            curr_dist_to_exit = compute_distance(rover_pos, exit_pos)
            new_dist_to_exit = compute_distance(new_pos, exit_pos)
            features[45] = (curr_dist_to_exit - new_dist_to_exit) / max(grid_size...)  # Exit progress
            
            # Progress toward uncertain rocks
            min_dist_to_uncertain_old = minimum([compute_distance(rover_pos, rock_positions[i]) 
                                                for i in 1:length(rock_beliefs) if 0.3 < rock_beliefs[i] < 0.7], 
                                            init=Inf)
            min_dist_to_uncertain_new = minimum([compute_distance(new_pos, rock_positions[i]) 
                                                for i in 1:length(rock_beliefs) if 0.3 < rock_beliefs[i] < 0.7], 
                                            init=Inf)
            features[46] = (min_dist_to_uncertain_old - min_dist_to_uncertain_new) / max(grid_size...)  # Info progress
            
            # Progress toward good rocks
            min_dist_to_good_old = minimum([compute_distance(rover_pos, rock_positions[i]) 
                                        for i in 1:length(rock_beliefs) if rock_beliefs[i] > 0.6], 
                                        init=Inf)
            min_dist_to_good_new = minimum([compute_distance(new_pos, rock_positions[i]) 
                                        for i in 1:length(rock_beliefs) if rock_beliefs[i] > 0.6], 
                                        init=Inf)
            features[47] = (min_dist_to_good_old - min_dist_to_good_new) / max(grid_size...)  # Value progress
            
            # Directional indicators
            features[48] = (action_type == :north) ? 1.0 : 0.0
            features[49] = (action_type == :south) ? 1.0 : 0.0
            features[50] = (action_type == :east) ? 1.0 : 0.0
            features[51] = (action_type == :west) ? 1.0 : 0.0
            
            # Combined movement value
            features[52] = 0.3 * features[45] + 0.4 * features[46] + 0.3 * features[47]
        end
        
        # === GLOBAL STATE FEATURES (53-65) ===
        # Rover state
        features[53] = rover_pos[1] / grid_size[1]
        features[54] = rover_pos[2] / grid_size[2]
        features[55] = compute_distance(rover_pos, exit_pos) / sqrt(grid_size[1]^2 + grid_size[2]^2)
        
        # Rock state summary
        features[56] = sum(rock_beliefs) / length(rock_beliefs)
        features[57] = sum(compute_entropy(b) for b in rock_beliefs) / length(rock_beliefs)
        features[58] = sum(0.3 < b < 0.7 for b in rock_beliefs) / length(rock_beliefs)
        features[59] = sum(b > 0.6 for b in rock_beliefs) / length(rock_beliefs)
        features[60] = sum(b < 0.3 for b in rock_beliefs) / length(rock_beliefs)
        
        # Game phase indicators
        likely_collected = sum(b < 0.1 for b in rock_beliefs)
        remaining_good = sum(b > 0.5 for b in rock_beliefs)
        
        features[61] = likely_collected / length(rock_beliefs)
        features[62] = (remaining_good == 0) ? 1.0 : 0.0
        features[63] = (features[57] < 0.2) ? 1.0 : 0.0
        features[64] = (features[57] > 0.5) ? 1.0 : 0.0
        features[65] = (rover_pos[1] > grid_size[1] * 0.7) ? 1.0 : 0.0
        
        # === ACTION-SPECIFIC VALUE ESTIMATES (66-70) ===
        if features[62] == 1.0
            if action_type == :east
                features[66] = 1.0
            elseif action_type in [:check, :sample]
                features[67] = -1.0
            end
        end
        
        if features[64] == 1.0
            if action_type == :check
                features[68] = 1.0
            end
        end
        
        if features[63] == 1.0
            if action_type == :sample && features[35] == 1.0
                features[69] = features[36]
            end
        end
        
        features[70] = minimum([compute_distance(rover_pos, rp) for rp in rock_positions]) / max(grid_size...)
        
        # === PAIRWISE COMPARISONS (71-80) ===
        if action_type == :check && target_idx !== nothing
            my_value = features[32]
            other_check_values = [compute_entropy(rock_beliefs[i]) * exp(-0.2 * compute_distance(rover_pos, rock_positions[i]))
                                for i in 1:length(rock_beliefs) if i != target_idx]
            
            if !isempty(other_check_values)
                features[71] = my_value > maximum(other_check_values) ? 1.0 : 0.0
                features[72] = my_value > median(other_check_values) ? 1.0 : 0.0
                features[73] = safe_zscore(my_value, other_check_values)
            end
            
            my_dist = compute_distance(rover_pos, rock_positions[target_idx])
            all_dists = [compute_distance(rover_pos, rock_positions[i]) for i in 1:length(rock_beliefs)]
            features[74] = sum(my_dist < d for d in all_dists) / length(all_dists)
            
            my_entropy = compute_entropy(rock_beliefs[target_idx])
            all_entropies = [compute_entropy(rock_beliefs[i]) for i in 1:length(rock_beliefs)]
            features[75] = sum(my_entropy > e for e in all_entropies) / length(all_entropies)
        end
        
        if action_type in [:north, :south, :east, :west]
            my_combined_value = features[52]
            
            other_values = Float64[]
            for other_action in [:north, :south, :east, :west]
                if other_action != action_type
                    other_pos = compute_new_position(rover_pos, other_action, grid_size)
                    if (1 <= other_pos[1] <= grid_size[1]) && (1 <= other_pos[2] <= grid_size[2])
                        exit_prog = (compute_distance(rover_pos, exit_pos) - compute_distance(other_pos, exit_pos)) / max(grid_size...)
                        push!(other_values, exit_prog)
                    end
                end
            end
            
            if !isempty(other_values)
                features[76] = my_combined_value > maximum(other_values) ? 1.0 : 0.0
                features[77] = my_combined_value > mean(other_values) ? 1.0 : 0.0
                std_val = std(other_values)
                if std_val > 1e-6
                    z_score = (my_combined_value - mean(other_values)) / std_val
                    features[78] = clamp(z_score, -3.0, 3.0)
                else
                    features[78] = 0.0
                end
            end
            
            features[79] = (action_type == :east && features[62] == 1.0) ? 1.0 : 0.0
            features[80] = (action_type != :east && remaining_good > 0) ? 1.0 : 0.0
        end
        
        return features
    end
    
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end
    
    # UPDATED: Edge features now expanded to 35 to include particle support features
    function create_rocksample_edge_features_extended_v1(
        edge_type::Symbol, 
        weight::Float64 = 1.0,
        arg_position::Union{Int, Nothing} = nothing,
        particle_support::Union{Float64, Nothing} = nothing,
        support_level::Union{Symbol, Nothing} = nothing  # :unanimous, :strong, :weak, :split
    )
        features = zeros(35)  # Expanded from 30 to 35
        
        # Original features 1-13
        if edge_type == :action_object
            features[1] = 1.0
        elseif edge_type == :object_action
            features[2] = 1.0
        elseif edge_type == :predicate_object
            features[3] = 1.0
        elseif edge_type == :object_predicate
            features[4] = 1.0
        elseif edge_type == :predicate_location
            features[5] = 1.0
        elseif edge_type == :location_predicate
            features[6] = 1.0
        elseif edge_type == :goal_object
            features[7] = 1.0
        elseif edge_type == :object_goal
            features[8] = 1.0
        elseif edge_type == :goal_location
            features[9] = 1.0
        elseif edge_type == :location_goal
            features[10] = 1.0
        end
        
        if arg_position == 1
            features[11] = 1.0
        elseif arg_position == 2
            features[12] = 1.0
        end
        
        features[13] = weight
        
        # NEW FEATURES 31-35: Particle support features
        
        # Feature 31: Raw particle support value (0-1)
        if particle_support !== nothing
            features[31] = particle_support
        end
        
        # Features 32-35: Support level categories (exactly one can be 1.0)
        if support_level == :unanimous  # >95% particles agree
            features[32] = 1.0
        elseif support_level == :strong  # 70-95% particles agree
            features[33] = 1.0
        elseif support_level == :weak  # 30-70% particles agree
            features[34] = 1.0
        elseif support_level == :split  # <30% particles agree (controversial)
            features[35] = 1.0
        end
        
        return features
    end


    # Update edge feature creation for atRock-specific edges
    # We need to expand edge features to 40 (from 35) for new atRock edge features

    function create_rocksample_edge_features_extended(
        edge_type::Symbol, 
        weight::Float64 = 1.0,
        arg_position::Union{Int, Nothing} = nothing,
        particle_support::Union{Float64, Nothing} = nothing,
        support_level::Union{Symbol, Nothing} = nothing,
        is_precondition_edge::Bool = false,
        is_at_rock_edge::Bool = false
    )
        features = zeros(40)  # Expanded from 35 to 40
        
        # Original features 1-13 (unchanged)
        if edge_type == :action_object
            features[1] = 1.0
        elseif edge_type == :object_action
            features[2] = 1.0
        elseif edge_type == :predicate_object
            features[3] = 1.0
        elseif edge_type == :object_predicate
            features[4] = 1.0
        elseif edge_type == :predicate_location
            features[5] = 1.0
        elseif edge_type == :location_predicate
            features[6] = 1.0
        elseif edge_type == :goal_object
            features[7] = 1.0
        elseif edge_type == :object_goal
            features[8] = 1.0
        elseif edge_type == :goal_location
            features[9] = 1.0
        elseif edge_type == :location_goal
            features[10] = 1.0
        end
        
        if arg_position == 1
            features[11] = 1.0
        elseif arg_position == 2
            features[12] = 1.0
        end
        
        features[13] = weight
        
        # Features 14-30: Your original specialized features (unchanged)
        
        # Features 31-35: Particle support features (unchanged)
        if particle_support !== nothing
            features[31] = particle_support
        end
        
        if support_level == :unanimous
            features[32] = 1.0
        elseif support_level == :strong
            features[33] = 1.0
        elseif support_level == :weak
            features[34] = 1.0
        elseif support_level == :split
            features[35] = 1.0
        end
        
        # NEW features 36-40 for atRock edges
        
        # Feature 36: Is this a precondition edge?
        if is_precondition_edge
            features[36] = 1.0
        end
        
        # Feature 37: Is this an atRock-related edge?
        if is_at_rock_edge
            features[37] = 1.0
        end
        
        # Feature 38: Precondition satisfaction strength (1.0 if satisfied, 0.0 otherwise)
        if is_precondition_edge && is_at_rock_edge
            features[38] = 1.0  # Precondition is satisfied
        end
        
        # Features 39-40: Reserved for future precondition types
        
        return features
    end
    
    # Helper to categorize support level
    function categorize_support(support::Float64)
        if support > 0.95
            return :unanimous
        elseif support > 0.7
            return :strong
        elseif support > 0.3
            return :weak
        else
            return :split
        end
    end
    
    # Updated bidirectional edge function
    function add_bidirectional_edge_with_support!(
        idx1::Int, 
        idx2::Int, 
        edge_type::Symbol, 
        weight::Float64 = 1.0,
        arg_position::Union{Int, Nothing} = nothing,
        particle_support::Union{Float64, Nothing} = nothing
    )
        # Determine reverse edge type
        if edge_type == :action_object
            reverse_type = :object_action
        elseif edge_type == :predicate_object
            reverse_type = :object_predicate
        elseif edge_type == :predicate_location
            reverse_type = :location_predicate
        elseif edge_type == :goal_object
            reverse_type = :object_goal
        elseif edge_type == :goal_location
            reverse_type = :location_goal
        else
            reverse_type = edge_type
        end
        
        # Categorize support if provided
        support_level = particle_support !== nothing ? categorize_support(particle_support) : nothing
        
        # Create base features with particle support
        base_features = create_rocksample_edge_features_extended(
            edge_type, weight, arg_position, particle_support, support_level
        )
        base_features_rev = create_rocksample_edge_features_extended(
            reverse_type, weight, arg_position, particle_support, support_level
        )
        
        # Ensure we still have all 35 features (base 13 + extended 17 + new 5)
        while length(base_features) < 35
            push!(base_features, 0.0)
        end
        while length(base_features_rev) < 35
            push!(base_features_rev, 0.0)
        end
        
        # Add global context features at the end (keeping positions 29-30)
        total_entropy = sum(compute_entropy(b) for b in rock_beliefs) / length(rock_beliefs)
        avg_belief = mean(rock_beliefs)
        
        base_features[29] = total_entropy
        base_features[30] = avg_belief
        base_features_rev[29] = total_entropy
        base_features_rev[30] = avg_belief
        
        # Add edges
        push!(edges, GraphEdgeWithFeatures(idx1, idx2, edge_type, weight, base_features))
        push!(edges, GraphEdgeWithFeatures(idx2, idx1, reverse_type, weight, base_features_rev))
    end
    
    # Keep the original function for backward compatibility
    function add_bidirectional_edge!(
        idx1::Int, 
        idx2::Int, 
        edge_type::Symbol, 
        weight::Float64 = 1.0,
        arg_position::Union{Int, Nothing} = nothing
    )
        add_bidirectional_edge_with_support!(idx1, idx2, edge_type, weight, arg_position, nothing)
    end
    
    predicate_instances = PredicateInstance[]
    
    for i in 1:actual_rocks
        belief_val = rock_beliefs[i]
        belief_bin = discretize_belief(belief_val)
        
        if belief_bin == :low
            push!(predicate_instances, PredicateInstance(
                :isGood, ["rock_$i"], :low, 1.0 - belief_val
            ))
        elseif belief_bin == :uncertain
            push!(predicate_instances, PredicateInstance(
                :isGood, ["rock_$i"], :uncertain, 1.0
            ))
        elseif belief_bin == :high
            push!(predicate_instances, PredicateInstance(
                :isGood, ["rock_$i"], :high, belief_val
            ))
        end
        
        if 0.25 < belief_val < 0.35 && belief_val > MIN_PARTICLE_SUPPORT
            push!(predicate_instances, PredicateInstance(
                :isGood, ["rock_$i"], :uncertain, 0.5
            ))
        elseif 0.65 < belief_val < 0.75
            push!(predicate_instances, PredicateInstance(
                :isGood, ["rock_$i"], :uncertain, 0.5
            ))
        end
    end
    
    # Find indices for action features
    entropies = [compute_entropy(b) for b in rock_beliefs]
    distances_to_rover = [compute_distance(rover_pos, rp) for rp in belief.rock_positions]
    
    highest_entropy_rock_idx = isempty(entropies) ? 0 : argmax(entropies)
    
    closest_uncertain_rock_idx = let
        min_dist = Inf
        idx = 0
        for i in 1:length(rock_beliefs)
            if 0.3 < rock_beliefs[i] < 0.7 && distances_to_rover[i] < min_dist
                min_dist = distances_to_rover[i]
                idx = i
            end
        end
        idx
    end
    
    # Create all nodes (locations, objects, predicates, actions) - same as before
    # ... [keeping all the node creation code the same] ...
    
    # 1. Create location nodes
    location_positions = Set{Tuple{Int, Int}}()
    push!(location_positions, rover_pos)
    for rock_pos in belief.rock_positions
        push!(location_positions, rock_pos)
    end
    push!(location_positions, exit_pos)
    
    location_indices = Dict{Tuple{Int, Int}, Int}()
    for loc_pos in location_positions
        norm_x = normalize ? loc_pos[1] / grid_size[1] : Float64(loc_pos[1])
        norm_y = normalize ? loc_pos[2] / grid_size[2] : Float64(loc_pos[2])
        
        loc_features = create_node_features(
            :location, nothing, nothing, nothing, true, nothing,
            (norm_x, norm_y), nothing, nothing, nothing
        )
        
        loc_name = "location_$(loc_pos[1])_$(loc_pos[2])"
        loc_node = GraphNode(:location, loc_name, loc_features, Dict())
        location_indices[loc_pos] = add_regular_node!(loc_node)
    end
    
    # 2. Create object nodes
    rover_features = create_node_features(
        :object, nothing, :rover, nothing, false, nothing,
        nothing, nothing, nothing, nothing
    )
    rover_node = GraphNode(:object, "rover", rover_features, Dict())
    rover_idx = add_regular_node!(rover_node)
    
    exit_features = create_node_features(
        :object, nothing, :exit_zone, nothing, false, nothing,
        nothing, nothing, nothing, nothing
    )
    exit_node = GraphNode(:object, "exit_zone", exit_features, Dict())
    exit_idx = add_regular_node!(exit_node)
    
    rock_indices = Dict{Int, Int}()
    for i in 1:actual_rocks
        rock_belief = rock_beliefs[i]
        rock_features = create_node_features(
            :object, nothing, :rock, nothing, false, nothing,
            nothing, rock_belief, nothing, nothing
        )
        rock_name = "rock_$i"
        rock_node = GraphNode(:object, rock_name, rock_features, Dict())
        rock_indices[i] = add_regular_node!(rock_node)
    end
    
    # 3. Create predicate instance nodes
    predicate_indices = Dict{String, Int}()
    for pred_inst in predicate_instances
        args_str = join(pred_inst.arguments, "_")
        pred_name = "$(pred_inst.predicate_type)_$(args_str)_$(pred_inst.belief_level)"
        
        pred_features = create_node_features(
            :predicate, nothing, nothing, pred_inst.predicate_type,
            false, nothing, nothing, pred_inst.particle_support,
            nothing, nothing, true, pred_inst.belief_level,
            pred_inst.particle_support
        )
        
        pred_node = GraphNode(:predicate_instance, pred_name, pred_features, Dict())
        predicate_indices[pred_name] = add_regular_node!(pred_node)
    end

    # 3b. Create atRock predicate if rover is at a rock location
    at_rock_idx = nothing
    at_rock_rock_id = nothing

    # Check if rover is at any rock's position
    for i in 1:actual_rocks
        if belief.rock_positions[i] == rover_pos
            at_rock_rock_id = i
            
            # Create atRock predicate node with NEW dedicated features
            at_rock_features = zeros(100)  # Expanding to 100 to accommodate new features
            
            # Standard predicate node type
            at_rock_features[3] = 1.0  # Is predicate node
            
            # NEW: Dedicated atRock indicators
            at_rock_features[96] = 1.0  # Is atRock predicate (NEW)
            at_rock_features[97] = 1.0  # atRock type indicator (NEW, distinct from atLocation)
            
            # Position is observable, so full certainty
            at_rock_features[22] = 1.0  # Belief probability = 1.0
            at_rock_features[23] = 0.0  # Entropy = 0.0
            
            # Discretization features
            at_rock_features[81] = 1.0  # Is predicate instance
            at_rock_features[84] = 1.0  # High belief level (certain)
            at_rock_features[85] = 1.0  # Full particle support
            
            # NEW: Which rock we're at (normalized)
            at_rock_features[98] = Float64(i) / actual_rocks
            
            # NEW: Binary indicator for precondition satisfaction
            at_rock_features[99] = 1.0  # Precondition is satisfied
            
            at_rock_node = GraphNode(:predicate_instance, "atRock_rock_$i", at_rock_features, Dict())
            at_rock_idx = add_regular_node!(at_rock_node)
            
            break  # Can only be at one rock
        end
    end
        
    # 4. Create atLocation predicates
    at_rover_features = create_node_features(
        :predicate, nothing, nothing, :atLocation, false, nothing,
        nothing, 1.0, 0.0, nothing
    )
    at_rover_pred = GraphNode(:predicate, "atLocation_rover", at_rover_features, Dict())
    at_rover_idx = add_regular_node!(at_rover_pred)
    
    add_bidirectional_edge!(at_rover_idx, rover_idx, :predicate_object, 1.0, 1)
    add_bidirectional_edge!(at_rover_idx, location_indices[rover_pos], :predicate_location, 1.0, 2)
    
    for i in 1:actual_rocks
        rock_pos = belief.rock_positions[i]
        
        at_rock_features = create_node_features(
            :predicate, nothing, nothing, :atLocation,
            false, nothing, nothing, 1.0, 0.0, nothing
        )
        
        at_rock_pred = GraphNode(:predicate, "atLocation_rock_$i", at_rock_features, Dict())
        at_rock_idx = add_regular_node!(at_rock_pred)
        
        add_bidirectional_edge!(at_rock_idx, rock_indices[i], :predicate_object, 1.0, 1)
        add_bidirectional_edge!(at_rock_idx, location_indices[rock_pos], :predicate_location, 1.0, 2)
    end
    
    at_exit_features = create_node_features(
        :predicate, nothing, nothing, :atLocation,
        false, nothing, nothing, 1.0, 0.0, nothing
    )
    at_exit_pred = GraphNode(:predicate, "atLocation_exit", at_exit_features, Dict())
    at_exit_idx = add_regular_node!(at_exit_pred)
    
    add_bidirectional_edge!(at_exit_idx, exit_idx, :predicate_object, 1.0, 1)
    add_bidirectional_edge!(at_exit_idx, location_indices[exit_pos], :predicate_location, 1.0, 2)
    
    # 5. Create action nodes
    action_indices = Dict{String, Int}()
    
    for (name, action_type) in [("north", :north), ("south", :south), 
                                ("east", :east), ("west", :west)]
        base_features = create_node_features(:action, action_type)
        features = create_enhanced_node_features(
            base_features, action_type, nothing, 
            rover_pos, belief.rock_positions, rock_beliefs, 
            grid_size, exit_pos,
            highest_entropy_rock_idx, closest_uncertain_rock_idx
        )
        action_node = GraphNode(:action, name, features, Dict())
        action_indices[name] = add_regular_node!(action_node)
    end
    
    base_features = create_node_features(:action, :sample)
    features = create_enhanced_node_features(
        base_features, :sample, nothing,
        rover_pos, belief.rock_positions, rock_beliefs,
        grid_size, exit_pos,
        highest_entropy_rock_idx, closest_uncertain_rock_idx
    )
    sample_node = GraphNode(:action, "sample", features, Dict())
    action_indices["sample"] = add_regular_node!(sample_node)
    
    for i in 1:actual_rocks
        check_name = "check_rock_$i"
        base_features = create_node_features(:action, :check)
        features = create_enhanced_node_features(
            base_features, :check, i,
            rover_pos, belief.rock_positions, rock_beliefs,
            grid_size, exit_pos,
            highest_entropy_rock_idx, closest_uncertain_rock_idx
        )
        check_node = GraphNode(:action, check_name, features, Dict())
        action_indices[check_name] = add_regular_node!(check_node)
    end
    
    # 6. Create goal node
    goal_achieved = (rover_pos == exit_pos) ? 1.0 : 0.0
    
    goal_features = create_node_features(
        :goal, nothing, nothing, nothing, false, :reach_exit,
        nothing, nothing, nothing, goal_achieved
    )
    
    goal_node = GraphNode(:goal, "reach_exit", goal_features, Dict())
    goal_idx = add_regular_node!(goal_node)
    
    add_bidirectional_edge!(goal_idx, rover_idx, :goal_object, 1.0)
    add_bidirectional_edge!(goal_idx, exit_idx, :goal_object, 1.0)
    add_bidirectional_edge!(goal_idx, location_indices[exit_pos], :goal_location, 1.0)
    
    # 7. Add action-object edges with enhanced features INCLUDING particle support
    
    # Movement actions to rover
    for action_name in ["north", "south", "east", "west"]
        base_edge_features = create_rocksample_edge_features_extended(:action_object, 1.0, nothing, 1.0, :unanimous)
        enhanced_features = copy(base_edge_features)
        
        # Ensure 35 dimensions
        while length(enhanced_features) < 35
            push!(enhanced_features, 0.0)
        end
        
        # Original movement features (19-23)
        enhanced_features[19] = 1.0
        enhanced_features[20] = action_name == "north" ? 1.0 : 0.0
        enhanced_features[21] = action_name == "south" ? 1.0 : 0.0
        enhanced_features[22] = action_name == "east" ? 1.0 : 0.0
        enhanced_features[23] = action_name == "west" ? 1.0 : 0.0
        
        # Global context
        enhanced_features[29] = sum(compute_entropy(b) for b in rock_beliefs) / length(rock_beliefs)
        enhanced_features[30] = mean(rock_beliefs)
        
        push!(edges, GraphEdgeWithFeatures(action_indices[action_name], rover_idx, 
                                        :action_object, 1.0, enhanced_features))
        
        base_edge_features_rev = create_rocksample_edge_features_extended(:object_action, 1.0, nothing, 1.0, :unanimous)
        enhanced_features_rev = copy(base_edge_features_rev)
        while length(enhanced_features_rev) < 35
            push!(enhanced_features_rev, 0.0)
        end
        enhanced_features_rev[19:23] = enhanced_features[19:23]
        enhanced_features_rev[29:30] = enhanced_features[29:30]
        
        push!(edges, GraphEdgeWithFeatures(rover_idx, action_indices[action_name],
                                        :object_action, 1.0, enhanced_features_rev))
    end
    
    # Sample action edges
    base_edge_features = create_rocksample_edge_features_extended(:action_object, 1.0, nothing, 1.0, :unanimous)
    enhanced_features = copy(base_edge_features)
    while length(enhanced_features) < 35
        push!(enhanced_features, 0.0)
    end
    enhanced_features[24] = 1.0
    enhanced_features[29] = sum(compute_entropy(b) for b in rock_beliefs) / length(rock_beliefs)
    enhanced_features[30] = mean(rock_beliefs)
    
    push!(edges, GraphEdgeWithFeatures(action_indices["sample"], rover_idx,
                                    :action_object, 1.0, enhanced_features))
    
    base_edge_features_rev = create_rocksample_edge_features_extended(:object_action, 1.0, nothing, 1.0, :unanimous)
    enhanced_features_rev = copy(base_edge_features_rev)
    while length(enhanced_features_rev) < 35
        push!(enhanced_features_rev, 0.0)
    end
    enhanced_features_rev[24] = 1.0
    enhanced_features_rev[29:30] = enhanced_features[29:30]
    
    push!(edges, GraphEdgeWithFeatures(rover_idx, action_indices["sample"],
                                  :object_action, 1.0, enhanced_features_rev))
    
    # Sample to rocks at position
    for i in 1:actual_rocks
        if belief.rock_positions[i] == rover_pos
            # Here the support is 1.0 (deterministic that we can sample if at location)
            base_edge_features = create_rocksample_edge_features_extended(:action_object, 1.0, nothing, 1.0, :unanimous)
            enhanced_features = copy(base_edge_features)
            while length(enhanced_features) < 35
                push!(enhanced_features, 0.0)
            end
            
            enhanced_features[19] = 1.0
            enhanced_features[20] = rock_beliefs[i]
            enhanced_features[21] = rock_beliefs[i] > 0.5 ? rock_beliefs[i] : -(1-rock_beliefs[i])
            enhanced_features[22] = Float64(i) / actual_rocks
            enhanced_features[29] = sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks
            enhanced_features[30] = mean(rock_beliefs)
            
            push!(edges, GraphEdgeWithFeatures(action_indices["sample"], rock_indices[i],
                                            :action_object, 1.0, enhanced_features))
            
            base_edge_features_rev = create_rocksample_edge_features_extended(:object_action, 1.0, nothing, 1.0, :unanimous)
            enhanced_features_rev = copy(base_edge_features_rev)
            while length(enhanced_features_rev) < 35
                push!(enhanced_features_rev, 0.0)
            end
            enhanced_features_rev[19:22] = enhanced_features[19:22]
            enhanced_features_rev[29:30] = enhanced_features[29:30]
            
            push!(edges, GraphEdgeWithFeatures(rock_indices[i], action_indices["sample"],
                                            :object_action, 1.0, enhanced_features_rev))
        end
    end
    
    # Check actions with observation accuracy as particle support
    for i in 1:actual_rocks
        check_name = "check_rock_$i"
        dist = compute_distance(rover_pos, belief.rock_positions[i])
        observation_accuracy = exp(-0.2 * dist)
        # Categorize observation accuracy as support level
        accuracy_level = categorize_support(observation_accuracy)
        
        # Edge from CHECK to ROCK with particle support features
        base_edge_features = create_rocksample_edge_features_extended(
            :action_object, observation_accuracy, 1, observation_accuracy, accuracy_level
        )
        enhanced_features_rock = copy(base_edge_features)
        while length(enhanced_features_rock) < 35
            push!(enhanced_features_rock, 0.0)
        end
        
        # Original check-rock features (14-23)
        enhanced_features_rock[14] = exp(-0.2 * dist)
        enhanced_features_rock[15] = rock_beliefs[i]
        enhanced_features_rock[16] = compute_entropy(rock_beliefs[i])
        enhanced_features_rock[17] = Float64(i) / actual_rocks
        enhanced_features_rock[18] = 1.0 / (1.0 + dist)
        enhanced_features_rock[19] = (i == highest_entropy_rock_idx) ? 1.0 : 0.0
        enhanced_features_rock[20] = (i == closest_uncertain_rock_idx) ? 1.0 : 0.0
        
        all_info_gains = [compute_entropy(rock_beliefs[j]) * exp(-0.2 * compute_distance(rover_pos, belief.rock_positions[j])) 
                        for j in 1:actual_rocks]
        my_info_gain = enhanced_features_rock[16] * enhanced_features_rock[14]
        enhanced_features_rock[21] = my_info_gain / (maximum(all_info_gains) + 1e-8)
        enhanced_features_rock[22] = my_info_gain > median(all_info_gains) ? 1.0 : 0.0
        enhanced_features_rock[23] = 1.0
        
        enhanced_features_rock[29] = sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks
        enhanced_features_rock[30] = mean(rock_beliefs)
        
        push!(edges, GraphEdgeWithFeatures(action_indices[check_name], rock_indices[i],
                                        :action_object, observation_accuracy, enhanced_features_rock))
        
        # Reverse edge
        base_edge_features_rev = create_rocksample_edge_features_extended(
            :object_action, observation_accuracy, 1, observation_accuracy, accuracy_level
        )
        enhanced_features_rock_rev = copy(base_edge_features_rev)
        while length(enhanced_features_rock_rev) < 35
            push!(enhanced_features_rock_rev, 0.0)
        end
        enhanced_features_rock_rev[14:23] = enhanced_features_rock[14:23]
        enhanced_features_rock_rev[29:30] = enhanced_features_rock[29:30]
        
        push!(edges, GraphEdgeWithFeatures(rock_indices[i], action_indices[check_name],
                                        :object_action, observation_accuracy, enhanced_features_rock_rev))
        
        # Edge from CHECK to ROVER
        base_edge_features_rover = create_rocksample_edge_features_extended(
            :action_object, 1.0, 0, 1.0, :unanimous
        )
        enhanced_features_rover = copy(base_edge_features_rover)
        while length(enhanced_features_rover) < 35
            push!(enhanced_features_rover, 0.0)
        end
        
        enhanced_features_rover[24] = exp(-0.2 * dist)
        enhanced_features_rover[25] = Float64(i) / actual_rocks
        enhanced_features_rover[26] = 1.0
        enhanced_features_rover[29] = sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks
        enhanced_features_rover[30] = mean(rock_beliefs)
        
        push!(edges, GraphEdgeWithFeatures(action_indices[check_name], rover_idx,
                                        :action_object, 1.0, enhanced_features_rover))
        
        base_edge_features_rover_rev = create_rocksample_edge_features_extended(
            :object_action, 1.0, 0, 1.0, :unanimous
        )
        enhanced_features_rover_rev = copy(base_edge_features_rover_rev)
        while length(enhanced_features_rover_rev) < 35
            push!(enhanced_features_rover_rev, 0.0)
        end
        enhanced_features_rover_rev[24:26] = enhanced_features_rover[24:26]
        enhanced_features_rover_rev[29:30] = enhanced_features_rover[29:30]
        
        push!(edges, GraphEdgeWithFeatures(rover_idx, action_indices[check_name],
                                        :object_action, 1.0, enhanced_features_rover_rev))
    end
    
    # 8. Connect predicate instances to rocks WITH particle support
    for pred_inst in predicate_instances
        args_str = join(pred_inst.arguments, "_")
        pred_name = "$(pred_inst.predicate_type)_$(args_str)_$(pred_inst.belief_level)"
        pred_idx = predicate_indices[pred_name]
        
        if pred_inst.predicate_type == :isGood && length(pred_inst.arguments) == 1
            rock_match = match(r"rock_(\d+)", pred_inst.arguments[1])
            if rock_match !== nothing
                rock_id = parse(Int, rock_match.captures[1])
                rock_idx = rock_indices[rock_id]
                
                # Use particle support in the edge
                support_level = categorize_support(pred_inst.particle_support)
                
                base_edge_features = create_rocksample_edge_features_extended(
                    :predicate_object, pred_inst.particle_support, nothing,
                    pred_inst.particle_support, support_level
                )
                enhanced_features = copy(base_edge_features)
                while length(enhanced_features) < 35
                    push!(enhanced_features, 0.0)
                end
                enhanced_features[29] = sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks
                enhanced_features[30] = mean(rock_beliefs)
                
                push!(edges, GraphEdgeWithFeatures(pred_idx, rock_idx,
                                                :predicate_object, pred_inst.particle_support, enhanced_features))
                
                base_edge_features_rev = create_rocksample_edge_features_extended(
                    :object_predicate, pred_inst.particle_support, nothing,
                    pred_inst.particle_support, support_level
                )
                enhanced_features_rev = copy(base_edge_features_rev)
                while length(enhanced_features_rev) < 35
                    push!(enhanced_features_rev, 0.0)
                end
                enhanced_features_rev[29:30] = enhanced_features[29:30]
                
                push!(edges, GraphEdgeWithFeatures(rock_idx, pred_idx,
                                                :object_predicate, pred_inst.particle_support, enhanced_features_rev))
            end
        end
    end
    
    # 9. Connect check actions to predicate instances WITH information value as support
    for i in 1:actual_rocks
        check_name = "check_rock_$i"
        
        for pred_inst in predicate_instances
            if pred_inst.predicate_type == :isGood && 
               length(pred_inst.arguments) == 1 && 
               pred_inst.arguments[1] == "rock_$i"
                
                args_str = join(pred_inst.arguments, "_")
                pred_name = "$(pred_inst.predicate_type)_$(args_str)_$(pred_inst.belief_level)"
                pred_idx = predicate_indices[pred_name]
                
                dist = compute_distance(rover_pos, belief.rock_positions[i])
                observation_accuracy = exp(-0.2 * dist)
                information_value = compute_entropy(rock_beliefs[i]) * observation_accuracy
                info_level = categorize_support(information_value)
                
                base_edge_features = create_rocksample_edge_features_extended(
                    :action_object, information_value, nothing,
                    information_value, info_level
                )
                enhanced_features = copy(base_edge_features)
                while length(enhanced_features) < 35
                    push!(enhanced_features, 0.0)
                end
                enhanced_features[27] = 1.0  # Action-to-predicate indicator
                enhanced_features[28] = information_value
                enhanced_features[29] = sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks
                enhanced_features[30] = mean(rock_beliefs)
                
                push!(edges, GraphEdgeWithFeatures(action_indices[check_name], pred_idx,
                                                :action_predicate, information_value, enhanced_features))
                
                base_edge_features_rev = create_rocksample_edge_features_extended(
                    :predicate_object, information_value, nothing,
                    information_value, info_level
                )
                enhanced_features_rev = copy(base_edge_features_rev)
                while length(enhanced_features_rev) < 35
                    push!(enhanced_features_rev, 0.0)
                end
                enhanced_features_rev[27:30] = enhanced_features[27:30]
                
                push!(edges, GraphEdgeWithFeatures(pred_idx, action_indices[check_name],
                                                :predicate_action, information_value, enhanced_features_rev))
            end
        end
    end

    # Now add the edges for atRock predicate
    if at_rock_idx !== nothing && at_rock_rock_id !== nothing
        # Connect atRock predicate to the rover with NEW edge features
        support_level = :unanimous
        
        base_edge_features = create_rocksample_edge_features_extended(
            :predicate_object, 1.0, 1, 1.0, support_level, false, true  # is_at_rock_edge = true
        )
        enhanced_features = copy(base_edge_features)
        enhanced_features[29] = sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks
        enhanced_features[30] = mean(rock_beliefs)
        
        push!(edges, GraphEdgeWithFeatures(at_rock_idx, rover_idx,
                                        :predicate_object, 1.0, enhanced_features))
        
        base_edge_features_rev = create_rocksample_edge_features_extended(
            :object_predicate, 1.0, 1, 1.0, support_level, false, true
        )
        enhanced_features_rev = copy(base_edge_features_rev)
        enhanced_features_rev[29:30] = enhanced_features[29:30]
        
        push!(edges, GraphEdgeWithFeatures(rover_idx, at_rock_idx,
                                        :object_predicate, 1.0, enhanced_features_rev))
        
        # Connect atRock predicate to the specific rock
        base_edge_features = create_rocksample_edge_features_extended(
            :predicate_object, 1.0, 2, 1.0, support_level, false, true
        )
        enhanced_features = copy(base_edge_features)
        enhanced_features[29:30] = [sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks, mean(rock_beliefs)]
        
        push!(edges, GraphEdgeWithFeatures(at_rock_idx, rock_indices[at_rock_rock_id],
                                        :predicate_object, 1.0, enhanced_features))
        
        base_edge_features_rev = create_rocksample_edge_features_extended(
            :object_predicate, 1.0, 2, 1.0, support_level, false, true
        )
        enhanced_features_rev = copy(base_edge_features_rev)
        enhanced_features_rev[29:30] = enhanced_features[29:30]
        
        push!(edges, GraphEdgeWithFeatures(rock_indices[at_rock_rock_id], at_rock_idx,
                                        :object_predicate, 1.0, enhanced_features_rev))
        
        # CRITICAL: Connect sample action to atRock predicate with PRECONDITION edge features
        base_edge_features = create_rocksample_edge_features_extended(
            :action_object, 1.0, nothing, 1.0, :unanimous, 
            true,  # is_precondition_edge = true
            true   # is_at_rock_edge = true
        )
        enhanced_features = copy(base_edge_features)
        enhanced_features[29:30] = [sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks, mean(rock_beliefs)]
        
        push!(edges, GraphEdgeWithFeatures(action_indices["sample"], at_rock_idx,
                                        :action_predicate, 1.0, enhanced_features))
        
        base_edge_features_rev = create_rocksample_edge_features_extended(
            :predicate_object, 1.0, nothing, 1.0, :unanimous,
            true,  # is_precondition_edge = true
            true   # is_at_rock_edge = true
        )
        enhanced_features_rev = copy(base_edge_features_rev)
        enhanced_features_rev[29:30] = enhanced_features[29:30]
        
        push!(edges, GraphEdgeWithFeatures(at_rock_idx, action_indices["sample"],
                                        :predicate_action, 1.0, enhanced_features_rev))
    end
        
    # 10. Create global node with all features
    global_features = zeros(100)
    global_features[1] = Float64(grid_size[1]) / 20.0
    global_features[2] = Float64(grid_size[2]) / 20.0
    global_features[3] = Float64(actual_rocks) / 10.0
    global_features[4] = sum(compute_entropy(b) for b in rock_beliefs) / actual_rocks
    
    rocks_cleared = sum(b < 0.1 for b in rock_beliefs)
    global_features[5] = rocks_cleared / actual_rocks
    
    potential_value = sum(rock_beliefs)
    global_features[6] = potential_value / actual_rocks
    
    dist_to_nearest_uncertain = isempty(distances_to_rover) ? grid_size[1] : 
        minimum([d for (i, d) in enumerate(distances_to_rover) if 0.3 < rock_beliefs[i] < 0.7], 
                init=grid_size[1])
    global_features[7] = exp(-0.2 * dist_to_nearest_uncertain)
    
    # New global features for discretization
    global_features[86] = length(predicate_instances) / max(1, actual_rocks * 3)
    global_features[87] = sum(p.belief_level == :uncertain for p in predicate_instances) / max(1, length(predicate_instances))
    global_features[88] = sum(p.belief_level == :high for p in predicate_instances) / max(1, length(predicate_instances))
    global_features[89] = sum(p.belief_level == :low for p in predicate_instances) / max(1, length(predicate_instances))
    
    # Particle support distribution features
    if !isempty(predicate_instances)
        support_values = [p.particle_support for p in predicate_instances]
        global_features[90] = mean(support_values)
        global_features[91] = std(support_values)
        global_features[92] = minimum(support_values)
        global_features[93] = maximum(support_values)
        global_features[94] = sum(s > 0.7 for s in support_values) / length(support_values)  # Fraction with strong support
        global_features[95] = sum(s < 0.3 for s in support_values) / length(support_values)  # Fraction with weak support
    end

    global_features[100] = at_rock_idx !== nothing ? 1.0 : 0.0  # Is rover at any rock location?

    
    global_node = GraphNode(
        :global,
        "global",
        global_features,
        Dict()
    )
    
    metadata = Dict{Symbol, Any}(
        :num_particles => length(belief.particles),
        :grid_size => grid_size,
        :num_rocks => actual_rocks,
        :rover_position => rover_pos,
        :normalized => normalize,
        :num_predicate_instances => length(predicate_instances),
        :belief_discretization => BELIEF_THRESHOLDS,
        :min_particle_support => MIN_PARTICLE_SUPPORT
    )
    
    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end
        
        

# Use the normalized version by default
const rocksample_graph_converter = rocksample_graph_converter_normalized

function get_heuristic_function(pomdp::RockSamplePOMDP)
    function rocksample_heuristic(bmdp, b, d)
        particles = ParticleFilters.particles(b)
        if isempty(particles)
            return 0.0
        end
        
        # Extract grid dimensions from rock positions (they're within the grid)
        # The exit is always at the right edge
        max_x = maximum(rock_pos[1] for rock_pos in pomdp.rocks_positions)
        grid_width = max_x + 1  # Assuming grid goes from 1 to n
        
        total_value = 0.0
        for s in particles
            # Distance to exit (right edge)
            dist_to_exit = grid_width - s.pos[1]
            
            # Count good rocks remaining
            good_rocks = sum(s.rocks .== :good)
            
            # Heuristic value
            value = good_rocks * 20.0 - dist_to_exit * 0.5
            total_value += value
        end
        
        return total_value / length(particles)
    end
    return rocksample_heuristic
end

# Debug heuristic to see what's being called
function debug_heuristic(bmdp_inner, b, d)
    particles = ParticleFilters.particles(b)
    if !isempty(particles)
        s = particles[1]
        good_rocks = sum(s.rocks .== :good)
        println("Heuristic called: pos=$(s.pos), good_rocks=$good_rocks, depth=$d")
    end
    
    # Simple heuristic
    if isempty(particles)
        return 0.0
    end
    
    total = 0.0
    for s in particles
        # Very simple: reward good rocks and x position
        value = sum(s.rocks .== :good) * 10.0 + s.pos[1] * 1.0
        total += value
    end
    return total / length(particles)
end

# Add this to see if MCTS ever reaches a terminal state
function test_random_rollout(pomdp, s, max_steps=30)
    total_reward = 0.0
    
    for i in 1:max_steps
        a = rand(actions(pomdp))
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        
        println("Step $i: action=$a, reward=$r, pos=$(sp.pos)")
        total_reward += r
        
        if isterminal(pomdp, sp)
            println("Reached terminal! Total reward: $total_reward")
            return total_reward
        end
        
        s = sp
    end
    
    println("Max steps reached. Total reward: $total_reward")
    return total_reward
end


function rocksample_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    #println(" type of bmdp : ", typeof(bmdp))
    #println("Type of pomdp ", typeof(pomdp))
    #exit()
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return 0.0
    end
    
    # Simple rollout from a random particle
    s = rand(particles)
    value = 0.0
    discount = 1.0
    
    for step in 1:min(d, 30)
        # Simple policy: move east if no good rocks, otherwise sample if on a rock
        a = if sum(s.rocks) == 0
            3  # Move east toward exit
        elseif any(s.pos == pomdp.rocks_positions[i] && s.rocks[i] for i in 1:length(s.rocks))
            1  # Sample if on a good rock
        else
            rand([2, 3, 4, 5])  # Move randomly
        end
        
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        value += discount * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        #discount *= discount(pomdp)
        discount *= 0.95  # Fixed discount for rollout
    end
    
    #println("Rollout value: $value")
    return value
end

function rocksample_default_action(bmdp, b)
    pomdp = bmdp.pomdp
    #println(" type of bmdp : ", typeof(bmdp))
    #println("Type of pomdp ", typeof(pomdp))
    #exit()
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return rand(actions(bmdp))
    end
    
    # Use weighted voting across particles
    action_scores = Dict(a => 0.0 for a in actions(bmdp))
    
    for s in particles
        # Prioritize checking rocks we're uncertain about
        for (i, rock_pos) in enumerate(pomdp.rocks_positions)
            if s.rocks[i] == :good  # If we believe it's good
                dist = norm(s.pos - rock_pos)
                check_action = Symbol("check_$i")
                if check_action in keys(action_scores)
                    action_scores[check_action] += 1.0 / (dist + 1.0)
                end
            end
        end
        
        # Always give some weight to moving east
        action_scores[3] += 0.5  # East action
        
        # If on a good rock, heavily weight sampling
        for (i, rock_pos) in enumerate(pomdp.rocks_positions)
            if s.pos == rock_pos && s.rocks[i] == :good
                action_scores[1] += 10.0  # Sample action
            end
        end
    end
    
    # Return action with highest score
    return argmax(action_scores)
end

# ============================================================================
# RockSample Domain Implementations
# ============================================================================

function _run_episode_with_mcts_impl(pomdp::RockSamplePOMDP, mcts_policy, updater, b0, s0, max_steps, debug::Bool)
    b = b0
    s = s0
    total_reward = 0.0
    γ = discount(pomdp)
    n_actions = 0
    rocks_sampled = 0
    
    if debug
        println("\n" * "="^60)
        println("MCTS EPISODE - RockSample")
        println("="^60)
        println("Starting state: pos=$(s.pos), rocks=$(s.rocks)")
        println("Rock positions: ", pomdp.rocks_positions)
        println("Action method: ", @which action(mcts_policy, b))
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        a = action(mcts_policy, b)
        
        sp = rand(transition(pomdp, s, a))
        o = rand(observation(pomdp, a, sp))
        r = reward(pomdp, s, a, sp)
        
        total_reward += γ^t * r
        n_actions += 1
        
        if debug && r != 0
            if r > 0
                if isterminal(pomdp, sp)
                    println("Step $t: EXIT - Reward: $r at position $(s.pos)")
                else
                    rocks_sampled += 1
                    println("Step $t: SAMPLED GOOD ROCK - Reward: $r at position $(s.pos)")
                end
            else
                println("Step $t: PENALTY - Reward: $r (bad rock or invalid sample)")
            end
        end
        
        if isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            if debug
                println("\n" * "="^60)
                println("EPISODE COMPLETE")
                println("  Rocks sampled: $rocks_sampled")
                println("  Total reward: $total_reward")
                println("  Actions taken: $n_actions")
                println("  Success: $accuracy")
                println("="^60 * "\n")
            end
            return total_reward, accuracy, n_actions
        end
        
        bp = update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    if debug
        println("Max steps reached without termination")
    end
    
    return total_reward, false, n_actions
end

function _run_raw_value_episode_gnn_impl(pomdp::RockSamplePOMDP, model, graph_converter::Function,
                                        updater, b0, s0, max_steps::Int,
                                        override_model_train_mode::Union{Nothing, String},
                                        n_obs::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    rocks_sampled = 0
    
    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end
    
    can_compute_value = effective_train_mode != "policy_only"
    
    if debug
        println("\n" * "="^60)
        println("RAW VALUE EPISODE - RockSample")
        println("="^60)
        println("Starting state: pos=$(s0.pos), rocks=$(s0.rocks)")
        println("Rock positions: ", pomdp.rocks_positions)
        println("Model mode: $effective_train_mode")
        println("Can compute value: $can_compute_value")
        println("Observations per action: $n_obs")
        println("="^60 * "\n")
    end
    
    for t in 0:(max_steps-1)
        if can_compute_value
            if debug
                println("\n--- Step $t ---")
                println("Current: pos=$(s.pos), rocks=$(s.rocks)")
            end
            
            start_time = time()
            a = select_greedy_action_by_value_gnn(pomdp, model, graph_converter, b, updater,
                                                 effective_train_mode, n_obs)
            computation_time = time() - start_time
            
            if debug
                println("Selected action: $a ($(round(computation_time, digits=3))s)")
            end
        else
            a = rand(POMDPs.actions(pomdp))
            if debug
                println("Step $t: Random action = $a")
            end
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if debug && r != 0
            if r > 0
                if POMDPs.isterminal(pomdp, sp)
                    println("  Result: EXIT reward = $r")
                else
                    rocks_sampled += 1
                    println("  Result: GOOD ROCK SAMPLED! Reward = $r")
                end
            else
                println("  Result: PENALTY! Reward = $r")
            end
        end
        
        if POMDPs.isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            
            if debug
                println("\n" * "="^60)
                println("EPISODE SUMMARY")
                println("  Rocks sampled: $rocks_sampled")
                println("  Total reward: $total_reward")
                println("  Total actions: $n_actions")
                println("  Success: $accuracy")
                println("="^60 * "\n")
            end
            
            return total_reward, accuracy, n_actions
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    if debug
        println("\nEpisode ended (max steps). Reward: $total_reward")
    end
    
    return total_reward, false, n_actions
end

function _run_raw_policy_episode_impl(pomdp::RockSamplePOMDP, model, graph_converter::Function,
                                     updater, b0, s0, max_steps::Int, debug::Bool)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    rocks_sampled = 0
    
    capabilities = check_model_capabilities(model)
    
    if debug
        println("\n" * "="^60)
        println("RAW POLICY EPISODE - RockSample")
        println("="^60)
        println("Starting state: pos=$(s0.pos), rocks=$(s0.rocks)")
        println("Rock positions: ", pomdp.rocks_positions)
        println("Can compute policy: $(capabilities.can_compute_policy)")
        println("="^60 * "\n")
    end
    
    if !capabilities.can_compute_policy
        @warn "Model cannot compute policy, using random policy"
    end
    
    for t in 0:(max_steps-1)
        if capabilities.can_compute_policy
            policy_probs = GammaZeroEvaluation.gnn_policy_lookup(model, graph_converter, b, pomdp)
            action_space = POMDPs.actions(pomdp)
            a = action_space[sample(1:length(action_space), Weights(policy_probs))]
            
            if debug
                println("Step $t: pos=$(s.pos), action=$a")
            end
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        if debug && r != 0
            if r > 0
                if POMDPs.isterminal(pomdp, sp)
                    println("  EXIT reward: $r")
                else
                    rocks_sampled += 1
                    println("  SAMPLING reward: $r")
                end
            else
                println("  Penalty: $r")
            end
        end
        
        if POMDPs.isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            if debug
                println("\nEpisode complete: $rocks_sampled rocks sampled, reward=$total_reward")
            end
            return total_reward, accuracy, n_actions
        end
        
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    return total_reward, false, n_actions
end