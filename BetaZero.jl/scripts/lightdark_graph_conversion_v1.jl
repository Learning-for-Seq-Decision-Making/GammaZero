using Random
using StatsBase
using GNNGraphs

# Structure definitions for the graph
struct GraphNode
    node_type::Symbol  # :object, :action, :predicate
    name::String
    features::Vector{Float64}
    properties::Dict{Symbol, Any}
end
struct GraphEdge
    source::Int  # Index into nodes array
    target::Int  # Index into nodes array
    edge_type::Symbol
    weight::Float64
end
struct BeliefGraph
    nodes::Vector{GraphNode}
    edges::Vector{GraphEdge}
    node_index::Dict{String, Int}  # Map node names to indices
end
# LightDark specific structures
struct LightDarkBeliefParticle
    position::Float64
    weight::Float64
end
struct LightDarkBelief
    particles::Vector{LightDarkBeliefParticle}
end

# Updated BeliefGraph struct to handle heterogeneous nodes
struct HeteroBeliefGraph
    regular_nodes::Vector{GraphNode}
    global_node::GraphNode
    edges::Vector{GraphEdge}  # Only edges between regular nodes
    node_index::Dict{String, Int}  # Map node names to indices within regular_nodes
    metadata::Dict{Symbol, Any}
end

function lightdark_belief_to_hetero_graph(
    belief::LightDarkBelief, 
    k::Int=20,
    position_discretization::Float64=1.0,
    position_range::Tuple{Float64, Float64}=(-10.0, 10.0),
    include_action_predicate_edges::Bool=false
)
    regular_nodes = GraphNode[]
    edges = GraphEdge[]
    node_index = Dict{String, Int}()
    
    # Helper function to create homogeneous node features (17 dimensions)
    function create_node_features(
        node_type::Symbol,
        action_features::Vector{Float64},
        object_features::Vector{Float64},
        predicate_features::Vector{Float64}
    )
        # First 3 features: node type indicators (within regular nodes)
        type_indicators = zeros(3)
        if node_type == :action
            type_indicators[1] = 1.0
        elseif node_type == :object
            type_indicators[2] = 1.0
        elseif node_type == :predicate
            type_indicators[3] = 1.0
        end
        
        # Concatenate all features: [type_indicators(3), action(4), object(4), predicate(5)]
        # Total: 16 features
        return vcat(type_indicators, action_features, object_features, predicate_features)
    end

    
    # Helper function to add regular node
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end
    
    # 1. Sample k particles using weighted sampling
    weights = [p.weight for p in belief.particles]
    sampled_indices = sample(1:length(belief.particles), Weights(weights), k, replace=true)
    sampled_particles = belief.particles[sampled_indices]
    
    # 2. Create object nodes
    # Agent node
    agent_features = create_node_features(
        :object,
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0]
    )
    agent_node = GraphNode(
        :object,
        "agent",
        agent_features,
        Dict(:object_type => :agent)
    )
    agent_idx = add_regular_node!(agent_node)
    
    # Goal node
    goal_features = create_node_features(
        :object,
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0]
    )
    goal_node = GraphNode(
        :object,
        "goal",
        goal_features,
        Dict(:object_type => :goal, :position => 0.0)
    )
    goal_idx = add_regular_node!(goal_node)
    
    # Location nodes
    location_indices = Dict{Float64, Int}()
    for pos in position_range[1]:position_discretization:position_range[2]
        loc_name = "loc$(pos)"
        loc_features = create_node_features(
            :object,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, pos/position_range[2]],
            [0.0, 0.0, 0.0, 0.0, 0.0]
        )
        loc_node = GraphNode(
            :object,
            loc_name,
            loc_features,
            Dict(:object_type => :location, :position => pos)
        )
        location_indices[pos] = add_regular_node!(loc_node)
    end
    
    # 3. Create action nodes
    action_names = ["move_left", "stop", "move_right"]
    action_values = [-1.0, 0.0, 1.0]
    action_indices = Dict{String, Int}()
    
    for (name, val) in zip(action_names, action_values)
        action_features_vec = zeros(4)
        if name == "move_left"
            action_features_vec[1] = 1.0
        elseif name == "stop"
            action_features_vec[2] = 1.0
        elseif name == "move_right"
            action_features_vec[3] = 1.0
        end
        action_features_vec[4] = val
        
        features = create_node_features(
            :action,
            action_features_vec,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0]
        )
        
        action_node = GraphNode(
            :action,
            name,
            features,
            Dict(:action_type => name, :value => val)
        )
        action_indices[name] = add_regular_node!(action_node)
    end
    
    # 4. Create predicate nodes
    location_counts = Dict{Float64, Int}()
    for particle in sampled_particles
        disc_pos = round(particle.position / position_discretization) * position_discretization
        disc_pos = clamp(disc_pos, position_range[1], position_range[2])
        location_counts[disc_pos] = get(location_counts, disc_pos, 0) + 1
    end
    
    predicate_indices = Dict{String, Int}()
    for (loc, count) in location_counts
        prob = count / k
        pred_name = "atLocation_agent_$(loc)"
        entropy_contrib = prob > 0 ? -prob * log(prob) : 0.0
        
        features = create_node_features(
            :predicate,
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, prob, entropy_contrib]
        )
        
        pred_node = GraphNode(
            :predicate,
            pred_name,
            features,
            Dict(:predicate_type => :atLocation, 
                 :probability => prob,
                 :arguments => ["agent", "loc$(loc)"])
        )
        pred_idx = add_regular_node!(pred_node)
        predicate_indices[pred_name] = pred_idx
        
        # Add edges between regular nodes only
        push!(edges, GraphEdge(pred_idx, agent_idx, :predicate_object, prob))
        if haskey(location_indices, loc)
            push!(edges, GraphEdge(pred_idx, location_indices[loc], :predicate_object, prob))
        end
    end
    
    # 5. Add goal-related predicates
    goal_tolerance = 1.0
    near_goal_count = count(p -> abs(p.position) <= goal_tolerance, sampled_particles)
    near_goal_prob = near_goal_count / k
    entropy_contrib = near_goal_prob > 0 ? -near_goal_prob * log(near_goal_prob) : 0.0
    
    near_goal_features = create_node_features(
        :predicate,
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, near_goal_prob, entropy_contrib]
    )
    
    near_goal_pred = GraphNode(
        :predicate,
        "nearGoal_agent",
        near_goal_features,
        Dict(:predicate_type => :nearGoal, 
             :probability => near_goal_prob,
             :arguments => ["agent"])
    )
    near_goal_idx = add_regular_node!(near_goal_pred)
    push!(edges, GraphEdge(near_goal_idx, agent_idx, :predicate_object, near_goal_prob))
    push!(edges, GraphEdge(near_goal_idx, goal_idx, :predicate_object, near_goal_prob))
    
    # 6. Add light region predicates
    light_position = 5.0
    light_threshold = 2.0
    in_light_count = count(p -> abs(p.position - light_position) <= light_threshold, sampled_particles)
    in_light_prob = in_light_count / k
    entropy_contrib = in_light_prob > 0 ? -in_light_prob * log(in_light_prob) : 0.0
    
    in_light_features = create_node_features(
        :predicate,
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, in_light_prob, entropy_contrib]
    )
    
    in_light_pred = GraphNode(
        :predicate,
        "inLightRegion_agent",
        in_light_features,
        Dict(:predicate_type => :inLightRegion,
             :probability => in_light_prob,
             :arguments => ["agent"])
    )
    in_light_idx = add_regular_node!(in_light_pred)
    push!(edges, GraphEdge(in_light_idx, agent_idx, :predicate_object, in_light_prob))
    
    # 7. Add action-object edges
    for (action_name, action_idx) in action_indices
        push!(edges, GraphEdge(action_idx, agent_idx, :action_object, 1.0))
        if action_name == "stop"
            push!(edges, GraphEdge(action_idx, goal_idx, :action_object, 1.0))
        end
    end
    
    # 8. Optionally add action-predicate edges
    if include_action_predicate_edges
        for (action_name, action_idx) in action_indices
            for (pred_name, pred_idx) in predicate_indices
                if action_name != "stop"
                    push!(edges, GraphEdge(action_idx, pred_idx, :action_predicate, 0.5))
                end
            end
            push!(edges, GraphEdge(action_idx, near_goal_idx, :action_predicate, 0.3))
            if action_name != "stop"
                push!(edges, GraphEdge(action_idx, in_light_idx, :action_predicate, 0.3))
            end
        end
    end
    
    # 9. Create global node (with same feature dimension as regular nodes)
    global_features = zeros(16)  # All zeros for global node
    global_node = GraphNode(
        :global,
        "global",
        global_features,
        Dict(:node_type => :global, :is_aggregator => true)
    )
    
    # Create metadata
    metadata = Dict{Symbol, Any}(
        :num_particles => k,
        :position_range => position_range,
        :discretization => position_discretization
    )
    
    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

# Setter functions
function set_node_features!(g::GNNHeteroGraph, node_type::Symbol; kwargs...)
    for (feature_name, feature_values) in kwargs
        g.ndata[node_type][feature_name] = feature_values
    end
    return g
end

function set_edge_features!(g::GNNHeteroGraph, edge_type::Tuple{Symbol,Symbol,Symbol}; kwargs...)
    for (feature_name, feature_values) in kwargs
        g.edata[edge_type][feature_name] = feature_values
    end
    return g
end

function create_edge_features(edge_type::Symbol, weight::Float64)
    features = zeros(4)
    if edge_type == :predicate_object
        features[1] = 1.0
    elseif edge_type == :action_object
        features[2] = 1.0
    elseif edge_type == :action_predicate
        features[3] = 1.0
    end
    features[4] = weight
    return features
end

function hetero_belief_graph_to_gnn_explicit(graph::HeteroBeliefGraph)
    n_regular = length(graph.regular_nodes)
    
    # Create edge list and 4D edge features
    src = Int[]
    dst = Int[]
    edge_feature_vectors = []
    
    for edge in graph.edges
        push!(src, edge.source)
        push!(dst, edge.target)
        # Create 4-feature vector for each edge
        push!(edge_feature_vectors, create_edge_features(edge.edge_type, edge.weight))
    end
    
    # Convert edge features to matrix (4 × n_edges)
    edge_feature_matrix = length(edge_feature_vectors) > 0 ? 
                          Float32.(hcat(edge_feature_vectors...)) : 
                          zeros(Float32, 4, 0)
    
    # Create feature matrices
    regular_features = hcat([Float32.(node.features) for node in graph.regular_nodes]...)
    global_features = reshape(Float32.(graph.global_node.features), :, 1)
    
    # Build heterograph
    edge_data = (src, dst)
    
    g = GNNHeteroGraph(
        (:regular, :connects, :regular) => edge_data,
        (:global, :self, :global) => ([1], [1])  # Dummy self-loop to register global node
    )
    
    # Set node data
    g.ndata[:regular] = DataStore(x = regular_features)
    g.ndata[:global] = DataStore(x = global_features)
    
    # Set edge data with 4D features
    if length(src) > 0
        g.edata[(:regular, :connects, :regular)] = DataStore(
            features = edge_feature_matrix,  # 4 × n_edges matrix
            weight = Float32[edge.weight for edge in graph.edges]  # Keep scalar weights too
        )
    else
        # Empty edge case
        g.edata[(:regular, :connects, :regular)] = DataStore(
            features = zeros(Float32, 4, 0),
            weight = Float32[]
        )
    end
    
    return g
end

# Helper functions to access heterograph components
function get_regular_features(g::GNNHeteroGraph)
    return g.ndata[:regular].x
end

function get_global_features(g::GNNHeteroGraph)
    return g.ndata[:global].x
end

function get_edge_weights(g::GNNHeteroGraph)
    return g.edata[(:regular, :connects, :regular)].weight
end

# Example usage
function test_lightdark_graph()
    # Create a sample belief
    particles = [
        LightDarkBeliefParticle(-2.0, 0.15),
        LightDarkBeliefParticle(-1.0, 0.25),
        LightDarkBeliefParticle(0.0, 0.35),
        LightDarkBeliefParticle(1.0, 0.20),
        LightDarkBeliefParticle(2.0, 0.05)
    ]
    belief = LightDarkBelief(particles)
    # Convert to graph
    graph = lightdark_belief_to_graph(belief, 20)
    # Convert to NN input
    nn_input = graph_to_nn_input(graph)
    return graph, nn_input
end

# Helper function to create homogeneous edge features
function create_homogeneous_edge_features(
    edge_type::Symbol,
    weight::Float64
)
    # Edge features: [is_predicate_object, is_action_object, is_action_predicate, weight]
    # Total: 4 features
    features = zeros(4)
    
    if edge_type == :predicate_object
        features[1] = 1.0
    elseif edge_type == :action_object
        features[2] = 1.0
    elseif edge_type == :action_predicate
        features[3] = 1.0
    end
    
    features[4] = weight
    
    return features
end

# Updated GraphEdge structure to support homogeneous features
struct HomogeneousGraphEdge
    source::Int
    target::Int
    edge_type::Symbol  # Keep for metadata
    features::Vector{Float64}  # Homogeneous edge features
    metadata::Dict{Symbol, Any}
    
    function HomogeneousGraphEdge(source::Int, target::Int, edge_type::Symbol, weight::Float64)
        features = create_homogeneous_edge_features(edge_type, weight)
        new(source, target, edge_type, features, Dict(:weight => weight))
    end
end

# Override GammaZero functions for MCTS integration
function GammaZero.solve_for_action_value(collector::EvaluationFramework.GeneralMCTSCollector, belief)
    planner = POMDPs.solve(collector.mcts_solver, collector.bmdp)
    #println("Planner type: ", typeof(planner))
    #println("Belief type: ", typeof(belief))
    #exit()
    a = POMDPs.action(planner, belief)
    
    value = 0.0
    try
        info = POMDPTools.action_info(planner, belief, tree_in_info=true)
        
        if haskey(info, :tree)
            tree = info.tree
            if hasproperty(tree, :q) && !isempty(tree.q)
                root_idx = tree.s_lookup[belief]
                if haskey(tree.q, (root_idx, a))
                    value = tree.q[(root_idx, a)]
                end
            elseif hasproperty(tree, :v) && !isempty(tree.v)
                value = tree.v[1]
            end
        end
    catch e
        @debug "Could not extract value from tree: $e"
    end
    
    return a, value
end

function lightdark_graph_converter(b)
    particles = ParticleFilters.particles(b)
    #weights = ParticleFilters.weights(b)
    weights = ones(length(particles)) / length(particles)
    
    # Convert to domain-specific belief representation
    ld_particles = [LightDarkBeliefParticle(p.y, w) 
                    for (p, w) in zip(particles, weights)]
    ld_belief = LightDarkBelief(ld_particles)
    
    # Convert to graph
    graph = lightdark_belief_to_hetero_graph(ld_belief, 20)
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    
    return gnn_graph
end