module GammaZero

using Reexport
@reexport using Flux
@reexport using Flux: DataLoader
@reexport using Flux.NNlib
@reexport using Graphs
@reexport using GNNGraphs
@reexport using GraphNeuralNetworks
@reexport using POMDPs
@reexport using Random
@reexport using Statistics
@reexport using StatsBase
@reexport using DataStructures
@reexport using Parameters
@reexport using ProgressMeter
@reexport using BSON
@reexport using JLD2
@reexport using ChainRulesCore
@reexport using MLUtils

export
    GammaZeroSolver,
    GammaZeroPolicy,
    GammaZeroParameters,
    GNNParameters,
    GraphData,
    GraphDataset,
    save_graph_data,
    load_graph_data,
    save_gnn_policy,
    load_gnn_policy,
    collect_graph_data,
    train_gnn,
    graph_to_gnn_input,
    create_hetero_gnn_val,
    compute_graph_representation,
    GNN_Val_Fast

# Abstract interface that domains must implement
abstract type AbstractGraphRepresentation end

# Parameters for GammaZero
@with_kw mutable struct GammaZeroParameters
    # Data collection parameters
    n_collect::Int = 1000  # Number of episodes to collect
    n_buffer::Int = 10000  # Size of data buffer
    max_steps::Int = 100  # Max steps per episode
    
    # Training parameters
    n_epochs::Int = 100  # Number of training epochs
    batch_size::Int = 32  # Batch size for training
    learning_rate::Float64 = 1e-3  # Learning rate
    training_split::Float64 = 0.8  # Train/validation split
    
    # GNN architecture parameters
    use_gnn::Bool = true  # Use GNN (vs standard NN)
    n_gnn_layers::Int = 3  # Number of GNN layers
    hidden_dim::Int = 128  # Hidden dimension
    
    # Policy parameters
    discount_factor::Float64 = 0.99
    use_value_head::Bool = true  # Include value head
    use_policy_head::Bool = true  # Include policy head
    
    # Misc parameters
    verbose::Bool = true
    save_frequency::Int = 10  # Save model every N epochs
    device::Symbol = :cpu  # :cpu or :gpu
end

# GNN specific parameters
@with_kw mutable struct GNNParameters
    node_feature_dim::Int = 16  # Dimension of node features
    edge_feature_dim::Int = 4  # Dimension of edge features
    global_feature_dim::Int = 16  # Dimension of global features
    
    # Architecture
    hidden_dim::Int = 128
    dropout::Float32 = 0.1
    gnn_rounds::Int = 3  # Number of GNN message passing rounds
    
    # Attn 
    attn_dropout::Float32 = 0.0
    n_heads::Int = 2
end

# Data structures
struct GraphData
    #graph::GNNGraph  # GraphNeuralNetworks graph
    graph::GNNHeteroGraph
    value::Float32  # Optimal value
    policy::Vector{Float32}  # Policy vector
    metadata::Dict{Symbol, Any}  # Additional metadata
end

#mutable struct GraphDataset
#    data::Vector{GraphData}
#    train_idx::Vector{Int}
#    valid_idx::Vector{Int}
#end

mutable struct GraphDataset
    data::Vector{GraphData}
    train_idx::Vector{Int}
    valid_idx::Vector{Int}
    train_loader::Union{DataLoader, Nothing}  # Add DataLoader fields
    valid_loader::Union{DataLoader, Nothing}
end

# Alternative: Wrapper struct to keep graph and batch_info together
struct BatchedHeteroGraph
    graph::GNNHeteroGraph
    batch_info::NamedTuple
end

# Policy structure
struct GammaZeroPolicy{T} <: POMDPs.Policy
    gnn_model::T
    params::GammaZeroParameters
    gnn_params::GNNParameters
    graph_converter::Function
end


GraphDataset(data, train_idx, valid_idx) = GraphDataset(data, train_idx, valid_idx, nothing, nothing)

# Core solver structure
@with_kw mutable struct GammaZeroSolver
    pomdp::POMDP
    base_solver::Any  # Base solver (e.g., MCTS, ValueIteration)
    params::GammaZeroParameters = GammaZeroParameters()
    gnn_params::GNNParameters = GNNParameters()
    
    # Data storage
    graph_buffer::CircularBuffer{GraphData} = CircularBuffer{GraphData}(params.n_buffer)#CircularBuffer(params.n_buffer)
    dataset::Union{GraphDataset, Nothing} = nothing
    
    # Models
    #gnn_model::Union{Chain, Nothing} = nothing
    gnn_model::Any = nothing  # Or Union{Function, Chain, Nothing}
    #optimizer::Any = Adam(params.learning_rate)
    opt = Adam(params.learning_rate)  
    optimizer = nothing 
    
    # Metrics
    training_losses::Vector{Float64} = Float64[]
    validation_losses::Vector{Float64} = Float64[]
    
    # Domain-specific functions (must be provided)
    graph_converter::Function = (b, pomdp) -> error("graph_converter not implemented")
    belief_updater::Any = nothing
end


# Main data collection function
function collect_graph_data(solver::GammaZeroSolver; 
                           use_expert::Bool=false,
                           expert_policy::Union{Nothing, POMDPs.Policy}=nothing)
    
    if solver.params.verbose
        println("Collecting graph data...")
    end
    
    pomdp = solver.pomdp
    base_solver = solver.base_solver
    graph_converter = solver.graph_converter
    
    progress = Progress(solver.params.n_collect)
    
    for ep in 1:solver.params.n_collect
        # Initialize episode
        s0 = rand(initialstate(pomdp))
        b0 = initialize_belief(solver.belief_updater, initialstate(pomdp))
        
        # Collect trajectory
        trajectory_data = collect_episode_data(
            pomdp, base_solver, solver.belief_updater, 
            b0, s0, graph_converter;
            max_steps=solver.params.max_steps,
            discount=solver.params.discount_factor,
            use_expert=use_expert,
            expert_policy=expert_policy
        )
        
        # Store graph data
        for data in trajectory_data
            push!(solver.graph_buffer, data)
        end
        
        next!(progress)
    end
    
    # Create dataset from buffer
    create_dataset!(solver)
    
    if solver.params.verbose
        println("Collected $(length(solver.graph_buffer)) graph samples")
    end
    
    return solver.dataset
end

# Collect data from single episode
function collect_episode_data(pomdp::POMDP, base_solver, updater, b0, s0, 
                             graph_converter::Function;
                             max_steps::Int=100,
                             discount::Float64=0.99,
                             use_expert::Bool=false,
                             expert_policy=nothing)
    
    trajectory_data = GraphData[]
    
    b = b0
    s = s0
    
    for t in 1:max_steps
        # Convert belief to graph
        graph = graph_converter(b, pomdp)
        
        # Get optimal action and value using base solver
        if use_expert && !isnothing(expert_policy)
            a = action(expert_policy, b)
            v = value(expert_policy, b)  # Assumes expert has value function
        else
            a, v = solve_for_action_value(base_solver, b)
        end
        
        # Get policy vector (action probabilities)
        π = compute_policy_vector(base_solver, b, pomdp)
        
        # Create graph data
        gnn_graph = belief_graph_to_gnn(graph)
        data = GraphData(gnn_graph, Float32(v), Float32.(π), 
                        Dict(:timestep => t, :action => a))
        push!(trajectory_data, data)
        
        # Step environment
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        bp = update(updater, b, a, o)
        
        # Check terminal
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        b = bp
    end
    
    return trajectory_data
end

# Convert custom graph to GNN graph ignore all heterogenity and trating everything 
# as numerical features and homogeneous graph
function belief_graph_to_gnn(graph::Any)
    # Extract nodes and edges
    n_nodes = length(graph.nodes)
    
    # Create edge list
    src = Int[]
    dst = Int[]
    edge_weights = Float32[]
    
    for edge in graph.edges
        push!(src, edge.source)
        push!(dst, edge.target)
        push!(edge_weights, Float32(edge.weight))
    end
    
    # Create node features matrix
    # All features are numerical (including one-hot encoded node types)
    node_features = hcat([Float32.(node.features) for node in graph.nodes]...)
    
    # Create homogeneous GNN graph with only numerical features
    g = GNNGraph(src, dst;
        ndata = (x = node_features,),  # All features are numerical
        edata = (weight = edge_weights,),
        num_nodes = n_nodes
    )
    
    return g
end

# Scatter operations implementation
function scatter_add!(dst::AbstractArray, src::AbstractArray, idx::AbstractVector{<:Integer})
    @assert size(src, 2) == length(idx)
    for (i, j) in enumerate(idx)
        @views dst[:, j] .+= src[:, i]
    end
    return dst
end

function scatter_mean(src::AbstractArray, idx::AbstractVector{<:Integer}, num_groups::Integer)
    dst = zeros(eltype(src), size(src, 1), num_groups)
    counts = zeros(Int, num_groups)
    
    for (i, j) in enumerate(idx)
        @views dst[:, j] .+= src[:, i]
        counts[j] += 1
    end
    
    for j in 1:num_groups
        if counts[j] > 0
            @views dst[:, j] ./= counts[j]
        end
    end
    
    return dst
end

function scatter_sum(src::AbstractArray, idx::AbstractVector{<:Integer}, num_groups::Integer)
    dst = zeros(eltype(src), size(src, 1), num_groups)
    for (i, j) in enumerate(idx)
        @views dst[:, j] .+= src[:, i]
    end
    return dst
end

function scatter_softmax_v1(src::AbstractMatrix, idx::AbstractVector{<:Integer}, num_groups::Integer)
    # Compute max for numerical stability
    max_vals = fill(typemin(eltype(src)), size(src, 1), num_groups)
    for (i, j) in enumerate(idx)
        @views max_vals[:, j] .= max.(max_vals[:, j], src[:, i])
    end
    
    # Compute exp(src - max) and sum
    exp_src = similar(src)
    exp_sums = zeros(eltype(src), size(src, 1), num_groups)
    
    for (i, j) in enumerate(idx)
        @views exp_src[:, i] = exp.(src[:, i] .- max_vals[:, j])
        @views exp_sums[:, j] .+= exp_src[:, i]
    end
    
    # Normalize
    result = similar(src)
    for (i, j) in enumerate(idx)
        @views result[:, i] = exp_src[:, i] ./ exp_sums[:, j]
    end
    
    return result
end

function scatter_softmax(src::AbstractMatrix, idx::AbstractVector{<:Integer}, num_groups::Integer)
    # Get max values for numerical stability
    max_vals = NNlib.scatter(max, src, idx; dstsize=(size(src, 1), num_groups))
    
    # Broadcast max values back to original positions
    max_broadcasted = NNlib.gather(max_vals, idx)
    
    # Compute exp(src - max)
    exp_src = exp.(src .- max_broadcasted)
    
    # Sum the exponentials per group
    exp_sums = NNlib.scatter(+, exp_src, idx; dstsize=(size(src, 1), num_groups))
    
    # Broadcast sums back and normalize
    sum_broadcasted = NNlib.gather(exp_sums, idx)
    
    return exp_src ./ sum_broadcasted
end

# MLP helper function
function MLP(layers::Vector{Int}, input_dim::Int; dropout::Float32=0.0f0)
    mlp_layers = []
    
    push!(mlp_layers, Dense(input_dim, layers[1]))
    
    for i in 1:(length(layers)-1)
        push!(mlp_layers, relu)
        push!(mlp_layers, Dense(layers[i], layers[i+1]))
    end
    
    if length(layers) > 1
        push!(mlp_layers, LayerNorm(layers[end]))
        if dropout > 0
            push!(mlp_layers, Dropout(dropout))
        end
    end
    
    return Chain(mlp_layers...)
end

# Complete GraphAttentionV2Layer with full scatter operations
struct GraphAttentionV2Layer
    linear_l::Dense
    linear_r::Dense
    attn::Dense
    n_heads::Int
    n_hidden_1::Int
    n_hidden_2::Int
    dropout::Dropout
    activation::Function
    share_weights::Bool
end

function GraphAttentionV2Layer(in_features_1::Int, out_features_1::Int,
                               in_features_2::Int, out_features_2::Int;
                               n_heads::Int=1, 
                               is_concat::Bool=false,
                               dropout::Float32=0.6f0,
                               leaky_relu_negative_slope::Float32=0.2f0,
                               share_weights::Bool=false)
    
    if is_concat
        @assert out_features_1 % n_heads == 0
        n_hidden_1 = out_features_1 ÷ n_heads
        n_hidden_2 = out_features_2 ÷ n_heads
    else
        n_hidden_1 = out_features_1
        n_hidden_2 = out_features_2
    end
    
    linear_l = Dense(in_features_1, n_hidden_1 * n_heads, bias=false)
    linear_r = share_weights ? linear_l : Dense(in_features_2, n_hidden_2 * n_heads, bias=false)
    attn = Dense(n_hidden_1 + n_hidden_2, 1, bias=false)
    activation = x -> leakyrelu(x, leaky_relu_negative_slope)
    
    return GraphAttentionV2Layer(linear_l, linear_r, attn, n_heads, 
                                 n_hidden_1, n_hidden_2, Dropout(dropout),
                                 activation, share_weights)
end

function (m::GraphAttentionV2Layer)(h::AbstractMatrix, e::AbstractMatrix,
                                    receivers::AbstractVector, u::Union{Nothing, AbstractMatrix}=nothing)
    n_nodes = size(h, 2)
    n_edges = size(e, 2)
    
    # Transform features
    g_l = m.linear_l(h)
    g_l = reshape(g_l, m.n_hidden_1, m.n_heads, n_nodes)
    
    g_r = m.linear_r(e)
    g_r = reshape(g_r, m.n_hidden_2, m.n_heads, n_edges)
    
    # Expand node features to edges (no need for receiver_counts anymore!)
    g_l_expanded = NNlib.gather(g_l, receivers)
    
    # Concatenate for attention computation
    g_concat = cat(g_l_expanded, g_r, dims=1)
    g_concat_reshaped = reshape(g_concat, m.n_hidden_1 + m.n_hidden_2, m.n_heads * n_edges)
    
    # Compute attention scores
    attn_logits = m.attn(m.activation(g_concat_reshaped))
    attn_logits = reshape(attn_logits, m.n_heads, n_edges)
    attn_logits = m.dropout(attn_logits)
    
    # Apply softmax per receiver node (using the differentiable version)
    attn_weights = scatter_softmax(attn_logits, receivers, n_nodes)
    
    # Apply attention weights to edge features
    weighted_features = g_r .* reshape(attn_weights, 1, m.n_heads, n_edges)
    
    # Aggregate to nodes
    aggregated = NNlib.scatter(+, weighted_features, receivers;
                              dstsize=(m.n_hidden_2, m.n_heads, n_nodes))
    
    # Average over heads and concatenate
    g_l_mean = dropdims(mean(g_l, dims=2), dims=2)
    aggregated_mean = dropdims(mean(aggregated, dims=2), dims=2)
    
    if !isnothing(u)
        out = vcat(g_l_mean, aggregated_mean, u)
    else
        out = vcat(g_l_mean, aggregated_mean)
    end
    
    return out
end


#Flux.@functor GraphAttentionV2Layer
Flux.@layer GraphAttentionV2Layer

# Edge Model
struct EdgeModelLtp
    edge_mlp::Chain
end

function EdgeModelLtp(n_features::Int, n_edge_features::Int, n_global::Int, 
                     n_hidden::Int; dropout::Float32=0.0f0)
    edge_mlp = Chain(
        Dense(2 * n_features + n_edge_features + n_global, n_hidden),
        relu,
        dropout > 0 ? Dropout(dropout) : identity,
        Dense(n_hidden, n_hidden),
        LayerNorm(n_hidden)
    )
    return EdgeModelLtp(edge_mlp)
end

function (m::EdgeModelLtp)(src, dest, edge_attr, u=nothing)
    if !isnothing(u)
        out = vcat(src, dest, edge_attr, u)
    else
        out = vcat(src, dest, edge_attr)
    end
    return m.edge_mlp(out)
end

#Flux.@functor EdgeModelLtp
Flux.@layer EdgeModelLtp

# Global Model
struct GlobalModel
    global_mlp::Chain
end

function GlobalModel(n_global_features::Int, n_hidden::Int; dropout::Float32=0.0f0)
    global_mlp = Chain(
        Dense(n_global_features, n_hidden),
        relu,
        dropout > 0 ? Dropout(dropout) : identity,
        Dense(n_hidden, n_hidden),
        LayerNorm(n_hidden)
    )
    return GlobalModel(global_mlp)
end

function (m::GlobalModel)(x, edge_batch_idx, edge_attr, u, node_batch_idx)
    # Aggregate nodes per graph in batch
    num_graphs = maximum(node_batch_idx)
    #nodes_agg = scatter_sum(x, node_batch_idx, num_graphs)
    
    # Aggregate edges per graph in batch
    #edges_agg = scatter_sum(edge_attr, edge_batch_idx, num_graphs)

    nodes_agg = NNlib.scatter(+, x, node_batch_idx; dstsize=(size(x, 1), num_graphs))
    edges_agg = NNlib.scatter(+, edge_attr, edge_batch_idx; dstsize=(size(edge_attr, 1), num_graphs))
    
    # Concatenate with global features
    u_cat = vcat(u, nodes_agg, edges_agg)
    return m.global_mlp(u_cat)
end


#Flux.@functor GlobalModel
Flux.@layer GlobalModel

# Optimized HeteroGNN that works directly with GNNGraph
struct HeteroGNN_global_Fast
    node_encoder::Chain
    edge_encoder::Chain
    global_encoder::Chain
    node_attention_layer::GraphAttentionV2Layer
    node_update::Chain
    edge_update::EdgeModelLtp
    global_update::GlobalModel
    num_rounds::Int
    representation_size::Int
end

function HeteroGNN_global_Fast(n_features::Int, n_edge_features::Int, n_global_features::Int,
                               representation_size::Int;
                               dropout::Float32=0.0f0,
                               attn_dropout::Float32=0.0f0,
                               num_rounds::Int=3,
                               n_heads::Int=1,
                               num_mlp_layers::Int=2)
    
    # Same initialization as before
    node_encoder = MLP(fill(representation_size, num_mlp_layers), n_features; dropout=dropout)
    edge_encoder = MLP(fill(representation_size, num_mlp_layers), n_edge_features; dropout=dropout)
    global_encoder = MLP(fill(representation_size, num_mlp_layers), n_global_features; dropout=dropout)
    
    node_attention_layer = GraphAttentionV2Layer(
        representation_size * 2, representation_size * 2,
        representation_size, representation_size;
        n_heads=n_heads, dropout=attn_dropout, is_concat=false
    )
    
    node_update = MLP(fill(representation_size, num_mlp_layers), 
                     representation_size * 5; dropout=dropout)
    
    edge_update = EdgeModelLtp(representation_size * 2, representation_size * 2,
                               representation_size * 2, representation_size;
                               dropout=dropout)
    
    global_update = GlobalModel(representation_size * 4, representation_size;
                               dropout=dropout)
    
    return HeteroGNN_global_Fast(
        node_encoder, edge_encoder, global_encoder,
        node_attention_layer, node_update, edge_update, global_update,
        num_rounds, representation_size
    )
end

# Forward pass function that takes BatchedHeteroGraph as input
function (m::HeteroGNN_global_Fast)(bg::BatchedHeteroGraph)
    g = bg.graph
    batch_info = bg.batch_info
    
    # Extract features from heterogeneous graph structure
    regular_features = g.ndata[:regular].x
    global_features = g.ndata[:global].x
    
    # Get batch membership information
    node_batch = g.ndata[:regular].batch  # Which graph each node belongs to
    
    # Get batch size from batch_info
    batch_size = batch_info.num_graphs
    
    # Get edge information for regular-to-regular connections
    regular_edge_type = (:regular, :connects, :regular)
    n_edges = g.num_edges[regular_edge_type]
    
    # Get edge batch membership
    edge_batch = g.edata[regular_edge_type].batch  # Which graph each edge belongs to
    
    # Extract edge features if they exist
    edge_features = if haskey(g.edata[regular_edge_type], :features)
        g.edata[regular_edge_type].features
    else
        ones(Float32, 1, n_edges)
    end
    
    # Initial encoding
    node_data = m.node_encoder(regular_features)
    edge_data = m.edge_encoder(edge_features)
    global_data = m.global_encoder(global_features)
    
    # Store original encodings
    node_data_original = copy(node_data)
    edge_data_original = copy(edge_data)
    global_data_original = copy(global_data)
    
    # Get edge connections
    src_idx, dst_idx = g.graph[regular_edge_type][1], g.graph[regular_edge_type][2]
    
    # Message passing rounds
    for round in 1:m.num_rounds
        # Efficient concatenation using views
        node_concat = vcat(node_data_original, node_data)
        edge_concat = vcat(edge_data_original, edge_data)
        global_concat = vcat(global_data_original, global_data)
        
        # Get source and destination node features
        src = @view node_concat[:, src_idx]
        dest = @view node_concat[:, dst_idx]
        
        # Use actual batch membership instead of computing it
        # Expand global features for edges and nodes using the batch indices
        global_edge_repeat = @view global_concat[:, edge_batch]
        global_node_repeat = @view global_concat[:, node_batch]
        
        # Update edge features
        edge_data = m.edge_update(src, dest, edge_concat, global_edge_repeat)
        
        # Update node features with attention
        attn_output = m.node_attention_layer(node_concat, edge_data, dst_idx, global_node_repeat)
        node_data = m.node_update(attn_output)
        
        # Update global features using scatter operations
        # This properly aggregates node and edge features by their graph membership
        global_data = m.global_update(
            node_data, edge_batch, edge_data, global_concat, node_batch
        )
    end
    
    # Return with proper node type structure for heterogeneous graph
    return (
        ndata = Dict(
            :regular => DataStore(size(node_data, 2), (x = node_data,)),
            :global => DataStore(size(global_data, 2), (x = global_data,))
        ),
        edata = Dict(
            regular_edge_type => DataStore(size(edge_data, 2), (x = edge_data,))
        ),
        nodes = node_data,  # Keep for backward compatibility
        edges = edge_data,
        globals = global_data
    )
end

#Flux.@functor HeteroGNN_global_Fast
Flux.@layer HeteroGNN_global_Fast

# Optimized GNN_Val that works with GNNGraph directly
struct GNN_Val_Fast
    encoder::HeteroGNN_global_Fast
    output_mlp::Chain
end

function GNN_Val_Fast(n_features::Int, n_edge_features::Int, n_global_features::Int,
                     n_hidden::Int; 
                     gnn_rounds::Int=3,
                     num_decoder_layers::Int=5,
                     dropout::Float32=0.0f0,
                     attn_dropout::Float32=0.0f0,
                     n_heads::Int=1)
    
    encoder = HeteroGNN_global_Fast(n_features, n_edge_features, n_global_features,
                                    n_hidden; 
                                    dropout=dropout,
                                    attn_dropout=attn_dropout,
                                    num_rounds=gnn_rounds,
                                    n_heads=n_heads)
    
    output_mlp = Chain(
        Dense(n_hidden, n_hidden),
        BatchNorm(n_hidden),
        relu,
        dropout > 0 ? Dropout(dropout) : identity,
        Dense(n_hidden, n_hidden ÷ 2),
        BatchNorm(n_hidden ÷ 2),
        relu,
        Dense(n_hidden ÷ 2, n_hidden ÷ 4),
        BatchNorm(n_hidden ÷ 4),
        relu,
        Dense(n_hidden ÷ 4, n_hidden ÷ 8),
        BatchNorm(n_hidden ÷ 8),
        relu,
        Dense(n_hidden ÷ 8, 1)
    )
    
    return GNN_Val_Fast(encoder, output_mlp)
end

function (m::GNN_Val_Fast)(g::BatchedHeteroGraph)
    encoder_output = m.encoder(g )
    global_features = encoder_output.globals
    value = m.output_mlp(global_features)
    return value
end

#Flux.@functor GNN_Val_Fast
Flux.@layer GNN_Val_Fast


function hetero_graph_collate(batch::Vector{GraphData})
    graphs = [item.graph for item in batch]
    values = [item.value for item in batch]
    
    # Batch heterogeneous graphs
    batched_graph = BatchedHeteroGraph(graphs)
    batched_values = Float32.(values)

    return (batched_graph, batched_values)
end

function batch_hetero_graphs_with_tracking(graphs::Vector)
    # Get structure from first graph
    ntypes = graphs[1].ntypes
    etypes = graphs[1].etypes
    
    # Initialize storage
    batched_num_nodes = Dict{Symbol, Int}()
    batched_edge_dict = Dict{Tuple{Symbol, Symbol, Symbol}, Tuple}()
    batched_ndata = Dict{Symbol, Any}()
    batched_edata = Dict{Tuple{Symbol, Symbol, Symbol}, Any}()
    
    # Track graph membership for nodes and edges
    node_graph_membership = Dict{Symbol, Vector{Int}}()
    edge_graph_membership = Dict{Tuple{Symbol, Symbol, Symbol}, Vector{Int}}()
    
    # Track nodes per graph for each node type
    nodes_per_graph = Dict{Symbol, Vector{Int}}()
    edges_per_graph = Dict{Tuple{Symbol, Symbol, Symbol}, Vector{Int}}()
    
    # Initialize
    for nt in ntypes
        batched_num_nodes[nt] = 0
        node_graph_membership[nt] = Int[]
        nodes_per_graph[nt] = Int[]
    end
    
    for et in etypes
        edge_graph_membership[et] = Int[]
        edges_per_graph[et] = Int[]
    end
    
    # Track node offsets for each type
    node_offsets = Dict(nt => 0 for nt in ntypes)
    
    for (graph_idx, g) in enumerate(graphs)
        # Process nodes for each type
        for nt in ntypes
            num_nodes_this_type = g.num_nodes[nt]
            
            # Track which graph these nodes belong to
            append!(node_graph_membership[nt], fill(graph_idx, num_nodes_this_type))
            push!(nodes_per_graph[nt], num_nodes_this_type)
            
            # Handle node data (stored as DataStore)
            ndata = g.ndata[nt]
            if graph_idx == 1
                # Initialize with first graph's data
                data_dict = Dict{Symbol, Any}()
                for key in keys(ndata)
                    data_dict[key] = ndata[key]
                end
                batched_ndata[nt] = data_dict
            else
                # Concatenate node features along node dimension (dimension 2)
                for key in keys(ndata)
                    batched_ndata[nt][key] = hcat(batched_ndata[nt][key], ndata[key])
                end
            end
            
            # Update total node count
            batched_num_nodes[nt] += num_nodes_this_type
        end
        
        # Process edges for each type
        for et in etypes
            src_type, rel_type, dst_type = et
            
            # Access edges from g.graph dictionary
            edges = g.graph[et]
            src_edges = edges[1]
            dst_edges = edges[2]
            
            # Track which graph these edges belong to
            num_edges_this_type = length(src_edges)
            append!(edge_graph_membership[et], fill(graph_idx, num_edges_this_type))
            push!(edges_per_graph[et], num_edges_this_type)
            
            if graph_idx == 1
                # Initialize with first graph's edges
                batched_edge_dict[et] = (src_edges, dst_edges, nothing)
            else
                # Apply offsets and concatenate
                src_offset = node_offsets[src_type]
                dst_offset = node_offsets[dst_type]
                
                # Offset the edge indices
                offset_src = src_edges .+ src_offset
                offset_dst = dst_edges .+ dst_offset
                
                # Concatenate with existing edges
                prev_edges = batched_edge_dict[et]
                batched_edge_dict[et] = (
                    vcat(prev_edges[1], offset_src),
                    vcat(prev_edges[2], offset_dst),
                    nothing
                )
            end
            
            # Handle edge data if it exists
            if haskey(g.edata, et)
                edata = g.edata[et]
                if !isempty(keys(edata))
                    if graph_idx == 1
                        data_dict = Dict{Symbol, Any}()
                        for key in keys(edata)
                            data_dict[key] = edata[key]
                        end
                        batched_edata[et] = data_dict
                    else
                        if haskey(batched_edata, et)
                            for key in keys(edata)
                                existing_data = batched_edata[et][key]
                                new_data = edata[key]
                                
                                if isa(existing_data, Vector) && isa(new_data, Vector)
                                    batched_edata[et][key] = vcat(existing_data, new_data)
                                elseif isa(existing_data, Matrix) && isa(new_data, Matrix)
                                    batched_edata[et][key] = hcat(existing_data, new_data)
                                else
                                    error("Unexpected edge data type for key $key")
                                end
                            end
                        end
                    end
                end
            end
        end
        
        # Update offsets for next graph
        if graph_idx < length(graphs)
            for nt in ntypes
                node_offsets[nt] += g.num_nodes[nt]
            end
        end
    end
    
    # Convert node data dicts to NamedTuples and create DataStores
    # Add graph membership info to node data
    final_ndata = Dict{Symbol, DataStore}()
    for nt in ntypes
        if haskey(batched_ndata, nt)
            data_dict = batched_ndata[nt]
            # Add batch indices to the data - this has one entry per node
            data_dict[:batch] = node_graph_membership[nt]
            
            ks = Tuple(keys(data_dict))
            vs = Tuple(values(data_dict))
            nt_data = NamedTuple{ks}(vs)
            num_nodes = size(nt_data.x, 2)
            final_ndata[nt] = DataStore(num_nodes, nt_data)
        end
    end
    
    # Convert edge data dicts to NamedTuples and create DataStores
    # Add graph membership info to edge data
    final_edata = Dict{Tuple{Symbol, Symbol, Symbol}, DataStore}()
    for et in etypes
        if haskey(batched_edata, et) && !isempty(batched_edata[et])
            data_dict = batched_edata[et]
            # Add batch indices to the data - this has one entry per edge
            data_dict[:batch] = edge_graph_membership[et]
            
            ks = Tuple(keys(data_dict))
            vs = Tuple(values(data_dict))
            et_data = NamedTuple{ks}(vs)
            num_edges = length(batched_edge_dict[et][1])
            final_edata[et] = DataStore(num_edges, et_data)
        else
            # Create DataStore with just batch info for edge types without features
            num_edges = length(batched_edge_dict[et][1])
            et_data = (batch = edge_graph_membership[et],)
            final_edata[et] = DataStore(num_edges, et_data)
        end
    end
    
    # Create the batched heterogeneous graph
    batched_graph = GNNHeteroGraph(
        batched_edge_dict;
        num_nodes = batched_num_nodes,
        ndata = final_ndata,
        edata = final_edata
    )
    
    # Return the graph along with batch info as a tuple
    batch_info = (
        num_graphs = length(graphs),
        nodes_per_graph = nodes_per_graph,
        edges_per_graph = edges_per_graph
    )
    
    return batched_graph, batch_info
end

# Wrapper type to hold batched graph and batch info
# Convenience constructor for the wrapper
function BatchedHeteroGraph(graphs::Vector)
    graph, batch_info = batch_hetero_graphs_with_tracking(graphs)
    return BatchedHeteroGraph(graph, batch_info)
end


# Update create_dataset! to also create DataLoaders
function create_dataset!(solver::GammaZeroSolver; batch_size::Int=32)
    all_data = collect(solver.graph_buffer)
    n_data = length(all_data)
    
    # Split into train/validation
    n_train = Int(floor(n_data * solver.params.training_split))
    perm = randperm(n_data)
    train_idx = perm[1:n_train]
    valid_idx = perm[n_train+1:end]
    
    # Create dataset
    solver.dataset = GraphDataset(all_data, train_idx, valid_idx)
    
    # Create DataLoaders
    create_dataloaders!(solver.dataset, batch_size)
    
    return solver.dataset
end

# Separate function to create/update DataLoaders
function create_dataloaders!(dataset::GraphDataset, batch_size::Int)
    # Create views of data for train and validation
    train_data = view(dataset.data, dataset.train_idx)
    valid_data = view(dataset.data, dataset.valid_idx)
    
    # Create DataLoaders with custom collate
    dataset.train_loader = DataLoader(
        train_data,
        batchsize=batch_size,
        shuffle=true,
        collate=hetero_graph_collate,
        partial=true,
    )
    
    dataset.valid_loader = DataLoader(
        valid_data,
        batchsize=batch_size,
        shuffle=false,
        collate=hetero_graph_collate,
        partial=true,
    )

    return dataset
end

function create_hetero_gnn_val(gnn_params::GNNParameters)
    model = GNN_Val_Fast(
        gnn_params.node_feature_dim,
        gnn_params.edge_feature_dim, 
        gnn_params.global_feature_dim,
        gnn_params.hidden_dim,
        gnn_rounds = gnn_params.gnn_rounds,
        dropout = gnn_params.dropout,
        attn_dropout = gnn_params.attn_dropout,
        n_heads = gnn_params.n_heads
    )
    return model
end

# Training function
function train_gnn(solver::GammaZeroSolver; 
                  n_epochs::Union{Nothing, Int}=nothing)
    
    model = solver.gnn_model
    
    if isnothing(n_epochs)
        n_epochs = solver.params.n_epochs
    end
    
    dataset = solver.dataset
    #opt = solver.optimizer

    opt = Flux.setup(solver.opt, model)

    # Check if DataLoaders exist, create if not
    if isnothing(dataset.train_loader) || isnothing(dataset.valid_loader)
        create_dataloaders!(dataset, solver.params.batch_size)
    end
    
    if solver.params.verbose
        println("Training GNN for $n_epochs epochs...")
    end
    
    for epoch in 1:n_epochs
        # Training
        train_loss = train_epoch!(model, dataset.train_loader, opt, solver.params, :train)
        push!(solver.training_losses, train_loss)
        
        # Validation
        valid_loss = train_epoch!(model, dataset.valid_loader, opt, solver.params, :valid)
        push!(solver.validation_losses, valid_loss)
        
        if solver.params.verbose && epoch % 10 == 0
            println("Epoch $epoch: Train loss = $(round(train_loss, digits=4)), Valid loss = $(round(valid_loss, digits=4))")
        end
        
        # Save checkpoint
        if epoch % solver.params.save_frequency == 0
            save_checkpoint(solver, epoch)
        end
    end
    
    return model
end

# Alternative version with batch_policies included
function train_epoch!(model, dataloader::DataLoader, opt, params, mode::Symbol)
    total_loss = 0.0
    n_batches = 0
    i = 0
    
    #for (batch_graph, batch_values, batch_policies) in dataloader
    for (batch_graph, batch_values ) in dataloader
        # batch_graph is now a BatchedHeteroGraph
        # batch_values is a Vector of Float32
        # batch_policies is a Matrix (n_actions × batch_size)
        
        i = i + 1

        #println("Batch $i:")
        #println("  Num nodes: ", batch_graph.graph.num_nodes)
        #println("  Num graphs in batch: ", batch_graph.batch_info.num_graphs)
        #println("  Batch size: ", length(batch_values))
        
        if mode == :train
            loss, grads = Flux.withgradient(model) do m
                output = m(batch_graph)  # Pass BatchedHeteroGraph directly
                
                if isa(output, NamedTuple)
                    # ValPolicy model
                    pred_values = vec(output.value)
                    pred_policies = output.policy
                    value_loss = Flux.mse(pred_values, batch_values)
                    policy_loss = -mean(sum(batch_policies .* log.(pred_policies .+ 1e-8), dims=1))
                    value_loss + policy_loss
                else
                    # Val only model
                    Flux.mse(vec(output), batch_values)
                end
            end
            
            Flux.update!(opt, model, grads[1])
        else
            # Validation - no gradients
            output = model(batch_graph)  # Pass BatchedHeteroGraph directly
            
            if isa(output, NamedTuple)
                pred_values = vec(output.value)
                pred_policies = output.policy
                value_loss = Flux.mse(pred_values, batch_values)
                policy_loss = -mean(sum(batch_policies .* log.(pred_policies .+ 1e-8), dims=1))
                loss = value_loss + policy_loss
            else
                loss = Flux.mse(vec(output), batch_values)
            end
        end
        
        total_loss += loss
        n_batches += 1
    end
    
    return total_loss / n_batches
end

# Loss function
function compute_loss(model, graph, target_values, target_policies)
    out = model(graph, graph.ndata.x)
    
    # Value loss (MSE)
    value_loss = Flux.mse(vec(out.value), target_values)
    
    #Policy loss (Cross-entropy)
    policy_loss = Flux.crossentropy(out.policy, target_policies)
   
    #Combined loss
    total_loss = value_loss + policy_loss
    
    return value_loss  # + policy_loss 
end

function compute_loss_v2(model, batch_graph, batch_features, values, policies)
    # Forward pass with explicit features
    #output = model(batch_graph, batch_features)
    batch_data = (
        x = batch_features,  # node features
        edge_index = batch_graph.edge_index,
        edge_attr = haskey(batch_graph, :edge_attr) ? batch_graph.edge_attr : nothing,
        batch = haskey(batch_graph, :batch) ? batch_graph.batch : nothing,
        globals = haskey(batch_graph, :globals) ? batch_graph.globals : nothing,
    )

    output = model(batch_data)
    
    # Extract predictions
    pred_values = vec(output.value)
    #pred_policies = output.policy
    
    # Compute losses
    value_loss = Flux.mse(pred_values, values)
    #policy_loss = -mean(sum(policies .* log.(pred_policies .+ 1e-8), dims=1))
    
    # Combined loss
    total_loss = value_loss 
    
    return total_loss
end

function compute_loss_v3(model::GNN_Val_Fast, batch_graph::GNNGraph, values::Vector{Float32})
    # Direct forward pass with GNNGraph
    pred_values = model(batch_graph)
    
    # Compute loss
    value_loss = Flux.mse(vec(pred_values), values)
    
    return value_loss
end

# Solve for action and value using base solver
function solve_for_action_value(solver, belief)
    # This is a placeholder - implement based on your base solver
    # For MCTS, you would run MCTS and extract the root value and action
    # For value iteration, you would lookup the value and policy
    
    error("solve_for_action_value not implemented for solver type $(typeof(solver))")
end

# Compute policy vector from solver
function compute_policy_vector(solver, belief, pomdp)
    # Placeholder - implement based on your solver
    # Should return normalized action probabilities
    
    n_actions = length(actions(pomdp))
    return ones(Float32, n_actions) / n_actions  # Uniform as placeholder
end

# Save/Load functions
function save_graph_data(dataset::GraphDataset, filename::String)
    JLD2.save(filename, "dataset", dataset)
end

function load_graph_data(filename::String)
    return JLD2.load(filename, "dataset")
end

function save_gnn_policy(policy::GammaZeroPolicy, filename::String)
    BSON.@save filename policy
end

function load_gnn_policy(filename::String)
    BSON.@load filename policy
    return policy
end

function save_checkpoint(solver::GammaZeroSolver, epoch::Int)
    filename = "checkpoint_epoch_$(epoch).bson"
    BSON.@save filename model=solver.gnn_model losses=solver.training_losses
end

# Policy interface
function POMDPs.action(policy::GammaZeroPolicy, b)
    # Convert belief to graph
    graph = policy.graph_converter(b, nothing)  # pomdp not needed for inference
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    
    # Run GNN
    out = policy.gnn_model(gnn_graph, gnn_graph.ndata.x)
    
    # Get action from policy head
    probs = vec(out.policy)
    
    # Sample or take argmax
    return argmax(probs)  # Deterministic for now
end

# Initialize belief (domain-specific, but provide default)
function initialize_belief(updater, dist)
    # Default implementation - override for specific domains
    return dist
end

# Solve function
function POMDPs.solve(solver::GammaZeroSolver)
    # Collect data
    collect_graph_data(solver)
    
    # Train GNN
    model = train_gnn(solver)
    
    # Create policy
    policy = GammaZeroPolicy(
        model,
        solver.params,
        solver.gnn_params,
        solver.graph_converter
    )
    
    return policy
end

function inspect_edge_data(solver::GammaZeroSolver)
    sample = first(solver.graph_buffer)
    g = sample.graph
    
    println("\n=== EDGE DATA INSPECTION ===")
    for et in g.etypes
        println("\nEdge type: $et")
        println("  Number of edges: $(g.num_edges[et])")
        
        if haskey(g.edata, et)
            edata = g.edata[et]
            println("  Has edata entry: yes")
            println("  Edata keys: $(keys(edata))")
            
            for key in keys(edata)
                data = edata[key]
                println("    $key:")
                println("      Type: $(typeof(data))")
                println("      Size: $(size(data))")
                
                # Handle matrices differently from vectors
                if isa(data, Matrix)
                    n_edges = size(data, 2)
                    if n_edges > 0 && n_edges <= 3
                        println("      Sample columns:")
                        for i in 1:n_edges
                            println("        Edge $i: $(data[:, i])")
                        end
                    elseif n_edges > 3
                        println("      First 3 edge features:")
                        for i in 1:3
                            println("        Edge $i: $(data[:, i])")
                        end
                    end
                elseif isa(data, Vector)
                    if length(data) > 0 && length(data) <= 5
                        println("      Sample: $data")
                    elseif length(data) > 5
                        println("      First 5 elements: $(data[1:5])")
                    end
                end
            end
        else
            println("  Has edata entry: no")
        end
    end
end

# Test function with better debugging
function test_batch_collation(solver::GammaZeroSolver)
    # First inspect edge data structure
    inspect_edge_data(solver)
    
    # Get a few samples
    samples = collect(Iterators.take(solver.graph_buffer, 3))
    
    println("\n\nTesting batch collation with $(length(samples)) graphs")
    
    # Show original graphs info
    for (i, sample) in enumerate(samples)
        g = sample.graph
        println("\nGraph $i:")
        for nt in g.ntypes
            println("  $nt nodes: $(g.num_nodes[nt])")
            println("    features shape: $(size(g.ndata[nt].x))")
        end
        for et in g.etypes
            println("  $et edges: $(g.num_edges[et])")
            if haskey(g.edata, et) && !isempty(keys(g.edata[et]))
                println("    has edge features: yes")
            else
                println("    has edge features: no")
            end
        end
    end
    
    # Test the collation
    batched_graph, batched_values = hetero_graph_collate(samples)
    
    println("\n=== BATCHED GRAPH ===")
    println("Batched values shape: $(size(batched_values))")
    println("Node types and counts:")
    for nt in batched_graph.ntypes
        println("  $nt: $(batched_graph.num_nodes[nt]) nodes")
        println("    features shape: $(size(batched_graph.ndata[nt].x))")
    end
    println("Edge types and counts:")
    for et in batched_graph.etypes
        println("  $et: $(batched_graph.num_edges[et]) edges")
        edges = batched_graph.graph[et]
        println("    min/max source: $(minimum(edges[1])), $(maximum(edges[1]))")
        println("    min/max dest: $(minimum(edges[2])), $(maximum(edges[2]))")
        
        if haskey(batched_graph.edata, et) && !isempty(keys(batched_graph.edata[et]))
            println("    has edge features: yes")
            for key in keys(batched_graph.edata[et])
                println("      $key: $(size(batched_graph.edata[et][key]))")
            end
        else
            println("    has edge features: no")
        end
    end
    
    return batched_graph, batched_values
end

function inspect_hetero_graph_complete(g)
    println("\n=== COMPLETE GRAPH INSPECTION ===")
    println("Type: $(typeof(g))")
    
    # Use the correct way to get node and edge types
    println("\nNode types from num_nodes keys: $(keys(g.num_nodes))")
    println("Edge types from num_edges keys: $(keys(g.num_edges))")
    
    # Node information
    println("\nNode Types and Counts:")
    for (nt, count) in pairs(g.num_nodes)
        println("  $nt: $count nodes")
    end
    
    # Try different ways to access edges
    println("\nEdge Types and Edge Indices:")
    for (et, count) in pairs(g.num_edges)
        println("  $et: $count edges")
        
        # Try to find how edges are stored
        println("    Looking for edge access method...")
        
        # Method 1: Try direct field access
        if isdefined(g, :graph)
            println("    Has :graph field")
            try
                edges = g.graph[et]
                println("    Found edges via g.graph[et]")
                println("    Edge shape: $(size(edges))")
            catch e
                println("    Error accessing g.graph[et]: $e")
            end
        end
        
        # Method 2: Check all fields
        for field in fieldnames(typeof(g))
            println("    Field: $field = $(typeof(getfield(g, field)))")
        end
    end
    
    # Try to access edges using getproperty
    println("\nTrying to access edges for first edge type:")
    first_et = first(keys(g.num_edges))
    println("  Edge type: $first_et")
    try
        # This might be how GNNHeteroGraph stores edges internally
        if isdefined(g, :graph)
            edges = g.graph
            println("  g.graph type: $(typeof(edges))")
            println("  g.graph keys (if Dict): $(isa(edges, Dict) ? keys(edges) : "not a dict")")
            
            if isa(edges, Dict) && haskey(edges, first_et)
                edge_data = edges[first_et]
                println("  Edge data for $first_et: $(typeof(edge_data))")
                if isa(edge_data, Tuple) && length(edge_data) >= 2
                    println("  Source nodes sample: $(edge_data[1][1:min(3, length(edge_data[1]))])")
                    println("  Target nodes sample: $(edge_data[2][1:min(3, length(edge_data[2]))])")
                end
            end
        end
    catch e
        println("  Error: $e")
    end
    
    return nothing
end

# Run this on one of your graphs
function test_inspect(solver::GammaZeroSolver)
    # Get a sample from your buffer
    sample = first(solver.graph_buffer)
    println("Inspecting single graph from buffer:")
    inspect_hetero_graph_complete(sample.graph)
    
    # Try to manually batch two graphs
    if length(solver.graph_buffer) >= 2
        samples = collect(Iterators.take(solver.graph_buffer, 2))
        graphs = [s.graph for s in samples]
        
        println("\n\nAttempting to batch 2 graphs...")
        println("Graph 1:")
        inspect_hetero_graph(graphs[1])
        println("\nGraph 2:")
        inspect_hetero_graph(graphs[2])
    end
end

end # module GammaZero