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

# Abstract interface that domains must implement
abstract type AbstractGraphRepresentation end

# GNN specific parameters
@with_kw mutable struct GNNParameters
    # Feature dimensions
    node_feature_dim::Int = 16  # Dimension of node features
    edge_feature_dim::Int = 4  # Dimension of edge features
    global_feature_dim::Int = 16  # Dimension of global features
    
    # Architecture
    hidden_dim::Int = 128
    dropout::Float32 = 0.1
    gnn_rounds::Int = 3  # Number of GNN message passing rounds
    
    # Attention parameters
    attn_dropout::Float32 = 0.0
    n_heads::Int = 2
    
    # MLP parameters
    num_mlp_layers::Int = 2
    
    # Training hyperparameters (for tracking)
    lr::Float64 = 1e-3
    wd::Float64 = 1e-4  # weight decay
    
    # Model type
    use_global_node::Bool = true
    ablation::String = ""  # For ablation studies

    # Training mode 
    train_mode::String = "main"  # Options: "main", "value_only", "policy_only"
    eval_mode::String = "main"  # Options: "main", "value_only", "policy_only"
end

# Data structures
struct GraphData
    graph::GNNHeteroGraph
    value::Float32  # Optimal value
    policy::Vector{Float32}  # Policy vector
    metadata::Dict{Symbol, Any}  # Additional metadata
    # ADD THESE TWO NEW FIELDS FOR ANALYSIS

    belief_state::Any # To store the raw belief
    hetero_graph::Any  
end

mutable struct GraphDataset
    data::Vector{GraphData}
    train_idx::Vector{Int}
    valid_idx::Vector{Int}
    train_loader::Union{DataLoader, Nothing}
    valid_loader::Union{DataLoader, Nothing}
end

# Alternative: Wrapper struct to keep graph and batch_info together
struct BatchedHeteroGraph
    graph::GNNHeteroGraph
    batch_info::NamedTuple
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
    leaky_relu_negative_slope::Float32  # Store parameter instead of function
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
    
    # Don't create activation function, just pass the parameter
    return GraphAttentionV2Layer(linear_l, linear_r, attn, n_heads,
                                 n_hidden_1, n_hidden_2, Dropout(dropout),
                                 leaky_relu_negative_slope, share_weights)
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
    
    # Compute attention scores - apply leakyrelu directly with the stored parameter
    activated = leakyrelu(g_concat_reshaped, m.leaky_relu_negative_slope)
    attn_logits = m.attn(activated)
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
    return (value = value, )
    #return value
end

#Flux.@functor GNN_Val_Fast
Flux.@layer GNN_Val_Fast

#=
# GRU-based action decoder
struct ActionDecoder
    gru::Flux.GRUCell
    action_score_mlp::Chain
    num_layers::Int
    hidden_dim::Int
end

function ActionDecoder(hidden_dim::Int; num_layers::Int=2, dropout::Float32=0.0f0)
    # For simplicity, using single GRU cell (can be extended to multi-layer)
    gru = Flux.GRUCell(hidden_dim => hidden_dim)
    
    action_score_mlp = Chain(
        Dense(hidden_dim + hidden_dim, hidden_dim),
        relu,
        Dropout(dropout),
        Dense(hidden_dim, hidden_dim ÷ 2),
        relu,
        Dense(hidden_dim ÷ 2, 1)  # Single score output
    )
    
    return ActionDecoder(gru, action_score_mlp, num_layers, hidden_dim)
end

function (m::ActionDecoder)(global_features::AbstractMatrix, action_features::AbstractMatrix,
    action_indices::AbstractVector{<:Integer}, batch_indices::AbstractVector{<:Integer})
    batch_size = size(global_features, 2)
    hidden_dim = size(global_features, 1)
    
    # Initialize hidden state - preserves type and device
    h = zero(global_features[:, 1:batch_size])
    
    # Process global features through GRU
    _, h = m.gru(h, global_features)
    
    # Process action features through MLP
    processed_actions = m.action_score_mlp(action_features)
    
    # Unified approach that works for both CPU and GPU
    # Gather the relevant h vectors for each action
    h_gathered = h[:, batch_indices]
    
    # Compute dot products efficiently using batched operations
    action_scores = vec(sum(processed_actions .* h_gathered, dims=1))

    action_scores = clamp.(action_scores, -3.0f0, 3.0f0)
    
    return action_scores
end

Flux.@layer ActionDecoder
=#

# Improved Action Decoder with multiple pathways and regularization
struct ActionDecoder
    gru::Flux.GRUCell
    layer_norm::LayerNorm  # Add layer normalization
    action_encoder::Chain  # Separate encoder for actions
    global_encoder::Chain  # Separate encoder for global features
    score_mlp::Chain      # Final scoring network
    hidden_dim::Int
    dropout::Float32
end

function ActionDecoder(hidden_dim::Int; num_layers::Int=2, dropout::Float32=0.1f0)
    gru = Flux.GRUCell(hidden_dim => hidden_dim)
    
    layer_norm = LayerNorm(hidden_dim)
    
    # Separate pathways for action and global features
    action_encoder = Chain(
        Dense(hidden_dim, hidden_dim),
        relu,
        Dropout(dropout),
        Dense(hidden_dim, hidden_dim ÷ 2)
    )
    
    global_encoder = Chain(
        Dense(hidden_dim, hidden_dim),
        relu,
        Dropout(dropout),
        Dense(hidden_dim, hidden_dim ÷ 2)
    )
    
    # Richer scoring function that takes concatenated features
    # Input: [action_encoded; global_encoded; action⊙global] 
    score_mlp = Chain(
        Dense(hidden_dim + hidden_dim, hidden_dim),
        relu,
        Dropout(dropout),
        Dense(hidden_dim, hidden_dim ÷ 2),
        relu,
        Dense(hidden_dim ÷ 2, 1)  # Single score output
    )
    #=
        score_mlp = Chain(
            Dense(hidden_dim + hidden_dim, hidden_dim, init=Flux.glorot_uniform),
            relu,
            Dropout(dropout),
            Dense(hidden_dim, hidden_dim ÷ 2, init=Flux.glorot_uniform),
            relu,
            Dense(hidden_dim ÷ 2, 1, init=(out, in) -> randn(Float32, out, in) * 0.01f0)  # Small final weights
        )
        =#
    
    return ActionDecoder(gru, layer_norm, action_encoder, global_encoder, 
                        score_mlp, hidden_dim, dropout)
end

#=
function (m::ActionDecoder)(global_features::AbstractMatrix, action_features::AbstractMatrix,
                           action_indices::AbstractVector{<:Integer}, 
                           batch_indices::AbstractVector{<:Integer},
                           temperature::Float32=1.0f0) 

    batch_size = size(global_features, 2)
    num_actions = size(action_features, 2)
    
    # Process global features through GRU with residual
    h_init = zero(global_features[:, 1:batch_size])
    _, h_gru = m.gru(h_init, global_features)
    
    # Add residual connection and layer norm to prevent saturation
    h_global = m.layer_norm(h_gru + global_features)  # Residual + normalization
    
    # Gather relevant h vectors for each action
    h_gathered = h_global[:, batch_indices]
    
    # Path 1: Encode action features (preserves action-specific information)
    action_encoded = m.action_encoder(action_features)
    
    # Path 2: Encode global features for this action (preserves global context)
    global_encoded = m.global_encoder(h_gathered)
    
    # Path 3: Element-wise interaction features (captures specific combinations)
    interaction_features = action_encoded .* global_encoded
    
    # Combine all pathways - concatenate different representations
    combined_features = vcat(
        action_encoded,
        global_encoded,
        interaction_features,
        action_features[1:min(m.hidden_dim÷2, end), :],  # Skip connection from raw actions
    )
    
    # Score computation with multiple layers
    scores_raw = m.score_mlp(combined_features)
    
    # Soft bounding with tanh to maintain gradients
    # This maps to approximately [-5, 5] but keeps gradients flowing
    #action_scores = 5.0f0 * tanh.(vec(scores_raw) / 3.0f0)
    action_scores = vec(scores_raw) / temperature
    
    # Optional: Add small noise during training to prevent collapse
    if m.dropout > 0  # Use dropout as indicator of training mode
        noise = randn(Float32, size(action_scores)) * 0.01f0
        action_scores = action_scores .+ noise
    end
    
    return action_scores
end
=#

using Flux
using CUDA

function (m::ActionDecoder)(global_features::AbstractMatrix, action_features::AbstractMatrix,
                           action_indices::AbstractVector{<:Integer}, 
                           batch_indices::AbstractVector{<:Integer},
                           temperature::Float32=1.0f0) 
    batch_size = size(global_features, 2)
    device = global_features isa CuArray ? gpu : cpu
    
    # Create h_init - zeros on the same device
    h_init = device(zeros(Float32, size(global_features, 1), batch_size))
    
    _, h_gru = m.gru(h_init, global_features)
    
    # Add residual connection and layer norm
    h_global = m.layer_norm(h_gru + global_features)
    
    # Gather relevant h vectors for each action
    h_gathered = h_global[:, batch_indices]
    
    # Three pathways
    action_encoded = m.action_encoder(action_features)
    global_encoded = m.global_encoder(h_gathered)
    interaction_features = action_encoded .* global_encoded
    
    # Combine features
    skip_dim = min(m.hidden_dim ÷ 2, size(action_features, 1))
    combined_features = vcat(
        action_encoded,
        global_encoded,
        interaction_features,
        action_features[1:skip_dim, :]
    )
    
    # Score computation
    scores_raw = m.score_mlp(combined_features)
    action_scores = vec(scores_raw) / temperature
    
    # Add noise during training (if dropout > 0)
    if m.dropout > 0
        noise = device(0.01f0 * randn(Float32, length(action_scores)))
        action_scores = action_scores .+ noise
    end
    
    return action_scores
end

Flux.@layer ActionDecoder

# Extended GNN with configurable Value and/or Policy heads
struct GNN_ValPolicy_Fast
    encoder::HeteroGNN_global_Fast
    value_mlp::Union{Chain, Nothing}  # Can be nothing if policy_only
    action_decoder::Union{ActionDecoder, Nothing}  # Can be nothing if value_only
    train_mode::String  # "main", "value_only", "policy_only"
end

function GNN_ValPolicy_Fast(n_features::Int, n_edge_features::Int, n_global_features::Int,
                           n_hidden::Int;  # NO n_actions parameter
                           gnn_rounds::Int=3,
                           num_decoder_layers::Int=2,
                           dropout::Float32=0.0f0,
                           attn_dropout::Float32=0.0f0,
                           n_heads::Int=1,
                           train_mode::String="main")  # Default to training both
    
    # Encoder is always created
    encoder = HeteroGNN_global_Fast(n_features, n_edge_features, n_global_features,
                                   n_hidden;
                                   dropout=dropout,
                                   attn_dropout=attn_dropout,
                                   num_rounds=gnn_rounds,
                                   n_heads=n_heads)
    
    # Create value head only if not policy_only
    value_mlp = if train_mode != "policy_only"
        Chain(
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
    else
        nothing
    end
    
    # Create action decoder only if not value_only
    action_decoder = if train_mode != "value_only"
        ActionDecoder(n_hidden; num_layers=num_decoder_layers, dropout=dropout)
    else
        nothing
    end
    
    # NO n_actions in the constructor
    return GNN_ValPolicy_Fast(encoder, value_mlp, action_decoder, train_mode)
end

function compute_policy(action_scores::AbstractVector,
                                       action_to_position::AbstractVector,
                                       action_to_graph::AbstractVector,
                                       max_n_actions::Int,
                                       num_graphs::Int,
                                       dtype::Type)
    
    # Softmax per graph
    max_scores = NNlib.scatter(max, action_scores, action_to_graph;
                              dstsize=num_graphs, init=dtype(-Inf))
    exp_scores = exp.(action_scores .- NNlib.gather(max_scores, action_to_graph))
    sum_exp = NNlib.scatter(+, exp_scores, action_to_graph;
                           dstsize=num_graphs, init=dtype(0))
    probabilities = exp_scores ./ NNlib.gather(sum_exp, action_to_graph)
    
    # Create policy using scatter on flattened array
    linear_indices = action_to_position .+ (action_to_graph .- 1) .* max_n_actions
    
    # Scatter into flattened policy (this is differentiable)
    policy_flat = NNlib.scatter(
        +,
        probabilities,
        linear_indices;
        dstsize = max_n_actions * num_graphs,
        init = dtype(0)
    )
    
    # Reshape to final shape
    policy = reshape(policy_flat, max_n_actions, num_graphs)
    
    return policy
end

function (m::GNN_ValPolicy_Fast)(bg::BatchedHeteroGraph)

    #start_time = time()

    # Run encoder
    encoder_output = m.encoder(bg)
    
    # Extract components
    global_features = encoder_output.globals
    node_features = encoder_output.nodes
    g = bg.graph
    batch_info = bg.batch_info
    
    # Get device from data
    device = global_features isa CuArray ? gpu : cpu
    
    # Use pre-computed values from batch_info
    n_actions = batch_info.max_n_actions
    batch_size = batch_info.num_graphs
    
    # Compute value if needed
    if m.train_mode != "policy_only"
        value = m.value_mlp(global_features)
    else
        # Create dummy value on same device as input
        value = zeros(eltype(global_features), 1, batch_size)
    end
    
    # Compute policy if needed
    if m.train_mode != "value_only"
        if isempty(batch_info.action_positions)
            # No actions found - return uniform policy
            policy = ones(eltype(global_features), n_actions, batch_size) / n_actions
        else
            # Use pre-computed action positions from batch_info
            action_indices = batch_info.action_positions
            action_to_position = batch_info.action_to_position
            action_to_graph = batch_info.action_to_graph
            
            # Move mapping vectors to device if needed
            if device == gpu
                action_indices = cu(action_indices)
                action_to_position = cu(action_to_position)
                action_to_graph = cu(action_to_graph)
            end
            
            # Extract action node features using pre-computed indices
            action_node_features = node_features[:, action_indices]
            
            # Compute action scores
            action_scores = m.action_decoder(global_features, action_node_features,
                                            action_indices, action_to_graph)
            
            # Compute policy using pure GPU/CPU operations
            policy = compute_policy(
                action_scores,
                action_to_position,
                action_to_graph,
                n_actions,
                batch_size,
                eltype(global_features)
            )
        end
    else
        # Return dummy policy for value_only mode
        policy = ones(eltype(global_features), n_actions, batch_size) / n_actions
    end

    
    #println("forward pass time : ", time()-start_time)
    
    return (value = value, policy = policy)
end

Flux.@layer GNN_ValPolicy_Fast