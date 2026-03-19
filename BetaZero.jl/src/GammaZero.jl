# src/GammaZero.jl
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
@reexport using CUDA
@reexport using LinearAlgebra: norm

# Include management modules
include("model_manager.jl")
include("data_manager.jl")
include("results_manager.jl")
include("graph_neural_network.jl")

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
    create_hetero_gnn_val_policy,
    compute_graph_representation,
    GNN_Val_Fast,
    BatchedHeteroGraph,
    # Management exports
    ModelManager,
    DataManager,
    ResultsManager,
    initialize_managers!,
    save_dataset,
    load_dataset,
    save_results,
    save_checkpoint,
    load_best_models,
    get_best_model_info,
    find_matching_dataset,
    collect_graph_data_multi_config

# Parameters for GammaZero
@with_kw mutable struct GammaZeroParameters
    # Data collection parameters
    n_collect::Int = 1000  # Number of episodes to collect
    n_buffer::Int = 10000  # Size of data buffer
    max_steps::Int = 100  # Max steps per episode
    n_mcts_iterations::Int = 100  # MCTS iterations for data collection
    
    # Training parameters
    n_epochs::Int = 100  # Number of training epochs
    batch_size::Int = 32  # Batch size for training
    learning_rate::Float64 = 1e-3  # Learning rate
    training_split::Float64 = 0.8  # Train/validation split
    weight_decay::Float64 = 1e-4  # Weight decay for regularization
    
    # GNN architecture parameters (moved to GNNParameters)
    use_gnn::Bool = true  # Use GNN (vs standard NN)
    
    # Policy parameters
    discount_factor::Float64 = 0.99
    use_value_head::Bool = true  # Include value head
    use_policy_head::Bool = true  # Include policy head
    
    # Misc parameters
    verbose::Bool = true
    save_frequency::Int = 10  # Save model every N epochs
    device ::Symbol = :cpu  # :cpu or :gpu
    
    # Domain and experiment info
    domain_name::String = "unknown"
    seed::Int = 0
end

# Policy structure
struct GammaZeroPolicy{T} <: POMDPs.Policy
    gnn_model::T
    params::GammaZeroParameters
    gnn_params::GNNParameters
    graph_converter::Function
end

GraphDataset(data, train_idx, valid_idx) = GraphDataset(data, train_idx, valid_idx, nothing, nothing)

# Enhanced solver structure with management integration
@with_kw mutable struct GammaZeroSolver
    pomdp::POMDP
    base_solver::Any  # Base solver (e.g., MCTS, ValueIteration)
    params::GammaZeroParameters = GammaZeroParameters()
    gnn_params::GNNParameters = GNNParameters()
    
    # Data storage
    graph_buffer::CircularBuffer{GraphData} = CircularBuffer{GraphData}(params.n_buffer)
    dataset::Union{GraphDataset, Nothing} = nothing
    
    # Models
    gnn_model::Any = nothing
    opt = Adam(params.learning_rate)
    optimizer = nothing
    
    # Metrics
    training_losses::Vector{Float64} = Float64[]
    validation_losses::Vector{Float64} = Float64[]
    
    # Domain-specific functions
    graph_converter::Function = (b, pomdp) -> error("graph_converter not implemented")
    belief_updater::Any = nothing
    
    # Management systems
    model_manager::Union{ModelManager, Nothing} = nothing
    data_manager::Union{DataManager, Nothing} = nothing
    results_manager::Union{ResultsManager, Nothing} = nothing
end

# Initialize management systems for solver
function initialize_managers!(solver::GammaZeroSolver; 
                            model_base_dir::String = "models",
                            data_base_dir::String = "data",
                            results_base_dir::String = "results",
                            ignore_defaults::Dict{String, Any} = Dict{String, Any}(),
                            training_mode::String = "supervised",
                            domain_config::Dict{Symbol, Any} = Dict())
    
    # Combine all hyperparameters
    gnn_hyperparams = Dict{String, Any}(
        "lr" => solver.gnn_params.lr,
        "gnn_rounds" => solver.gnn_params.gnn_rounds,
        "hidden_dim" => solver.gnn_params.hidden_dim,
        "ad" => solver.gnn_params.attn_dropout,
        "wd" => solver.gnn_params.wd,
        "heads" => solver.gnn_params.n_heads,
        "g_node" => solver.gnn_params.use_global_node,
        "mlp_layers" => solver.gnn_params.num_mlp_layers,
        "dropout" => solver.gnn_params.dropout,
        "train_mode" => solver.gnn_params.train_mode,
        "training_method" => training_mode
    )
    
    collection_params = Dict{String, Any}(
        "n_collect" => solver.params.n_collect,
        "n_mcts_iterations" => solver.params.n_mcts_iterations,
        "max_steps" => solver.params.max_steps,
        "n_buffer" => solver.params.n_buffer,
        "discount_factor" => solver.params.discount_factor
    )
    
    # Add domain configuration parameters
    for (k, v) in domain_config
        collection_params["domain_$(k)"] = v
    end
    
    # For multi-config training, add a hash of all configs
    if haskey(domain_config, :is_multi_config) && domain_config[:is_multi_config]
        collection_params["multi_config_hash"] = hash(domain_config[:configs])
        collection_params["multi_config"] = true
        collection_params["configs"] = domain_config[:configs]
    end

    combined_hyperparams = merge(gnn_hyperparams, collection_params)
    
    # Create model manager
    solver.model_manager = ModelManager(
        base_dir = model_base_dir,
        max_checkpoints_per_metric = 3,
        hyperparameters = combined_hyperparams,
        domain_name = solver.params.domain_name,
        seed = solver.params.seed,
        ignore_defaults = ignore_defaults
    )
    
    # Create data manager
    solver.data_manager = DataManager(
        base_dir = data_base_dir,
        domain_name = solver.params.domain_name,
        collection_params = collection_params,
        ignore_defaults = ignore_defaults
    )
    
    # Create results manager (combined hyperparams)
    solver.results_manager = ResultsManager(
        base_dir = results_base_dir,
        hyperparameters = combined_hyperparams,
        domain_name = solver.params.domain_name,
        ignore_defaults = ignore_defaults
    )
    
    return nothing
end

# Main data collection function
function collect_graph_data(solver::GammaZeroSolver; 
                           use_expert::Bool=false,
                           expert_policy::Union{Nothing, POMDPs.Policy}=nothing,
                           force_recollect::Bool=false)
    
    # Check if matching dataset already exists
    if !isnothing(solver.data_manager) && !force_recollect
        existing_dataset = find_matching_dataset(
            solver.data_manager.base_dir,
            solver.data_manager.domain_name,
            solver.data_manager.collection_params,
            solver.data_manager.ignore_defaults
        )
        
        if !isnothing(existing_dataset)
            @info "Found existing dataset matching parameters, loading..."
            dataset, metadata = load_dataset(solver.data_manager)
            solver.dataset = dataset
            
            # Populate buffer if needed
            if !isnothing(dataset)
                for data in dataset.data
                    push!(solver.graph_buffer, data)
                end
            end
            
            return solver.dataset
        end
    end
    
    if solver.params.verbose
        println("Collecting new graph data...")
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
    
    # Save dataset if data manager is available
    if !isnothing(solver.data_manager)
        save_dataset(solver.data_manager, solver.dataset, solver.graph_buffer;
                    additional_info = Dict(
                        "use_expert" => use_expert,
                        "discount_factor" => solver.params.discount_factor
                    ))
    end
    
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
        #graph = graph_converter(b, pomdp)
        graph = graph_converter(b)
        
        # Get optimal action and value using base solver
        if use_expert && !isnothing(expert_policy)
            a = action(expert_policy, b)
            v = value(expert_policy, b)  # Assumes expert has value function
        else
            a, v = solve_for_action_value(base_solver, b)
        end
        
        # Get policy vector (action probabilities)
        π = compute_policy_vector(base_solver, b, pomdp)
        
        # Create graph data - graph should already be GNNHeteroGraph from converter
        data = GraphData(graph, Float32(v), Float32.(π), 
                        Dict(:timestep => t, :action => a))
        push!(trajectory_data, data)
        
        # Step environment
        sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
        bp = POMDPs.update(updater, b, a, o)
        
        # Check terminal
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        b = bp
    end
    
    return trajectory_data
end

# Convert custom graph to GNN graph (for homogeneous graphs)
function belief_graph_to_gnn(graph::Any)
    # This is a fallback for homogeneous graphs
    # Domain-specific converters should return GNNHeteroGraph directly
    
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
    node_features = hcat([Float32.(node.features) for node in graph.nodes]...)
    
    # Create homogeneous GNN graph
    g = GNNGraph(src, dst;
        ndata = (x = node_features,),
        edata = (weight = edge_weights,),
        num_nodes = n_nodes
    )
    
    return g
end


# Solve for action and value using base solver
function solve_for_action_value(solver, belief)
    # This is a placeholder - should be implemented by domain
    error("solve_for_action_value not implemented for solver type $(typeof(solver))")
end

# Compute policy vector from solver
function compute_policy_vector(solver, belief, pomdp)
    # Placeholder - should be implemented by domain
    n_actions = length(actions(pomdp))
    return ones(Float32, n_actions) / n_actions  # Uniform as placeholder
end

# Initialize belief (domain-specific, but provide default)
function initialize_belief(updater, dist)
    # Default implementation - override for specific domains
    return dist
end

# Create dataset from buffer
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

# Create/update DataLoaders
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

# Collate function for batching heterogeneous graphs
function hetero_graph_collate(batch::Vector{GraphData})
    graphs = [item.graph for item in batch]
    values = [item.value for item in batch]
    policies = [item.policy for item in batch]  # Not used currently
    
    # Batch heterogeneous graphs
    batched_graph = BatchedHeteroGraph(graphs)
    batched_values = Float32.(values)
    #batched_policies = policies  # List of policy vectors
    # Stack policy vectors into matrix


    # Find the maximum length
    max_length = maximum(length.(policies))

    # Pad each policy vector to max_length with zeros
    padded_policies = [vcat(policy, zeros(max_length - length(policy))) for policy in policies]
    
    batched_policies = hcat(padded_policies...)

    return (batched_graph, batched_values,batched_policies)
end

# Batch heterogeneous graphs with tracking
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

    # Track action counts per graph
    n_actions_per_graph = Int[]
    max_n_actions = 0
    action_positions_per_graph = Vector{Vector{Int}}()  # Store positions of actions for each graph
    
    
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

        action_positions_this_graph = Int[]
        if haskey(g.ndata, :regular)
            regular_features = g.ndata[:regular].x
            for i in 1:size(regular_features, 2)
                if regular_features[1, i] == 1.0  # Action node
                    push!(action_positions_this_graph, i + node_offsets[:regular])
                end
            end
        end
        n_actions_this_graph = length(action_positions_this_graph)
        push!(n_actions_per_graph, n_actions_this_graph)
        push!(action_positions_per_graph, action_positions_this_graph)
        max_n_actions = max(max_n_actions, n_actions_this_graph)
        
        # Update offsets for next graph
        if graph_idx < length(graphs)
            for nt in ntypes
                node_offsets[nt] += g.num_nodes[nt]
            end
        end
    end

    # ADD: Create action mapping vectors for efficient policy computation
    # These map from flat action list to (position_in_graph, graph_idx)
    total_actions = sum(n_actions_per_graph)
    action_to_position = zeros(Int, total_actions)  # Position within each graph's action set (1-indexed)
    action_to_graph = zeros(Int, total_actions)     # Which graph each action belongs to
    
    idx = 1
    for (graph_idx, positions) in enumerate(action_positions_per_graph)
        for (pos_in_graph, _) in enumerate(positions)
            action_to_position[idx] = pos_in_graph
            action_to_graph[idx] = graph_idx
            idx += 1
        end
    end
    
    # Convert node data dicts to NamedTuples and create DataStores
    # Add graph membership info to node data
    final_ndata = Dict{Symbol, DataStore}()
    for nt in ntypes
        if haskey(batched_ndata, nt)
            data_dict = batched_ndata[nt]
            # Add batch indices to the data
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
            # Add batch indices to the data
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
    
    # Return the graph along with batch info
    batch_info = (
        num_graphs = length(graphs),
        nodes_per_graph = nodes_per_graph,
        edges_per_graph = edges_per_graph,
        max_n_actions = max_n_actions,
        n_actions_per_graph = n_actions_per_graph,
        action_positions = vcat(action_positions_per_graph...),  # Flat list of action node indices
        action_to_position = action_to_position,  # Maps action to its position in graph
        action_to_graph = action_to_graph         # Maps action to its graph index
    )
    
    return batched_graph, batch_info
end

# Convenience constructor for BatchedHeteroGraph
function BatchedHeteroGraph(graphs::Vector)
    graph, batch_info = batch_hetero_graphs_with_tracking(graphs)
    return BatchedHeteroGraph(graph, batch_info)
end

# Create heterogeneous GNN value network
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

function create_hetero_gnn_val_policy(gnn_params::GammaZero.GNNParameters;
                                     )
    model = GNN_ValPolicy_Fast(
        gnn_params.node_feature_dim,
        gnn_params.edge_feature_dim, 
        gnn_params.global_feature_dim,
        gnn_params.hidden_dim;  # NO n_actions here
        gnn_rounds = gnn_params.gnn_rounds,
        dropout = gnn_params.dropout,
        attn_dropout = gnn_params.attn_dropout,
        n_heads = gnn_params.n_heads,
        train_mode = gnn_params.train_mode
    )
    return model
end

# Loss tracking for dynamic scaling
mutable struct LossTracker
    avg_value_loss::Float32
    avg_policy_loss::Float64
    alpha::Float32  # exponential moving average factor
end

LossTracker(alpha::Float32=0.9f0) = LossTracker(0.0f0, 0.0f0, alpha)

function update!(tracker::LossTracker, value_loss::Float32, policy_loss::Union{Float32, Float64})
    if tracker.avg_value_loss == 0.0f0
        tracker.avg_value_loss = value_loss
        tracker.avg_policy_loss = policy_loss
    else
        tracker.avg_value_loss = tracker.alpha * tracker.avg_value_loss + (1 - tracker.alpha) * value_loss
        tracker.avg_policy_loss = tracker.alpha * tracker.avg_policy_loss + (1 - tracker.alpha) * policy_loss
    end
end

function get_loss_ratio(tracker::LossTracker)
    return tracker.avg_policy_loss / (tracker.avg_value_loss + 1f-8)
end

# Loss computation with classification for policy
function compute_loss_with_flux_ce(model, batched_graph, target_values, target_policies; 
                                   value_weight::Float32=0.5f0,
                                   tracker::Union{LossTracker, Nothing}=nothing)
    
    # Forward pass
    output = model(batched_graph)
    
    # Initialize losses
    value_loss = 0.0f0
    policy_loss = 0.0f0
    
    # Compute value loss (MSE) if model has value head
    if model.train_mode != "policy_only"
        pred_values = vec(output.value)
        value_loss = Flux.mse(pred_values, target_values)
    end
    
    # Compute policy loss using cross-entropy
    if model.train_mode != "value_only"
        pred_policies = output.policy
        # Use logitcrossentropy for numerical stability
        policy_loss = Flux.logitcrossentropy(pred_policies, target_policies)
    end
    
    # Combine losses based on training mode
    if model.train_mode == "value_only"
        total_loss = value_loss
    elseif model.train_mode == "policy_only"
        total_loss = policy_loss
    else  # main mode - train both
        if !isnothing(tracker) && value_loss > 0 && policy_loss > 0
            update!(tracker, value_loss, policy_loss)
            loss_ratio = get_loss_ratio(tracker)
            scaled_value_loss = value_loss * loss_ratio
            total_loss = value_weight * scaled_value_loss + (1 - value_weight) * policy_loss
        else
            total_loss = value_weight * value_loss + (1 - value_weight) * policy_loss
        end
    end
    
    return total_loss, value_loss, policy_loss
end

# Train one epoch with device handling and timing
function train_epoch!(solver::GammaZeroSolver, epoch::Int; 
                     value_weight::Float32=0.5f0,
                     tracker::Union{LossTracker, Nothing}=nothing,
                     verbose::Bool=false,
                     device=cpu,
                     opt_state=nothing)
    
    model = solver.gnn_model
    dataset = solver.dataset
    
    # Training phase
    Flux.trainmode!(model)
    train_losses = Float32[]
    train_value_losses = Float32[]
    train_policy_losses = Float32[]
    
    train_start_time = time()
    n_train_batches = 0
    batch_times = Float64[]
    
    for batch in dataset.train_loader
        batch_start = time()
        # Move data to device
        data_start = time()
        batch_graph = move_batch_to_device(batch[1], device)
        batch_values = batch[2] |> device
        batch_policies = batch[3] |> device
        data_time = time() - data_start
        
        # Compute gradients and capture loss values
        grad_start = time()
        local loss_val, v_loss, p_loss
        grads = Flux.gradient(model) do m
            loss, v_loss_inner, p_loss_inner = compute_loss_with_flux_ce(
                m, batch_graph, batch_values, batch_policies;
                value_weight=value_weight, tracker=tracker
            )
            # Capture values for use outside gradient computation
            loss_val = loss
            v_loss = v_loss_inner
            p_loss = p_loss_inner
            loss
        end
        grad_time = time() - grad_start

        # Update weights
        update_start = time()
        Flux.update!(opt_state, model, grads[1])
        update_time = time() - update_start
        
        # Store the already computed losses
        push!(train_losses, loss_val)
        push!(train_value_losses, v_loss)
        push!(train_policy_losses, p_loss)
        
        batch_time = time() - batch_start
        push!(batch_times, batch_time)
        n_train_batches += 1
        
        if verbose && n_train_batches % 10 == 0
            println("  Batch $n_train_batches: " *
                   "data=$(round(data_time*1000, digits=1))ms, " *
                   "grad=$(round(grad_time*1000, digits=1))ms, " *
                   "update=$(round(update_time*1000, digits=1))ms, " *
                   "total=$(round(batch_time*1000, digits=1))ms")
        end
    end
    
    train_time = time() - train_start_time
    avg_batch_time = mean(batch_times)
    
    # Validation phase
    Flux.testmode!(model)
    val_losses = Float32[]
    val_value_losses = Float32[]
    val_policy_losses = Float32[]
    
    val_start_time = time()
    n_val_batches = 0
    
    for batch in dataset.valid_loader
        # Move data to device
        batch_graph = move_batch_to_device(batch[1], device)
        batch_values = batch[2] |> device
        batch_policies = batch[3] |> device
        
        loss, v_loss, p_loss = compute_loss_with_flux_ce(
            model, batch_graph, batch_values, batch_policies;
            value_weight=value_weight, tracker=tracker
        )
        push!(val_losses, loss)
        push!(val_value_losses, v_loss)
        push!(val_policy_losses, p_loss)
        n_val_batches += 1
    end
    
    val_time = time() - val_start_time
    
    if verbose
        println("  Train: $(round(train_time, digits=2))s " *
               "($n_train_batches batches, $(round(avg_batch_time*1000, digits=1))ms/batch)")
        println("  Valid: $(round(val_time, digits=2))s " *
               "($n_val_batches batches, $(round(val_time/n_val_batches*1000, digits=1))ms/batch)")
    end
    
    return Dict(
        "train" => mean(train_losses),
        "train_value_loss" => mean(train_value_losses),
        "train_policy_loss" => mean(train_policy_losses),
        "val" => mean(val_losses),
        "val_value_loss" => mean(val_value_losses),
        "val_policy_loss" => mean(val_policy_losses),
        "train_time" => train_time,
        "val_time" => val_time,
        "n_train_batches" => n_train_batches,
        "n_val_batches" => n_val_batches
    )
end

# Debug version of loss computation
function compute_loss_with_flux_ce_debug(model, batched_graph, target_values, target_policies; 
                                         value_weight::Float32=0.5f0,
                                         tracker::Union{LossTracker, Nothing}=nothing,
                                         batch_idx::Int=0,
                                         debug::Bool=false)
    
    # Forward pass
    output = model(batched_graph)
    
    # Initialize losses
    value_loss = 0.0f0
    policy_loss = 0.0f0
    
    # Compute value loss (MSE) if model has value head
    if model.train_mode != "policy_only"
        pred_values = vec(output.value)
        value_loss = Flux.mse(pred_values, target_values)
        
        if debug && batch_idx <= 3
            println("\nVALUE LOSS COMPUTATION:")
            println("  Predicted values shape: ", size(pred_values))
            println("  Target values shape: ", size(target_values))
            println("  Pred range: [$(minimum(pred_values)), $(maximum(pred_values))]")
            println("  Target range: [$(minimum(target_values)), $(maximum(target_values))]")
            println("  Value loss (MSE): $value_loss")
            
            # Sample comparisons
            n_samples = min(3, length(pred_values))
            for i in 1:n_samples
                println("    Sample $i: pred=$(pred_values[i]), target=$(target_values[i]), diff=$(abs(pred_values[i]-target_values[i]))")
            end
        end
    end
    
    # Compute policy loss using cross-entropy
    if model.train_mode != "value_only"
        pred_policies = output.policy
        
        if debug && batch_idx <= 3
            println("\nPOLICY LOSS COMPUTATION:")
            println("  Logits shape: ", size(pred_policies))
            println("  Target shape: ", size(target_policies))
            println("  Logits range: [$(minimum(pred_policies)), $(maximum(pred_policies))]")
            println("  Logits std: $(std(pred_policies))")
            
            # Check for NaN or Inf
            if any(isnan.(pred_policies)) || any(isinf.(pred_policies))
                println("  ⚠️ WARNING: NaN or Inf in logits!")
            end
            
            # Compute probabilities
            probs = softmax(pred_policies, dims=1)
            println("  Probs range: [$(minimum(probs)), $(maximum(probs))]")
            
            # Sample analysis
            n_samples = min(3, size(pred_policies, 2))
            for i in 1:n_samples
                target_action = argmax(target_policies[:, i])
                pred_logits_sample = pred_policies[:, i]
                pred_probs_sample = probs[:, i]
                
                println("\n  Sample $i:")
                println("    Target action: $target_action")
                println("    Logits: $pred_logits_sample")
                println("    Probs: $pred_probs_sample")
                println("    Predicted action: $(argmax(pred_probs_sample))")
                println("    Prob at target: $(pred_probs_sample[target_action])")
                
                # Manual cross-entropy for this sample
                manual_ce = -log(pred_probs_sample[target_action] + 1e-10)
                println("    Manual CE for sample: $manual_ce")
            end
            
            # Check if all logits are identical
            if size(pred_policies, 2) > 1
                all_same = all(i -> norm(pred_policies[:, i] - pred_policies[:, 1]) < 1e-6, 
                              2:min(size(pred_policies, 2), 10))
                if all_same
                    println("\n  ⚠️ WARNING: All logits in batch are identical!")
                end
            end
            
            # Entropy analysis
            entropy = -mean(sum(probs .* log.(probs .+ 1e-10), dims=1))
            max_entropy = log(size(pred_policies, 1))  # Maximum possible entropy
            println("\n  Mean entropy: $entropy (max possible: $max_entropy)")
            println("  Relative entropy: $(entropy/max_entropy * 100)%")
        end
        
        # Compute the actual loss
        policy_loss = Flux.logitcrossentropy(pred_policies, target_policies)
        
        if debug && batch_idx <= 3
            println("  Policy loss (CE): $policy_loss")
            
            # Manual verification
            probs = softmax(pred_policies, dims=1)
            manual_loss = -mean(sum(target_policies .* log.(probs .+ 1e-10), dims=1))
            println("  Manual CE verification: $manual_loss")
            println("  Difference: $(abs(policy_loss - manual_loss))")
            
            if abs(policy_loss - manual_loss) > 0.01
                println("  ⚠️ WARNING: Large discrepancy between Flux and manual CE!")
            end
        end
    end
    
    # Combine losses based on training mode
    if model.train_mode == "value_only"
        total_loss = value_loss
        if debug && batch_idx <= 3
            println("\nTOTAL LOSS (value only): $total_loss")
        end
    elseif model.train_mode == "policy_only"
        total_loss = policy_loss
        if debug && batch_idx <= 3
            println("\nTOTAL LOSS (policy only): $total_loss")
        end
    else  # main mode - train both
        if !isnothing(tracker) && value_loss > 0 && policy_loss > 0
            update!(tracker, value_loss, policy_loss)
            loss_ratio = get_loss_ratio(tracker)
            scaled_value_loss = value_loss * loss_ratio
            
            if debug && batch_idx <= 3
                println("\nLOSS COMBINATION (with tracker):")
                println("  Loss ratio: $loss_ratio")
                println("  Scaled value loss: $scaled_value_loss")
                println("  Value weight: $value_weight")
            end
            
            total_loss = value_weight * scaled_value_loss + (1 - value_weight) * policy_loss
        else
            if debug && batch_idx <= 3
                println("\nLOSS COMBINATION (no tracker):")
                println("  Value weight: $value_weight")
                println("  Value loss contribution: $(value_weight * value_loss)")
                println("  Policy loss contribution: $((1 - value_weight) * policy_loss)")
            end
            
            total_loss = value_weight * value_loss + (1 - value_weight) * policy_loss
        end
        
        if debug && batch_idx <= 3
            println("  TOTAL LOSS: $total_loss")
        end
    end
    
    # Final sanity checks
    if debug && batch_idx <= 3
        println("\nFINAL CHECKS:")
        if isnan(total_loss) || isinf(total_loss)
            println("  ❌ ERROR: Total loss is NaN or Inf!")
        elseif total_loss < 0
            println("  ❌ ERROR: Total loss is negative!")
        elseif total_loss > 100
            println("  ⚠️ WARNING: Total loss is very large (>100)")
        else
            println("  ✓ Loss values appear reasonable")
        end
        
        # Check if loss is stuck
        if batch_idx == 3 && policy_loss > 0
            theoretical_uniform = -log(1.0 / size(pred_policies, 1))
            if abs(policy_loss - theoretical_uniform) < 0.1
                println("  ⚠️ WARNING: Policy loss ≈ uniform distribution loss ($(theoretical_uniform))")
                println("  This suggests model is outputting uniform distributions!")
            end
        end
    end
    
    return total_loss, value_loss, policy_loss
end

# Modified train_epoch with integrated debugging
function train_epoch_debug!(solver::GammaZeroSolver, epoch::Int; 
                           value_weight::Float32=0.5f0,
                           tracker::Union{LossTracker, Nothing}=nothing,
                           verbose::Bool=false,
                           device=cpu,
                           opt_state=nothing,
                           debug::Bool=true)
    
    model = solver.gnn_model
    dataset = solver.dataset
    
    # Training phase
    Flux.trainmode!(model)
    train_losses = Float32[]
    train_value_losses = Float32[]
    train_policy_losses = Float32[]
    
    train_start_time = time()
    n_train_batches = 0
    batch_times = Float64[]
    
    # Debug: Check initial model state
    if debug
        println("\n" * "="^60)
        println("INITIAL MODEL STATE CHECK")
        println("="^60)
        println("Model train mode: $(model.train_mode)")
        println("Device: $device")
        
        # Test with a single forward pass
        test_batch = first(dataset.train_loader)
        test_graph = move_batch_to_device(test_batch[1], device)
        test_output = model(test_graph)
        
        if haskey(test_output, :policy)
            test_logits = test_output.policy
            println("Test forward pass successful")
            println("  Output shape: ", size(test_logits))
            println("  Output range: [$(minimum(test_logits)), $(maximum(test_logits))]")
        else
            println("ERROR: No policy output from model!")
        end
    end
    
    for (batch_idx, batch) in enumerate(dataset.train_loader)
        batch_start = time()
        
        # Move data to device
        batch_graph = move_batch_to_device(batch[1], device)
        batch_values = batch[2] |> device
        batch_policies = batch[3] |> device
        
        # Only debug first 3 batches
        batch_debug = debug && batch_idx <= 3
        
        # Compute gradients
        grad_start = time()
        local loss_val, v_loss, p_loss
        grads = Flux.gradient(model) do m
            # Use debug version of loss function
            loss, v_loss_inner, p_loss_inner = compute_loss_with_flux_ce_debug(
                m, batch_graph, batch_values, batch_policies;
                value_weight=value_weight, tracker=tracker,
                batch_idx=batch_idx, debug=batch_debug
            )
            
            loss_val = loss
            v_loss = v_loss_inner
            p_loss = p_loss_inner
            loss
        end
        grad_time = time() - grad_start
        
        # Check gradients
        if batch_debug
            println("\n" * "-"^40)
            println("GRADIENT CHECK - Batch $batch_idx")
            println("-"^40)
            
            if isnothing(grads[1])
                println("  ❌ ERROR: Gradients are nothing!")
            else
                # Simple gradient norm check
                function simple_grad_norm(x, depth=0)
                    if depth > 5  # Prevent infinite recursion
                        return 0.0f0
                    elseif isnothing(x)
                        return 0.0f0
                    elseif x isa AbstractArray
                        return norm(vec(x))
                    elseif x isa NamedTuple
                        return sqrt(sum(simple_grad_norm(v, depth+1)^2 for v in values(x)))
                    else
                        return 0.0f0
                    end
                end
                
                total_grad_norm = simple_grad_norm(grads[1])
                println("  Total gradient norm: $total_grad_norm")
                
                if total_grad_norm < 1e-8
                    println("  ❌ WARNING: Near-zero gradients!")
                elseif total_grad_norm > 100
                    println("  ⚠️ WARNING: Very large gradients!")
                else
                    println("  ✓ Gradient magnitude reasonable")
                end
            end
        end
        
        # Update weights
        Flux.update!(opt_state, model, grads[1])
        
        # Store losses
        push!(train_losses, loss_val)
        push!(train_value_losses, v_loss)
        push!(train_policy_losses, p_loss)
        
        batch_time = time() - batch_start
        push!(batch_times, batch_time)
        n_train_batches += 1
        
        # Stop detailed debugging after 3 batches
        if batch_idx == 3 && debug
            println("\n" * "="^60)
            println("SUMMARY AFTER 3 BATCHES")
            println("="^60)
            println("Policy losses: $train_policy_losses")
            println("Value losses: $train_value_losses")
            println("Total losses: $train_losses")
            
            if model.train_mode == "policy_only" && all(x -> abs(x - train_policy_losses[1]) < 0.01, train_policy_losses)
                println("\n❌ CRITICAL: Policy loss not changing across batches!")
                println("   This indicates the model is not learning.")
            end
        end
    end
    
    train_time = time() - train_start_time
    
    # Standard validation (no debug needed)
    Flux.testmode!(model)
    val_losses = Float32[]
    val_value_losses = Float32[]
    val_policy_losses = Float32[]
    
    for batch in dataset.valid_loader
        batch_graph = move_batch_to_device(batch[1], device)
        batch_values = batch[2] |> device
        batch_policies = batch[3] |> device
        
        loss, v_loss, p_loss = compute_loss_with_flux_ce(
            model, batch_graph, batch_values, batch_policies;
            value_weight=value_weight, tracker=tracker
        )
        push!(val_losses, loss)
        push!(val_value_losses, v_loss)
        push!(val_policy_losses, p_loss)
    end
    
    return Dict(
        "train" => mean(train_losses),
        "train_value_loss" => mean(train_value_losses),
        "train_policy_loss" => mean(train_policy_losses),
        "val" => mean(val_losses),
        "val_value_loss" => mean(val_value_losses),
        "val_policy_loss" => mean(val_policy_losses),
        "train_time" => train_time,
        "n_train_batches" => n_train_batches
    )
end

# Main training function with full timing and device support
function train_gnn(solver::GammaZeroSolver;
                   n_epochs::Int=100,
                   batch_size::Int=32,
                   value_weight::Float32=0.5f0,
                   print_freq::Int=10,
                   save_freq::Int=10,
                   checkpoint_dir::String="checkpoints",
                   verbose::Bool=false)
    
    println("="^60)
    println("Starting GNN Training")
    println("="^60)

    #=
    audit_action_optimality_comprehensive(solver.dataset, "check_rock_1")
    audit_action_optimality_comprehensive(solver.dataset, "check_rock_2")
    audit_action_optimality_comprehensive(solver.dataset, "check_rock_3")
    audit_action_optimality_comprehensive(solver.dataset, "check_rock_4")
    audit_action_optimality_comprehensive(solver.dataset, "check_rock_5")
    exit()
    =#
    # Run the analysis
    #analyze_action_features(solver.gnn_model, solver.dataset; num_batches=5)
    #analyze_raw_input_features( solver.dataset, num_batches=5)
    #analyze_augmented_features(solver.dataset, num_batches=5)
    #comprehensive_graph_analysis(solver.gnn_model, solver.dataset;num_samples=5)
    #verify_training_data_quality(solver.dataset)
    #exit()
    for batch in Iterators.take(solver.dataset.train_loader, 10)
        if !validate_batch_data(batch)
            error("Invalid data detected!")
            #println("invalid data")
            #println("bathc : ", batch)
        end
    end
    #exit()
    
    # Determine device
    device = solver.params.device == :gpu && CUDA.functional() ? gpu : cpu
    device_name = device == gpu ? "GPU" : "CPU"
    println("Device: $device_name")
    
    # Create dataset from buffer
    dataset_start = time()
    # Check if DataLoaders exist, create if not
    if isnothing(solver.dataset.train_loader) || isnothing(solver.dataset.valid_loader)
        # Use appropriate collate function based on train_mode
        GammaZero.create_dataloaders!(solver.dataset, solver.params.batch_size)
    end
    
    dataset_time = time() - dataset_start
    
    println("Dataset created in $(round(dataset_time, digits=2))s")
    println("  Train samples: $(length(solver.dataset.train_idx))")
    println("  Valid samples: $(length(solver.dataset.valid_idx))")
    println("  Batch size: $batch_size")
    
    # Move model to device
    println("Moving model to $device_name...")
    solver.gnn_model = solver.gnn_model |> device
    opt = Flux.setup(solver.opt, solver.gnn_model)
    
    # Initialize loss tracker
    tracker = LossTracker(0.9f0)
    
    # Training history for timing
    epoch_times = Float64[]
    total_start_time = time()
    time_for_print_iters = time()
    training_history = []
    best_val_loss = Inf
    
    println("\nStarting training for $n_epochs epochs...")
    println("-"^60)
    
    # Training loop
    for epoch in 1:n_epochs
        epoch_start = time()
        
        # Train one epoch
        metrics = train_epoch!(
        #metrics = train_epoch_debug!(
            solver, epoch;
            value_weight=value_weight,
            tracker=tracker,
            verbose=verbose && (epoch % print_freq == 0),
            device=device,
            opt_state=opt,
        #    debug=true,
        )

        push!(solver.training_losses, metrics["train"])
        push!(solver.validation_losses, metrics["val"])

        valid_loss = metrics["val"]
        train_loss = metrics["train"]

        # Track best validation loss
        if valid_loss < best_val_loss
            best_val_loss = valid_loss
            if solver.params.verbose
                println("    🎯 New best validation loss: $(round(best_val_loss, digits=4))")
            end
        end
        
        epoch_time = time() - epoch_start
        push!(epoch_times, epoch_time)
        
        # Update training history
        push!(training_history, metrics)
        
        # Print progress
        if epoch % print_freq == 0
            print_iter_time = time() - time_for_print_iters
            avg_epoch_time = mean(epoch_times[max(1, end-print_freq+1):end])
            eta_seconds = avg_epoch_time * (n_epochs - epoch)

            if solver.params.verbose
                println("\nEpoch $epoch/$n_epochs " *
                    "(time for $print_freq epochs: $(round(print_iter_time, digits=1))s)")
                println("  Avg epoch time: $(round(avg_epoch_time, digits=2))s, " *
                    "ETA: $(round(eta_seconds/60, digits=1)) min")
                
                # Loss information
                println("  Train loss: $(round(metrics["train"], digits=4)) " *
                    "(V: $(round(metrics["train_value_loss"], digits=4)), " *
                    "P: $(round(metrics["train_policy_loss"], digits=4)))")
                println("  Valid loss: $(round(metrics["val"], digits=4)) " *
                    "(V: $(round(metrics["val_value_loss"], digits=4)), " *
                    "P: $(round(metrics["val_policy_loss"], digits=4)))")
                
                if !isnothing(tracker) && tracker.avg_value_loss > 0
                    ratio = get_loss_ratio(tracker)
                    println("  Loss scaling ratio: $(round(ratio, digits=2))")
                end
            else 
                loss_ratio_str = (!isnothing(tracker) && tracker.avg_value_loss > 0) ? 
                                ", R: $(round(get_loss_ratio(tracker), digits=2))" : ""
            
                println("Epoch $epoch/$n_epochs | $(round(print_iter_time, digits=1))s " *
                    "(avg: $(round(avg_epoch_time, digits=2))s, ETA: $(round(eta_seconds/60, digits=1))m) | " *
                    "Train: $(round(metrics["train"], digits=4)) " *
                    "(V: $(round(metrics["train_value_loss"], digits=4)), " *
                    "P: $(round(metrics["train_policy_loss"], digits=4))) | " *
                    "Val: $(round(metrics["val"], digits=4)) " *
                    "(V: $(round(metrics["val_value_loss"], digits=4)), " *
                    "P: $(round(metrics["val_policy_loss"], digits=4)))$loss_ratio_str")

            end
            
            time_for_print_iters = time()
        end
        
        # Save checkpoint
        if epoch % save_freq == 0 && epoch > 0
            save_start = time()
            losses = Dict("train" => Float64(train_loss), "val" => Float64(valid_loss))
            GammaZero.save_checkpoint(solver.model_manager, solver.gnn_model, opt, epoch,
                                    solver.params.domain_name, solver.params.seed, losses)
            save_time = time() - save_start
            #println("  Checkpoint saved ($(round(save_time, digits=2))s)")
        end
        
    end
    
    total_time = time() - total_start_time
    
    # Final summary
    println("\n" * "="^60)
    println("Training Complete")
    println("="^60)
    println("Total time: $(round(total_time/60, digits=1)) minutes")
    println("Average epoch: $(round(mean(epoch_times), digits=2))s")
    
    final_metrics = training_history[end]
    println("\nFinal performance:")
    println("  Train loss: $(round(final_metrics["train"], digits=4))")
    println("  Valid loss: $(round(final_metrics["val"], digits=4))")
    println("="^60)

    # Save final results
    if !isnothing(solver.results_manager)
        training_results = Dict(
            "final_train_loss" => solver.training_losses[end],
            "final_valid_loss" => solver.validation_losses[end],
            "best_valid_loss" => best_val_loss,
            "n_epochs" => n_epochs,
            "training_losses" => solver.training_losses,
            "validation_losses" => solver.validation_losses,
            #"timing_stats" => timing_stats,
            #"timing_summary" => timing_summary,
            #"total_training_time" => total_training_time,
            "train_mode" => solver.gnn_model.train_mode,
            #"policy_weight" => policy_weight
        )
        GammaZero.save_results(solver.results_manager, training_results;
                              experiment_name = "training_$(solver.gnn_model.train_mode)",
                              eval_mode = "final")
    end
    
    return solver.gnn_model 
end

function validate_batch_data(batch)
    graph, values, policies = batch
    
    # Check node features
    for (key, data) in graph.graph.ndata
        if any(isnan.(data.x)) || any(isinf.(data.x))
            println("WARNING: NaN/Inf in node features for $key")
            return false
        end
    end
    
    # Check values and policies
    if any(isnan.(values)) || any(isinf.(values))
        println("WARNING: NaN/Inf in target values")
        return false
    end
    
    if any(isnan.(policies)) || any(isinf.(policies))
        println("WARNING: NaN/Inf in target policies")
        return false
    end
    
    return true
end

function analyze_action_features(model::GNN_ValPolicy_Fast, dataset::GraphDataset; 
                                 num_batches::Int=5, device=cpu)
    println("="^60)
    println("ACTION FEATURE ANALYSIS")
    println("="^60)
    
    all_action_features = []
    all_action_labels = []
    all_global_features = []
    batch_action_counts = []
    
    for (batch_idx, batch) in enumerate(dataset.train_loader)
        batch_idx > num_batches && break
        
        # Get the batch
        batch_graph = move_batch_to_device(batch[1], device)
        target_policies = batch[3]
        
        # Run encoder to get features
        encoder_output = model.encoder(batch_graph)
        node_features = encoder_output.nodes
        global_features = encoder_output.globals
        
        # Get action information from batch_info
        batch_info = batch_graph.batch_info
        action_indices = batch_info.action_positions
        action_to_position = batch_info.action_to_position
        action_to_graph = batch_info.action_to_graph
        
        if !isempty(action_indices)
            # Extract action features
            action_features = node_features[:, action_indices]
            
            # Get true labels for these actions
            action_labels = []
            for (idx, graph_idx) in enumerate(action_to_graph)
                pos = action_to_position[idx]
                true_label = argmax(target_policies[:, graph_idx])
                push!(action_labels, pos == true_label ? 1 : 0)
            end
            
            push!(all_action_features, action_features)
            push!(all_action_labels, action_labels)
            push!(all_global_features, global_features)
            push!(batch_action_counts, size(action_features, 2))
            
            println("\nBatch $batch_idx:")
            println("  Number of actions: $(size(action_features, 2))")
            println("  Feature dimension: $(size(action_features, 1))")
            println("  Action feature stats:")
            println("    Mean: $(mean(action_features))")
            println("    Std: $(std(action_features))")
            println("    Range: [$(minimum(action_features)), $(maximum(action_features))]")
            
            # Compute variance across actions (should be high if features are different)
            variance_across_actions = mean(std(action_features, dims=2))
            println("    Average std across actions: $variance_across_actions")
            
            if variance_across_actions < 0.01
                println("    ⚠️ WARNING: Very low variance across actions!")
            end
            
            # Sample some action features to inspect
            if size(action_features, 2) >= 3
                println("  Sample action features (first 5 dims of 3 actions):")
                for i in 1:min(3, size(action_features, 2))
                    sample = action_features[1:min(5, end), i]
                    println("    Action $i: $sample...")
                end
            end
        end
    end
    
    # Detailed analysis on collected features
    if !isempty(all_action_features)
        println("\n" * "-"^40)
        println("AGGREGATE ANALYSIS")
        println("-"^40)
        
        # Concatenate all action features
        all_features_cat = hcat(all_action_features...)
        
        # 1. Feature diversity analysis
        println("\n1. Feature Diversity:")
        feature_stds = std(all_features_cat, dims=2)
        println("  Per-dimension std (first 10): $(feature_stds[1:min(10, end)])")
        dead_features = sum(feature_stds .< 1e-6)
        println("  Dead features (std < 1e-6): $dead_features / $(length(feature_stds))")
        
        # 2. Action similarity matrix (compute distances between actions)
        println("\n2. Pairwise Action Distances:")
        n_samples = min(100, size(all_features_cat, 2))
        sample_features = all_features_cat[:, 1:n_samples]
        
        # Compute pairwise L2 distances
        distances = zeros(Float32, n_samples, n_samples)
        for i in 1:n_samples
            for j in i+1:n_samples
                dist = norm(sample_features[:, i] - sample_features[:, j])
                distances[i, j] = dist
                distances[j, i] = dist
            end
        end
        
        println("  Distance matrix stats:")
        println("    Mean distance: $(mean(distances[distances .> 0]))")
        println("    Std distance: $(std(distances[distances .> 0]))")
        println("    Min non-zero distance: $(minimum(distances[distances .> 0]))")
        println("    Max distance: $(maximum(distances))")
        
        # Check if all actions are nearly identical
        if maximum(distances) < 0.1
            println("  ❌ CRITICAL: All actions have nearly identical features!")
        elseif mean(distances[distances .> 0]) < 0.5
            println("  ⚠️ WARNING: Actions have very similar features")
        end
        
        # 3. Clustering analysis - do actions naturally cluster?
        println("\n3. Action Clustering (by position):")
        position_features = Dict{Int, Vector{Vector{Float32}}}()
        
        # Re-iterate through loader to get batch_info
        for (batch_idx, batch) in enumerate(dataset.train_loader)
            batch_idx > length(all_action_features) && break
            
            features = all_action_features[batch_idx]
            batch_graph = move_batch_to_device(batch[1], device)
            positions = batch_graph.batch_info.action_to_position
            
            # Make sure we don't exceed the number of columns in features
            n_actions = min(length(positions), size(features, 2))
            
            for idx in 1:n_actions
                pos = positions[idx]
                if !haskey(position_features, pos)
                    position_features[pos] = []
                end
                push!(position_features[pos], vec(features[:, idx]))
            end
        end
        
        # Analyze features by position
        for pos in sort(collect(keys(position_features)))
            if length(position_features[pos]) > 0
                pos_features_mat = hcat(position_features[pos]...)
                pos_mean = mean(pos_features_mat, dims=2)
                pos_std = mean(std(pos_features_mat, dims=2))
                println("  Position $pos: $(length(position_features[pos])) samples, avg std: $pos_std")
                
                # Check if position 3 is special
                if pos == 3 && length(position_features[pos]) > 10
                    println("    → Action 3 mean (first 5 dims): $(pos_mean[1:min(5, end)])")
                end
            end
        end
        
        # 4. Compare winning vs non-winning action features
        println("\n4. Winning vs Non-winning Actions:")
        winning_features = []
        losing_features = []
        
        for (features, labels) in zip(all_action_features, all_action_labels)
            for (idx, label) in enumerate(labels)
                if label == 1
                    push!(winning_features, features[:, idx])
                else
                    push!(losing_features, features[:, idx])
                end
            end
        end
        
        if !isempty(winning_features) && !isempty(losing_features)
            win_mat = hcat(winning_features...)
            lose_mat = hcat(losing_features...)
            
            println("  Winning actions: $(size(win_mat, 2)) samples")
            println("    Mean norm: $(mean(norm.(eachcol(win_mat))))")
            println("    Mean: $(mean(win_mat))")
            
            println("  Losing actions: $(size(lose_mat, 2)) samples")  
            println("    Mean norm: $(mean(norm.(eachcol(lose_mat))))")
            println("    Mean: $(mean(lose_mat))")
            
            # Compute distance between winning and losing centroids
            win_centroid = mean(win_mat, dims=2)
            lose_centroid = mean(lose_mat, dims=2)
            centroid_distance = norm(win_centroid - lose_centroid)
            println("  Distance between win/lose centroids: $centroid_distance")
            
            if centroid_distance < 0.1
                println("  ❌ Winning and losing actions have nearly identical features!")
            end
        end
        
        # 5. Check correlation with global features
        println("\n5. Action-Global Feature Correlation:")
        first_batch_actions = all_action_features[1]
        first_batch_global = all_global_features[1]
        
        # For each action, compute its similarity to the global feature
        global_broadcast = first_batch_global[:, 1]  # Take first global
        for i in 1:min(5, size(first_batch_actions, 2))
            correlation = sum(first_batch_actions[:, i] .* global_broadcast) / 
                         (norm(first_batch_actions[:, i]) * norm(global_broadcast))
            println("  Action $i correlation with global: $correlation")
        end
    end
    
    println("\n" * "="^60)
    println("END OF ACTION FEATURE ANALYSIS")
    println("="^60)
end

"""
Analyzes the raw input features of action nodes across a dataset to check
if they are sufficiently distinct *before* being processed by the GNN.
This helps diagnose if the problem is in the feature engineering or in the model.
"""
function analyze_raw_input_features(dataset::GraphDataset; 
                                    num_batches::Int=5, device=cpu)
    println("="^60)
    println("RAW INPUT ACTION FEATURE ANALYSIS")
    println("="^60)
    
    all_action_features = []
    all_action_labels = []
    
    # --- Main Loop: Iterate through data to collect raw features ---
    for (batch_idx, batch) in enumerate(dataset.train_loader)
        batch_idx > num_batches && break
        
        batch_graph_container = move_batch_to_device(batch[1], device)
        target_policies = batch[3]
        
        # KEY CHANGE: Access raw features directly from the graph data, NOT the model output.
        raw_node_features = batch_graph_container.graph.ndata[:regular].x
        
        # Get action information from batch_info
        batch_info = batch_graph_container.batch_info
        action_indices = batch_info.action_positions
        action_to_position = batch_info.action_to_position
        action_to_graph = batch_info.action_to_graph
        
        if !isempty(action_indices)
            # Extract the raw features for nodes that are actions
            action_features = raw_node_features[:, action_indices]
            
            # Determine "winning" (1) vs "losing" (0) actions from the target policy
            action_labels = []
            for (idx, graph_idx) in enumerate(action_to_graph)
                pos = action_to_position[idx]
                true_label = argmax(target_policies[:, graph_idx])
                push!(action_labels, pos == true_label ? 1 : 0)
            end
            
            push!(all_action_features, action_features)
            push!(all_action_labels, action_labels)
            
            println("\nBatch $batch_idx:")
            println("  Number of actions: $(size(action_features, 2))")
            println("  Raw feature dimension: $(size(action_features, 1))")
            println("  Raw action feature stats:")
            println("    Mean: $(mean(action_features))")
            println("    Std: $(std(action_features))")
            println("    Range: [$(minimum(action_features)), $(maximum(action_features))]")
        end
    end
    
    # --- Aggregate Analysis: Perform diagnostics on all collected raw features ---
    if !isempty(all_action_features)
        println("\n" * "-"^40)
        println("AGGREGATE ANALYSIS OF RAW FEATURES")
        println("-"^40)
        
        all_features_cat = hcat(all_action_features...)
        all_labels_cat = vcat(all_action_labels...)
        
        # 1. Feature Diversity Analysis
        println("\n1. Raw Feature Diversity:")
        feature_stds = std(all_features_cat, dims=2)
        println("  Per-dimension std (first 10): $(feature_stds[1:min(10, end)])")
        dead_features = sum(feature_stds .< 1e-6)
        println("  Dead features (std < 1e-6): $dead_features / $(length(feature_stds))")
        
        # 2. Winning vs. Non-winning Action Comparison (CRITICAL DIAGNOSTIC)
        println("\n2. Winning vs Non-winning Raw Actions:")
        winning_indices = findall(isone, all_labels_cat)
        losing_indices = findall(iszero, all_labels_cat)
        
        if !isempty(winning_indices) && !isempty(losing_indices)
            win_mat = all_features_cat[:, winning_indices]
            lose_mat = all_features_cat[:, losing_indices]
            
            println("  Winning actions: $(size(win_mat, 2)) samples")
            println("  Losing actions: $(size(lose_mat, 2)) samples")
            
            # Compute the distance between the average "winning" and "losing" feature vectors
            win_centroid = mean(win_mat, dims=2)
            lose_centroid = mean(lose_mat, dims=2)
            centroid_distance = norm(win_centroid - lose_centroid)
            
            println("\n  Distance between win/lose centroids: $centroid_distance")
            
            if centroid_distance < 0.1
                println("  ❌ CRITICAL FINDING: Raw features for winning and losing actions are nearly identical!")
                println("     This suggests the feature engineering is not capturing the necessary information.")
            elseif centroid_distance < 0.5
                println("  ⚠️ WARNING: Weak separation between winning and losing actions. The GNN has a difficult task.")
            else
                println("  ✅ GOOD: Raw features show clear separation between winning and losing actions.")
            end
        end
    end
    
    println("\n" * "="^60)
    println("END OF RAW INPUT ANALYSIS")
    println("="^60)
end

"""
Analyzes "augmented" action features by combining a node's raw features with
the mean of its immediate neighbors' features. This simulates one round of
message passing to see if local context helps distinguish actions.
"""
function analyze_augmented_features(dataset::GraphDataset; 
                                    num_batches::Int=5, device=cpu)
    println("="^60)
    println("AUGMENTED (NEIGHBORHOOD) FEATURE ANALYSIS")
    println("="^60)
    
    all_augmented_features = []
    all_action_labels = []
    
    # --- Main Loop ---
    for (batch_idx, batch) in enumerate(dataset.train_loader)
        batch_idx > num_batches && break
        
        batch_graph_container = move_batch_to_device(batch[1], device)
        target_policies = batch[3]
        
        raw_node_features = batch_graph_container.graph.ndata[:regular].x
        batch_info = batch_graph_container.batch_info
        
        # Get graph structure for finding neighbors
        src_nodes, dst_nodes = batch_graph_container.graph.graph[(:regular, :connects, :regular)]

        action_indices = batch_info.action_positions
        if isempty(action_indices) continue end

        # --- Augmentation Logic ---
        # Pre-build an adjacency list for efficient neighbor lookup
        adj = [Int[] for _ in 1:size(raw_node_features, 2)]
        for (u, v) in zip(src_nodes, dst_nodes)
            push!(adj[u], v)
            push!(adj[v], u) # Assuming undirected edges for neighborhood
        end

        current_batch_augmented = []
        for action_node_idx in action_indices
            # 1. Get the action's own features
            action_feature_vec = raw_node_features[:, action_node_idx]
            
            # 2. Get its neighbors' features
            neighbor_indices = adj[action_node_idx]
            
            local aggregated_neighbor_features
            if isempty(neighbor_indices)
                # If an action has no neighbors, use a zero vector for the neighbor part
                aggregated_neighbor_features = zeros(Float32, size(raw_node_features, 1))
            else
                neighbor_features = raw_node_features[:, neighbor_indices]
                # 3. Aggregate them (mean is a simple, effective choice)
                aggregated_neighbor_features = mean(neighbor_features, dims=2)
            end
            
            # 4. Create the augmented feature vector
            augmented_feature = vcat(action_feature_vec, vec(aggregated_neighbor_features))
            push!(current_batch_augmented, augmented_feature)
        end
        
        augmented_features_matrix = hcat(current_batch_augmented...)
        
        # --- Collect data for aggregate analysis ---
        action_labels = []
        for (idx, graph_idx) in enumerate(batch_info.action_to_graph)
            pos = batch_info.action_to_position[idx]
            true_label = argmax(target_policies[:, graph_idx])
            push!(action_labels, pos == true_label ? 1 : 0)
        end
        
        push!(all_augmented_features, augmented_features_matrix)
        push!(all_action_labels, action_labels)

        println("\nBatch $batch_idx:")
        println("  Augmented feature dimension: $(size(augmented_features_matrix, 1))")
    end
    
    # --- Aggregate Analysis ---
    if !isempty(all_augmented_features)
        println("\n" * "-"^40)
        println("AGGREGATE ANALYSIS OF AUGMENTED FEATURES")
        println("-"^40)
        
        all_features_cat = hcat(all_augmented_features...)
        all_labels_cat = vcat(all_action_labels...)
        
        # Winning vs. Non-winning Action Comparison
        println("\nWinning vs Non-winning Augmented Actions:")
        winning_indices = findall(isone, all_labels_cat)
        losing_indices = findall(iszero, all_labels_cat)
        
        if !isempty(winning_indices) && !isempty(losing_indices)
            win_mat = all_features_cat[:, winning_indices]
            lose_mat = all_features_cat[:, losing_indices]
            
            win_centroid = mean(win_mat, dims=2)
            lose_centroid = mean(lose_mat, dims=2)
            centroid_distance = norm(win_centroid - lose_centroid)
            
            println("  Distance between win/lose centroids: $centroid_distance")
            
            if centroid_distance < 0.2
                println("  ❌ CRITICAL FINDING: Even with local neighborhood info, actions are poorly distinguished.")
                println("     The problem likely lies in the fundamental graph structure or edge features.")
            elseif centroid_distance > 0.5
                println("  ✅ GREAT NEWS: The distinguishing signal IS in the local neighborhood!")
                println("     This confirms your hypothesis. The GNN has the info it needs, but may be struggling to learn from it.")
            else
                println("  - OKAY: Some separation exists, but it's not a very strong signal.")
            end
        end
    end
    
    println("\n" * "="^60)
    println("END OF AUGMENTED FEATURE ANALYSIS")
    println("="^60)
end

"""
Compares the feature vector of a single action across two different graphs
to verify that its features are state-dependent.
"""
function compare_action_across_states(
    graph_A::Any,
    graph_B::Any,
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
function find_node_by_name(graph, node_name)
    if haskey(graph.node_index, node_name)
        idx = graph.node_index[node_name]
        return graph.regular_nodes[idx]
    end
    return nothing
end


function audit_action_optimality_comprehensive(dataset::GraphDataset, action_name::String)
    println("="^60)
    println("🔬 COMPREHENSIVE AUDIT FOR ACTION: '$action_name'")
    println("="^60)

    optimal_graphs = []
    suboptimal_graphs = []

    # --- 1. Find relevant examples in the dataset ---
    action_idx = -1
    for data in dataset.data
        if !isnothing(data.hetero_graph)
            node_names = [n.name for n in data.hetero_graph.regular_nodes if n.node_type == :action]
            idx = findfirst(==(action_name), node_names)
            if !isnothing(idx)
                action_idx = idx
                break
            end
        end
    end

    if action_idx == -1
        println("Could not find action '$action_name' in the dataset.")
        return
    end

    # Collect graphs
    for data in dataset.data
        if !isnothing(data.hetero_graph) && length(data.policy) >= action_idx
            if !isnothing(find_node_by_name(data.hetero_graph, action_name))
                if data.policy[action_idx] == 1.0
                    push!(optimal_graphs, data.hetero_graph)
                else
                    push!(suboptimal_graphs, data.hetero_graph)
                end
            end
        end
    end

    if isempty(optimal_graphs) || isempty(suboptimal_graphs)
        println("Insufficient examples: $(length(optimal_graphs)) optimal, $(length(suboptimal_graphs)) suboptimal")
        return
    end

    println("Dataset: $(length(optimal_graphs)) optimal, $(length(suboptimal_graphs)) suboptimal instances")

    # --- 2. Extract all features ---
    opt_features = hcat([find_node_by_name(g, action_name).features for g in optimal_graphs]...)
    subopt_features = hcat([find_node_by_name(g, action_name).features for g in suboptimal_graphs]...)

    # --- 3. Compute comprehensive statistics ---
    opt_centroid = mean(opt_features, dims=2)
    subopt_centroid = mean(subopt_features, dims=2)
    centroid_dist = norm(opt_centroid - subopt_centroid)
    
    println("\n" * "="^40)
    println("OVERALL SEPARATION")
    println("="^40)
    println("Centroid Distance: $(round(centroid_dist, digits=4))")
    
    # --- 4. Per-Feature Analysis ---
    println("\n" * "="^40)
    println("PER-FEATURE DISCRIMINATION ANALYSIS")
    println("="^40)
    
    feature_stats = []
    for i in 1:80
        opt_mean = mean(opt_features[i, :])
        subopt_mean = mean(subopt_features[i, :])
        opt_std = std(opt_features[i, :])
        subopt_std = std(subopt_features[i, :])
        
        # Mean difference (how much the feature differs between classes)
        mean_diff = abs(opt_mean - subopt_mean)
        
        # Cohen's d (effect size - accounts for variance)
        pooled_std = sqrt((opt_std^2 + subopt_std^2) / 2)
        cohens_d = pooled_std > 0 ? mean_diff / pooled_std : 0.0
        
        # Check if feature is constant (useless)
        is_constant = opt_std < 1e-6 && subopt_std < 1e-6
        
        push!(feature_stats, (
            idx = i,
            opt_mean = opt_mean,
            subopt_mean = subopt_mean,
            mean_diff = mean_diff,
            opt_std = opt_std,
            subopt_std = subopt_std,
            cohens_d = cohens_d,
            is_constant = is_constant
        ))
    end
    
    # Sort by discrimination power (Cohen's d)
    sort!(feature_stats, by=x->x.cohens_d, rev=true)
    
    # --- 5. Show most discriminative features ---
    println("\nTOP 15 MOST DISCRIMINATIVE FEATURES (by Cohen's d):")
    println("-"^80)
    @printf "%-8s %-12s %-12s %-12s %-12s %-12s\n" "Feature" "Opt Mean" "Subopt Mean" "Diff" "Cohen's d" "Status"
    println("-"^80)
    
    for i in 1:min(15, length(feature_stats))
        stat = feature_stats[i]
        status = stat.is_constant ? "CONST" : (stat.cohens_d > 0.8 ? "HIGH" : stat.cohens_d > 0.5 ? "MED" : "LOW")
        @printf "%-8d %-12.4f %-12.4f %-12.4f %-12.4f %-12s\n" stat.idx stat.opt_mean stat.subopt_mean stat.mean_diff stat.cohens_d status
    end
    
    # --- 6. Identify dead/constant features ---
    println("\n" * "="^40)
    println("FEATURE UTILIZATION ANALYSIS")
    println("="^40)
    
    constant_features = [f.idx for f in feature_stats if f.is_constant]
    low_variance_features = [f.idx for f in feature_stats if f.opt_std < 0.01 && f.subopt_std < 0.01]
    zero_features = [f.idx for f in feature_stats if abs(f.opt_mean) < 1e-6 && abs(f.subopt_mean) < 1e-6]
    
    println("Constant features (no variance): $(length(constant_features))")
    if !isempty(constant_features)
        println("  Indices: $(constant_features[1:min(20, end)])")
    end
    
    println("\nLow variance features (std < 0.01): $(length(low_variance_features))")
    if !isempty(low_variance_features)
        println("  Indices: $(low_variance_features[1:min(20, end)])")
    end
    
    println("\nZero-valued features: $(length(zero_features))")
    if !isempty(zero_features)
        println("  Indices: $(zero_features[1:min(20, end)])")
    end
    
    # --- 7. Feature groups analysis ---
    println("\n" * "="^40)
    println("FEATURE GROUP ANALYSIS")
    println("="^40)
    
    groups = [
        ("Base type indicators", 1:24),
        ("Check-specific", 25:34),
        ("Sample-specific", 35:42),
        ("Movement-specific", 43:52),
        ("Global state", 53:65),
        ("Value estimates", 66:70),
        ("Pairwise comparisons", 71:80)
    ]
    
    for (name, range) in groups
        group_features = [f for f in feature_stats if f.idx in range]
        if !isempty(group_features)
            avg_cohens_d = mean([f.cohens_d for f in group_features])
            active_count = count(f -> !f.is_constant && f.mean_diff > 0.01, group_features)
            println("$name ($(first(range))-$(last(range))):")
            println("  Avg Cohen's d: $(round(avg_cohens_d, digits=3))")
            println("  Active features: $active_count / $(length(range))")
        end
    end
    
    # --- 8. Recommendations ---
    println("\n" * "="^40)
    println("RECOMMENDATIONS")
    println("="^40)
    
    if centroid_dist < 0.5
        println("⚠️ WARNING: Poor class separation (distance < 0.5)")
        println("   The model will struggle to distinguish optimal from suboptimal actions.")
    elseif centroid_dist < 1.0
        println("⚠️ CAUTION: Moderate class separation (0.5 < distance < 1.0)")
        println("   Consider adding more discriminative features.")
    else
        println("✅ GOOD: Adequate class separation (distance > 1.0)")
    end
    
    high_discrim_count = count(f -> f.cohens_d > 0.8, feature_stats)
    if high_discrim_count < 5
        println("\n⚠️ Too few highly discriminative features (Cohen's d > 0.8): $high_discrim_count")
        println("   Add more features that strongly correlate with optimality.")
    end
    
    if length(constant_features) > 30
        println("\n⚠️ Many wasted dimensions: $(length(constant_features)) constant features")
        println("   These features are not contributing to discrimination.")
    end
end


"""
Finds instances of a specific action being optimal and suboptimal in the dataset,
then performs a deep, audit-level comparison of their raw feature representations.
"""
function audit_action_optimality(dataset::GraphDataset, action_name::String)
    println("="^60)
    println("🔬 AUDITING OPTIMAL vs. SUBOPTIMAL FOR ACTION: '$action_name'")
    println("="^60)

    optimal_graphs = []
    suboptimal_graphs = []

    # --- 1. Find relevant examples in the dataset ---
    # First, we need to map the action name to its index in the policy vector.
    # We can infer this from the first data point that contains the action.
    action_idx = -1
    for data in dataset.data
        if !isnothing(data.hetero_graph)
            node_names = [n.name for n in data.hetero_graph.regular_nodes if n.node_type == :action]
            idx = findfirst(==(action_name), node_names)
            if !isnothing(idx)
                action_idx = idx
                break
            end
        end
    end

    if action_idx == -1
        println("Could not find action '$action_name' in the dataset to determine its policy index.")
        return
    end
    println("Inferred policy index for '$action_name' is $action_idx.")

    # Now, collect the graphs
    for data in dataset.data
        if !isnothing(data.hetero_graph) && length(data.policy) >= action_idx
            # Check if the action exists in this specific graph
            if !isnothing(find_node_by_name(data.hetero_graph, action_name))
                if data.policy[action_idx] == 1.0
                    push!(optimal_graphs, data.hetero_graph)
                else
                    push!(suboptimal_graphs, data.hetero_graph)
                end
            end
        end
    end

    if isempty(optimal_graphs) || isempty(suboptimal_graphs)
        println("\n❌ Could not find sufficient examples for comparison.")
        println("Found $(length(optimal_graphs)) optimal instances and $(length(suboptimal_graphs)) suboptimal instances.")
        return
    end

    println("Found $(length(optimal_graphs)) optimal instances and $(length(suboptimal_graphs)) suboptimal instances.")

    # --- 2. Aggregate Analysis ---
    println("\n" * "-"^40)
    println("AGGREGATE ANALYSIS")
    println("-"^40)
    
    opt_features = hcat([find_node_by_name(g, action_name).features for g in optimal_graphs]...)
    subopt_features = hcat([find_node_by_name(g, action_name).features for g in suboptimal_graphs]...)

    opt_centroid = mean(opt_features, dims=2)
    subopt_centroid = mean(subopt_features, dims=2)
    centroid_dist = norm(opt_centroid - subopt_centroid)

    println("Distance between Optimal and Suboptimal centroids: $centroid_dist")

    # --- 3. Feature Variance Analysis ---
    println("\n" * "-"^40)
    println("FEATURE VARIANCE ANALYSIS (State-Dependence Check)")
    println("-"^40)
    println("High variance indicates a feature is changing with the state.")
    @printf "%-10s %-20s %-20s\n" "Feat_Idx" "StdDev (Optimal)" "StdDev (Suboptimal)"
    
    opt_stds = std(opt_features, dims=2)
    subopt_stds = std(subopt_features, dims=2)
    for i in 25:40
         @printf "%-10d %-20.4f %-20.4f\n" i opt_stds[i] subopt_stds[i]
    end


    # --- 4. Sampled Deep Dive Audit ---
    println("\n" * "-"^40)
    println("SAMPLED DEEP DIVE")
    println("-"^40)
    println("Comparing the first found optimal instance vs. the first suboptimal instance.")
    
    # We can reuse the function from before for the detailed printout
    compare_action_across_states(
        optimal_graphs[1], 
        suboptimal_graphs[1], 
        action_name
    )
end

function comprehensive_graph_analysis(model::GNN_ValPolicy_Fast, dataset::GraphDataset; 
                                     num_samples::Int=5, device=cpu)
    println("\n" * "="^60)
    println("COMPREHENSIVE GRAPH ANALYSIS")
    println("="^60)
    
    for (idx, data) in enumerate(Iterators.take(dataset.data, num_samples))
        println("="^40)
        println("SAMPLE $idx")
        println("="^40)
        
        graph = data.graph
        true_value = data.value
        true_policy = data.policy
        optimal_action_idx = argmax(true_policy)
        
        # ==========================================
        # PART 1: RAW INPUT GRAPH ANALYSIS
        # ==========================================
        println("\n📊 RAW INPUT GRAPH STRUCTURE:")
        
        # Analyze node features
        if haskey(graph.ndata, :regular)
            node_features = graph.ndata[:regular].x
            n_nodes = size(node_features, 2)
            n_features = size(node_features, 1)
            
            println("  Total nodes: $n_nodes")
            println("  Features per node: $n_features")
            
            # Decode node types from one-hot encoding (features 1-5)
            node_types = Dict(:action => 0, :object => 0, :predicate => 0, 
                            :location => 0, :goal => 0)
            action_nodes = Int[]
            object_nodes = Int[]
            predicate_nodes = Int[]
            location_nodes = Int[]
            
            for i in 1:n_nodes
                if node_features[1, i] == 1.0  # action
                    node_types[:action] += 1
                    push!(action_nodes, i)
                elseif node_features[2, i] == 1.0  # object
                    node_types[:object] += 1
                    push!(object_nodes, i)
                elseif node_features[3, i] == 1.0  # predicate
                    node_types[:predicate] += 1
                    push!(predicate_nodes, i)
                elseif node_features[4, i] == 1.0  # location
                    node_types[:location] += 1
                    push!(location_nodes, i)
                elseif node_features[5, i] == 1.0  # goal
                    node_types[:goal] += 1
                end
            end
            
            println("\n  Node type breakdown:")
            for (type, count) in node_types
                println("    $type: $count")
            end
            
            # Analyze action nodes in detail
            if !isempty(action_nodes)
                println("\n  🎯 ACTION NODE ANALYSIS:")
                println("    Total actions: $(length(action_nodes))")
                
                # Decode action types (features 6-11)
                action_types = Dict()
                for (j, idx) in enumerate(action_nodes)
                    action_feat = node_features[:, idx]
                    action_type = if action_feat[6] == 1.0
                        "north"
                    elseif action_feat[7] == 1.0
                        "south"
                    elseif action_feat[8] == 1.0
                        "east"
                    elseif action_feat[9] == 1.0
                        "west"
                    elseif action_feat[10] == 1.0
                        "sample"
                    elseif action_feat[11] == 1.0
                        "check"
                    else
                        "unknown"
                    end
                    action_types[j] = action_type
                    
                    if j == optimal_action_idx
                        println("    Action $j ($action_type): ** OPTIMAL **")
                    else
                        println("    Action $j ($action_type)")
                    end
                end
                
                # Check variance in action features
                action_features_matrix = node_features[:, action_nodes]
                feature_variance = var(action_features_matrix, dims=2)
                println("\n    Feature variance across actions:")
                println("      Mean variance: $(mean(feature_variance))")
                println("      Non-zero variance dims: $(sum(feature_variance .> 1e-6))")
                
                # The problem: Do action features encode state-dependent value?
                println("\n    ⚠️ Key Question: Do action features vary with state?")
                # All actions of same type should NOT be identical
                for action_type in ["north", "east", "check"]
                    type_indices = [i for (i,t) in action_types if t == action_type]
                    if length(type_indices) > 1
                        type_features = node_features[:, action_nodes[type_indices]]
                        type_var = mean(var(type_features, dims=2))
                        println("      '$action_type' actions variance: $type_var")
                        if type_var < 1e-6
                            println("        ❌ All '$action_type' actions are IDENTICAL!")
                        end
                    end
                end
            end
            
            # Analyze state encoding
            println("\n  🗺️ STATE REPRESENTATION:")
            if !isempty(location_nodes)
                loc_features = node_features[20:21, location_nodes]  # x,y positions
                println("    Locations: $(length(location_nodes))")
                for (i, loc_idx) in enumerate(location_nodes)
                    pos = loc_features[:, i]
                    println("      Location $i: position = $pos")
                end
            end
            
            if !isempty(object_nodes)
                println("    Objects: $(length(object_nodes))")
                for obj_idx in object_nodes
                    obj_feat = node_features[:, obj_idx]
                    obj_type = if obj_feat[12] == 1.0
                        "rover"
                    elseif obj_feat[13] == 1.0
                        "exit_zone"
                    elseif obj_feat[14] == 1.0
                        belief = obj_feat[22]  # Rock belief
                        "rock (belief=$belief)"
                    else
                        "unknown"
                    end
                    println("      Object: $obj_type")
                end
            end
        end
        
        # ==========================================
        # PART 2: EDGE STRUCTURE ANALYSIS
        # ==========================================
        println("\n  🔗 EDGE ANALYSIS:")
        
        edges = graph.graph[(:regular, :connects, :regular)]
        n_edges = length(edges[1])
        println("    Total edges: $n_edges")
        
        # Analyze edges connected to actions
        action_edges_out = Dict(i => Int[] for i in 1:length(action_nodes))
        action_edges_in = Dict(i => Int[] for i in 1:length(action_nodes))
        
        for (src, dst) in zip(edges[1], edges[2])
            for (i, action_idx) in enumerate(action_nodes)
                if src == action_idx
                    push!(action_edges_out[i], dst)
                elseif dst == action_idx
                    push!(action_edges_in[i], src)
                end
            end
        end
        
        println("\n    Action connectivity:")
        for i in 1:min(3, length(action_nodes))
            println("      Action $i: $(length(action_edges_out[i])) outgoing, $(length(action_edges_in[i])) incoming")
        end
        
        # Check edge features if they exist
        if haskey(graph.edata, (:regular, :connects, :regular))
            edata = graph.edata[(:regular, :connects, :regular)]
            println("\n    Edge features exist: checking properties...")
            
            # Try to access edge features
            try
                # For edges from actions, check if features vary
                action_edge_indices = Int[]
                for (i, (src, dst)) in enumerate(zip(edges[1], edges[2]))
                    if src in action_nodes || dst in action_nodes
                        push!(action_edge_indices, i)
                    end
                end
                
                println("      Edges involving actions: $(length(action_edge_indices))")
                
                # Here you'd analyze edge features if accessible
                # This depends on your DataStore implementation
            catch e
                println("      Could not analyze edge features: $e")
            end
        end
        
        # ==========================================
        # PART 3: POST-ENCODER ANALYSIS
        # ==========================================
        println("\n  🧠 POST-ENCODER FEATURES:")
        
        # Process through encoder
        batched = BatchedHeteroGraph([graph])
        batched = move_batch_to_device(batched, device)
        
        encoder_output = model.encoder(batched)
        encoded_nodes = encoder_output.nodes
        encoded_global = encoder_output.globals
        
        println("    Encoded node dims: $(size(encoded_nodes))")
        println("    Encoded global dims: $(size(encoded_global))")
        
        # Extract encoded action features
        if !isempty(action_nodes)
            encoded_actions = encoded_nodes[:, action_nodes]
            
            println("\n    Encoded action analysis:")
            println("      Feature dimension: $(size(encoded_actions, 1))")
            println("      Mean norm: $(mean(norm.(eachcol(encoded_actions))))")
            
            # Compute pairwise distances
            distances = Float32[]
            for i in 1:size(encoded_actions, 2)
                for j in i+1:size(encoded_actions, 2)
                    push!(distances, norm(encoded_actions[:, i] - encoded_actions[:, j]))
                end
            end
            
            if !isempty(distances)
                println("      Distance stats:")
                println("        Mean: $(mean(distances))")
                println("        Min: $(minimum(distances))")
                println("        Max: $(maximum(distances))")
                
                if maximum(distances) < 0.5
                    println("        ❌ Actions too similar after encoding!")
                end
            end
            
            # Check if optimal action is distinguishable
            if optimal_action_idx <= length(action_nodes)
                opt_features = encoded_actions[:, optimal_action_idx]
                other_indices = setdiff(1:size(encoded_actions,2), optimal_action_idx)
                
                if !isempty(other_indices)
                    other_features = encoded_actions[:, other_indices]
                    dists_to_optimal = [norm(opt_features - other_features[:, i]) 
                                       for i in 1:size(other_features, 2)]
                    
                    println("\n      Optimal action distinguishability:")
                    println("        Mean distance to optimal: $(mean(dists_to_optimal))")
                    println("        Min distance to optimal: $(minimum(dists_to_optimal))")
                    
                    closest_idx = argmin(dists_to_optimal)
                    println("        Closest action to optimal: #$closest_idx")
                end
            end
        end
        
        # ==========================================
        # PART 4: CRITICAL DIAGNOSTICS
        # ==========================================
        println("\n  ⚡ CRITICAL CHECKS:")
        
        # Check 1: Are states actually different across samples?
        if idx > 1 && haskey(graph.ndata, :regular)
            println("    Checking if state changed from previous sample...")
            # You'd compare with previous sample here
        end
        
        # Check 2: Information flow analysis
        println("\n    Information flow potential:")
        println("      Can actions 'see' the state? ")
        println("        → Via edges: $(n_edges > 0 ? "Yes" : "No")")
        println("        → Via global: Always yes")
        
        # Check 3: Feature engineering quality
        println("\n    Feature engineering assessment:")
        issues = String[]
        
        if !isempty(action_nodes)
            action_features_matrix = node_features[:, action_nodes]
            if mean(var(action_features_matrix, dims=2)) < 0.01
                push!(issues, "Actions lack diversity")
            end
        end
        
        # Check if edges have meaningful weights
        # (This would need actual edge feature access)
        
        if isempty(issues)
            println("      ✅ No obvious issues detected")
        else
            for issue in issues
                println("      ❌ $issue")
            end
        end
    end
    
    # ==========================================
    # PART 5: CROSS-SAMPLE ANALYSIS
    # ==========================================
    println("\n" * "="^60)
    println("CROSS-SAMPLE PATTERNS")
    println("="^60)
    
    all_states = []
    all_optimal_actions = []
    
    for (idx, data) in enumerate(Iterators.take(dataset.data, min(10, length(dataset.data))))
        graph = data.graph
        if haskey(graph.ndata, :regular)
            node_features = graph.ndata[:regular].x
            
            # Extract state signature (rover position + rock beliefs)
            location_nodes = findall(i -> node_features[4, i] == 1.0, 1:size(node_features, 2))
            rock_nodes = findall(i -> node_features[14, i] == 1.0, 1:size(node_features, 2))
            
            state_sig = Dict()
            if !isempty(location_nodes)
                state_sig["rover_pos"] = node_features[20:21, location_nodes[1]]
            end
            if !isempty(rock_nodes)
                state_sig["rock_beliefs"] = [node_features[22, i] for i in rock_nodes]
            end
            
            push!(all_states, state_sig)
            push!(all_optimal_actions, argmax(data.policy))
        end
    end
    
    # Check for duplicate states with different optimal actions
    println("\n  State diversity check:")
    unique_states = length(unique(all_states))
    println("    Unique states: $unique_states / $(length(all_states))")
    
    if unique_states < length(all_states)
        println("    ⚠️ WARNING: Duplicate states detected!")
        println("    This could indicate:")
        println("      - Sequential data from same episode")
        println("      - Data collection issues")
        println("      - Non-Markovian optimal actions")
    end
    
    println("\n" * "="^60)
    println("END OF ANALYSIS")
    println("="^60)
end

function verify_training_data_quality(dataset)
    issues = []
    
    # Check 1: State diversity
    states = [extract_state(d.graph) for d in dataset.data]
    unique_states = unique(states)
    if length(unique_states) < length(states) * 0.9
        push!(issues, "Low state diversity: $(length(unique_states))/$(length(states)) unique")
    end
    
    # Check 2: Policy diversity  
    policies = [d.policy for d in dataset.data]
    unique_policies = unique(policies)
    if length(unique_policies) < length(policies) * 0.5
        push!(issues, "Low policy diversity: many identical optimal actions")
    end
    
    # Check 3: Contradictions
    state_to_policy = Dict()
    for (s, p) in zip(states, policies)
        if haskey(state_to_policy, s)
            if state_to_policy[s] != p
                push!(issues, "Same state has different optimal actions!")
            end
        else
            state_to_policy[s] = p
        end
    end
    
    # Check 4: Action coverage
    action_counts = zeros(Int, maximum(length(p) for p in policies))
    for p in policies
        action_counts[argmax(p)] += 1
    end
    
    if maximum(action_counts) > length(policies) * 0.5
        push!(issues, "Action imbalance: $(maximum(action_counts))/$(length(policies)) same action")
    end
    
    return issues
end


function move_batch_to_device(bg::BatchedHeteroGraph, device)
    # Try the simple approach first - Flux.gpu should handle nested structures
    if device == gpu
        # This might work if GNNGraphs implements proper Functors
        new_graph = bg.graph |> gpu
        return BatchedHeteroGraph(new_graph, bg.batch_info)
    else
        # For CPU, just return as-is
        return bg
    end
end

# Helper function to calculate timing summary statistics
function calculate_timing_summary(timing_stats::Dict, total_time::Float64)
    summary = Dict{String, Any}()
    
    # Calculate statistics for each timing component
    for (key, values) in timing_stats
        if !isempty(values)
            summary[key] = Dict(
                "total" => sum(values),
                "mean" => mean(values),
                "std" => length(values) > 1 ? std(values) : 0.0,
                "min" => minimum(values),
                "max" => maximum(values),
                "count" => length(values)
            )
        end
    end
    
    # Calculate percentages of total time
    if haskey(summary, "epoch_total")
        total_epoch_time = summary["epoch_total"]["total"]
        percentages = Dict{String, Float64}()
        
        # Main components
        for key in ["train_epoch", "valid_epoch", "checkpoint_save"]
            if haskey(summary, key)
                percentages[key] = (summary[key]["total"] / total_epoch_time) * 100
            end
        end
        
        # Detailed training components (as % of training time)
        if haskey(summary, "train_epoch")
            train_total = summary["train_epoch"]["total"]
            train_percentages = Dict{String, Float64}()
            for key in ["train_data_loading", "train_forward", "train_backward", "train_optimizer"]
                if haskey(summary, key)
                    train_percentages[key] = (summary[key]["total"] / train_total) * 100
                end
            end
            summary["train_percentages"] = train_percentages
        end
        
        # Detailed validation components (as % of validation time)
        if haskey(summary, "valid_epoch")
            valid_total = summary["valid_epoch"]["total"]
            valid_percentages = Dict{String, Float64}()
            for key in ["valid_data_loading", "valid_forward"]
                if haskey(summary, key)
                    valid_percentages[key] = (summary[key]["total"] / valid_total) * 100
                end
            end
            summary["valid_percentages"] = valid_percentages
        end
        
        summary["main_percentages"] = percentages
    end
    
    summary["total_time"] = total_time
    return summary
end

# Helper function to print final timing report
function print_final_timing_report(summary::Dict, n_epochs::Int, total_time::Float64)
    println("\n" * "=" ^ 80)
    println("⏱️  TRAINING TIMING REPORT")
    println("=" ^ 80)
    
    println("\n📈 Overall Statistics:")
    println("  • Total training time: $(round(total_time, digits=2)) seconds")
    println("  • Average time per epoch: $(round(summary["epoch_total"]["mean"], digits=3)) seconds")
    println("  • Time per epoch range: [$(round(summary["epoch_total"]["min"], digits=3)), $(round(summary["epoch_total"]["max"], digits=3))] seconds")
    
    # Main component breakdown
    println("\n📊 Main Components (% of total epoch time):")
    println("  • Training:    $(round(summary["main_percentages"]["train_epoch"], digits=1))%")
    println("  • Validation:  $(round(summary["main_percentages"]["valid_epoch"], digits=1))%")
    if haskey(summary["main_percentages"], "checkpoint_save")
        println("  • Checkpoints: $(round(summary["main_percentages"]["checkpoint_save"], digits=1))%")
    end
    
    # Training breakdown
    println("\n🏋️ Training Phase Breakdown (% of training time):")
    train_pct = summary["train_percentages"]
    println("  • Data loading: $(round(get(train_pct, "train_data_loading", 0.0), digits=1))%")
    println("  • Forward pass: $(round(get(train_pct, "train_forward", 0.0), digits=1))%")
    println("  • Backward pass: $(round(get(train_pct, "train_backward", 0.0), digits=1))%")
    println("  • Optimizer update: $(round(get(train_pct, "train_optimizer", 0.0), digits=1))%")
    
    # Validation breakdown
    println("\n✅ Validation Phase Breakdown (% of validation time):")
    valid_pct = summary["valid_percentages"]
    println("  • Data loading: $(round(get(valid_pct, "valid_data_loading", 0.0), digits=1))%")
    println("  • Forward pass: $(round(get(valid_pct, "valid_forward", 0.0), digits=1))%")
    
    # Absolute time statistics
    println("\n⏳ Absolute Time Statistics (seconds):")
    println("  Training per epoch:   $(round(summary["train_epoch"]["mean"], digits=3)) ± $(round(summary["train_epoch"]["std"], digits=3))")
    println("  Validation per epoch: $(round(summary["valid_epoch"]["mean"], digits=3)) ± $(round(summary["valid_epoch"]["std"], digits=3))")
    
    # Performance insights
    println("\n💡 Performance Insights:")
    
    # Identify bottlenecks
    train_bottleneck = findmax(Dict(
        "Data loading" => get(train_pct, "train_data_loading", 0.0),
        "Forward pass" => get(train_pct, "train_forward", 0.0),
        "Backward pass" => get(train_pct, "train_backward", 0.0),
        "Optimizer" => get(train_pct, "train_optimizer", 0.0)
    ))
    
    println("  • Training bottleneck: $(train_bottleneck[2]) ($(round(train_bottleneck[1], digits=1))% of training time)")
    
    # Calculate throughput if batch information is available
    if haskey(summary, "train_epoch") && summary["train_epoch"]["count"] > 0
        epochs_per_hour = 3600.0 / summary["epoch_total"]["mean"]
        println("  • Throughput: ~$(round(epochs_per_hour, digits=1)) epochs/hour")
    end
    
    println("=" ^ 80)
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

function POMDPs.action(policy::GammaZeroPolicy, b)
    # For direct policy usage (RAW_POLICY mode)
    # This will only be called when not using MCTS
    graph = policy.graph_converter(b)
    batched_graph = BatchedHeteroGraph([graph])
    
    # Get policy output (when you implement policy head)
    # For now return random
    #return rand(actions(b.mdp))
    return 0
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


end