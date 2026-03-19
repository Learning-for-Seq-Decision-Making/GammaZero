# lightdark_graph.jl - LightDark specific graph implementation for GammaZero

include(joinpath(@__DIR__, "..", "src", "GammaZero.jl"))

using .GammaZero
using LightDark
using POMDPs
using POMDPTools
using ParticleFilters
using Random
using StatsBase
using Statistics
using Flux
using GraphNeuralNetworks
using MCTS  
using Plots

# Include the graph conversion code you provided
include("lightdark_graph_conversion.jl")  # This would contain your graph conversion code

# LightDark-specific GNN architecture
function create_lightdark_gnn(params::GammaZero.GNNParameters)
    # Custom architecture for LightDark
    
    # Node encoder based on node type
    node_encoder = Chain(
        Dense(params.node_feature_dim, params.hidden_dim),
        LayerNorm(params.hidden_dim),
        x -> relu.(x)
    )
    
    # Message passing layers
    conv_layers = []
    for i in 1:params.n_layers
        if i == 1
            in_dim = params.hidden_dim
        else
            in_dim = params.hidden_dim
        end
        
        # Use different convolutions based on layer
        if i <= 2
            conv = GCNConv(in_dim => params.hidden_dim, relu)
        else
            conv = GATConv(in_dim => params.hidden_dim, relu; heads=4, concat=false)
        end
        
        push!(conv_layers, conv)
        
        if params.use_batch_norm
            push!(conv_layers, x -> BatchNorm(params.hidden_dim)(x))
        end
    end
    
    # Readout layers
    readout = GlobalPool(:mean)
    
    # Task-specific heads
    value_head = Chain(
        Dense(params.hidden_dim, params.hidden_dim),
        LayerNorm(params.hidden_dim),
        relu,
        Dropout(0.1),
        Dense(params.hidden_dim, 64),
        relu,
        Dense(64, 1),
        x -> tanh.(x) * 10.0  # Scale to [-10, 10] for LightDark rewards
    )
    
    policy_head = Chain(
        Dense(params.hidden_dim, params.hidden_dim),
        LayerNorm(params.hidden_dim),
        relu,
        Dropout(0.1),
        Dense(params.hidden_dim, 64),
        relu,
        Dense(64, params.n_actions),
        softmax
    )
    
    # Full model
    function model(g::GNNGraph)
        # Initial node encoding
        x = g.ndata.x
        h = node_encoder(x)
        
        # Message passing
        for conv in conv_layers
            if conv isa GCNConv || conv isa GATConv || conv isa GraphConv
                h = conv(g, h)
            else
                h = conv(h)  # For BatchNorm, Dropout, etc.
            end
        end
        
        # Global readout
        h_global = readout(g, h)
        
        # Output heads
        value = value_head(h_global)
        policy = policy_head(h_global)
        
        return (value = value, policy = policy)
    end
    
    return model
end

# Create LightDark solver with graph support
function create_lightdark_graph_solver(pomdp::LightDarkPOMDP, updater;
                                      n_mcts_iterations::Int=100,
                                      exploration_constant::Float64=1.0,
                                      use_expert::Bool=false)
    
    # MCTS solver for data collection
    mcts_solver = MCTS.MCTSSolver(
        n_iterations=n_mcts_iterations,
        exploration_constant=exploration_constant,
        reuse_tree=false,
        tree_in_info=true
    )
    
    # GNN parameters specific to LightDark
    gnn_params = GammaZero.GNNParameters(
        node_feature_dim=16,        # Updated from 5 to 16 (homogeneous features)
        edge_feature_dim=4,         # Updated from 1 to 4 (if using HomogeneousGraphEdge)
        global_feature_dim=16,      # New global feature dimension

        hidden_dim=128,             # Keep 128 hidden dim
        dropout=0.1,                # Keep 0.1 dropout
        gnn_rounds=3,                 # Keep 3 layers

        attn_dropout=0.0,           # No attention dropout
    )
    
    # General parameters
    params = GammaZero.GammaZeroParameters(
        n_collect=1000,
        n_buffer=10000,
        max_steps=100,
        n_epochs=100,
        batch_size=32,
        learning_rate=1e-3,
        training_split=0.8,
        use_gnn=true,
        n_gnn_layers=3,
        hidden_dim=128,
        discount_factor=discount(pomdp),
        verbose=true,
        save_frequency=10
    )
    
    # Create graph converter function
    function graph_converter(b::ParticleHistoryBelief{LightDarkState}, pomdp_ref)
        # Convert particle belief to LightDarkBelief
        particles = ParticleFilters.particles(b)
        weights = ParticleFilters.weights(b)
        
        ld_particles = [LightDarkBeliefParticle(p.y, w) 
                       for (p, w) in zip(particles, weights)]
        ld_belief = LightDarkBelief(ld_particles)
        
        # Convert to graph using your provided function
        graph = lightdark_belief_to_graph(ld_belief, 20)  # k=20 particles
        
        return graph
    end
    
    # Create solver
    solver = GammaZero.GammaZeroSolver(
        pomdp=pomdp,
        base_solver=mcts_solver,
        params=params,
        gnn_params=gnn_params,
        graph_buffer=CircularBuffer{GammaZero.GraphData}(params.n_buffer),
        dataset=nothing,
        gnn_model=nothing,
        optimizer=Adam(params.learning_rate),
        training_losses=Float64[],
        validation_losses=Float64[],
        graph_converter=graph_converter,
        belief_updater=updater
    )
    
    return solver
end

# Override solve_for_action_value for MCTS
function GammaZero.solve_for_action_value(mcts_solver::MCTS.MCTSSolver, belief)
    # Create a belief MDP for MCTS
    # This is a simplified version - you'd need proper belief MDP setup
    
    planner = solve(mcts_solver, belief)
    
    # Get action with highest Q-value
    tree = planner.tree
    root_node = 1  # Root is always index 1
    
    best_q = -Inf
    best_action = nothing
    
    for child_idx in tree.children[root_node]
        q_value = tree.q[child_idx]
        action = tree.a_labels[child_idx]
        
        if q_value > best_q
            best_q = q_value
            best_action = action
        end
    end
    
    # Root value is the value of the best action
    value = best_q
    
    return best_action, value
end

# Override compute_policy_vector for MCTS
function GammaZero.compute_policy_vector(mcts_solver::MCTS.MCTSSolver, belief, pomdp::LightDarkPOMDP)
    planner = solve(mcts_solver, belief)
    tree = planner.tree
    root_node = 1
    
    action_space = actions(pomdp)
    policy_vec = zeros(Float32, length(action_space))
    
    # Get visit counts for each action
    total_visits = 0
    for child_idx in tree.children[root_node]
        visits = tree.n[child_idx]
        action = tree.a_labels[child_idx]
        action_idx = findfirst(a -> a == action, action_space)
        
        if !isnothing(action_idx)
            policy_vec[action_idx] = visits
            total_visits += visits
        end
    end
    
    # Normalize to get probabilities
    if total_visits > 0
        policy_vec ./= total_visits
    else
        # Uniform if no visits
        policy_vec .= 1.0 / length(action_space)
    end
    
    return policy_vec
end

# Training function specific to LightDark
function train_lightdark_graph(pomdp::LightDarkPOMDP, updater;
                              use_pretrained::Bool=false,
                              pretrained_path::String="",
                              save_path::String="lightdark_gnn_policy.bson")
    
    # Create solver
    solver = create_lightdark_graph_solver(pomdp, updater)
    
    if use_pretrained && !isempty(pretrained_path)
        # Load pretrained model
        solver.gnn_model = GammaZero.load_gnn_policy(pretrained_path).gnn_model
        @info "Loaded pretrained model from $pretrained_path"
    else
        # Create new model with LightDark-specific architecture
        solver.gnn_model = create_lightdark_gnn(solver.gnn_params)
    end
    
    # Collect data
    @info "Collecting graph data for LightDark..."
    GammaZero.collect_graph_data(solver)
    
    # Train model
    @info "Training GNN on LightDark..."
    model = GammaZero.train_gnn(solver)
    
    # Create and save policy
    policy = GammaZero.GammaZeroPolicy(
        model,
        solver.params,
        solver.gnn_params,
        solver.graph_converter
    )
    
    GammaZero.save_gnn_policy(policy, save_path)
    @info "Saved policy to $save_path"
    
    return policy, solver
end

# Evaluation function
function evaluate_lightdark_graph_policy(pomdp::LightDarkPOMDP, 
                                        policy::GammaZero.GammaZeroPolicy,
                                        updater;
                                        n_episodes::Int=100)
    
    returns = Float64[]
    accuracies = Bool[]
    
    for ep in 1:n_episodes
        s0 = rand(initialstate(pomdp))
        b0 = initialize_belief(updater, initialstate(pomdp))
        
        total_reward = 0.0
        γ = discount(pomdp)
        t = 0
        
        s = s0
        b = b0
        
        for step in 1:100  # Max steps
            # Get action from GNN policy
            a = action(policy, b)
            
            # Step environment
            sp, o, r = @gen(:sp, :o, :r)(pomdp, s, a)
            total_reward += γ^t * r
            
            # Update belief
            bp = update(updater, b, a, o)
            
            # Check terminal
            if isterminal(pomdp, sp)
                # Check accuracy (correct decision)
                accuracy = r == pomdp.correct_r
                push!(accuracies, accuracy)
                break
            end
            
            s = sp
            b = bp
            t += 1
        end
        
        push!(returns, total_reward)
    end
    
    mean_return = mean(returns)
    std_return = std(returns)
    mean_accuracy = mean(accuracies)
    
    @info "Evaluation Results:"
    @info "  Mean Return: $(round(mean_return, digits=2)) ± $(round(std_return/sqrt(n_episodes), digits=2))"
    @info "  Accuracy: $(round(mean_accuracy*100, digits=1))%"
    
    return (returns=returns, accuracies=accuracies, 
            mean_return=mean_return, mean_accuracy=mean_accuracy)
end

# Visualization function for graph policy
function visualize_graph_policy(pomdp::LightDarkPOMDP, 
                               policy::GammaZero.GammaZeroPolicy;
                               y_range=(-10.0, 10.0),
                               σ_range=(0.1, 3.0))
    
    
    # Create grid of belief states
    ys = range(y_range[1], y_range[2], length=50)
    σs = range(σ_range[1], σ_range[2], length=50)
    
    values = zeros(length(ys), length(σs))
    policies = zeros(length(ys), length(σs), 3)  # 3 actions
    
    for (i, y) in enumerate(ys)
        for (j, σ) in enumerate(σs)
            # Create particle belief
            particles = [LightDarkState(0, y + randn() * σ) for _ in 1:500]
            weights = ones(500) / 500
            b = ParticleHistoryBelief(particles, weights, Float64[], Int[])
            
            # Convert to graph and run GNN
            graph = policy.graph_converter(b, pomdp)
            gnn_graph = GammaZero.belief_graph_to_gnn(graph)
            
            out = policy.gnn_model(gnn_graph, gnn_graph.ndata.x)
            
            values[i, j] = out.value[1]
            policies[i, j, :] = vec(out.policy)
        end
    end
    
    # Plot value function
    p1 = heatmap(σs, ys, values,
                 xlabel="Uncertainty (σ)",
                 ylabel="Position (y)",
                 title="Value Function",
                 color=:viridis)
    
    # Plot policy (dominant action)
    dominant_action = argmax(policies, dims=3)[:, :, 1]
    action_map = zeros(size(dominant_action))
    for i in 1:size(dominant_action, 1)
        for j in 1:size(dominant_action, 2)
            action_map[i, j] = dominant_action[i, j][3]  # Extract action index
        end
    end
    
    p2 = heatmap(σs, ys, action_map,
                 xlabel="Uncertainty (σ)",
                 ylabel="Position (y)",
                 title="Policy (1=Left, 2=Stop, 3=Right)",
                 color=:RdYlBu,
                 clims=(1, 3))
    
    plot(p1, p2, layout=(1, 2), size=(1000, 400))
end

# Main training script for LightDark with graphs
function main_lightdark_graph_training()
    # Setup problem
    USE_LIGHTDARK_5 = false
    if USE_LIGHTDARK_5
        pomdp = LightDarkPOMDP(; light_loc=5, 
                              sigma = y->abs(y - 5)/sqrt(2) + 1e-2, 
                              correct_r=10, incorrect_r=-10)
        @info "Using LightDark(5)"
    else
        pomdp = LightDarkPOMDP()
        @info "Using LightDark(10)"
    end
    
    # Setup belief updater
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 500))
    
    # Train GNN policy
    policy, solver = train_lightdark_graph(pomdp, updater;
                                          save_path="lightdark_gnn_policy.bson")
    
    # Evaluate policy
    results = evaluate_lightdark_graph_policy(pomdp, policy, updater;
                                             n_episodes=100)
    
    # Visualize policy
    viz = visualize_graph_policy(pomdp, policy)
    savefig(viz, "lightdark_gnn_policy_viz.png")
    
    # Plot training curves
    p_loss = plot(solver.training_losses, 
                  label="Training Loss",
                  xlabel="Epoch",
                  ylabel="Loss",
                  title="Training Progress")
    plot!(p_loss, solver.validation_losses, 
          label="Validation Loss")
    savefig(p_loss, "lightdark_training_curves.png")
    
    return policy, solver, results
end

# Export functions
export create_lightdark_graph_solver,
       train_lightdark_graph,
       evaluate_lightdark_graph_policy,
       visualize_graph_policy,
       main_lightdark_graph_training,
       create_lightdark_gnn
