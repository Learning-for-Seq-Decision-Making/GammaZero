# scripts/lasertag_graph_conversion.jl

using LaserTag
using ParticleFilters
using Statistics
using LinearAlgebra
using POMDPTools
using StatsBase
using POMDPs

# Update the structures in lasertag_graph_conversion.jl
struct LaserTagBeliefParticle
    robot_pos::SVector{2, Int}  # Changed from Tuple
    robot_belief::Union{Nothing, Matrix{Float64}}
    weight::Float64
end

struct LaserTagBelief
    particles::Vector{LaserTagBeliefParticle}
    agent_pos::SVector{2, Int}  # Changed from Tuple
    grid_size::Tuple{Int, Int}  # Keep as tuple for grid dimensions
    obstacles::Set{SVector{2, Int}}  # Changed from Set{Tuple}
    robot_position_known::Bool
end

# Factory function
function create_lasertag_graph_converter(pomdp::LaserTagPOMDP)
    return function(b)
        return lasertag_graph_converter_normalized(b, pomdp)
    end
end

function lasertag_graph_converter_normalized(b, pomdp::LaserTag.LaserTagPOMDP)
    normalize_features = TrainingConfig.get_domain_param(:normalize_features, true)
    
    particles = ParticleFilters.particles(b)
    weights = ones(length(particles)) / length(particles)
    
    # Extract grid size from the POMDP's floor
    grid_size = (pomdp.floor.n_rows, pomdp.floor.n_cols)
    
    # Get obstacles from the POMDP (already Set{SVector})
    obstacles = pomdp.obstacles
    
    # Get agent position (robot field is the agent we control)
    agent_pos = if !isempty(particles)
        particles[1].robot  # Already SVector
    else
        SVector(1, 1)  # Default position
    end
    
    # Process opponent beliefs
    robot_position_known = !isnothing(pomdp.robot_init)
    robot_pos = nothing
    robot_belief = nothing
    
    if robot_position_known && !isempty(particles)
        robot_pos = particles[1].opponent  # Already SVector
    else
        # Aggregate opponent position beliefs
        robot_belief = zeros(grid_size...)
        for (p, w) in zip(particles, weights)
            robot_belief[p.opponent[1], p.opponent[2]] += w
        end
    end
    
    # Create LaserTag particles
    lt_particles = [LaserTagBeliefParticle(
        robot_position_known ? p.opponent : SVector(0, 0),
        robot_position_known ? nothing : robot_belief,
        w
    ) for (p, w) in zip(particles, weights)]
    
    lt_belief = LaserTagBelief(
        lt_particles,
        agent_pos,
        grid_size,
        obstacles,
        robot_position_known
    )
    
    graph = lasertag_belief_to_normalized_hetero_graph(lt_belief, normalize_features)
    gnn_graph = hetero_belief_graph_to_gnn_explicit(graph)
    
    return gnn_graph
end

function lasertag_belief_to_normalized_hetero_graph(
    belief::LaserTagBelief,
    normalize::Bool
)
    regular_nodes = GraphNode[]
    edges = GraphEdgeWithFeatures[]
    node_index = Dict{String, Int}()
    
    # Feature dimensions
    NODE_TYPE_DIM = 5  # action, object, location, obstacle, goal
    ACTION_TYPE_DIM = 5  # north, south, east, west, tag
    OBJECT_TYPE_DIM = 2  # agent, robot
    POSITION_DIM = 2
    BELIEF_DIM = 2  # probability, entropy
    VISIBILITY_DIM = 1  # is_visible
    
    # Total: 5 + 5 + 2 + 2 + 2 + 1 = 17 features
    
    function create_node_features(
        node_type::Symbol,
        action_type::Union{Symbol, Nothing} = nothing,
        object_type::Union{Symbol, Nothing} = nothing,
        position::Union{Tuple{Float64, Float64}, Nothing} = nothing,
        belief_prob::Union{Float64, Nothing} = nothing,
        belief_entropy::Union{Float64, Nothing} = nothing,
        is_visible::Bool = false
    )
        features = zeros(17)
        
        # Node type
        if node_type == :action
            features[1] = 1.0
        elseif node_type == :object
            features[2] = 1.0
        elseif node_type == :location
            features[3] = 1.0
        elseif node_type == :obstacle
            features[4] = 1.0
        elseif node_type == :goal
            features[5] = 1.0
        end
        
        # Action type (6-10)
        if action_type == :north
            features[6] = 1.0
        elseif action_type == :south
            features[7] = 1.0
        elseif action_type == :east
            features[8] = 1.0
        elseif action_type == :west
            features[9] = 1.0
        elseif action_type == :tag
            features[10] = 1.0
        end
        
        # Object type (11-12)
        if object_type == :agent
            features[11] = 1.0
        elseif object_type == :robot
            features[12] = 1.0
        end
        
        # Position (13-14)
        if position !== nothing
            if normalize
                features[13] = position[1] / belief.grid_size[1]
                features[14] = position[2] / belief.grid_size[2]
            else
                features[13] = position[1]
                features[14] = position[2]
            end
        end
        
        # Belief (15-16)
        if belief_prob !== nothing
            features[15] = belief_prob
        end
        if belief_entropy !== nothing
            features[16] = belief_entropy
        end
        
        # Visibility (17)
        if is_visible
            features[17] = 1.0
        end
        
        return features
    end
    
    function add_regular_node!(node::GraphNode)
        push!(regular_nodes, node)
        node_index[node.name] = length(regular_nodes)
        return length(regular_nodes)
    end
    
    function add_bidirectional_edge!(idx1::Int, idx2::Int, edge_type::Symbol, weight::Float64 = 1.0)
        features_forward = zeros(13)
        features_backward = zeros(13)
        
        # Simple edge type encoding
        if edge_type == :action_object
            features_forward[1] = 1.0
            features_backward[2] = 1.0
        elseif edge_type == :object_location
            features_forward[3] = 1.0
            features_backward[4] = 1.0
        elseif edge_type == :location_obstacle
            features_forward[5] = 1.0
            features_backward[6] = 1.0
        end
        
        features_forward[13] = weight
        features_backward[13] = weight
        
        push!(edges, GraphEdgeWithFeatures(idx1, idx2, edge_type, weight, features_forward))
        push!(edges, GraphEdgeWithFeatures(idx2, idx1, edge_type, weight, features_backward))
    end
    
    # Create location nodes
    location_indices = Dict{Tuple{Int, Int}, Int}()

    for x in 1:belief.grid_size[1]
        for y in 1:belief.grid_size[2]
            if SVector(x, y) ∉ belief.obstacles  # Use SVector for comparison
                loc_features = create_node_features(
                    :location,
                    nothing,
                    nothing,
                    normalize ? (Float64(x), Float64(y)) : (Float64(x), Float64(y))
                )
                
                loc_name = "location_$(x)_$(y)"
                loc_node = GraphNode(:location, loc_name, loc_features, Dict())
                location_indices[(x, y)] = add_regular_node!(loc_node)  # Keep tuple as key
            end
        end
    end

    
    
    # Create obstacle nodes
    for obs_pos in belief.obstacles
        obs_features = create_node_features(
            :obstacle,
            nothing,
            nothing,
            normalize ? (Float64(obs_pos[1]), Float64(obs_pos[2])) : (Float64(obs_pos[1]), Float64(obs_pos[2]))
        )
        
        obs_name = "obstacle_$(obs_pos[1])_$(obs_pos[2])"
        obs_node = GraphNode(:obstacle, obs_name, obs_features, Dict())
        add_regular_node!(obs_node)
    end
    
    # Create agent node
    agent_features = create_node_features(
        :object,
        nothing,
        :agent,
        nothing,
        1.0,  # Agent position is certain
        0.0   # No entropy
    )
    agent_node = GraphNode(:object, "agent", agent_features, Dict())
    agent_idx = add_regular_node!(agent_node)
    
    # Connect agent to its location
    if haskey(location_indices, (belief.agent_pos[1], belief.agent_pos[2]))
        add_bidirectional_edge!(agent_idx, location_indices[(belief.agent_pos[1], belief.agent_pos[2])], :object_location)
    end
    
    # Create robot node
    if belief.robot_position_known
        # Known robot position
        robot_pos = belief.particles[1].robot_pos
        robot_features = create_node_features(
            :object,
            nothing,
            :robot,
            nothing,
            1.0,
            0.0,
            true  # Robot is visible
        )
    else
        # Uncertain robot position
        robot_belief = belief.particles[1].robot_belief
        max_prob = maximum(robot_belief)
        entropy = -sum(p * log(p + 1e-10) for p in robot_belief if p > 0)
        
        robot_features = create_node_features(
            :object,
            nothing,
            :robot,
            nothing,
            max_prob,
            entropy,
            false
        )
    end
    
    robot_node = GraphNode(:object, "robot", robot_features, Dict())
    robot_idx = add_regular_node!(robot_node)
    
    # If robot position is known, connect to location
    if belief.robot_position_known
        robot_pos = belief.particles[1].robot_pos
        if haskey(location_indices, robot_pos)
            add_bidirectional_edge!(robot_idx, location_indices[robot_pos], :object_location)
        end
    end
    
    # Create action nodes
    action_indices = Dict{String, Int}()
    
    # Movement actions
    for (name, action_type) in [("north", :north), ("south", :south), 
                                 ("east", :east), ("west", :west)]
        features = create_node_features(:action, action_type)
        action_node = GraphNode(:action, name, features, Dict())
        action_indices[name] = add_regular_node!(action_node)
        
        # Connect to agent
        add_bidirectional_edge!(action_indices[name], agent_idx, :action_object)
    end
    
    # Tag action
    features = create_node_features(:action, :tag)
    tag_node = GraphNode(:action, "tag", features, Dict())
    action_indices["tag"] = add_regular_node!(tag_node)
    
    # Connect tag to both agent and robot
    add_bidirectional_edge!(action_indices["tag"], agent_idx, :action_object)
    add_bidirectional_edge!(action_indices["tag"], robot_idx, :action_object)
    
    # Create goal node
    goal_features = create_node_features(
        :goal,
        nothing,
        nothing,
        nothing,
        nothing,
        nothing,
        false
    )
    
    goal_node = GraphNode(:goal, "tag_robot", goal_features, Dict())
    goal_idx = add_regular_node!(goal_node)
    
    # Connect goal to robot
    add_bidirectional_edge!(goal_idx, robot_idx, :action_object)
    
    # Create global node
    global_features = zeros(17)
    if normalize
        global_features[1] = belief.grid_size[1] / 50.0
        global_features[2] = belief.grid_size[2] / 50.0
    else
        global_features[1] = Float64(belief.grid_size[1])
        global_features[2] = Float64(belief.grid_size[2])
    end
    global_features[3] = Float64(length(belief.obstacles))
    global_features[4] = belief.robot_position_known ? 1.0 : 0.0
    
    global_node = GraphNode(
        :global,
        "global",
        global_features,
        Dict()
    )
    
    # Create metadata
    metadata = Dict{Symbol, Any}(
        :num_particles => length(belief.particles),
        :grid_size => belief.grid_size,
        :agent_position => belief.agent_pos,
        :robot_position_known => belief.robot_position_known,
        :normalized => normalize
    )
    
    return HeteroBeliefGraph(regular_nodes, global_node, edges, node_index, metadata)
end

#=
# Heuristic and rollout functions
function lasertag_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return 0.0
    end
    
    s = rand(particles)
    value = 0.0
    discount = 1.0
    
    for step in 1:min(d, 30)
        # Simple policy: move toward robot if known, else explore
        a = if pomdp.robot_position_known
            # Move toward robot and tag when close
            if norm(s.agent_pos - s.robot_pos) <= 1.5
                5  # Tag
            else
                # Move toward robot
                dx = s.robot_pos[1] - s.agent_pos[1]
                dy = s.robot_pos[2] - s.agent_pos[2]
                
                if abs(dx) > abs(dy)
                    dx > 0 ? 3 : 4  # East or West
                else
                    dy > 0 ? 1 : 2  # North or South
                end
            end
        else
            rand(1:5)  # Random exploration
        end
        
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        value += discount * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        discount *= 0.95
    end
    
    return value
end

function lasertag_default_action(bmdp, b)
    #println(" type of bmdp : ", typeof(bmdp))
    #println("Type of pomdp ", typeof(pomdp))
    #exit()
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return rand(actions(bmdp))
    end
    
    # Use most likely particle
    s = particles[1]
    
    # Similar logic to rollout
    if pomdp.robot_position_known
        if norm(s.agent_pos - s.robot_pos) <= 1.5
            return 5  # Tag
        else
            # Move toward robot
            dx = s.robot_pos[1] - s.agent_pos[1]
            dy = s.robot_pos[2] - s.agent_pos[2]
            
            if abs(dx) > abs(dy)
                return dx > 0 ? 3 : 4
            else
                return dy > 0 ? 1 : 2
            end
        end
    else
        return rand(1:5)
    end
end
=#
# Fixed rollout and default action functions for LaserTag

function lasertag_rollout(bmdp, b, d)
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return 0.0
    end
    
    s = rand(particles)
    value = 0.0
    discount = 1.0
    
    # Determine if robot position is known based on pomdp.robot_init
    robot_position_known = !isnothing(pomdp.robot_init)
    
    for step in 1:min(d, 30)
        # Simple policy: move toward robot if known, else explore
        a = if robot_position_known
            # Move toward robot and tag when close
            if norm(s.robot - s.opponent) <= 1.5  # Note: robot is the agent, opponent is the target
                5  # Tag (TAG_ACTION)
            else
                # Move toward opponent (the target we're trying to tag)
                dx = s.opponent[1] - s.robot[1]
                dy = s.opponent[2] - s.robot[2]
                
                if abs(dx) > abs(dy)
                    dx > 0 ? 3 : 4  # East or West
                else
                    dy > 0 ? 1 : 2  # North or South
                end
            end
        else
            rand(1:5)  # Random exploration
        end
        
        sp = rand(transition(pomdp, s, a))
        r = reward(pomdp, s, a, sp)
        value += discount * r
        
        if isterminal(pomdp, sp)
            break
        end
        
        s = sp
        discount *= pomdp.discount  # Use the POMDP's discount factor
    end
    
    return value
end

function lasertag_default_action(bmdp, b)
    pomdp = bmdp.pomdp
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return rand(actions(bmdp))
    end
    
    # Use most likely particle
    s = particles[1]
    
    # Determine if robot position is known based on pomdp.robot_init
    robot_position_known = !isnothing(pomdp.robot_init)
    
    # Similar logic to rollout
    if robot_position_known
        if norm(s.robot - s.opponent) <= 1.5
            return 5  # Tag
        else
            # Move toward opponent (the target)
            dx = s.opponent[1] - s.robot[1]
            dy = s.opponent[2] - s.robot[2]
            
            if abs(dx) > abs(dy)
                return dx > 0 ? 3 : 4
            else
                return dy > 0 ? 1 : 2
            end
        end
    else
        return rand(1:5)
    end
end

# Export converter
const lasertag_graph_converter = lasertag_graph_converter_normalized