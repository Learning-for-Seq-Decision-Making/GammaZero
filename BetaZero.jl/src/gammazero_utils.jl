# src/shared_utils.jl
module GammaZeroUtils 

using POMDPs
using POMDPTools
using ParticleFilters
using BetaZero: BeliefMDP, BootstrapFilter
using ..GammaZero
using ..GammaZeroEvaluation
using ..TrainingConfig

using BetaZero
using ParticleBeliefs
using ProgressMeter
using Statistics
using Random
using JLD2
using BSON
using Plots
using DataFrames
using CSV
using Dates
using LightDark
using JSON
using JSON3
using InteractiveUtils
using Distributed
using LaserTag
using StaticArrays
using MultiObjectSearch
#using Rearrangement
using AcademicAdvising
using CryingBaby

# Include local modules (not packages)
include(joinpath(@__DIR__, "..", "submodules", "academic_advising", "src", "AcademicAdvising.jl"))
include(joinpath(@__DIR__, "..", "submodules", "CryingBaby", "src", "CryingBaby.jl"))
using .AcademicAdvising
using .CryingBaby

# Include local modules (not packages)
include(joinpath(@__DIR__, "..", "submodules", "academic_advising", "src", "AcademicAdvising.jl"))
include(joinpath(@__DIR__, "..", "submodules", "CryingBaby", "src", "CryingBaby.jl"))
using .AcademicAdvising
using .CryingBaby

mutable struct GeneralMCTSCollector
    mcts_solver
    bmdp::BeliefMDP
    pomdp::POMDP
    updater
end

export create_pomdp_and_updater, create_pomdp_from_config
export get_domain_graph_converter,create_temp_collector_dpw
export collect_graph_data_multi_config, get_config_distribution, initialize_belief
export setup_domain_from_config, create_mcts_collector_dpw
export get_domain_data_collection_estimate_value, get_domain_data_collection_default_action
export estimate_action_value_with_gnn, select_greedy_action_by_value_gnn
export run_raw_policy_episode,run_raw_value_episode_gnn 

script_dir = dirname(@__DIR__)
include(joinpath(script_dir, "scripts", "lightdark_graph_conversion.jl"))
include(joinpath(script_dir, "scripts", "rocksample_graph_conversion.jl"))
include(joinpath(script_dir, "scripts", "lasertag_graph_conversion.jl"))
include(joinpath(script_dir, "scripts", "mos_graph_conversion.jl"))
include(joinpath(script_dir, "scripts", "mos_deep_diagnostics.jl"))
include(joinpath(script_dir, "scripts", "launch_lightdark.jl"))
include(joinpath(script_dir, "scripts", "academic_advising_graph_conversion.jl"))
include(joinpath(script_dir, "scripts", "cryingbaby_graph_conversion.jl"))

#=
"""
    create_pomdp_and_updater(domain_name::String, config::Union{Dict, Nothing}=nothing)
    
Create POMDP and updater either from provided config or from TrainingConfig.
"""
function create_pomdp_and_updater(domain_name::String, config::Union{Dict, Nothing}=nothing)
    # Helper function to get parameter
    function get_param(key::Symbol, default)
        if !isnothing(config)
            return get(config, key, default)
        else
            return TrainingConfig.get_domain_param(key, default)
        end
    end
    
    # Create POMDP based on domain
    if domain_name == "lightdark"
        light_loc = get_param(:light_loc, 5)
        
        if light_loc == 5
            pomdp = LightDarkPOMDP(
                light_loc = 5,
                sigma = y -> abs(y - 5)/sqrt(2) + 1e-2,
                correct_r = get_param(:correct_r, 10),
                incorrect_r = get_param(:incorrect_r, -10)
            )
        else
            pomdp = LightDarkPOMDP()
        end
        
    elseif domain_name == "rocksample"
        grid_size = get_param(:grid_size, (15, 15))
        n_rocks = get_param(:n_rocks, 8)

        if isa(grid_size, Int)
            grid_size = (grid_size, grid_size)
        end
        
        pomdp = RockSamplePOMDP(grid_size, n_rocks)
        
    elseif domain_name == "minex"
        mine_types = get_param(:mine_types, [:gold, :silver])
        extraction_costs = get_param(:extraction_costs, [100, 50])
        
        pomdp = MinExPOMDP(
            mine_types = mine_types,
            extraction_costs = extraction_costs
        )
    elseif domain_name == "lasertag"
        grid_size = get_param(:size, (7, 11))
        n_obstacles = get_param(:n_obstacles, 4)
        robot_position_known = get_param(:robot_position_known, false)
        seed_value = get_param(:seed, 42)
        
        rng = MersenneTwister(seed_value)
        
        # Use gen_lasertag with the correct parameters
        pomdp = gen_lasertag(
            grid_size[1],  # n_rows
            grid_size[2],  # n_cols
            n_obstacles;    # n_obstacles
            rng = rng,
            robot_position_known = robot_position_known
        )
        
        n_particles = get_param(:n_particles, 10000)
        updater = SIRParticleFilter(pomdp, n_particles, rng=rng)

    elseif domain_name == "mos_2d"
        grid_size = get_param(:grid_size, (7, 7))
        n_objects = get_param(:n_objects, 3)
        n_obstacles = get_param(:n_obstacles, 10)

        sensor_range = get_param(:sensor_range, 5.0)
        epsilon = get_param(:epsilon, 0.1)
        sigma = get_param(:sigma, 1.0)
        discount_factor = get_param(:discount_factor, 0.95)
        seed_value = get_param(:seed, 42)
        
        rng = MersenneTwister(seed_value)
        init_pomdp = MOSPOMDP(grid_size, n_objects, n_obstacles, rng)
        
        pomdp = MOSPOMDP(
            map_size = grid_size,
            robot_init_pos = MOSPos2D(init_pomdp.robot_init_state.pose[1], init_pomdp.robot_init_state.pose[2]),
            target_positions = collect([obj.pose for obj in init_pomdp.target_objects]),
            obstacle_positions = collect([obs.pose for obs in init_pomdp.obstacles]),
            sensor_range = sensor_range,
            epsilon = epsilon,
            sigma = sigma,
            discount_factor = discount_factor,
        )

    elseif domain_name == "rearrangement"
        grid_size = get_param(:grid_size, (15, 15))
        n_rocks = get_param(:n_rocks, 8)

        if isa(grid_size, Int)
            grid_size = (grid_size, grid_size)
        end
        
        pomdp = RockSamplePOMDP(grid_size, n_rocks)

    else
        error("Unknown domain: $domain_name")
    end
    
    updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 1000))
    
    return pomdp, updater
end
=#

function create_pomdp_and_updater(domain_name::String, config::Union{Dict, Nothing}=nothing)
    # Helper function to get parameter
    function get_param(key::Symbol, default)
        if !isnothing(config)
            return get(config, key, default)
        else
            return TrainingConfig.get_domain_param(key, default)
        end
    end
    
    updater = nothing # Initialize updater as nothing

    # Create POMDP based on domain
    if domain_name == "lightdark"
    light_loc = get_param(:light_loc, 5)
        
        if light_loc == 5
            pomdp = LightDarkPOMDP(
                light_loc = 5,
                sigma = y -> abs(y - 5)/sqrt(2) + 1e-2,
           correct_r = get_param(:correct_r, 10),
                incorrect_r = get_param(:incorrect_r, -10)
            )
        else
            pomdp = LightDarkPOMDP()
        end
        
    elseif domain_name == "rocksample"
        grid_size = get_param(:grid_size, (15, 15))
        n_rocks = get_param(:n_rocks, 
8)

        if isa(grid_size, Int)
            grid_size = (grid_size, grid_size)
        end
        
        pomdp = RockSamplePOMDP(grid_size, n_rocks)
        
    elseif domain_name == "minex"
        mine_types = get_param(:mine_types, [:gold, :silver])
        extraction_costs = get_param(:extraction_costs, [100, 50])
        
       pomdp = MinExPOMDP(
            mine_types = mine_types,
            extraction_costs = extraction_costs
        )
    elseif domain_name == "lasertag"
        grid_size = get_param(:size, (7, 11))
        n_obstacles = get_param(:n_obstacles, 4)
        robot_position_known = get_param(:robot_position_known, false)
        seed_value = get_param(:seed, 42)
     
        rng = MersenneTwister(seed_value)
        
        # Use gen_lasertag with the correct parameters
        pomdp = gen_lasertag(
            grid_size[1],  # n_rows
            grid_size[2],  # n_cols
            n_obstacles;
# n_obstacles
            rng = rng,
            robot_position_known = robot_position_known
        )
        
        n_particles = get_param(:n_particles, 10000)
        
        # --- MODIFICATION ---
        updater = SIRParticleFilter(pomdp, n_particles, rng=rng)

    elseif domain_name == "mos_2d"
        grid_size = get_param(:grid_size, (7, 7))
        n_objects = get_param(:n_objects, 3)
        n_obstacles = get_param(:n_obstacles, 10)

        sensor_range = get_param(:sensor_range, 5.0)
        epsilon = get_param(:epsilon, 1.0)
        sigma = get_param(:sigma, 1.0)
        discount_factor = get_param(:discount_factor, 0.95)
        seed_value = get_param(:seed, 42)
        
        rng = MersenneTwister(seed_value)
        init_pomdp = MOSPOMDP(grid_size, n_objects, n_obstacles, rng)
   
        pomdp = MOSPOMDP(
            map_size = grid_size,
            robot_init_pos = MOSPos2D(init_pomdp.robot_init_state.pose[1], init_pomdp.robot_init_state.pose[2]),
            target_positions = collect([obj.pose for obj in init_pomdp.target_objects]),
            obstacle_positions = collect([obs.pose for obs in init_pomdp.obstacles]),
            sensor_range = sensor_range,
            epsilon = epsilon,
            sigma = sigma,
            discount_factor = discount_factor,
        )

        # --- START MODIFICATION ---
        n_particles = get_param(:n_particles, 1000)
        #updater = MOSParticleFilter(pomdp, n_particles, rng=rng)
        #updater = SIRParticleFilter(pomdp, n_particles, rng=rng)
        sir_filter = SIRParticleFilter(pomdp, n_particles, rng=rng)
        #updater = ParticleHistoryBeliefUpdater(sir_filter)
        updater = MOSBeliefUpdater(sir_filter, pomdp)

    elseif domain_name == "rearrangement"
        grid_size = get_param(:grid_size, (15, 15))
        n_rocks = get_param(:n_rocks, 8)

        if isa(grid_size, Int)
            grid_size = (grid_size, grid_size)
     end

        pomdp = RockSamplePOMDP(grid_size, n_rocks)

    elseif domain_name == "academic_advising"
        # Academic Advising - A NON-PHYSICAL, NON-SPATIAL POMDP domain
        # Demonstrates GammaZero working on abstract dependency graphs
        n_courses = get_param(:n_courses, 10)
        n_requirements = get_param(:n_requirements, 4)
        prereq_density = get_param(:prereq_density, 0.3)
        seed_value = get_param(:seed, 42)

        rng = MersenneTwister(seed_value)

        if n_courses == 10
            # Use the standard 10-course example
            pomdp = AcademicAdvising.create_academic_advising_10()
        else
            # Create scalable problem
            pomdp = AcademicAdvising.create_academic_advising_scalable(
                n_courses;
                n_requirements = n_requirements,
                prereq_density = prereq_density,
                rng = rng
            )
        end

        n_particles = get_param(:n_particles, 1000)
        updater = SIRParticleFilter(pomdp, n_particles, rng=rng)

    elseif domain_name == "cryingbaby"
        # CryingBaby - A CLASSIC NON-SPATIAL POMDP domain
        # Demonstrates GammaZero on the simplest non-trivial POMDP
        pomdp = CryingBabyPOMDP()
        updater = CryingBaby.DiscreteHistoryUpdater(pomdp)

    else
        error("Unknown domain: $domain_name")
    end

    # --- START MODIFICATION ---
    if isnothing(updater)
        updater = ParticleHistoryBeliefUpdater(BootstrapFilter(pomdp, 1000))
    end

    return pomdp, updater
end

"""
    create_pomdp_from_config(domain_name::String, config::Dict)
    
Create a POMDP instance from a configuration dictionary.
"""
function create_pomdp_from_config(domain_name::String, config::Dict)
    pomdp, _ = create_pomdp_and_updater(domain_name, config)
    return pomdp
end

"""
    get_domain_graph_converter(domain_name::String, pomdp::POMDP, updater)

Get the appropriate graph converter function for the domain.
"""
function get_domain_graph_converter(domain_name::String, pomdp::POMDP, updater)
    script_dir = dirname(@__DIR__)
    
    if domain_name == "lightdark"
        return lightdark_graph_converter
        
    elseif domain_name == "rocksample"
        return create_rocksample_graph_converter(pomdp)
        
    elseif domain_name == "minex"
        return (b, pomdp_ref) -> nothing

    elseif domain_name == "lasertag"
        return create_lasertag_graph_converter(pomdp)

    elseif domain_name == "mos_2d"
        return create_mos_graph_converter(pomdp)

    elseif domain_name == "academic_advising"
        # Academic Advising - NON-PHYSICAL domain with prerequisite graph structure
        return create_academic_advising_graph_converter(pomdp)

    elseif domain_name == "cryingbaby"
        # CryingBaby - CLASSIC NON-SPATIAL POMDP with belief state graph
        return create_cryingbaby_graph_converter(pomdp)

    #elseif domain_name == "rearrangement"
    #    return create_lasertag_graph_converter(pomdp)

    else
        error("No graph converter defined for domain: $domain_name")
    end
end

"""
    collect_graph_data_multi_config(solver::GammaZeroSolver, configs::Vector; kwargs...)
    
Collect training data from multiple domain configurations.
"""
function collect_graph_data_multi_config(solver::GammaZero.GammaZeroSolver, 
                                        configs::Vector;
                                        episodes_per_config::Int = -1,
                                        total_episodes::Int = -1,
                                        use_expert::Bool = false,
                                        expert_policy::Union{Nothing, POMDPs.Policy} = nothing,
                                        force_recollect::Bool = false)
    
    if solver.params.verbose
        println("Collecting data from $(length(configs)) domain configurations...")
    end
    
    actual_total_episodes = total_episodes > 0 ? total_episodes : solver.params.n_collect
    
    if episodes_per_config > 0
        eps_per_config = episodes_per_config
        actual_total_episodes = episodes_per_config * length(configs)
    else
        eps_per_config = actual_total_episodes ÷ length(configs)
    end
    
    progress = Progress(actual_total_episodes, desc="Collecting multi-config data: ")
    episode_count = 0
    all_graph_data = GammaZero.GraphData[]
    
    max_steps = solver.params.max_steps

    for (idx, config) in enumerate(configs)
        current_eps = idx == length(configs) ? 
            eps_per_config + (actual_total_episodes % length(configs)) : 
            eps_per_config
        
        if solver.params.verbose
            println("\nConfiguration $idx/$(length(configs)):")
            for (k, v) in config
                println("  $k: $v")
            end
            println("  Episodes: $current_eps")
        end
        
        pomdp_temp, updater_temp = create_pomdp_and_updater(solver.params.domain_name, config)
        solver_temp = create_temp_collector_dpw(solver.base_solver.mcts_solver, pomdp_temp, updater_temp)
        graph_converter = get_domain_graph_converter(solver.params.domain_name, pomdp_temp, updater_temp)

        #println(" ##########################################################################")
        #println("config : ", config)
        #println("\nStarting data collection for configuration $idx...")
        #println("POMDP : ", pomdp_temp)
        #println("Updater : ", updater_temp)

        for ep in 1:current_eps
            Random.seed!(ep + idx * 1000)
            
            s0 = rand(initialstate(pomdp_temp))
            b0 = initialize_belief(updater_temp, initialstate(pomdp_temp))

            s = s0
            b = b0

            for t in 1:max_steps
                gnn_graph = graph_converter(b)
                a, v = GammaZero.solve_for_action_value(solver_temp, b)
                policy = Float32.(1:length(actions(pomdp_temp)) .== a)

                hetero_graph_new = nothing 
                
                graph_data = GammaZero.GraphData(
                    gnn_graph, Float32(v), Float32.(policy), 
                    Dict(:timestep => t, :action => a, :source_config => config),
                    b,
                    hetero_graph_new ,
                )

                push!(all_graph_data, graph_data)
                
                sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp_temp, s, a)

                bp = POMDPs.update(updater_temp, b, a, o)

                println(" ##########################################################################")
                println("step : ", t)
                println(" current state : ", s)
                #println("current belief : ", b)
                #println("  Robot at: $(b.robot_state.pose)")
                #println("  Objects found: $(b.robot_state.objects_found)")
                #println("  Total objects: $(b.num_objects)")
                println(" value gotten : ", v)
                println("action picked : ",a)
                println("reward gotten : ", r)
                println("observation gotten : ", o)
                println("next state : ", sp)
                #println("next belief : ", bp)
                #println("  Robot at: $(bp.robot_state.pose)")
                #println("  Objects found: $(bp.robot_state.objects_found)")
                #println("  Total objects: $(bp.num_objects)")
                println(" value gotten : ", v)
                println(" ##########################################################################")
                
                if isterminal(pomdp_temp, sp)
                    break
                end
                
                s = sp
                b = bp
            end
            
            episode_count += 1
            next!(progress)
        end
    end

    for data in all_graph_data
        push!(solver.graph_buffer, data)
    end
    
    GammaZero.create_dataset!(solver, batch_size=solver.params.batch_size)

    exit()
    
    if !isnothing(solver.data_manager)
        solver.data_manager.collection_params["multi_config"] = true
        solver.data_manager.collection_params["configs"] = configs
        solver.data_manager.collection_params["num_configs"] = length(configs)
        solver.data_manager.collection_params["actual_episodes_collected"] = actual_total_episodes
        
        save_dataset(solver.data_manager, solver.dataset, solver.graph_buffer;
                    additional_info = Dict(
                        "use_expert" => use_expert,
                        "discount_factor" => solver.params.discount_factor,
                        "multi_config" => true,
                        "num_configs" => length(configs),
                        "configs" => configs,
                        "config_distribution" => get_config_distribution(all_graph_data),
                        "training_mode" => "supervised_multi_config",
                        "total_episodes" => actual_total_episodes
                    ))
    end
    
    if solver.params.verbose
        println("\nCollected $(length(solver.graph_buffer)) graph samples from $(length(configs)) configurations")
        println("Total episodes: $actual_total_episodes")
    end
    
    return solver.dataset
end


#LASER TAG UPDATED REWARD FUNCTION AND ACTION DEFINITION
const TAG_ACTION = 5
function POMDPs.reward(p::LaserTagPOMDP, s::LTState, a::Int )
    if s.terminal
        return 0.0
    end

    if a == TAG_ACTION
        if s.robot == s.opponent
            return p.tag_reward
        else
            return -p.tag_reward
        end
    else
        return -p.step_cost
    end
end

# Helper function
function create_temp_collector_dpw(mcts_solver, pomdp, updater)
    belief_reward = (pomdp, b, a, bp) -> mean(reward(pomdp, s, a) for s in particles(b))
    bmdp = BeliefMDP(pomdp, updater, belief_reward)
    
    return GeneralMCTSCollector(mcts_solver, bmdp, pomdp, updater)
end

function get_config_distribution(graph_data::Vector{GammaZero.GraphData})
    distribution = Dict{String, Int}()
    for data in graph_data
        if haskey(data.metadata, :source_config)
            config_str = string(data.metadata[:source_config])
            distribution[config_str] = get(distribution, config_str, 0) + 1
        end
    end
    return distribution
end

function initialize_belief(updater::POMDPs.Updater, dist)
    #println("################################ REACHED INIT CORRECT LOCATION 1 ###############################")
    #which(myfunction, (Int, String))
    #@which foo(1, 2.0)
    #println(@which ParticleFilters.initialize_belief(updater, dist))
    return ParticleFilters.initialize_belief(updater, dist)
end

"""
    setup_domain_from_config(domain_config)
Set up POMDP and updater based on domain configuration.
"""
function setup_domain_from_config(domain_config::Dict)
    domain_name = domain_config[:domain_name]
    return create_pomdp_and_updater(domain_name, nothing)  # Use global config
end


"""
    run_raw_policy_episode(pomdp, model, graph_converter, updater, b0, s0, max_steps)

Run episode using only the policy head of the GNN (no MCTS).
"""
#=
function run_raw_policy_episode_v1(pomdp::POMDP, model, graph_converter::Function,
                               updater, b0, s0, max_steps::Int)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)

    println("POMDP : ", pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    times=[]
    println("Inside running policy : ", s)
    
    # Check model capabilities
    capabilities = check_model_capabilities(model)
    if !capabilities.can_compute_policy
        @warn "Model cannot compute policy (train_mode=$(capabilities.train_mode)), using random policy"
    end
    
    for t in 0:(max_steps-1)
        # Get action from policy
        if capabilities.can_compute_policy
            start_time = time()
            policy_probs = GammaZeroEvaluation.gnn_policy_lookup(model, graph_converter, b, pomdp)
            push!(times, time()-start_time)
            action_space = POMDPs.actions(pomdp)
            a = action_space[sample(1:length(action_space), Weights(policy_probs))]
            #println("policy probs : ", policy_probs)
            #println("action space : ", action_space)
            #println("action picked: ", a)
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        
        # Step environment
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r

        if r > 0
            println(" got positive reward : ", sp , " reward : ", r)
        end
        #println("total current reward : ", total_reward)
        
        # Check terminal
        if POMDPs.isterminal(pomdp, sp)
            accuracy = r > 0  # Assuming positive reward means success
            println("average time taken for forward pass : " , sum(times)/length(times))
            println("reward when terminal : ", total_reward )
            println("sp : ", sp)
            return total_reward, accuracy, n_actions
        end
        
        # Update belief
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    println("average time taken for forward pass : " , sum(times)/length(times))
    println(" length of times : ", length(times))
    
    return total_reward, false, n_actions
end
=#

#=
function run_raw_policy_episode(pomdp::POMDP, model, graph_converter::Function,
                               updater, b0, s0, max_steps::Int)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    times = []
    rocks_sampled = 0
    
    #println("Starting state: ", s0)
    
    # Check model capabilities
    capabilities = check_model_capabilities(model)
    if !capabilities.can_compute_policy
        @warn "Model cannot compute policy (train_mode=$(capabilities.train_mode)), using random policy"
    end
    
    # Add this at the start to see rock positions
    max_steps = 100
    for t in 0:(max_steps-1)
        # Get action from policy
        if capabilities.can_compute_policy
            start_time = time()
            policy_probs = GammaZeroEvaluation.gnn_policy_lookup(model, graph_converter, b, pomdp)
            push!(times, time()-start_time)
            action_space = POMDPs.actions(pomdp)
            a = action_space[sample(1:length(action_space), Weights(policy_probs))]
            
            # Debug: print action taken
            #println("Step $t: State=$s, Action=$a")
            #if a isa Int && a > 4  # Sample actions
            #    println("  -> Attempting to sample rock $(a-4)")
            #end
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        
        # Step environment
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        # Track rewards
        if r > 0
            if POMDPs.isterminal(pomdp, sp)
                println("Got EXIT reward: $r ")#at position $(s.pos)")
            else
                rocks_sampled += 1
                #println("Got SAMPLING reward: $r for rock at position $(s.pos)")
                println("got positive reward : ", r)
            end
        #elseif r < 0
        #    println(" got negative reward")
            #println("Got penalty: $r (sampled bad rock or already sampled rock)")
        end
        
        # Check terminal
        if POMDPs.isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            #println("\nEpisode Summary:")
            println("  Rocks sampled: $rocks_sampled")
            #println("  Total reward: $total_reward")
            #println("  Terminal state: $sp")
            return total_reward, accuracy, n_actions
        end
        
        # Update belief
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    return total_reward, false, n_actions
end
=#

"""
Generic episode runner that delegates to domain-specific implementations.
Uses multiple dispatch to route to the correct domain implementation.
"""
function run_episode_with_mcts(pomdp::POMDP, mcts_policy, updater, b0, s0, max_steps; debug::Bool = false)
    return _run_episode_with_mcts_impl(pomdp, mcts_policy, updater, b0, s0, max_steps, debug)
end

function run_raw_value_episode_gnn(pomdp::POMDP, model, graph_converter::Function,
                                  updater, b0, s0, max_steps::Int,
                                  override_model_train_mode::Union{Nothing, String}=nothing,
                                  n_obs=5; debug::Bool = false)
    return _run_raw_value_episode_gnn_impl(pomdp, model, graph_converter, updater, b0, s0, 
                                           max_steps, override_model_train_mode, n_obs, debug)
end

function run_raw_policy_episode(pomdp::POMDP, model, graph_converter::Function,
                               updater, b0, s0, max_steps::Int; debug::Bool = false)
    return _run_raw_policy_episode_impl(pomdp, model, graph_converter, updater, b0, s0, max_steps, debug)
end

"""
    check_model_capabilities(model)

Check what capabilities a GNN model has based on its structure and train_mode.
Returns a NamedTuple with flags for available features.
"""
function check_model_capabilities(model)
    # Check train_mode
    train_mode = if hasproperty(model, :train_mode)
        model.train_mode
    else
        "unknown"
    end
    
    # Check actual model structure
    has_value_mlp = hasproperty(model, :value_mlp) && !isnothing(model.value_mlp)
    has_action_decoder = hasproperty(model, :action_decoder) && !isnothing(model.action_decoder)
    
    # Determine capabilities
    can_compute_value = train_mode != "policy_only" && has_value_mlp
    can_compute_policy = train_mode != "value_only" && has_action_decoder
    
    return (
        train_mode = train_mode,
        can_compute_value = can_compute_value,
        can_compute_policy = can_compute_policy,
        has_value_mlp = has_value_mlp,
        has_action_decoder = has_action_decoder
    )
end

function get_domain_data_collection_estimate_value(domain_name::String)
    if domain_name == "rocksample"
        return rocksample_rollout
    elseif domain_name == "lasertag"
        return lasertag_rollout
    elseif domain_name == "mos_2d"
        return mos_rollout
    elseif domain_name == "academic_advising"
        return academic_advising_rollout
    elseif domain_name == "cryingbaby"
        return cryingbaby_rollout
    else
        return (bmdp, b, d) -> 0.0
    end
end

# CryingBaby rollout heuristic
function cryingbaby_rollout(bmdp, b, d)
    # Estimate value based on belief about hunger state
    p_hungry = 0.5

    if hasproperty(b, :belief)
        p_hungry = b.belief.b[1]
    elseif hasproperty(b, :b)
        p_hungry = b.b[1]
    end

    # Expected immediate reward for optimal action
    # Feed: -5 (always)
    # Ignore: -10 * p_hungry
    q_feed = -5.0
    q_ignore = -10.0 * p_hungry

    # Return best Q-value as heuristic
    return max(q_feed, q_ignore) * d  # Scaled by discount
end

# Academic advising rollout heuristic
function academic_advising_rollout(bmdp, b, d)
    # Simple heuristic: estimate value based on progress toward completion
    pomdp = bmdp.pomdp

    # Get particles from belief
    particles = ParticleFilters.particles(b)
    if isempty(particles)
        return 0.0
    end

    # Estimate expected number of requirements completed
    expected_reqs = 0.0
    for s in particles
        for req in pomdp.program_requirements
            if s.course_states[req].passed
                expected_reqs += 1.0
            end
        end
    end
    expected_reqs /= length(particles)

    # Value proportional to progress
    n_reqs = length(pomdp.program_requirements)
    completion_ratio = expected_reqs / max(n_reqs, 1)

    # Rough estimate: high value for near completion, low otherwise
    return completion_ratio * 100.0 - 10.0 * (n_reqs - expected_reqs)
end

function get_domain_data_collection_default_action(domain_name::String, pomdp::POMDP)
    if domain_name == "rocksample"
        return rocksample_default_action
    elseif domain_name == "lasertag"
        return lasertag_default_action
    elseif domain_name == "mos_2d"
        return mos_default_action
    elseif domain_name == "academic_advising"
        return create_academic_advising_default_action(pomdp)
    elseif domain_name == "cryingbaby"
        return create_cryingbaby_default_action(pomdp)
    #elseif domain_name == "rearrangement"
    #    return lasertag_default_action
    else
        return (b) -> rand(actions(pomdp))
    end
end

# CryingBaby default action: feed if likely hungry, otherwise ignore
function create_cryingbaby_default_action(pomdp)
    return function(b)
        p_hungry = 0.5

        if hasproperty(b, :belief)
            p_hungry = b.belief.b[1]
        elseif hasproperty(b, :b)
            p_hungry = b.b[1]
        end

        # Optimal policy: feed if E[R(feed)] > E[R(ignore)]
        # -5 > -10 * p_hungry  =>  p_hungry > 0.5
        if p_hungry > 0.5
            return CryingBaby.feed
        else
            return CryingBaby.ignore
        end
    end
end

# Academic advising default action: prefer courses with satisfied prerequisites
function create_academic_advising_default_action(pomdp)
    return function(b)
        particles = ParticleFilters.particles(b)
        if isempty(particles)
            return rand(POMDPs.actions(pomdp))
        end

        # Get the most likely state
        s = particles[1]

        # Find courses that are:
        # 1. Not yet passed
        # 2. Have all prerequisites satisfied
        # 3. Are requirements (preferentially)
        best_action = nothing
        best_score = -Inf

        for course in pomdp.courses
            if s.course_states[course.id].passed
                continue
            end

            prereqs = get(pomdp.prerequisites, course.id, Int[])
            prereqs_satisfied = all(p -> s.course_states[p].passed, prereqs)

            if prereqs_satisfied
                score = 0.0
                if course.is_requirement
                    score += 100.0  # Prefer requirements
                end
                score += length(get(pomdp.prerequisites, course.id, Int[])) * 10.0  # Later courses

                if score > best_score
                    best_score = score
                    best_action = AcademicAdvising.TakeCourseAction(course.id)
                end
            end
        end

        if best_action === nothing
            # No course with satisfied prereqs, take any unpassed course
            for course in pomdp.courses
                if !s.course_states[course.id].passed
                    return AcademicAdvising.TakeCourseAction(course.id)
                end
            end
            # All passed, take random
            return rand(POMDPs.actions(pomdp))
        end

        return best_action
    end
end

"""
    check_existing_dataset(solver, config)

Check if a compatible dataset already exists.
"""
function check_existing_dataset(solver)
    if !isdefined(solver, :data_manager) || isnothing(solver.data_manager)
        return false
    end
    
    metadata_file = solver.data_manager.metadata_file
    return isfile(metadata_file)
end


"""
    run_raw_value_episode_gnn(pomdp, model, graph_converter, updater, b0, s0, max_steps)

Run episode using only the value head of the GNN for greedy action selection (no MCTS).
"""
#=
function run_raw_value_episode_gnn_v1(pomdp::POMDP, model, graph_converter::Function,
                                  updater, b0, s0, max_steps::Int,
                                  override_model_train_mode::Union{Nothing, String}=nothing,
                                  n_obs=5)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    
    # Check model capabilities
    #capabilities = check_model_capabilities(model)
    #if !capabilities.can_compute_value
    #    @warn "Model cannot compute values (train_mode=$(capabilities.train_mode)), using random policy"
    #end

    # Check effective capabilities
    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end
    
    can_compute_value = effective_train_mode != "policy_only"

    # Check effective capabilities
    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end
    
    can_compute_value = effective_train_mode != "policy_only"
    
    for t in 0:(max_steps-1)
        # Select action greedily based on value estimates
        if can_compute_value
            a = select_greedy_action_by_value_gnn(pomdp, model, graph_converter, b, updater,
                                                 effective_train_mode,n_obs)
        else
            a = rand(POMDPs.actions(pomdp))
        end
        
        n_actions += 1
        #println("Seleeeeected action : ", a)
        
        # Step environment
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        # Check terminal
        if POMDPs.isterminal(pomdp, sp)
            accuracy = r > 0  # Assuming positive reward means success
            return total_reward, accuracy, n_actions
        end
        
        # Update belief
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    return total_reward, false, n_actions
end
=#

#=
function run_raw_value_episode_gnn(pomdp::POMDP, model, graph_converter::Function,
                                  updater, b0, s0, max_steps::Int,
                                  override_model_train_mode::Union{Nothing, String}=nothing,
                                  n_obs=5)
    total_reward = 0.0
    γ = POMDPs.discount(pomdp)
    
    s = s0
    b = b0
    n_actions = 0
    rocks_sampled = 0
    
    println("\n" * "="^60)
    println("Running VALUE-BASED policy")
    println("Starting state: ", s0)
    
    # Try to get rock positions if available
    if isdefined(pomdp, :rock_pos)
        println("Rock positions: ", pomdp.rock_pos)
    elseif isdefined(pomdp, :rocks_positions)
        println("Rock positions: ", pomdp.rocks_positions)
    end
    
    # Count initial good rocks
    #initial_good_rocks = sum(s0.rocks)  # Assuming rocks is a Bool array
    #println("Initial good rocks: $initial_good_rocks at indices: ", findall(s0.rocks))
    println("="^60 * "\n")
    
    # Check effective capabilities
    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end
    
    can_compute_value = effective_train_mode != "policy_only"
    println("Model mode: $effective_train_mode, Can compute value: $can_compute_value")
    println("Number of observations per action: $n_obs")
    
    max_steps = 50
    for t in 0:(max_steps-1)
        # Select action greedily based on value estimates
        if can_compute_value
            #println("\n--- Step $t ---")
            #println("Current state: pos=$(s.pos), rocks=$(s.rocks)")
            #println("Computing best action using $n_obs observations per action...")
            
            start_time = time()
            a = select_greedy_action_by_value_gnn(pomdp, model, graph_converter, b, updater,
                                                 effective_train_mode, n_obs)
            computation_time = time() - start_time
            
            #println("Selected action: $a (computed in $(round(computation_time, digits=3))s)")
            
            # Describe the action
            #=
            if a isa Symbol
                println("  -> Movement action: $a")
            elseif a isa Int
                if a <= 4  # Assuming first 4 are movement/check actions
                    action_names = [:north, :south, :east, :west]
                    println("  -> Movement action: $(action_names[a])")
                else
                    println("  -> Attempting to sample rock $(a-4)")
                    println("     Robot at: $(s.pos)")
                end
            end
            =#
        else
            a = rand(POMDPs.actions(pomdp))
            println("Step $t: Random action = $a")
        end
        
        n_actions += 1
        
        # Store old state for comparison
        #old_rocks = s.rocks
        
        # Step environment
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, a)
        total_reward += γ^t * r
        
        # Analyze the result
        if r > 0
            if POMDPs.isterminal(pomdp, sp)
                println("  Result: EXIT reward = $r")
                #println("  Robot exited at position: $(s.pos)")
            else
                rocks_sampled += 1
                println( "positive reward $r")
                #changed_rock = findfirst(old_rocks .!= sp.rocks)
                #println("  Result: GOOD ROCK SAMPLED! Reward = $r")
                #println("  Rock $(changed_rock) collected at position $(s.pos)")
                #println("  Rocks before: $old_rocks")
                #println("  Rocks after:  $(sp.rocks)")
            end
        #elseif r < 0
        #    println("  Result: PENALTY! Reward = $r")
            #if a isa Int && a > 4
                #println("  Sampled bad rock or already-sampled rock at position $(s.pos)")
            #end
        #else
            # No reward
            #if a isa Int && a > 4
            #    println("  Result: Sample attempt failed (no reward)")
                #println("  Likely not at rock position or rock doesn't exist")
            #end
        end
        
        # Check terminal
        if POMDPs.isterminal(pomdp, sp)
            accuracy = rocks_sampled > 0
            
            println("\n" * "="^60)
            println("EPISODE SUMMARY")
            println("="^60)
            #println("Rocks sampled: $rocks_sampled / $initial_good_rocks")
            #println("Total reward: $total_reward")
            #println("Total actions: $n_actions")
            #println("Success: $accuracy")
            #println("Terminal state: $sp")
            println("="^60 * "\n")
            
            return total_reward, accuracy, n_actions
        end
        
        # Update belief
        bp = POMDPs.update(updater, b, a, o)
        s = sp
        b = bp
    end
    
    # Episode ended due to max steps
    println("\n" * "="^60)
    println("EPISODE ENDED (MAX STEPS REACHED)")
    println("="^60)
    #println("Rocks sampled: $rocks_sampled / $initial_good_rocks")
    #println("Total reward: $total_reward")
    #println("Total actions: $n_actions")
    #println("Final state: $s")
    #println("="^60 * "\n")
    
    return total_reward, false, n_actions
end
=#

"""
    select_greedy_action_by_value_gnn(pomdp, model, graph_converter, belief, updater)

Select action greedily based on GNN value estimates.
Used for RAW_VALUE evaluation mode.
"""
function select_greedy_action_by_value_gnn(pomdp::POMDP, model, graph_converter::Function,
                                          belief, updater, 
                                          override_model_train_mode::Union{Nothing, String}=nothing,
                                          n_obs=5)

    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end

    # If in policy_only mode, just return random action
    if effective_train_mode == "policy_only"
        return rand(POMDPs.actions(pomdp))
    end
                    
    action_space = POMDPs.actions(pomdp)
    best_value = -Inf
    best_action = first(action_space)
    
    for a in action_space
        # Estimate Q(b,a) using the value network
        value_est = estimate_action_value_with_gnn(pomdp, model, graph_converter, 
                                                  belief, a, updater, override_model_train_mode,n_obs)
        
        if value_est > best_value
            best_value = value_est
            best_action = a
        end
    end
    
    return best_action
end

"""
    estimate_action_value_with_gnn(pomdp, model, graph_converter, belief, action, updater)

Estimate Q(b,a) using the GNN value function.
Handles both old and new model output structures.
"""
function estimate_action_value_with_gnn(pomdp::POMDP, model, graph_converter::Function,
                                       belief, action, updater,
                                       override_model_train_mode::Union{Nothing, String}=nothing,
                                       n_obs=5)


    effective_train_mode = if !isnothing(override_model_train_mode)
        override_model_train_mode
    elseif hasproperty(model, :train_mode)
        model.train_mode
    else
        "main"
    end
    
    # If in policy_only mode, return 0 (no value guidance)
    if effective_train_mode == "policy_only"
        return 0.0
    end

    # Get particles from belief
    particles = ParticleFilters.particles(belief)
    n_samples = min(n_obs, length(particles))
    
    if n_samples == 0
        return 0.0
    end

    sample_indices = sample(1:length(particles), n_samples, replace=false)
    
    total_value = 0.0
    for idx in sample_indices
        s = particles[idx]
        
        # Generate next state and observation
        sp, o, r = POMDPs.@gen(:sp, :o, :r)(pomdp, s, action)
        
        # If terminal, just return the reward
        if POMDPs.isterminal(pomdp, sp)
            total_value += r
        else
            # Update belief and get value estimate
            bp = POMDPs.update(updater, belief, action, o)
            
            # Get value from GNN
            v = GammaZeroEvaluation.gnn_value_lookup(model, graph_converter, bp, override_model_train_mode)
            
            total_value += r + POMDPs.discount(pomdp) * v
        end
    end
    
    return total_value / n_samples
end

function save_selfplay_best_model(sp_manager)
    solver = sp_manager.solver
    
    # Add self-play specific metadata to losses dict
    losses = Dict{String, Float64}(
        "train" => 0.0,  # Not meaningful for self-play
        "val" => -sp_manager.best_performance  # Negative because ModelManager expects loss (lower=better)
    )
    
    # Create a special "epoch" number for self-play final model
    # Use a high number to distinguish from regular training epochs
    final_epoch = 999000 + sp_manager.iteration
    
    # Save through ModelManager - it will create the proper path with training_method
    save_path = GammaZero.save_checkpoint(
        solver.model_manager, 
        sp_manager.best_model,
        nothing,  # No optimizer state needed
        final_epoch,
        solver.params.domain_name,
        solver.params.seed,
        losses
    )
    
    # Additionally save self-play specific metadata
    sp_metadata_path = joinpath(dirname(save_path), "selfplay_metadata.json")
    sp_metadata = Dict(
        "best_performance" => sp_manager.best_performance,
        "final_iteration" => sp_manager.iteration,
        "performance_history" => sp_manager.performance_history,
        "best_model_epoch" => final_epoch,
        "best_model_path" => save_path
    )
    
    open(sp_metadata_path, "w") do f
        JSON3.write(f, sp_metadata)
    end
    
    return save_path
end

# For loading, modify get_or_create_gammazero_policy to check training method:

function load_selfplay_model(config, solver::GammaZero.GammaZeroSolver)
    # First check if there's self-play metadata
    model_dir = solver.model_manager.model_dir
    sp_metadata_path = joinpath(model_dir, "selfplay_metadata.json")
    
    if isfile(sp_metadata_path)
        metadata = JSON3.read(read(sp_metadata_path, String))
        best_path = metadata["best_model_path"]
        
        if isfile(best_path)
            data = BSON.load(best_path)
            model = data[:model]
            
            println("Loading self-play best model:")
            println("  Performance: $(metadata["best_performance"])")
            println("  Path: $best_path")
            
            return GammaZero.GammaZeroPolicy(
                model,
                solver.params,
                solver.gnn_params,
                config.graph_converter
            )
        end
    end
end

end # module SharedUtils