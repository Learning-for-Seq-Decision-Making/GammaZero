# baselines_gammazero.jl
# Clean module containing only baseline solver functions for use with GammaZero evaluation

module BaselinesGammaZero

using POMCPOW
using BetaZero
using ParticleBeliefs
using Random
using AdaOPS
using ARDESPOT
using POMDPs
using POMDPTools
using StaticArrays
using LightDark
using RockSample
# using MinEx  # Uncomment if using MinEx

# For LightDark heuristics
using LocalApproximationValueIteration
using LocalFunctionApproximation
using GridInterpolations

export solve_pomcpow, solve_adaops, solve_despot
export extract_mcts, extract_mcts_rand_values

# Include necessary helper methods
Base.convert(::Type{SVector{1,Float64}}, s::LightDarkState) = SVector{1,Float64}(s.y)
POMDPs.actionindex(::LightDarkPOMDP, a::Int) = a + 2
POMDPs.action(p::AlphaVectorPolicy, s::RSState) = action(p, ParticleCollection([s]))
POMDPs.value(p::AlphaVectorPolicy, s::RSState) = value(p, ParticleCollection([s]))
AdaOPS.pdf(::Union{Nothing,Float32}, ::Union{Nothing,Float32}) = 1.0  # weight for MinEx nothing or -Inf32 observation

"""
    extract_mcts(solver, pomdp)

Extract a pure MCTS solver from a BetaZero solver with zeroed value estimates.
"""
function extract_mcts(solver, pomdp)
    mcts_solver = deepcopy(solver.mcts_solver)
    mcts_solver.estimate_value = (bmdp,b,d)->0.0
    mcts_solver.next_action = RandomActionGenerator()
    planner = solve(mcts_solver, solver.bmdp)
    return planner
end

"""
    extract_mcts_rand_values(solver, pomdp)

Extract a pure MCTS solver from a BetaZero solver with random value estimates.
"""
function extract_mcts_rand_values(solver, pomdp)
    mcts_solver = deepcopy(solver.mcts_solver)
    mcts_solver.estimate_value = (bmdp,b,d)->rand()
    mcts_solver.next_action = RandomActionGenerator()
    planner = solve(mcts_solver, solver.bmdp)
    return planner
end

"""
    solve_pomcpow(pomdp, n_iterations; tree_in_info=false, override=false, use_heuristics=true)

Create and solve a POMCPOW planner for the given POMDP.
"""
function solve_pomcpow(pomdp, n_iterations; tree_in_info=false, override=false, use_heuristics=true)
    timing_results = @elapsed begin
        if pomdp isa LightDarkPOMDP
            if use_heuristics
                interp = LocalGIFunctionApproximator(RectangleGrid(range(-1, stop=1, length=3), range(-100, stop=100, length=401)))
                approx_mdp = solve(LocalApproximationValueIterationSolver(
                    interp,
                    verbose=true,
                    max_iterations=1000,
                    is_mdp_generative=true,
                    n_generative_samples=1000),
                    pomdp)
                value_estimator = FOValue(approx_mdp)
            else
                @warn "Not using POMCPOW heuristics"
                value_estimator = AdaOPS.RolloutEstimator(RandomSolver())
            end
            if override
                @warn "Overriding POMCPOW iterations"
                n_iterations = 100_000  # From AdaOPS paper
            end
            pomcpow_solver = POMCPOWSolver(;
                tree_queries=n_iterations,
                estimate_value=value_estimator,
                max_time=1.0,
                criterion=MaxUCB(10.0),
                max_depth=20,
                k_observation=4.0,
                alpha_observation=0.03,
            )
        elseif pomdp isa RockSamplePOMDP
            if use_heuristics
                move_east = RSExitSolver()
                value_estimator = FOValue(move_east)
            else
                @warn "Not using POMCPOW heuristics"
                value_estimator = AdaOPS.RolloutEstimator(RandomSolver())
            end
            if override
                @warn "Overriding POMCPOW iterations"
                n_iterations = 200_000
            end
            pomcpow_solver = POMCPOWSolver(;
                tree_queries=n_iterations,
                estimate_value=value_estimator,
                max_time=1.0,
                enable_action_pw=false,
                criterion=MaxUCB(10.0),
                k_observation=1.0,
                alpha_observation=1.0,
            )
        # elseif pomdp isa MinExPOMDP
        #     if use_heuristics
        #         value_estimator = (pomdp, s, h, steps) -> isterminal(pomdp, s) ? 0 : max(0, MinEx.extraction_reward(pomdp, s))
        #     else
        #         @warn "Not using POMCPOW heuristics"
        #         value_estimator = AdaOPS.RolloutEstimator(RandomSolver())
        #     end
        #     if override
        #         @warn "Overriding POMCPOW iterations"
        #         n_iterations = 100_000
        #     end
        #     pomcpow_solver = POMCPOWSolver(
        #         tree_queries=n_iterations,
        #         criterion=POMCPOW.MaxUCB(100.0),
        #         k_action=4.0,
        #         alpha_action=0.5,
        #         k_observation=2.0,
        #         alpha_observation=0.25,
        #         estimate_value=value_estimator,
        #         tree_in_info=tree_in_info,
        #     )
        else
            error("No POMCPOW configuration for $(typeof(pomdp))")
        end
        pomcpow_planner = solve(pomcpow_solver, pomdp)
    end
    @info "POMCPOW solve time: $timing_results seconds"
    return pomcpow_planner
end

"""
    solve_adaops(pomdp; use_rocksample_mdp_solution=false, use_fixed_bounds=false)

Create and solve an AdaOPS planner for the given POMDP.
"""
function solve_adaops(pomdp; use_rocksample_mdp_solution=false, use_fixed_bounds=false)
    timing_results = @elapsed begin
        if pomdp isa LightDarkPOMDP
            if use_fixed_bounds
                @warn "Using fixed bound in AdaOPS for LightDark."
                bds = AdaOPS.IndependentBounds(pomdp.incorrect_r, pomdp.correct_r, check_terminal=true)
                adaops_solver = AdaOPSSolver(
                    bounds=bds,
                    m_min=10,
                    delta=1.0,
                    rng=Random.GLOBAL_RNG,
                    tree_in_info=false
                )
            else
                interp = LocalGIFunctionApproximator(RectangleGrid(range(-1, stop=1, length=3), range(-100, stop=100, length=401)))
                approx_mdp = solve(LocalApproximationValueIterationSolver(
                    interp,
                    verbose=true,
                    max_iterations=1000,
                    is_mdp_generative=true,
                    n_generative_samples=1000),
                    pomdp)
                approx_random = solve(LocalApproximationRandomSolver(
                    interp,
                    verbose=true,
                    max_iterations=1000,
                    is_mdp_generative=true,
                    n_generative_samples=1000),
                    pomdp)
                grid = StateGrid(range(-10, stop=15, length=26))
                bds = AdaOPS.IndependentBounds(FOValue(approx_random), FOValue(approx_mdp), check_terminal=true)
                adaops_solver = AdaOPSSolver(
                    bounds=bds,
                    grid=grid,
                    m_min=10,
                    delta=1.0,
                    rng=Random.GLOBAL_RNG,
                    tree_in_info=false
                )
            end
        elseif pomdp isa RockSamplePOMDP
            move_east = RSExitSolver()
            if use_fixed_bounds
                @warn "Using fixed bound in AdaOPS for RockSample."
                n = pomdp.map_size[1]
                k = length(pomdp.rocks_positions)
                upper_bnd_fixed = sum(discount(pomdp)^(t-1)*pomdp.good_rock_reward for t in (1+n-k):(2k-n)) + pomdp.exit_reward
                bds = AdaOPS.IndependentBounds(FOValue(move_east), upper_bnd_fixed, check_terminal=true, consistency_fix_thresh=1e-5)
            else
                if use_rocksample_mdp_solution
                    @warn "Using MDP solution in AdaOPS for RockSample."
                    upper_bnd_solver = RSMDPSolver()
                else
                    upper_bnd_solver = RSQMDPSolver()
                end
                bds = AdaOPS.IndependentBounds(FOValue(move_east), POValue(upper_bnd_solver), check_terminal=true, consistency_fix_thresh=1e-5)
            end
            adaops_solver = AdaOPSSolver(
                bounds=bds,
                m_min=100,
                delta=0.1,
                timeout_warning_threshold=Inf,
                tree_in_info=false
            )
        # elseif pomdp isa MinExPOMDP
        #     minex_lb = compute_lowerbound_return_minex(pomdp)
        #     minex_up = compute_optimal_return_minex(pomdp, initialstate(pomdp))[1]  # mean of optimal return
        #     bds = AdaOPS.IndependentBounds(minex_lb, minex_up, check_terminal=true, consistency_fix_thresh=1e-5)
        #     bds = init_param(pomdp, bds)
        #     adaops_solver = AdaOPSSolver(
        #         bounds=bds,
        #         m_min=500,
        #         delta=0.1,
        #         timeout_warning_threshold=Inf,
        #         tree_in_info=false
        #     )
        else
            error("No AdaOPS configuration for $(typeof(pomdp))")
        end
        adaops_planner = solve(adaops_solver, pomdp)
    end
    @info "AdaOPS solve time: $timing_results seconds"
    return adaops_planner
end

"""
    solve_despot(pomdp; use_rocksample_mdp_solution=false, use_fixed_bounds=false)

Create and solve a DESPOT planner for the given POMDP.
"""
function solve_despot(pomdp; use_rocksample_mdp_solution=false, use_fixed_bounds=false)
    timing_results = @elapsed begin
        if pomdp isa LightDarkPOMDP
            random = solve(RandomSolver(), pomdp)
            if use_fixed_bounds
                @warn "Using fixed bound in DESPOT for LightDark."
                bds = ARDESPOT.IndependentBounds(pomdp.incorrect_r, pomdp.correct_r, check_terminal=true)
                despot_solver = DESPOTSolver(; lambda=0.1, K=30, bounds=bds, bounds_warnings=false)
            else
                bds = ARDESPOT.IndependentBounds(ARDESPOT.DefaultPolicyLB(random), pomdp.correct_r, check_terminal=true)
                despot_solver = DESPOTSolver(; default_action=random, lambda=0.1, K=30, bounds=bds, bounds_warnings=false)
            end
        elseif pomdp isa RockSamplePOMDP
            move_east = RSExitSolver()
            if use_fixed_bounds
                @warn "Using fixed bound in DESPOT for RockSample."
                n = pomdp.map_size[1]
                k = length(pomdp.rocks_positions)
                upper_bnd_fixed = sum(discount(pomdp)^(t-1)*pomdp.good_rock_reward for t in (1+n-k):(2k-n)) + pomdp.exit_reward
                bds = ARDESPOT.IndependentBounds(ARDESPOT.DefaultPolicyLB(move_east), upper_bnd_fixed, check_terminal=true, consistency_fix_thresh=1e-5)
            else
                if use_rocksample_mdp_solution
                    @warn "Using MDP solution in DESPOT for RockSample."
                    upper_bnd_solver = RSMDPSolver()
                else
                    upper_bnd_solver = RSQMDPSolver()
                end
                bds = ARDESPOT.IndependentBounds(ARDESPOT.DefaultPolicyLB(move_east), ARDESPOT.FullyObservableValueUB(upper_bnd_solver), check_terminal=true, consistency_fix_thresh=1e-5)
            end
            despot_solver = DESPOTSolver(; default_action=move_east, lambda=0.0, K=100, bounds=bds)
        # elseif pomdp isa MinExPOMDP
        #     random = solve(RandomSolver(), pomdp)
        #     minex_lb = compute_lowerbound_return_minex(pomdp)
        #     minex_up = compute_optimal_return_minex(pomdp, initialstate(pomdp))[1]  # mean of optimal return
        #     bds = ARDESPOT.IndependentBounds(minex_lb, minex_up, check_terminal=true, consistency_fix_thresh=1e-5)
        #     despot_solver = DESPOTSolver(; default_action=random, lambda=0.0, K=100, bounds=bds)
        else
            error("No DESPOT configuration for $(typeof(pomdp))")
        end
        despot_planner = solve(despot_solver, pomdp)
    end
    @info "DESPOT solve time: $timing_results seconds"
    return despot_planner
end

end # module BaselinesGammaZero