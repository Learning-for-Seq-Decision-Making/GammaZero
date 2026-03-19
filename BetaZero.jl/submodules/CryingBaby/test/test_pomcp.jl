# test_pomcp.jl - Test CryingBaby POMDP with various solvers
#
# This script tests the CryingBaby domain with POMCP, POMCPOW, DESPOT, and AdaOPS
# solvers and runs scaling experiments.
#
# REWARD ANALYSIS (1 baby):
#   R(s,a) = (hungry ? -10 : 0) + (feed ? -5 : 0)
#   Optimal MDP policy: feed when hungry, ignore when full
#   Optimal MDP values (γ=0.9): V(full)≈-12.4, V(hungry)≈-26.2
#   Expected optimal MDP value from 50/50 initial: ≈-19.3
#   POMDP value is worse due to uncertainty; results of -22 to -27 are reasonable.

using POMDPs
using POMDPTools
using POMCPOW
using BasicPOMCP
using ARDESPOT: DESPOTSolver, DefaultPolicyLB, IndependentBounds
using AdaOPS: AdaOPSSolver, FORollout, IndependentBounds as AdaOPSIndependentBounds
using Random
using Statistics

# Include CryingBaby module
include(joinpath(@__DIR__, "..", "src", "CryingBaby.jl"))
using .CryingBaby

# ============================================================================
# Test 1: Basic POMDP interface
# ============================================================================

function test_pomdp_interface()
    println("=" ^ 60)
    println("Test 1: POMDP Interface")
    println("=" ^ 60)

    pomdp = CryingBabyPOMDP()

    println("✓ States: $(states(pomdp))")
    println("✓ Actions: $(actions(pomdp))")
    println("✓ Observations: $(observations(pomdp))")
    println("✓ Discount: $(discount(pomdp))")

    d0 = initialstate(pomdp)
    println("✓ Initial state: P(hungry)=$(pdf(d0, hungry)), P(full)=$(pdf(d0, full))")

    println("\n✓ All POMDP interface tests passed!\n")
end

# ============================================================================
# Helper: Run solver experiment with progress
# ============================================================================

function run_solver_experiment(solver_name::String, pomdp, solver, up;
                               n_simulations::Int=10, max_steps::Int=50)
    planner = solve(solver, pomdp)

    returns = Float64[]
    rng = MersenneTwister(42)

    for i in 1:n_simulations
        print("\r    Episode $i/$n_simulations...")

        s0 = rand(rng, initialstate(pomdp))
        b0 = initialize_belief(up, initialstate(pomdp))

        total_reward = 0.0
        s = s0
        b = b0
        γ = 1.0

        for step in 1:max_steps
            a = action(planner, b)
            sp = rand(rng, transition(pomdp, s, a))
            o = rand(rng, observation(pomdp, s, a, sp))
            r = reward(pomdp, s, a)

            total_reward += γ * r
            γ *= discount(pomdp)

            s = sp
            b = update(up, b, a, o)
        end

        push!(returns, total_reward)
    end
    print("\r" * " "^30 * "\r")  # Clear progress line

    return mean(returns), std(returns)
end

# ============================================================================
# SCALING EXPERIMENTS
# ============================================================================

function run_simulation_budget_scaling(; n_eval::Int=10, max_steps::Int=50)
    println("\n" * "=" ^ 70)
    println("SIMULATION BUDGET SCALING EXPERIMENT - CryingBaby (Single Baby)")
    println("=" ^ 70)

    pomdp = CryingBabyPOMDP()
    up = updater(pomdp)

    simulation_budgets = [100, 500, 1000]
    results = Dict{String, Vector{Tuple{Int, Float64, Float64}}}()

    for budget in simulation_budgets
        println("\n--- Simulation Budget: $budget ---")

        # POMCP
        print("  POMCP...")
        pomcp_solver = POMCPSolver(tree_queries=budget, c=10.0, max_depth=20, rng=MersenneTwister(42))
        μ, σ = run_solver_experiment("POMCP", pomdp, pomcp_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "POMCP", [])
        push!(results["POMCP"], (budget, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")

        # POMCPOW
        print("  POMCPOW...")
        pomcpow_solver = POMCPOWSolver(tree_queries=budget, criterion=MaxUCB(10.0), max_depth=20,
                                        k_observation=2.0, alpha_observation=0.1, rng=MersenneTwister(42))
        μ, σ = run_solver_experiment("POMCPOW", pomdp, pomcpow_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "POMCPOW", [])
        push!(results["POMCPOW"], (budget, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")

        # DESPOT
        print("  DESPOT...")
        K = max(10, budget ÷ 10)
        despot_solver = DESPOTSolver(
            bounds=IndependentBounds(DefaultPolicyLB(RandomSolver()), 0.0, check_terminal=true),
            K=K, D=15, lambda=0.01, rng=MersenneTwister(42)
        )
        μ, σ = run_solver_experiment("DESPOT", pomdp, despot_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "DESPOT", [])
        push!(results["DESPOT"], (budget, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")

        # AdaOPS
        print("  AdaOPS...")
        adaops_solver = AdaOPSSolver(
            bounds=AdaOPSIndependentBounds(FORollout(RandomSolver()), 0.0),
            m_min=5, delta=0.2, rng=MersenneTwister(42)
        )
        μ, σ = run_solver_experiment("AdaOPS", pomdp, adaops_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "AdaOPS", [])
        push!(results["AdaOPS"], (budget, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")
    end

    # Print summary table
    println("\n" * "=" ^ 70)
    println("SUMMARY: Simulation Budget Scaling (CryingBaby Single)")
    println("=" ^ 70)
    println(rpad("Solver", 12) * " | " * join([lpad("$b sims", 15) for b in simulation_budgets], " | "))
    println("-" ^ 70)
    for solver_name in ["POMCP", "POMCPOW", "DESPOT", "AdaOPS"]
        row = rpad(solver_name, 12) * " | "
        for (budget, μ, σ) in results[solver_name]
            row *= lpad("$(round(μ, digits=1)) ± $(round(σ, digits=1))", 15) * " | "
        end
        println(row)
    end
    println("=" ^ 70)

    return results
end

function run_nbaby_scaling(; n_eval::Int=10, max_steps::Int=30, tree_queries::Int=500)
    println("\n" * "=" ^ 70)
    println("N-BABY SCALING EXPERIMENT - CryingBabies")
    println("=" ^ 70)

    n_babies_list = [1, 2, 3, 4, 5]
    results = Dict{String, Vector{Tuple{Int, Float64, Float64}}}()

    for n_babies in n_babies_list
        println("\n--- Number of Babies: $n_babies (|S|=$(2^n_babies), |A|=$(n_babies+1)) ---")

        if n_babies == 1
            pomdp = CryingBabyPOMDP()
        else
            pomdp = CryingBabiesN(n_babies)
        end
        up = updater(pomdp)

        # POMCP
        print("  POMCP...")
        pomcp_solver = POMCPSolver(tree_queries=tree_queries, c=10.0, max_depth=15, rng=MersenneTwister(42))
        μ, σ = run_solver_experiment("POMCP", pomdp, pomcp_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "POMCP", [])
        push!(results["POMCP"], (n_babies, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")

        # POMCPOW
        print("  POMCPOW...")
        pomcpow_solver = POMCPOWSolver(tree_queries=tree_queries, criterion=MaxUCB(10.0), max_depth=15,
                                        k_observation=2.0, alpha_observation=0.1, rng=MersenneTwister(42))
        μ, σ = run_solver_experiment("POMCPOW", pomdp, pomcpow_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "POMCPOW", [])
        push!(results["POMCPOW"], (n_babies, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")

        # DESPOT
        print("  DESPOT...")
        despot_solver = DESPOTSolver(
            bounds=IndependentBounds(DefaultPolicyLB(RandomSolver()), 0.0, check_terminal=true),
            K=50, D=10, lambda=0.01, rng=MersenneTwister(42)
        )
        μ, σ = run_solver_experiment("DESPOT", pomdp, despot_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "DESPOT", [])
        push!(results["DESPOT"], (n_babies, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")

        # AdaOPS
        print("  AdaOPS...")
        adaops_solver = AdaOPSSolver(
            bounds=AdaOPSIndependentBounds(FORollout(RandomSolver()), 0.0),
            m_min=5, delta=0.2, rng=MersenneTwister(42)
        )
        μ, σ = run_solver_experiment("AdaOPS", pomdp, adaops_solver, up, n_simulations=n_eval, max_steps=max_steps)
        get!(results, "AdaOPS", [])
        push!(results["AdaOPS"], (n_babies, μ, σ))
        println(" μ=$(round(μ, digits=2)), σ=$(round(σ, digits=2))")
    end

    # Print summary table
    println("\n" * "=" ^ 70)
    println("SUMMARY: N-Baby Scaling (tree_queries=$tree_queries)")
    println("=" ^ 70)
    println(rpad("Solver", 12) * " | " * join([lpad("n=$n", 15) for n in n_babies_list], " | "))
    println("-" ^ 70)
    for solver_name in ["POMCP", "POMCPOW", "DESPOT", "AdaOPS"]
        row = rpad(solver_name, 12) * " | "
        for (n, μ, σ) in results[solver_name]
            row *= lpad("$(round(μ, digits=1)) ± $(round(σ, digits=1))", 15) * " | "
        end
        println(row)
    end
    println("=" ^ 70)

    return results
end

function run_all_scaling_experiments()
    println("\n")
    println("╔" * "═" ^ 68 * "╗")
    println("║" * lpad("CRYING BABY SCALING EXPERIMENTS", 50) * " " ^ 18 * "║")
    println("╚" * "═" ^ 68 * "╝")

    budget_results = run_simulation_budget_scaling(n_eval=30, max_steps=50)
    nbaby_results = run_nbaby_scaling(n_eval=30, max_steps=30, tree_queries=500)

    println("\n" * "=" ^ 70)
    println("ALL SCALING EXPERIMENTS COMPLETE")
    println("=" ^ 70)

    return budget_results, nbaby_results
end

# ============================================================================
# MAIN EXECUTION
# ============================================================================

println("\n" * "=" ^ 70)
println("Running CryingBaby Scaling Experiments")
println("=" ^ 70)

test_pomdp_interface()
run_all_scaling_experiments()
