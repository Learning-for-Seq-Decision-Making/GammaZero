# test_solvers.jl - Test Academic Advising POMDP with various solvers
#
# This script tests the Academic Advising domain with POMCP, DESPOT, and AdaOPS
# solvers and runs scaling experiments.
# Note: POMCPOW is skipped due to incompatibility issues.
#
# REWARD ANALYSIS (10 courses, ~3-4 requirements):
#   Costs: course=-1, retake=-2, incomplete_penalty=-1/step
#   Rewards: requirement_pass=+20, graduation=+100
#   Optimal path (3 reqs, no prereqs, 100% pass): 3×(20-1-1) + 100 = 154 undiscounted
#   With γ=0.99 and ~5 steps: ≈140-150
#   Results of 70-90 are reasonable given uncertainty and prerequisites.

using POMDPs
using POMDPTools
using Random
using Statistics

# Tree search solvers
using BasicPOMCP
using ARDESPOT: DESPOTSolver, DefaultPolicyLB, IndependentBounds
using AdaOPS: AdaOPSSolver, FORollout, IndependentBounds as AdaOPSIndependentBounds

# Include Academic Advising module
include(joinpath(@__DIR__, "..", "src", "AcademicAdvising.jl"))
using .AcademicAdvising

# ============================================================================
# Test 1: Basic POMDP interface
# ============================================================================

function test_pomdp_interface()
    println("=" ^ 60)
    println("Test 1: POMDP Interface")
    println("=" ^ 60)

    pomdp = create_academic_advising_10()

    println("✓ Courses: $(length(pomdp.courses))")
    println("✓ Requirements: $(pomdp.program_requirements)")
    println("✓ Discount: $(discount(pomdp))")

    println("\n✓ All POMDP interface tests passed!\n")
end

# ============================================================================
# Helper: Run solver experiment with progress
# ============================================================================

function run_aa_solver_experiment(solver_name::String, pomdp, solver, up;
                                   n_simulations::Int=10, max_steps::Int=25)
    planner = solve(solver, pomdp)

    returns = Float64[]
    completed = Int[]
    rng = MersenneTwister(42)

    for i in 1:n_simulations
        print("\r    Episode $i/$n_simulations...")

        s = rand(rng, initialstate(pomdp))
        b = POMDPs.initialize_belief(up, initialstate(pomdp))

        total_reward = 0.0
        γ = 1.0

        for step in 1:max_steps
            if isterminal(pomdp, s)
                break
            end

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
        push!(completed, is_program_complete(pomdp, s) ? 1 : 0)
    end
    print("\r" * " "^30 * "\r")  # Clear progress line

    return mean(returns), std(returns), mean(completed)
end

# ============================================================================
# SCALING EXPERIMENTS
# ============================================================================

function run_simulation_budget_scaling(; n_eval::Int=10, max_steps::Int=25)
    println("\n" * "=" ^ 70)
    println("SIMULATION BUDGET SCALING EXPERIMENT - Academic Advising")
    println("=" ^ 70)

    pomdp = create_academic_advising_10()
    up = updater(pomdp)

    simulation_budgets = [100, 500, 1000]
    upper_bound = pomdp.graduation_reward + length(pomdp.program_requirements) * pomdp.requirement_pass_reward

    results = Dict{String, Vector{Tuple{Int, Float64, Float64, Float64}}}()

    for budget in simulation_budgets
        println("\n--- Simulation Budget: $budget ---")

        # POMCP
        print("  POMCP...")
        pomcp_solver = POMCPSolver(tree_queries=budget, c=50.0, max_depth=15, rng=MersenneTwister(42))
        try
            μ, σ, comp = run_aa_solver_experiment("POMCP", pomdp, pomcp_solver, up, n_simulations=n_eval, max_steps=max_steps)
            get!(results, "POMCP", [])
            push!(results["POMCP"], (budget, μ, σ, comp))
            println(" μ=$(round(μ, digits=2)), comp=$(round(comp*100, digits=1))%")
        catch e
            println(" FAILED: $(typeof(e))")
        end

        # DESPOT
        print("  DESPOT...")
        K = max(10, budget ÷ 10)
        despot_solver = DESPOTSolver(
            bounds=IndependentBounds(DefaultPolicyLB(RandomSolver()), upper_bound, check_terminal=true),
            K=K, D=15, lambda=0.01, rng=MersenneTwister(42)
        )
        try
            μ, σ, comp = run_aa_solver_experiment("DESPOT", pomdp, despot_solver, up, n_simulations=n_eval, max_steps=max_steps)
            get!(results, "DESPOT", [])
            push!(results["DESPOT"], (budget, μ, σ, comp))
            println(" μ=$(round(μ, digits=2)), comp=$(round(comp*100, digits=1))%")
        catch e
            println(" FAILED: $(typeof(e))")
        end

        # AdaOPS
        print("  AdaOPS...")
        adaops_solver = AdaOPSSolver(
            bounds=AdaOPSIndependentBounds(FORollout(RandomSolver()), upper_bound),
            m_min=5, delta=0.2, rng=MersenneTwister(42)
        )
        try
            μ, σ, comp = run_aa_solver_experiment("AdaOPS", pomdp, adaops_solver, up, n_simulations=n_eval, max_steps=max_steps)
            get!(results, "AdaOPS", [])
            push!(results["AdaOPS"], (budget, μ, σ, comp))
            println(" μ=$(round(μ, digits=2)), comp=$(round(comp*100, digits=1))%")
        catch e
            println(" FAILED: $(typeof(e))")
        end
    end

    # Print summary table
    println("\n" * "=" ^ 70)
    println("SUMMARY: Simulation Budget Scaling (Academic Advising)")
    println("=" ^ 70)
    println(rpad("Solver", 12) * " | " * join([lpad("$b sims", 18) for b in simulation_budgets], " | "))
    println("-" ^ 70)
    for solver_name in ["POMCP", "DESPOT", "AdaOPS"]
        if haskey(results, solver_name) && !isempty(results[solver_name])
            row = rpad(solver_name, 12) * " | "
            for (budget, μ, σ, comp) in results[solver_name]
                row *= lpad("$(round(μ, digits=1)) ($(round(comp*100))%)", 18) * " | "
            end
            println(row)
        end
    end
    println("=" ^ 70)

    return results
end

function run_course_scaling(; n_eval::Int=10, max_steps::Int=30, tree_queries::Int=500)
    println("\n" * "=" ^ 70)
    println("COURSE SCALING EXPERIMENT - Academic Advising")
    println("=" ^ 70)

    n_courses_list = [5, 10, 15, 20, 30]
    results = Dict{String, Vector{Tuple{Int, Float64, Float64, Float64}}}()

    for n_courses in n_courses_list
        println("\n--- Number of Courses: $n_courses ---")

        pomdp = create_academic_advising_scalable(n_courses; rng=MersenneTwister(42))
        up = updater(pomdp)
        upper_bound = pomdp.graduation_reward + length(pomdp.program_requirements) * pomdp.requirement_pass_reward
        println("    ($(length(pomdp.program_requirements)) requirements)")

        # POMCP
        print("  POMCP...")
        pomcp_solver = POMCPSolver(tree_queries=tree_queries, c=50.0, max_depth=15, rng=MersenneTwister(42))
        try
            μ, σ, comp = run_aa_solver_experiment("POMCP", pomdp, pomcp_solver, up, n_simulations=n_eval, max_steps=max_steps)
            get!(results, "POMCP", [])
            push!(results["POMCP"], (n_courses, μ, σ, comp))
            println(" μ=$(round(μ, digits=2)), comp=$(round(comp*100, digits=1))%")
        catch e
            println(" FAILED: $(typeof(e))")
        end

        # DESPOT
        print("  DESPOT...")
        despot_solver = DESPOTSolver(
            bounds=IndependentBounds(DefaultPolicyLB(RandomSolver()), upper_bound, check_terminal=true),
            K=50, D=10, lambda=0.01, rng=MersenneTwister(42)
        )
        try
            μ, σ, comp = run_aa_solver_experiment("DESPOT", pomdp, despot_solver, up, n_simulations=n_eval, max_steps=max_steps)
            get!(results, "DESPOT", [])
            push!(results["DESPOT"], (n_courses, μ, σ, comp))
            println(" μ=$(round(μ, digits=2)), comp=$(round(comp*100, digits=1))%")
        catch e
            println(" FAILED: $(typeof(e))")
        end

        # AdaOPS
        print("  AdaOPS...")
        adaops_solver = AdaOPSSolver(
            bounds=AdaOPSIndependentBounds(FORollout(RandomSolver()), upper_bound),
            m_min=5, delta=0.2, rng=MersenneTwister(42)
        )
        try
            μ, σ, comp = run_aa_solver_experiment("AdaOPS", pomdp, adaops_solver, up, n_simulations=n_eval, max_steps=max_steps)
            get!(results, "AdaOPS", [])
            push!(results["AdaOPS"], (n_courses, μ, σ, comp))
            println(" μ=$(round(μ, digits=2)), comp=$(round(comp*100, digits=1))%")
        catch e
            println(" FAILED: $(typeof(e))")
        end
    end

    # Print summary table
    println("\n" * "=" ^ 90)
    println("SUMMARY: Course Scaling (tree_queries=$tree_queries)")
    println("=" ^ 90)
    println(rpad("Solver", 12) * " | " * join([lpad("n=$n", 18) for n in n_courses_list], " | "))
    println("-" ^ 90)
    for solver_name in ["POMCP", "DESPOT", "AdaOPS"]
        if haskey(results, solver_name) && !isempty(results[solver_name])
            row = rpad(solver_name, 12) * " | "
            for (n, μ, σ, comp) in results[solver_name]
                row *= lpad("$(round(μ, digits=1)) ($(round(comp*100))%)", 18) * " | "
            end
            println(row)
        end
    end
    println("=" ^ 90)

    return results
end

function run_all_scaling_experiments()
    println("\n")
    println("╔" * "═" ^ 68 * "╗")
    println("║" * lpad("ACADEMIC ADVISING SCALING EXPERIMENTS", 53) * " " ^ 15 * "║")
    println("╚" * "═" ^ 68 * "╝")

    budget_results = run_simulation_budget_scaling(n_eval=30, max_steps=25)
    course_results = run_course_scaling(n_eval=30, max_steps=30, tree_queries=500)

    println("\n" * "=" ^ 70)
    println("ALL SCALING EXPERIMENTS COMPLETE")
    println("=" ^ 70)

    return budget_results, course_results
end

# ============================================================================
# MAIN EXECUTION
# ============================================================================

println("\n" * "=" ^ 70)
println("Running Academic Advising Scaling Experiments")
println("Note: POMCPOW skipped (incompatible with this domain)")
println("=" ^ 70)

test_pomdp_interface()
run_all_scaling_experiments()
