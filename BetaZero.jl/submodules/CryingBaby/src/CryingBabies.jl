# CryingBabies.jl - Scalable multi-baby extension of CryingBaby POMDP
#
# This extends the classic CryingBaby problem to N independent babies,
# creating a scalable POMDP with graph structure (one node per baby).
#
# The caregiver can feed one baby per timestep and observes all babies'
# crying/quiet signals simultaneously.

using POMDPs
using POMDPTools
using Random

export CryingBabiesPOMDP, CryingBabiesState, CryingBabiesAction, CryingBabiesObservation
export BabyState, FeedBaby, IgnoreAll
export n_babies, get_baby_state, is_hungry

# ============================================================================
# Types
# ============================================================================

"""
    BabyState

State of a single baby: hungry or full.
"""
@enum BabyState baby_hungry baby_full

"""
    CryingBabiesState

State of all babies in the environment.
"""
struct CryingBabiesState
    babies::Vector{BabyState}  # State of each baby
end

Base.hash(s::CryingBabiesState, h::UInt) = hash(s.babies, h)
Base.:(==)(s1::CryingBabiesState, s2::CryingBabiesState) = s1.babies == s2.babies

"""
    CryingBabiesAction

Action: feed a specific baby or ignore all.
"""
struct CryingBabiesAction
    baby_id::Int  # 0 means ignore all, 1-N means feed baby i
end

FeedBaby(i::Int) = CryingBabiesAction(i)
IgnoreAll() = CryingBabiesAction(0)

Base.hash(a::CryingBabiesAction, h::UInt) = hash(a.baby_id, h)
Base.:(==)(a1::CryingBabiesAction, a2::CryingBabiesAction) = a1.baby_id == a2.baby_id

"""
    CryingBabiesObservation

Observation: crying/quiet signal from each baby.
"""
struct CryingBabiesObservation
    signals::Vector{Bool}  # true = crying, false = quiet
end

Base.hash(o::CryingBabiesObservation, h::UInt) = hash(o.signals, h)
Base.:(==)(o1::CryingBabiesObservation, o2::CryingBabiesObservation) = o1.signals == o2.signals

# ============================================================================
# POMDP Definition
# ============================================================================

"""
    CryingBabiesPOMDP

Scalable multi-baby POMDP.

Parameters:
- n_babies: Number of babies
- p_cry_hungry: P(crying | hungry) - default 0.8
- p_cry_full: P(crying | full) - default 0.1
- p_become_hungry: P(hungry' | full, ignore) - default 0.1
- r_hungry: Reward for each hungry baby per step - default -10
- r_feed: Cost of feeding action - default -5
- γ: Discount factor - default 0.9
"""
struct CryingBabiesPOMDP <: POMDP{CryingBabiesState, CryingBabiesAction, CryingBabiesObservation}
    n_babies::Int
    p_cry_hungry::Float64
    p_cry_full::Float64
    p_become_hungry::Float64
    r_hungry::Float64
    r_feed::Float64
    γ::Float64
end

function CryingBabiesPOMDP(;
    n_babies::Int = 3,
    p_cry_hungry::Float64 = 0.8,
    p_cry_full::Float64 = 0.1,
    p_become_hungry::Float64 = 0.1,
    r_hungry::Float64 = -10.0,
    r_feed::Float64 = -5.0,
    γ::Float64 = 0.9
)
    return CryingBabiesPOMDP(n_babies, p_cry_hungry, p_cry_full, p_become_hungry, r_hungry, r_feed, γ)
end

n_babies(pomdp::CryingBabiesPOMDP) = pomdp.n_babies

# ============================================================================
# State Space
# ============================================================================

function POMDPs.states(pomdp::CryingBabiesPOMDP)
    n = pomdp.n_babies
    all_states = CryingBabiesState[]

    # Generate all 2^n combinations
    for i in 0:(2^n - 1)
        babies = BabyState[]
        for b in 1:n
            if (i >> (b-1)) & 1 == 0
                push!(babies, baby_hungry)
            else
                push!(babies, baby_full)
            end
        end
        push!(all_states, CryingBabiesState(babies))
    end

    return all_states
end

function POMDPs.stateindex(pomdp::CryingBabiesPOMDP, s::CryingBabiesState)
    idx = 1
    for (i, baby) in enumerate(s.babies)
        if baby == baby_full
            idx += 2^(i-1)
        end
    end
    return idx
end

function POMDPs.initialstate(pomdp::CryingBabiesPOMDP)
    # Each baby independently 50% hungry, 50% full
    all_states = states(pomdp)
    n = length(all_states)
    return SparseCat(all_states, fill(1.0/n, n))
end

# ============================================================================
# Action Space
# ============================================================================

function POMDPs.actions(pomdp::CryingBabiesPOMDP)
    # Action 0 = ignore all, Action i = feed baby i
    return [CryingBabiesAction(i) for i in 0:pomdp.n_babies]
end

function POMDPs.actionindex(pomdp::CryingBabiesPOMDP, a::CryingBabiesAction)
    return a.baby_id + 1  # 1-indexed
end

# ============================================================================
# Observation Space
# ============================================================================

function POMDPs.observations(pomdp::CryingBabiesPOMDP)
    n = pomdp.n_babies
    all_obs = CryingBabiesObservation[]

    # Generate all 2^n combinations
    for i in 0:(2^n - 1)
        signals = Bool[]
        for b in 1:n
            push!(signals, (i >> (b-1)) & 1 == 1)
        end
        push!(all_obs, CryingBabiesObservation(signals))
    end

    return all_obs
end

function POMDPs.obsindex(pomdp::CryingBabiesPOMDP, o::CryingBabiesObservation)
    idx = 1
    for (i, crying) in enumerate(o.signals)
        if crying
            idx += 2^(i-1)
        end
    end
    return idx
end

# ============================================================================
# Transition Model
# ============================================================================

function POMDPs.transition(pomdp::CryingBabiesPOMDP, s::CryingBabiesState, a::CryingBabiesAction)
    n = pomdp.n_babies

    # Compute transition for each baby independently
    # If fed: baby becomes full
    # If ignored and hungry: stays hungry
    # If ignored and full: becomes hungry with p_become_hungry

    # Build all possible next states with probabilities
    next_states = CryingBabiesState[]
    probs = Float64[]

    # For each baby, compute P(hungry'), P(full')
    baby_probs = Vector{Tuple{Float64, Float64}}()  # (P(hungry'), P(full'))

    for i in 1:n
        if a.baby_id == i
            # Fed this baby -> becomes full
            push!(baby_probs, (0.0, 1.0))
        elseif s.babies[i] == baby_hungry
            # Hungry and ignored -> stays hungry
            push!(baby_probs, (1.0, 0.0))
        else
            # Full and ignored -> might become hungry
            push!(baby_probs, (pomdp.p_become_hungry, 1.0 - pomdp.p_become_hungry))
        end
    end

    # Generate all combinations
    for i in 0:(2^n - 1)
        babies = BabyState[]
        prob = 1.0
        for b in 1:n
            if (i >> (b-1)) & 1 == 0
                push!(babies, baby_hungry)
                prob *= baby_probs[b][1]
            else
                push!(babies, baby_full)
                prob *= baby_probs[b][2]
            end
        end
        if prob > 0
            push!(next_states, CryingBabiesState(babies))
            push!(probs, prob)
        end
    end

    return SparseCat(next_states, probs)
end

# ============================================================================
# Observation Model
# ============================================================================

function POMDPs.observation(pomdp::CryingBabiesPOMDP, s::CryingBabiesState, a::CryingBabiesAction, sp::CryingBabiesState)
    n = pomdp.n_babies

    # Each baby cries independently based on their state
    # P(crying | hungry) = p_cry_hungry
    # P(crying | full) = p_cry_full

    # Compute probability for each observation
    baby_cry_probs = Float64[]
    for i in 1:n
        if sp.babies[i] == baby_hungry
            push!(baby_cry_probs, pomdp.p_cry_hungry)
        else
            push!(baby_cry_probs, pomdp.p_cry_full)
        end
    end

    # Generate all observation combinations with probabilities
    all_obs = CryingBabiesObservation[]
    probs = Float64[]

    for i in 0:(2^n - 1)
        signals = Bool[]
        prob = 1.0
        for b in 1:n
            crying = (i >> (b-1)) & 1 == 1
            push!(signals, crying)
            if crying
                prob *= baby_cry_probs[b]
            else
                prob *= (1.0 - baby_cry_probs[b])
            end
        end
        push!(all_obs, CryingBabiesObservation(signals))
        push!(probs, prob)
    end

    return SparseCat(all_obs, probs)
end

# Convenience method for AdaOPS (observation depends only on result state)
function POMDPs.observation(pomdp::CryingBabiesPOMDP, sp::CryingBabiesState)
    n = pomdp.n_babies

    baby_cry_probs = Float64[]
    for i in 1:n
        if sp.babies[i] == baby_hungry
            push!(baby_cry_probs, pomdp.p_cry_hungry)
        else
            push!(baby_cry_probs, pomdp.p_cry_full)
        end
    end

    all_obs = CryingBabiesObservation[]
    probs = Float64[]

    for i in 0:(2^n - 1)
        signals = Bool[]
        prob = 1.0
        for b in 1:n
            crying = (i >> (b-1)) & 1 == 1
            push!(signals, crying)
            if crying
                prob *= baby_cry_probs[b]
            else
                prob *= (1.0 - baby_cry_probs[b])
            end
        end
        push!(all_obs, CryingBabiesObservation(signals))
        push!(probs, prob)
    end

    return SparseCat(all_obs, probs)
end

# ============================================================================
# Reward Model
# ============================================================================

function POMDPs.reward(pomdp::CryingBabiesPOMDP, s::CryingBabiesState, a::CryingBabiesAction)
    r = 0.0

    # Penalty for each hungry baby
    for baby in s.babies
        if baby == baby_hungry
            r += pomdp.r_hungry
        end
    end

    # Cost of feeding (if we feed someone)
    if a.baby_id > 0
        r += pomdp.r_feed
    end

    return r
end

# ============================================================================
# Discount
# ============================================================================

POMDPs.discount(pomdp::CryingBabiesPOMDP) = pomdp.γ

# ============================================================================
# Utility functions
# ============================================================================

is_hungry(s::CryingBabiesState, i::Int) = s.babies[i] == baby_hungry
get_baby_state(s::CryingBabiesState, i::Int) = s.babies[i]

function num_hungry(s::CryingBabiesState)
    return count(b -> b == baby_hungry, s.babies)
end

"""
    hungry_baby_ids(s::CryingBabiesState)

Return indices of hungry babies (for debugging/visualization).
"""
function hungry_baby_ids(s::CryingBabiesState)
    return findall(b -> b == baby_hungry, s.babies)
end

# ============================================================================
# Belief representation for GammaZero
# ============================================================================

"""
    CryingBabiesBelief

Factored belief representation where each baby's hunger probability is tracked independently.
This is exact for this domain since babies are independent.
"""
struct CryingBabiesBelief
    p_hungry::Vector{Float64}  # P(hungry) for each baby
end

function CryingBabiesBelief(pomdp::CryingBabiesPOMDP)
    return CryingBabiesBelief(fill(0.5, pomdp.n_babies))
end

Base.hash(b::CryingBabiesBelief, h::UInt) = hash(b.p_hungry, h)
Base.:(==)(b1::CryingBabiesBelief, b2::CryingBabiesBelief) = b1.p_hungry ≈ b2.p_hungry

function Base.rand(rng::AbstractRNG, b::CryingBabiesBelief)
    babies = BabyState[]
    for p in b.p_hungry
        if rand(rng) < p
            push!(babies, baby_hungry)
        else
            push!(babies, baby_full)
        end
    end
    return CryingBabiesState(babies)
end

"""
    CryingBabiesBeliefUpdater

Exact belief updater using factored independence.
"""
struct CryingBabiesBeliefUpdater <: POMDPs.Updater
    pomdp::CryingBabiesPOMDP
end

function POMDPs.initialize_belief(up::CryingBabiesBeliefUpdater, dist)
    return CryingBabiesBelief(up.pomdp)
end

function POMDPs.update(up::CryingBabiesBeliefUpdater, b::CryingBabiesBelief,
                       a::CryingBabiesAction, o::CryingBabiesObservation)
    pomdp = up.pomdp
    new_p_hungry = Float64[]

    for i in 1:pomdp.n_babies
        if a.baby_id == i
            # Fed this baby -> definitely full now
            push!(new_p_hungry, 0.0)
        else
            # Predict step: update belief based on transition
            p_h = b.p_hungry[i]  # prior P(hungry)

            if p_h ≈ 1.0
                # Was hungry, ignored -> stays hungry
                p_h_pred = 1.0
            elseif p_h ≈ 0.0
                # Was full, ignored -> might become hungry
                p_h_pred = pomdp.p_become_hungry
            else
                # Mixed: P(hungry') = P(hungry) * 1 + P(full) * p_become_hungry
                p_h_pred = p_h * 1.0 + (1 - p_h) * pomdp.p_become_hungry
            end

            # Update step: condition on observation
            crying = o.signals[i]

            # P(crying | hungry) and P(crying | full)
            p_cry_h = pomdp.p_cry_hungry
            p_cry_f = pomdp.p_cry_full

            if crying
                # Bayes: P(hungry | crying) = P(crying|hungry) * P(hungry) / P(crying)
                p_cry = p_h_pred * p_cry_h + (1 - p_h_pred) * p_cry_f
                p_h_post = (p_cry_h * p_h_pred) / p_cry
            else
                # P(hungry | quiet)
                p_quiet = p_h_pred * (1 - p_cry_h) + (1 - p_h_pred) * (1 - p_cry_f)
                p_h_post = ((1 - p_cry_h) * p_h_pred) / p_quiet
            end

            push!(new_p_hungry, p_h_post)
        end
    end

    return CryingBabiesBelief(new_p_hungry)
end

POMDPs.updater(pomdp::CryingBabiesPOMDP) = CryingBabiesBeliefUpdater(pomdp)

# Support sampling from belief
function POMDPs.support(b::CryingBabiesBelief)
    # Return states with non-zero probability
    n = length(b.p_hungry)
    support_states = CryingBabiesState[]

    for i in 0:(2^n - 1)
        babies = BabyState[]
        for j in 1:n
            if (i >> (j-1)) & 1 == 0
                push!(babies, baby_hungry)
            else
                push!(babies, baby_full)
            end
        end
        push!(support_states, CryingBabiesState(babies))
    end

    return support_states
end

function POMDPs.pdf(b::CryingBabiesBelief, s::CryingBabiesState)
    prob = 1.0
    for (i, baby) in enumerate(s.babies)
        if baby == baby_hungry
            prob *= b.p_hungry[i]
        else
            prob *= (1.0 - b.p_hungry[i])
        end
    end
    return prob
end

# ============================================================================
# Convenience constructors
# ============================================================================

"""Create a 3-baby problem (default)"""
CryingBabies3() = CryingBabiesPOMDP(n_babies=3)

"""Create a 5-baby problem"""
CryingBabies5() = CryingBabiesPOMDP(n_babies=5)

"""Create a scalable N-baby problem"""
CryingBabiesN(n::Int) = CryingBabiesPOMDP(n_babies=n)
