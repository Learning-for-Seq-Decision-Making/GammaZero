using StatsBase
POMDPs.solve(solver::PUCTSolver, mdp::Union{POMDP,MDP}) = PUCTPlanner(solver, mdp)

"""
Delete existing decision tree.
"""
function clear_tree!(p::PUCTPlanner)
    p.tree = nothing
end

"""
Construct an MCTSPUCT tree and choose the best action.
"""
POMDPs.action(p::PUCTPlanner, s) = first(action_info(p, s))

"""
Construct an MCTSPUCT tree and choose the best action. Also output some information.
"""
function POMDPTools.action_info(p::PUCTPlanner, s; tree_in_info=false, counts_in_info=false)
    local a::actiontype(p.mdp)

    info = Dict{Symbol, Any}()
    try
        if isterminal(p.mdp, s)
            error("""
                  MCTS cannot handle terminal states. action was called with
                  s = $s
                  """)
        end

        S = statetype(p.mdp)
        A = actiontype(p.mdp)
        if p.solver.keep_tree && p.tree != nothing
            tree = p.tree
            if haskey(tree.s_lookup, s)
                snode = tree.s_lookup[s]
            else
                snode = insert_state_node!(tree, s, true)
            end
        else
            #tree = PUCTTree{S,A}(p.solver.n_iterations, p.solver.c)
            tree = PUCTTree{S,A}(p.solver.n_iterations, p.solver.use_value_cache )
            p.tree = tree
            snode = insert_state_node!(tree, s, p.solver.check_repeat_state)
        end

        timer = p.solver.timer
        p.solver.show_progress ? progress = Progress(p.solver.n_iterations) : nothing
        nquery = 0
        start_s = timer()
        for i = 1:p.solver.n_iterations
            nquery += 1
            simulate(p, snode, p.solver.depth) # (not 100% sure we need to make a copy of the state here)
            p.solver.show_progress ? next!(progress) : nothing
            if timer() - start_s >= p.solver.max_time
                p.solver.show_progress ? finish!(progress) : nothing
                break
            end
        end
        p.reset_callback(p.mdp, s) # Optional: leave the MDP in the current state.
        info[:search_time] = timer() - start_s
        info[:search_time_us] = info[:search_time]*1e6
        info[:tree_queries] = nquery
        if p.solver.tree_in_info || tree_in_info
            info[:tree] = tree
        end
        if p.solver.counts_in_info || counts_in_info
            root_idx = first(tree.children)
            root_actions = tree.a_labels[root_idx]
            root_counts = tree.n[root_idx]
            root_values = tree.q[root_idx]
            info[:counts] = Dict(map(i->Pair(root_actions[i], (root_counts[i], root_values[i])), eachindex(root_actions)))
        end

        sanode = select_best(p.solver.final_criterion, tree, snode)
        a = tree.a_labels[sanode] # choose action with highest approximate value
    catch ex
        a = convert(actiontype(p.mdp), default_action(p.solver.default_action, p.mdp, s, ex))
        info[:exception] = ex
    end

    return a, info
end

#=
function POMDPTools.action_info(p::PUCTPlanner, s; tree_in_info=false, counts_in_info=false)
    local a::actiontype(p.mdp)
    info = Dict{Symbol, Any}()
    try
        if isterminal(p.mdp, s)
            error("""
                  MCTS cannot handle terminal states. action was called with
                  s = $s
                  """)
        end

        S = statetype(p.mdp)
        A = actiontype(p.mdp)
        if p.solver.keep_tree && p.tree != nothing
            tree = p.tree
            if haskey(tree.s_lookup, s)
                snode = tree.s_lookup[s]
            else
                snode = insert_state_node!(tree, s, true)
            end
        else
            #tree = PUCTTree{S,A}(p.solver.n_iterations, p.solver.c)
            tree = PUCTTree{S,A}(p.solver.n_iterations, p.solver.use_value_cache )
            p.tree = tree
            snode = insert_state_node!(tree, s, p.solver.check_repeat_state)
        end

        # ADD DEBUGGING HERE
        println("DEBUG: snode = $snode")
        actions_available = actions(p.mdp, s)
        println("DEBUG: Available actions = $actions_available")
        println("DEBUG: Number of available actions = $(length(actions_available))")
        
        timer = p.solver.timer
        p.solver.show_progress ? progress = Progress(p.solver.n_iterations) : nothing
        nquery = 0
        start_s = timer()
        
        for i = 1:p.solver.n_iterations
            nquery += 1
            simulate(p, snode, p.solver.depth)
            p.solver.show_progress ? next!(progress) : nothing
            if timer() - start_s >= p.solver.max_time
                p.solver.show_progress ? finish!(progress) : nothing
                break
            end
        end
        
        # ADD MORE DEBUG HERE
        println("DEBUG: Simulations complete. nquery = $nquery")
        println("DEBUG: snode = $snode")
        println("DEBUG: tree.children[snode] = $(tree.children[snode])")
        
        p.reset_callback(p.mdp, s)
        info[:search_time] = timer() - start_s
        info[:search_time_us] = info[:search_time]*1e6
        info[:tree_queries] = nquery
        
        if p.solver.tree_in_info || tree_in_info
            info[:tree] = tree
        end
        
        # This section might be the problem
        if p.solver.counts_in_info || counts_in_info
            println("DEBUG: Processing counts_in_info")
            println("DEBUG: tree.children type = $(typeof(tree.children))")
            println("DEBUG: tree.children length = $(length(tree.children))")
            
            # The bug is likely here - this line is WRONG
            root_idx = first(tree.children)  # This gets the first STATE's children vector!
            println("DEBUG: root_idx = $root_idx")
            println("DEBUG: root_idx type = $(typeof(root_idx))")
            
            # These will fail if root_idx is a Vector instead of an Int
            root_actions = tree.a_labels[root_idx]
            root_counts = tree.n[root_idx]
            root_values = tree.q[root_idx]
            info[:counts] = Dict(map(i->Pair(root_actions[i], (root_counts[i], root_values[i])), eachindex(root_actions)))
        end

        println("DEBUG: About to call select_best")
        sanode = select_best(p.solver.final_criterion, tree, snode)
        println("DEBUG: select_best returned sanode = $sanode")
        
        if sanode == 0 || sanode < 1
            error("select_best returned invalid sanode: $sanode")
        end
        
        a = tree.a_labels[sanode]
    catch ex
        println("DEBUG: Exception caught: $ex")
        println("DEBUG: Stacktrace: $(stacktrace(catch_backtrace()))")
        a = convert(actiontype(p.mdp), default_action(p.solver.default_action, p.mdp, s, ex))
        info[:exception] = ex
    end

    return a, info
end
=#

"""
Return the reward for one iteration of MCTSPUCT.
"""
function simulate(dpw::PUCTPlanner, snode::Int, d::Int)
    S = statetype(dpw.mdp)
    A = actiontype(dpw.mdp)
    sol = dpw.solver
    tree = dpw.tree
    s = tree.s_labels[snode]
    dpw.reset_callback(dpw.mdp, s) # Optional: used to reset/reinitialize MDP to a given state.
    if isterminal(dpw.mdp, s)
        return 0.0
    elseif d == 0
        if dpw.solver.use_value_cache && snode <= length(dpw.tree.cached_values)
            #return dpw.tree.cached_values[snode]
            return dpw.tree.cached_values[snode]
        else
            return estimate_value(dpw.value_estimate, dpw.mdp, s, d)
        end
        #return estimate_value(dpw.value_estimate, dpw.mdp, s, d)
    end

    # action progressive widening
    if dpw.solver.enable_action_pw
        action_widen!(dpw, tree, snode, s)
    elseif isempty(tree.children[snode])
        for a in actions(dpw.mdp, s)
            n0 = init_N(sol.init_N, dpw.mdp, s, a)
            insert_action_node!(tree, snode, a, n0,
                                init_Q(sol.init_Q, dpw.mdp, s, a),
                                false)
            tree.total_n[snode] += n0
        end
    end
    
    p = estimate_policy(dpw.policy_estimate, dpw.mdp, s)
    sanode = best_sanode_PUCT(dpw.mdp, tree, snode, sol.exploration_constant, p)
    a = tree.a_labels[sanode]

    q = state_widen!(dpw, tree, sol, sanode, s, a, d)

    tree.n[sanode] += 1
    tree.total_n[snode] += 1
    tree.q[sanode] += (q - tree.q[sanode])/tree.n[sanode]

    # max-Q backups
    # maxq_node = select_best(MaxQ(), tree, snode)
    # return tree.q[maxq_node]

    return q
end

#=
function simulate_debug(dpw::PUCTPlanner, snode::Int, d::Int)
    S = statetype(dpw.mdp)
    A = actiontype(dpw.mdp)
    sol = dpw.solver
    tree = dpw.tree
    s = tree.s_labels[snode]
    dpw.reset_callback(dpw.mdp, s)
    
    if isterminal(dpw.mdp, s)
        return 0.0
    elseif d == 0
        if dpw.solver.use_value_cache && snode <= length(dpw.tree.cached_values)
            return dpw.tree.cached_values[snode]
        else
            return estimate_value(dpw.value_estimate, dpw.mdp, s, d)
        end
    end

    # action progressive widening
    if dpw.solver.enable_action_pw
        action_widen!(dpw, tree, snode, s)
    elseif isempty(tree.children[snode])
        # ADD DEBUG HERE
        println("DEBUG simulate: Adding actions for snode=$snode")
        for a in actions(dpw.mdp, s)
            n0 = init_N(sol.init_N, dpw.mdp, s, a)
            insert_action_node!(tree, snode, a, n0,
                                init_Q(sol.init_Q, dpw.mdp, s, a),
                                false)
            tree.total_n[snode] += n0
        end
        println("DEBUG simulate: Added $(length(tree.children[snode])) actions")
    end
    
    p = estimate_policy(dpw.policy_estimate, dpw.mdp, s)
    
    # ADD DEBUG HERE
    println("DEBUG simulate: Before PUCT - snode=$snode, children=$(tree.children[snode])")
    
    sanode = best_sanode_PUCT_debug(dpw.mdp, tree, snode, sol.exploration_constant, p)
    
    # ADD DEBUG HERE
    println("DEBUG simulate: PUCT returned sanode=$sanode")
    if sanode == 0
        error("best_sanode_PUCT returned 0 for snode=$snode with children=$(tree.children[snode])")
    end
    
    a = tree.a_labels[sanode]

    q = state_widen!(dpw, tree, sol, sanode, s, a, d)

    tree.n[sanode] += 1
    tree.total_n[snode] += 1
    tree.q[sanode] += (q - tree.q[sanode])/tree.n[sanode]

    return q
end
=#


"""
Action progressive widening.
"""
function action_widen!(dpw::PUCTPlanner, tree, snode::Int, s)
    sol = dpw.solver
    if length(tree.children[snode]) <= sol.k_action*tree.total_n[snode]^sol.alpha_action # criterion for new action generation
        a = next_action(dpw.next_action, dpw.mdp, s, PUCTStateNode(tree, snode)) # action generation step
        add_action!(dpw, tree, snode, s, a)
    end
end


function add_action!(dpw::PUCTPlanner, tree, snode::Int, s, a)
    sol = dpw.solver
    if !sol.check_repeat_action || !haskey(tree.a_lookup, (snode, a))
        n0 = init_N(sol.init_N, dpw.mdp, s, a)
        insert_action_node!(tree, snode, a, n0,
                            init_Q(sol.init_Q, dpw.mdp, s, a),
                            sol.check_repeat_action
                           )
        tree.total_n[snode] += n0
    end
end



"""
State progressive widening.
"""
function state_widen_v1!(dpw::PUCTPlanner, tree, sol, sanode, s, a, d)
    new_node = false
    if (sol.enable_state_pw && tree.n_a_children[sanode] <= sol.k_state*tree.n[sanode]^sol.alpha_state) || tree.n_a_children[sanode] == 0
    # if (sol.enable_state_pw && tree.n_a_children[sanode] <= sol.k_state) || tree.n_a_children[sanode] == 0 #! Note.
        sp, r = @gen(:sp, :r)(dpw.mdp, s, a, dpw.rng)

        if sol.check_repeat_state && haskey(tree.s_lookup, sp)
            spnode = tree.s_lookup[sp]
        else
            spnode = insert_state_node!(tree, sp, sol.keep_tree || sol.check_repeat_state)
            new_node = true
        end

        push!(tree.transitions[sanode], (spnode, r))

        if !sol.check_repeat_state
            tree.n_a_children[sanode] += 1
        elseif !((sanode,spnode) in tree.unique_transitions)
            push!(tree.unique_transitions, (sanode,spnode))
            tree.n_a_children[sanode] += 1
        end
    else
        spnode, r = rand(dpw.rng, tree.transitions[sanode])
    end

    if new_node
        q = r + discount(dpw.mdp)*estimate_value(dpw.value_estimate, dpw.mdp, sp, d-1)
    else
        q = r + discount(dpw.mdp)*simulate(dpw, spnode, d-1)
    end

    return q
end

# Simplified select_belief_by_criterion function
function select_belief_by_criterion(dpw, tree, sanode, sol)
    transitions = tree.transitions[sanode]
    
    if sol.belief_selection_mode == :random
        return rand(dpw.rng, transitions)
    end
    
    # Build weights based on selection mode
    # All nodes in transitions should be cached if caching is enabled
    weights = if sol.belief_selection_mode == :visit_count
        [Float64(tree.total_n[t[1]]) for t in transitions]
        
    elseif sol.belief_selection_mode == :value && sol.use_value_cache
        values = [tree.cached_values[t[1]] for t in transitions]
        exp.(values .- maximum(values))  # Stable softmax
        
    elseif sol.belief_selection_mode == :combined && sol.use_value_cache
        α = sol.belief_value_weight
        counts = [Float64(tree.total_n[t[1]]) for t in transitions]
        values = [tree.cached_values[t[1]] for t in transitions]
        
        # Normalize both to [0,1] range
        norm_counts = counts ./ max(maximum(counts), 1)
        if length(values) > 1 && maximum(values) > minimum(values)
            norm_values = (values .- minimum(values)) ./ (maximum(values) - minimum(values))
        else
            norm_values = ones(length(values))
        end
        
        α .* norm_counts .+ (1-α) .* norm_values
        
    else
        # Fallback to uniform/random
        ones(length(transitions))
    end
    
    # Handle edge cases
    if all(w -> w <= 0, weights) || any(isnan, weights)
        weights = ones(length(transitions))
    end
    
    # Normalize and sample
    weights = weights / sum(weights)
    idx = sample(dpw.rng, 1:length(transitions), Weights(weights))
    return transitions[idx]
end

function state_widen!(dpw::PUCTPlanner, tree, sol, sanode, s, a, d)
    new_node = false
    
    # Progressive widening check (unchanged)
    if (sol.enable_state_pw && tree.n_a_children[sanode] <= sol.k_state*tree.n[sanode]^sol.alpha_state) || tree.n_a_children[sanode] == 0
        sp, r = @gen(:sp, :r)(dpw.mdp, s, a, dpw.rng)
        
        if sol.check_repeat_state && haskey(tree.s_lookup, sp)
            spnode = tree.s_lookup[sp]
        else
            spnode = insert_state_node!(tree, sp, sol.keep_tree || sol.check_repeat_state)
            new_node = true
            
            # ONLY cache if enabled
            if sol.use_value_cache
                # Cache value
                cached_value = estimate_value(dpw.value_estimate, dpw.mdp, sp, d-1)
                #push!(tree.cached_values, cached_value)
                tree.cached_values[spnode] = cached_value
                
                # Cache policy if needed for belief selection
                #if sol.belief_selection_mode in [:policy, :combined_with_policy]
                #    cached_policy = estimate_policy(dpw.policy_estimate, dpw.mdp, sp)
                #    push!(tree.cached_policies, cached_policy)
                #end
            end
        end
        
        push!(tree.transitions[sanode], (spnode, r))
        
        if !sol.check_repeat_state
            tree.n_a_children[sanode] += 1
        elseif !((sanode,spnode) in tree.unique_transitions)
            push!(tree.unique_transitions, (sanode,spnode))
            tree.n_a_children[sanode] += 1
        end
    else
        # Belief selection based on mode
        if sol.belief_selection_mode == :random || !sol.use_value_cache
            # DEFAULT: Original random selection
            spnode, r = rand(dpw.rng, tree.transitions[sanode])
        else
            # Use advanced selection only if caching is enabled
            spnode, r = select_belief_by_criterion(dpw, tree, sanode, sol)
        end
    end
    
    # Value computation
    if new_node
        if sol.use_value_cache && !isempty(tree.cached_values)
            # Use cached value if available
            q = r + discount(dpw.mdp) * tree.cached_values[spnode] 
        else
            # DEFAULT: Original behavior - compute value
            q = r + discount(dpw.mdp) * estimate_value(dpw.value_estimate, dpw.mdp, sp, d-1)
        end
    else 
        q = r + discount(dpw.mdp) * simulate(dpw, spnode, d-1)
    end
    
    return q
end




function add_state!(sol::PUCTSolver, tree, sanode, sp, r)
    new_node = false
    if sol.check_repeat_state && haskey(tree.s_lookup, sp)
        spnode = tree.s_lookup[sp]
    else
        spnode = insert_state_node!(tree, sp, sol.keep_tree || sol.check_repeat_state)
        new_node = true
    end

    push!(tree.transitions[sanode], (spnode, r))

    if !sol.check_repeat_state
        tree.n_a_children[sanode] += 1
    elseif !((sanode,spnode) in tree.unique_transitions)
        push!(tree.unique_transitions, (sanode,spnode))
        tree.n_a_children[sanode] += 1
    end

    return new_node, spnode
end



normalize_q(q, Q) = normalize01(q, Q)

"""
Return the best action node based on the PUCT score with exploration constant c
"""
function best_sanode_PUCT(mdp::MDP, tree::PUCTTree, snode::Int, c::Float64, p::Vector)
    best_PUCT = -Inf
    sanode = 0
    Ns = sum(tree.total_n[snode])
    for child in tree.children[snode]
        n = tree.n[child]
        q = tree.q[child]
        if (Ns <= 0 && n == 0) || c == 0.0
            PUCT = q
        else
            q = normalize_q(q, tree.q)
            q = isnan(q) ? 0 : q
            a = tree.a_labels[child]
            ai = findfirst(map(ab->a == ab, actions(mdp)))
            pa = p[ai]
            PUCT = q + pa*c*sqrt(Ns)/(n+1)
        end
        @assert !isnan(PUCT) "PUCT was NaN (q=$q, pa=$pa, c=$c, Ns=$Ns, n=$n)"
        @assert !isequal(PUCT, -Inf)
        if PUCT > best_PUCT
            best_PUCT = PUCT
            sanode = child
        end
    end
    return sanode
end

#=
function best_sanode_PUCT_debug(mdp::MDP, tree::PUCTTree, snode::Int, c::Float64, p::Vector)
    best_PUCT = -Inf
    sanode = 0
    Ns = sum(tree.total_n[snode])  # This might be wrong - should probably be tree.total_n[snode]
    
    # ADD DEBUG
    println("DEBUG PUCT: snode=$snode, Ns=$Ns, children=$(tree.children[snode])")
    println("DEBUG PUCT: policy p length=$(length(p))")
    
    for child in tree.children[snode]
        n = tree.n[child]
        q = tree.q[child]
        if (Ns <= 0 && n == 0) || c == 0.0
            PUCT = q
        else
            q = normalize_q(q, tree.q)
            q = isnan(q) ? 0 : q
            a = tree.a_labels[child]
            
            # This is likely where the problem is!
            ai = findfirst(map(ab->a == ab, actions(mdp)))
            
            # ADD DEBUG
            println("DEBUG PUCT: child=$child, a=$a, ai=$ai")
            if ai === nothing
                error("Action $a not found in mdp actions!")
            end
            
            pa = p[ai]
            PUCT = q + pa*c*sqrt(Ns)/(n+1)
        end
        @assert !isnan(PUCT) "PUCT was NaN (q=$q, pa=$pa, c=$c, Ns=$Ns, n=$n)"
        @assert !isequal(PUCT, -Inf)
        if PUCT > best_PUCT
            best_PUCT = PUCT
            sanode = child
        end
    end
    
    println("DEBUG PUCT: returning sanode=$sanode")
    return sanode
end

=#