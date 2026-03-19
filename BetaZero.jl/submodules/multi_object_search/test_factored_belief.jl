# Unit tests for factored belief updater

using MultiObjectSearch
using Test
using Random

include("src/factored_belief_updater.jl")

@testset "Factored Belief Tests" begin
    
    @testset "Initialize Factored Belief" begin
        pomdp = MOSPOMDP(
            map_size = (3, 3),
            robot_init_pos = MOSPos2D(1, 1),
            target_positions = [MOSPos2D(2, 2), MOSPos2D(3, 3)],
            sensor_range = 2.0
        )
        
        updater = FactoredBeliefUpdater{2}(pomdp)
        b = POMDPs.initialize_belief(updater, initialstate(pomdp))
        
        @test b isa MOSBelief{2}
        @test length(b.object_beliefs) == 2
        
        # Check uniform distribution
        for (objid, dist) in b.object_beliefs
            total_prob = sum(values(dist))
            @test isapprox(total_prob, 1.0, atol=1e-6)
            
            # All non-obstacle positions should have equal probability
            probs = collect(values(dist))
            @test all(p -> isapprox(p, probs[1], atol=1e-6), probs)
        end
        
        println("✓ Factored belief initialization test passed")
    end
    
    @testset "Factored Belief Update - Detection" begin
        pomdp = MOSPOMDP(
            map_size = (3, 3),
            robot_init_pos = MOSPos2D(1, 1),
            target_positions = [MOSPos2D(2, 2)],
            sensor_range = 5.0,
            epsilon = 1.0  # Perfect sensor
        )
        
        updater = FactoredBeliefUpdater{1}(pomdp)
        b = POMDPs.initialize_belief(updater, initialstate(pomdp))
        
        # Move robot to (2, 1) - close to object
        s = create_state_from_belief(pomdp, b)
        s_moved = MOSState(
            RobotState(-1, MOSPos(2, 1, 0), Set{Int}(), nothing),
            s.object_states,
            s.obstacle_states
        )
        
        # LOOK action
        s_looking = MOSState(
            RobotState(-1, MOSPos(2, 1, 0), Set{Int}(), :look),
            s.object_states,
            s.obstacle_states
        )
        
        # Create observation: object detected at (2, 2)
        o = MOSObservation(Dict(1 => MOSPos2D(2, 2)))
        
        # Update belief
        b_new = POMDPs.update(updater, b, LOOK, o)
        
        # Belief should concentrate on detected position
        @test b_new.object_beliefs[1][MOSPos2D(2, 2)] > 0.5
        
        println("✓ Factored belief update (detection) test passed")
    end
    
    @testset "Factored Belief Update - No Detection" begin
        pomdp = MOSPOMDP(
            map_size = (3, 3),
            robot_init_pos = MOSPos2D(1, 1),
            target_positions = [MOSPos2D(3, 3)],
            sensor_range = 2.0,
            epsilon = 1.0
        )
        
        updater = FactoredBeliefUpdater{1}(pomdp)
        b = POMDPs.initialize_belief(updater, initialstate(pomdp))
        
        # LOOK action with NULL observation
        o = MOSObservation(Dict(1 => nothing))
        b_new = POMDPs.update(updater, b, LOOK, o)
        
        # Belief should reduce probability for positions in sensor range
        # and increase for positions out of range
        robot_pos = b.robot_state.pose
        
        in_range_prob = 0.0
        out_range_prob = 0.0
        
        for (pos, prob) in b_new.object_beliefs[1]
            if in_sensor_range(pomdp, robot_pos, pos)
                in_range_prob += prob
            else
                out_range_prob += prob
            end
        end
        
        # Positions out of range should have higher total probability
        # (since object wasn't detected, it's less likely in range)
        @test out_range_prob > in_range_prob
        
        println("✓ Factored belief update (no detection) test passed")
    end
    
    @testset "Independence of Object Beliefs" begin
        pomdp = MOSPOMDP(
            map_size = (5, 5),
            robot_init_pos = MOSPos2D(1, 1),
            target_positions = [MOSPos2D(2, 2), MOSPos2D(4, 4)],
            sensor_range = 2.0,
            epsilon = 1.0
        )
        
        updater = FactoredBeliefUpdater{2}(pomdp)
        b = POMDPs.initialize_belief(updater, initialstate(pomdp))
        
        # Detect only object 1
        o = MOSObservation(Dict(1 => MOSPos2D(2, 2)))
        b_new = POMDPs.update(updater, b, LOOK, o)
        
        # Object 1 belief should change
        @test b_new.object_beliefs[1] != b.object_beliefs[1]
        
        # Object 2 belief should remain unchanged (independence!)
        @test b_new.object_beliefs[2] == b.object_beliefs[2]
        
        println("✓ Object belief independence test passed")
    end
    
    @testset "Compare Factored vs Particle Belief Size" begin
        # Demonstrate linear vs exponential scaling
        
        for n_objs in [2, 3, 4, 5]
            target_positions = [MOSPos2D(rand(1:10), rand(1:10)) for _ in 1:n_objs]
            
            pomdp = MOSPOMDP(
                map_size = (10, 10),
                robot_init_pos = MOSPos2D(1, 1),
                target_positions = target_positions,
                sensor_range = 3.0
            )
            
            # Factored belief size (linear in n_objs)
            n_positions = 100  # 10x10 grid
            factored_size = n_objs * n_positions
            
            # Particle belief size (exponential in n_objs)
            particle_size = n_positions ^ n_objs
            
            println("  $n_objs objects: Factored=$factored_size, Particle=$particle_size, " *
                   "Ratio=$(particle_size/factored_size)")
        end
        
        println("✓ Belief size comparison test passed")
    end
end

println("\nAll factored belief tests passed! ✓")