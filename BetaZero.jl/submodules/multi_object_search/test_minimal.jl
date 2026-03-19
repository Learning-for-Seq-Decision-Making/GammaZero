# Minimal test file to check if all components are defined correctly
# Run this INSTEAD of example_usage.jl first to debug

# First, test if the module loads
println("Loading MultiObjectSearch module...")
using MultiObjectSearch

println("Module loaded successfully!")

# Check if basic types are exported
println("\nChecking basic types...")
println("  MOSPos defined: ", isdefined(MultiObjectSearch, :MOSPos))
println("  MOSPos2D defined: ", isdefined(MultiObjectSearch, :MOSPos2D))
println("  ObjectState defined: ", isdefined(MultiObjectSearch, :ObjectState))
println("  RobotState defined: ", isdefined(MultiObjectSearch, :RobotState))
println("  MOSState defined: ", isdefined(MultiObjectSearch, :MOSState))
println("  MOSPOMDP defined: ", isdefined(MultiObjectSearch, :MOSPOMDP))
println("  MOSObservation defined: ", isdefined(MultiObjectSearch, :MOSObservation))

# Check if solver types are defined
println("\nChecking solver types...")
println("  MOSGreedySolver defined: ", isdefined(MultiObjectSearch, :MOSGreedySolver))
println("  MOSGreedyPolicy defined: ", isdefined(MultiObjectSearch, :MOSGreedyPolicy))
println("  MOSRandomPolicy defined: ", isdefined(MultiObjectSearch, :MOSRandomPolicy))
println("  MOSParticleFilter defined: ", isdefined(MultiObjectSearch, :MOSParticleFilter))

# Check if action constants are defined
println("\nChecking action constants...")
println("  MOVE_EAST defined: ", isdefined(MultiObjectSearch, :MOVE_EAST))
println("  LOOK defined: ", isdefined(MultiObjectSearch, :LOOK))
println("  FIND defined: ", isdefined(MultiObjectSearch, :FIND))

# Try to create a simple problem
println("\nTrying to create a simple POMDP...")
try
    pomdp = MOSPOMDP(
        map_size = (3, 3),
        robot_init_pos = MOSPos2D(1, 1),
        robot_init_theta = 0,
        target_positions = [MOSPos2D(2, 2)],
        obstacle_positions = MOSPos2D[],
        sensor_range = 2.0
    )
    println("✓ POMDP created successfully!")
    
    # Try to create a greedy solver
    println("\nTrying to create a greedy solver...")
    solver = MOSGreedySolver()
    println("✓ Solver created successfully!")
    
    println("\nAll basic components are working!")
    
catch e
    println("✗ Error creating components: ", e)
    println("\nStacktrace:")
    for (exc, bt) in Base.catch_stack()
        showerror(stdout, exc, bt)
        println()
    end
end