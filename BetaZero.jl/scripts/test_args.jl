# test_args.jl
println("Script started.")
println("Command-line arguments (ARGS):")
if isempty(ARGS)
    println("  No arguments were provided.")
else
    for (i, arg) in enumerate(ARGS)
        println("  Arg #$i: $arg")
    end
end
println("Script finished.")
