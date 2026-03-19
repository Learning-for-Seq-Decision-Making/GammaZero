# src/results_manager.jl
# Results management system for GammaZero experiments

using JSON3
using CSV
using DataFrames
using Dates
using SHA
using Statistics

export ResultsManager
export save_results, load_results, compare_results
export get_all_results, create_results_summary

"""
    ResultsManager

Manages experimental results with organized storage.
"""
mutable struct ResultsManager
    base_dir::String
    hyperparameters::Dict{String, Any}  # Combined GNN + dataset params
    domain_name::String
    results_dir::String
    summary_file::String
end

function ResultsManager(;
    base_dir::String = "results",
    hyperparameters::Dict{String, Any} = Dict{String, Any}(),
    domain_name::String = "",
    ignore_defaults::Dict{String, Any} = Dict{String, Any}()
)
    mkpath(base_dir)
    
    # Get results directory based on combined hyperparameters
    results_dir = get_results_dir(base_dir, domain_name, hyperparameters, ignore_defaults)
    summary_file = joinpath(results_dir, "summary.json")
    
    return ResultsManager(
        base_dir,
        hyperparameters,
        domain_name,
        results_dir,
        summary_file
    )
end

"""
    get_results_hash(hyperparameters, ignore_defaults)

Generate hash for results configuration.
"""
function get_results_hash(hyperparameters::Dict{String, Any},
                         ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    # Filter out default parameters
    filtered_params = Dict{String, Any}()
    for (k, v) in hyperparameters
        if !haskey(ignore_defaults, k) || v != ignore_defaults[k]
            filtered_params[k] = v
        end
    end
    
    # Sort for consistent hashing
    sorted_params = sort(collect(filtered_params), by=x->x[1])
    
    # Create config string
    config_str = ""
    for (k, v) in sorted_params
        config_str *= "$(k)_$(v)_"
    end
    
    # Return first 10 characters of hash
    return bytes2hex(sha256(config_str))[1:10]
end

"""
    get_readable_results_name(domain_name, hyperparameters, ignore_defaults)

Generate human-readable results folder name.
"""
function get_readable_results_name(domain_name::String, 
                                  hyperparameters::Dict{String, Any},
                                  ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    # Start with domain
    folder_name = domain_name
    
    # Priority parameters for GNN
    gnn_priority = ["lr", "gnn_rounds", "d", "heads", "ad", "wd"]
    
    # Priority parameters for dataset
    data_priority = ["n_collect", "n_mcts_iterations"]
    
    param_strs = String[]
    
    # Add priority parameters first
    for param in vcat(gnn_priority, data_priority)
        if haskey(hyperparameters, param)
            v = hyperparameters[param]
            if !haskey(ignore_defaults, param) || v != ignore_defaults[param]
                # Special formatting for certain parameters
                if param == "lr"
                    push!(param_strs, "lr$(Printf.@sprintf("%.0e", v))")
                elseif param == "gnn_rounds"
                    push!(param_strs, "r$(v)")
                elseif param == "d" || param == "n_collect"
                    push!(param_strs, "d$(v)")
                elseif param == "heads"
                    push!(param_strs, "h$(v)")
                else
                    push!(param_strs, "$(param)$(v)")
                end
            end
        end
    end
    
    # Add remaining parameters
    for (k, v) in sort(collect(hyperparameters), by=x->x[1])
        if k in vcat(gnn_priority, data_priority)
            continue  # Already added
        end
        
        # Skip if at default value
        if haskey(ignore_defaults, k) && v == ignore_defaults[k]
            continue
        end
        
        # Format parameter
        if isa(v, Float64) || isa(v, Float32)
            if v < 0.01
                param_str = "$(k)$(Printf.@sprintf("%.0e", v))"
            else
                param_str = "$(k)$(v)"
            end
        else
            param_str = "$(k)$(v)"
        end
        
        push!(param_strs, param_str)
    end
    
    if !isempty(param_strs)
        folder_name *= "_" * join(param_strs, "_")
    end
    
    # Clean up problematic characters
    folder_name = replace(folder_name, r"[^a-zA-Z0-9_-]" => "_")
    
    return folder_name
end

"""
    get_results_dir(base_dir, domain_name, hyperparameters, ignore_defaults)

Get or create directory for results.
"""
function get_results_dir(base_dir::String, domain_name::String,
                        hyperparameters::Dict{String, Any},
                        ignore_defaults::Dict{String, Any})
    folder_name = get_readable_results_name(domain_name, hyperparameters, ignore_defaults)
    results_dir = joinpath(base_dir, folder_name)
    mkpath(results_dir)
    return results_dir
end

"""
    save_results(manager, results; experiment_name, eval_mode)

Save experimental results with metadata.
"""
function save_results(manager::ResultsManager, results;
                     experiment_name::String = "experiment",
                     eval_mode::String = "",
                     additional_info::Dict{String, Any} = Dict{String, Any}())
    # Generate timestamp
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    
    # Create result entry
    result_entry = Dict(
        "timestamp" => timestamp,
        "experiment_name" => experiment_name,
        "eval_mode" => eval_mode,
        "domain_name" => manager.domain_name,
        "hyperparameters" => manager.hyperparameters,
        "results" => results,
        "creation_date" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    )
    
    # Add additional info
    for (k, v) in additional_info
        result_entry[string(k)] = v
    end
    
    # Save individual result file
    result_file = joinpath(manager.results_dir, 
                          "$(experiment_name)_$(eval_mode)_$(timestamp).json")
    open(result_file, "w") do f
        JSON3.write(f, result_entry)
    end
    
    # Update summary
    update_summary!(manager, result_entry)
    
    # Save CSV for easy viewing
    if haskey(results, :returns) || haskey(results, "returns")
        csv_file = joinpath(manager.results_dir,
                           "$(experiment_name)_$(eval_mode)_$(timestamp).csv")
        save_results_csv(results, csv_file)
    end
    
    @info "Saved results to $(result_file)"
    
    return result_file
end

"""
    update_summary!(manager, result_entry)

Update the summary file with new results.
"""
function update_summary!(manager::ResultsManager, result_entry::Dict)
    # Load existing summary if it exists
    if isfile(manager.summary_file)
        summary = JSON3.read(read(manager.summary_file, String))
        summary = Dict{String, Any}(summary)
    else
        summary = Dict{String, Any}(
            "domain_name" => manager.domain_name,
            "hyperparameters" => manager.hyperparameters,
            "experiments" => Vector{Dict{String, Any}}()
        )
    end
    
    # Extract key metrics for summary
    summary_entry = Dict{String, Any}(
        "timestamp" => result_entry["timestamp"],
        "experiment_name" => result_entry["experiment_name"],
        "eval_mode" => result_entry["eval_mode"]
    )
    
    # Add key metrics if available
    if haskey(result_entry, "results")
        results = result_entry["results"]
        
        # Handle both Symbol and String keys
        for (key_sym, key_str) in [
            (:mean_return, "mean_return"),
            (:std_return, "std_return"),
            (:mean_accuracy, "mean_accuracy"),
            (:mean_actions, "mean_actions")
        ]
            if haskey(results, key_sym)
                summary_entry[key_str] = results[key_sym]
            elseif haskey(results, key_str)
                summary_entry[key_str] = results[key_str]
            end
        end
    end
    
    # Add to experiments list
    if !haskey(summary, "experiments")
        summary["experiments"] = Vector{Dict{String, Any}}()
    end
    push!(summary["experiments"], summary_entry)
    
    # Sort experiments by timestamp
    sort!(summary["experiments"], by=x->x["timestamp"], rev=true)
    
    # Calculate aggregate statistics
    if length(summary["experiments"]) > 0
        all_returns = Float64[]
        all_accuracies = Float64[]
        
        for exp in summary["experiments"]
            if haskey(exp, "mean_return")
                push!(all_returns, exp["mean_return"])
            end
            if haskey(exp, "mean_accuracy")
                push!(all_accuracies, exp["mean_accuracy"])
            end
        end
        
        if !isempty(all_returns)
            summary["aggregate_stats"] = Dict(
                "mean_return" => mean(all_returns),
                "std_return" => std(all_returns),
                "best_return" => maximum(all_returns),
                "worst_return" => minimum(all_returns)
            )
        end
        
        if !isempty(all_accuracies)
            if !haskey(summary, "aggregate_stats")
                summary["aggregate_stats"] = Dict{String, Any}()
            end
            summary["aggregate_stats"]["mean_accuracy"] = mean(all_accuracies)
            summary["aggregate_stats"]["best_accuracy"] = maximum(all_accuracies)
        end
    end
    
    # Save updated summary
    open(manager.summary_file, "w") do f
        JSON3.write(f, summary)
    end
end

"""
    save_results_csv(results, filename)

Save results to CSV for easy viewing.
"""
function save_results_csv(results, filename::String)
    df = DataFrame()
    
    # Handle both Symbol and String keys
    if haskey(results, :returns) || haskey(results, "returns")
        returns = haskey(results, :returns) ? results[:returns] : results["returns"]
        df.episode = 1:length(returns)
        df.returns = returns
    end
    
    if haskey(results, :accuracies) || haskey(results, "accuracies")
        accuracies = haskey(results, :accuracies) ? results[:accuracies] : results["accuracies"]
        if !isempty(accuracies)
            # Pad with missing if needed
            if length(accuracies) < nrow(df)
                accuracies = vcat(accuracies, fill(missing, nrow(df) - length(accuracies)))
            end
            df.accuracy = accuracies
        end
    end
    
    if haskey(results, :action_counts) || haskey(results, "action_counts")
        action_counts = haskey(results, :action_counts) ? 
                       results[:action_counts] : results["action_counts"]
        if length(action_counts) == nrow(df)
            df.action_counts = action_counts
        end
    end
    
    CSV.write(filename, df)
end

"""
    load_results(manager; experiment_name, eval_mode, timestamp)

Load specific results from disk.
"""
function load_results(manager::ResultsManager;
                     experiment_name::Union{Nothing, String} = nothing,
                     eval_mode::Union{Nothing, String} = nothing,
                     timestamp::Union{Nothing, String} = nothing)
    # Find matching result files
    result_files = readdir(manager.results_dir, join=true)
    result_files = filter(f -> endswith(f, ".json") && !endswith(f, "summary.json"), 
                         result_files)
    
    # Filter by criteria
    if !isnothing(experiment_name)
        result_files = filter(f -> occursin(experiment_name, f), result_files)
    end
    
    if !isnothing(eval_mode)
        result_files = filter(f -> occursin(eval_mode, f), result_files)
    end
    
    if !isnothing(timestamp)
        result_files = filter(f -> occursin(timestamp, f), result_files)
    end
    
    if isempty(result_files)
        @warn "No matching result files found"
        return nothing
    end
    
    # Load the most recent matching file
    sort!(result_files, rev=true)
    result_file = result_files[1]
    
    @info "Loading results from $(result_file)"
    result = JSON3.read(read(result_file, String))
    
    return result
end

"""
    compare_results(manager; experiments)

Compare results across different experiments or evaluation modes.
"""
function compare_results(manager::ResultsManager;
                        experiments::Vector{String} = String[],
                        eval_modes::Vector{String} = String[])
    comparison = DataFrame()
    
    # Load summary
    if !isfile(manager.summary_file)
        @warn "No summary file found"
        return comparison
    end
    
    summary = JSON3.read(read(manager.summary_file, String))
    
    for exp in summary["experiments"]
        # Filter by criteria
        if !isempty(experiments) && !(exp["experiment_name"] in experiments)
            continue
        end
        
        if !isempty(eval_modes) && !(exp["eval_mode"] in eval_modes)
            continue
        end
        
        # Add to comparison
        row = Dict{Symbol, Any}(
            :experiment => exp["experiment_name"],
            :eval_mode => exp["eval_mode"],
            :timestamp => exp["timestamp"]
        )
        
        # Add metrics
        for metric in ["mean_return", "std_return", "mean_accuracy", "mean_actions"]
            if haskey(exp, metric)
                row[Symbol(metric)] = exp[metric]
            end
        end
        
        push!(comparison, row)
    end
    
    return comparison
end

"""
    get_all_results(base_dir)

Get information about all saved results.
"""
function get_all_results(base_dir::String)
    if !isdir(base_dir)
        @warn "Results directory not found: $(base_dir)"
        return Vector{Dict{String, Any}}()
    end
    
    all_results = Vector{Dict{String, Any}}()
    
    # Iterate through all result directories
    for results_dir in readdir(base_dir, join=true)
        if !isdir(results_dir)
            continue
        end
        
        summary_file = joinpath(results_dir, "summary.json")
        
        if isfile(summary_file)
            try
                summary = JSON3.read(read(summary_file, String))
                push!(all_results, Dict{String, Any}(summary))
            catch e
                @warn "Error reading summary from $(summary_file): $e"
            end
        end
    end
    
    return all_results
end

"""
    create_results_summary(base_dir; output_file)

Create a comprehensive summary of all results.
"""
function create_results_summary(base_dir::String; 
                               output_file::String = "results_summary.csv")
    all_results = get_all_results(base_dir)
    
    summary_df = DataFrame()
    
    for result in all_results
        if haskey(result, "experiments")
            for exp in result["experiments"]
                row = Dict{Symbol, Any}(
                    :domain => get(result, "domain_name", "unknown"),
                    :experiment => exp["experiment_name"],
                    :eval_mode => exp["eval_mode"],
                    :timestamp => exp["timestamp"]
                )
                
                # Add hyperparameters
                if haskey(result, "hyperparameters")
                    for (k, v) in result["hyperparameters"]
                        row[Symbol("hp_$(k)")] = v
                    end
                end
                
                # Add metrics
                for metric in ["mean_return", "std_return", "mean_accuracy", "mean_actions"]
                    if haskey(exp, metric)
                        row[Symbol(metric)] = exp[metric]
                    end
                end
                
                push!(summary_df, row)
            end
        end
    end
    
    # Sort by domain and timestamp
    if nrow(summary_df) > 0
        sort!(summary_df, [:domain, :timestamp], rev=[false, true])
        CSV.write(output_file, summary_df)
        @info "Created summary with $(nrow(summary_df)) entries: $(output_file)"
    else
        @warn "No results found to summarize"
    end
    
    return summary_df
end