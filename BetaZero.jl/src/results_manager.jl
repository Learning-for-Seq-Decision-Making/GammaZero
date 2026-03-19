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
#=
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
=#

function get_readable_results_name(domain_name::String, 
                                  hyperparameters::Dict{String, Any},
                                  ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    # Start with domain and training method
    training_method = get(hyperparameters, "training_method", "supervised")
    folder_name = "$(domain_name)_$(training_method)"
    
    # Check if multi-config
    if get(hyperparameters, "multi_config", false)
        if haskey(hyperparameters, "configs")
            configs = hyperparameters["configs"]
            # Use the multi-config identifier function
            multi_id = get_multi_config_identifier_for_results(configs)
            folder_name *= "_$(multi_id)"
        else
            folder_name *= "_multi"
        end
    else
        # Add domain-specific params for single config
        domain_params = filter(k -> startswith(string(k), "domain_"), keys(hyperparameters))
        domain_strs = String[]
        for param in sort(collect(domain_params))
            v = hyperparameters[param]
            clean_param = replace(string(param), "domain_" => "")
            push!(domain_strs, "$(clean_param)$(v)")
        end
        if !isempty(domain_strs)
            folder_name *= "_" * join(domain_strs, "_")
        end
    end
    
    # Priority parameters for GNN
    gnn_priority = ["lr", "gnn_rounds", "hidden_dim", "heads"]
    
    param_strs = String[]
    
    # Add priority parameters
    for param in gnn_priority
        if haskey(hyperparameters, param)
            v = hyperparameters[param]
            if !haskey(ignore_defaults, param) || v != ignore_defaults[param]
                # Special formatting
                if param == "lr"
                    push!(param_strs, "lr$(Printf.@sprintf("%.0e", v))")
                elseif param == "gnn_rounds"
                    push!(param_strs, "r$(v)")
                elseif param == "hidden_dim"
                    push!(param_strs, "d$(v)")
                elseif param == "heads"
                    push!(param_strs, "h$(v)")
                else
                    push!(param_strs, "$(param)$(v)")
                end
            end
        end
    end
    
    # Add collection parameters
    data_priority = ["n_collect", "n_mcts_iterations"]
    for param in data_priority
        if haskey(hyperparameters, param)
            v = hyperparameters[param]
            if !haskey(ignore_defaults, param) || v != ignore_defaults[param]
                push!(param_strs, "$(param)$(v)")
            end
        end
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
#=
function save_results(manager::ResultsManager, results;
                     experiment_name::String = "experiment",
                     eval_mode::String = "",
                     additional_info::Dict{String, Any} = Dict{String, Any}())
    # Generate timestamp
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    
    # Convert results to Dict with string keys if it's a NamedTuple
    results_dict = if isa(results, NamedTuple)
        Dict{String, Any}(string(k) => v for (k, v) in pairs(results))
    elseif isa(results, Dict)
        # Ensure all keys are strings
        Dict{String, Any}(string(k) => v for (k, v) in results)
    else
        Dict{String, Any}("data" => results)
    end
    
    # Sanitize NaN and Inf values in results
    results_dict = sanitize_for_json(results_dict)
    
    # Create result entry
    result_entry = Dict(
        "timestamp" => timestamp,
        "experiment_name" => experiment_name,
        "eval_mode" => eval_mode,
        "domain_name" => manager.domain_name,
        "hyperparameters" => manager.hyperparameters,
        "results" => results_dict,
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
    if haskey(results_dict, "returns")
        csv_file = joinpath(manager.results_dir,
                           "$(experiment_name)_$(eval_mode)_$(timestamp).csv")
        save_results_csv(results_dict, csv_file)
    end
    
    @info "Saved results to $(result_file)"
    
    return result_file
end
=#
function save_results(manager::ResultsManager, results;
                     experiment_name::String = "experiment",
                     eval_mode::String = "",
                     additional_info::Dict{String, Any} = Dict{String, Any}())
    # Generate timestamp
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    
    # Convert results to Dict with string keys if it's a NamedTuple
    results_dict = if isa(results, NamedTuple)
        Dict{String, Any}(string(k) => v for (k, v) in pairs(results))
    elseif isa(results, Dict)
        Dict{String, Any}(string(k) => v for (k, v) in results)
    else
        Dict{String, Any}("data" => results)
    end
    
    # Sanitize NaN and Inf values in results
    results_dict = sanitize_for_json(results_dict)
    
    # Extract training method and config info
    training_method = get(manager.hyperparameters, "training_method", "supervised")
    is_multi_config = get(manager.hyperparameters, "multi_config", false)
    
    # Create result entry
    result_entry = Dict(
        "timestamp" => timestamp,
        "experiment_name" => experiment_name,
        "eval_mode" => eval_mode,
        "training_method" => training_method,
        "is_multi_config" => is_multi_config,
        "domain_name" => manager.domain_name,
        "hyperparameters" => manager.hyperparameters,
        "results" => results_dict,
        "creation_date" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    )
    
    # Add config details if multi-config
    if is_multi_config && haskey(manager.hyperparameters, "configs")
        result_entry["configs"] = manager.hyperparameters["configs"]
        result_entry["num_configs"] = length(manager.hyperparameters["configs"])
    end
    
    # Add domain-specific params for single config
    if !is_multi_config
        domain_params = Dict{String, Any}()
        for (k, v) in manager.hyperparameters
            if startswith(string(k), "domain_")
                clean_key = replace(string(k), "domain_" => "")
                domain_params[clean_key] = v
            end
        end
        if !isempty(domain_params)
            result_entry["domain_config"] = domain_params
        end
    end
    
    # Add additional info
    for (k, v) in additional_info
        result_entry[string(k)] = v
    end
    
    # Save individual result file
    result_file = joinpath(manager.results_dir, 
                          "$(experiment_name)_$(training_method)_$(eval_mode)_$(timestamp).json")
    open(result_file, "w") do f
        JSON3.write(f, result_entry)
    end
    
    # Update summary
    update_summary!(manager, result_entry)
    
    # Save CSV for easy viewing
    if haskey(results_dict, "returns")
        csv_file = joinpath(manager.results_dir,
                           "$(experiment_name)_$(training_method)_$(eval_mode)_$(timestamp).csv")
        save_results_csv(results_dict, csv_file)
    end
    
    @info "Saved results to $(result_file)"
    @info "Training method: $(training_method), Multi-config: $(is_multi_config)"
    
    return result_file
end

function get_multi_config_identifier_for_results(configs)
    # Similar to data_manager version but for results
    if isa(configs, Vector{Dict{Symbol, Any}})
        sorted_configs = sort(configs, by=c->string(c))
    else
        sorted_configs = configs
    end
    
    config_strs = String[]
    for config in sorted_configs
        if isa(config, Dict)
            if haskey(config, :grid_size) && haskey(config, :n_rocks)
                push!(config_strs, "g$(config[:grid_size][1])x$(config[:grid_size][2])r$(config[:n_rocks])")
            elseif haskey(config, :light_loc)
                push!(config_strs, "l$(config[:light_loc])")
            end
        end
    end
    
    if length(config_strs) <= 3
        return join(config_strs, "_")
    else
        hash_str = bytes2hex(sha256(string(sorted_configs)))[1:8]
        return "$(length(configs))configs_$(hash_str)"
    end
end

"""
    sanitize_for_json(data)

Replace NaN and Inf values with null or appropriate values for JSON serialization.
"""
function sanitize_for_json(data)
    if isa(data, Dict)
        sanitized = Dict{String, Any}()
        for (k, v) in data
            sanitized[string(k)] = sanitize_for_json(v)
        end
        return sanitized
    elseif isa(data, Array)
        return [sanitize_for_json(x) for x in data]
    elseif isa(data, AbstractFloat)
        if isnan(data)
            return nothing  # JSON null
        elseif isinf(data)
            return data > 0 ? 1e308 : -1e308  # Large but valid JSON numbers
        else
            return data
        end
    else
        return data
    end
end

"""
    update_summary!(manager, result_entry)

Update the summary file with new results.
"""
#=
function update_summary!(manager::ResultsManager, result_entry::Dict)
    # Load existing summary if it exists
    if isfile(manager.summary_file)
        file_content = read(manager.summary_file, String)
        
        # Check if file is empty or contains only whitespace
        if isempty(strip(file_content))
            @warn "Summary file exists but is empty, creating new summary"
            summary = Dict{String, Any}(
                "domain_name" => manager.domain_name,
                "hyperparameters" => manager.hyperparameters,
                "experiments" => Vector{Dict{String, Any}}()
            )
        else
            try
                summary_json = JSON3.read(file_content)
                # Convert JSON3 object to Dict with string keys
                summary = Dict{String, Any}()
                for (k, v) in pairs(summary_json)
                    key_str = string(k)
                    if key_str == "experiments" && isa(v, JSON3.Array)
                        # Convert experiments array
                        experiments = Vector{Dict{String, Any}}()
                        for exp in v
                            exp_dict = Dict{String, Any}()
                            for (ek, ev) in pairs(exp)
                                exp_dict[string(ek)] = ev
                            end
                            push!(experiments, exp_dict)
                        end
                        summary[key_str] = experiments
                    else
                        summary[key_str] = v
                    end
                end
            catch e
                @warn "Failed to parse summary file, creating new summary: $e"
                summary = Dict{String, Any}(
                    "domain_name" => manager.domain_name,
                    "hyperparameters" => manager.hyperparameters,
                    "experiments" => Vector{Dict{String, Any}}()
                )
            end
        end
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
        
        # Handle both Symbol and String keys and NamedTuples
        if isa(results, NamedTuple)
            # Convert NamedTuple to Dict with string keys
            for (key, value) in pairs(results)
                key_str = string(key)
                if key_str in ["mean_return", "std_return", "mean_accuracy", "mean_actions", "stderr_return"]
                    summary_entry[key_str] = value
                end
            end
        else
            # Handle Dict with Symbol or String keys
            for (key_sym, key_str) in [
                (:mean_return, "mean_return"),
                (:std_return, "std_return"),
                (:stderr_return, "stderr_return"),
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
            if haskey(exp, "mean_return") && !isnothing(exp["mean_return"])
                val = exp["mean_return"]
                if isa(val, Number) && !isnan(val) && !isinf(val)
                    push!(all_returns, val)
                end
            end
            if haskey(exp, "mean_accuracy") && !isnothing(exp["mean_accuracy"])
                val = exp["mean_accuracy"]
                if isa(val, Number) && !isnan(val) && !isinf(val)
                    push!(all_accuracies, val)
                end
            end
        end
        
        if !isempty(all_returns)
            summary["aggregate_stats"] = Dict(
                "mean_return" => mean(all_returns),
                "std_return" => length(all_returns) > 1 ? std(all_returns) : 0.0,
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
=#

function update_summary!(manager::ResultsManager, result_entry::Dict)
    # Load existing summary if it exists
    if isfile(manager.summary_file)
        file_content = read(manager.summary_file, String)
        
        if isempty(strip(file_content))
            @warn "Summary file exists but is empty, creating new summary"
            summary = create_new_summary(manager)
        else
            try
                summary_json = JSON3.read(file_content)
                summary = Dict{String, Any}()
                for (k, v) in pairs(summary_json)
                    key_str = string(k)
                    if key_str == "experiments" && isa(v, JSON3.Array)
                        experiments = Vector{Dict{String, Any}}()
                        for exp in v
                            exp_dict = Dict{String, Any}()
                            for (ek, ev) in pairs(exp)
                                exp_dict[string(ek)] = ev
                            end
                            push!(experiments, exp_dict)
                        end
                        summary[key_str] = experiments
                    else
                        summary[key_str] = v
                    end
                end
            catch e
                @warn "Failed to parse summary file, creating new summary: $e"
                summary = create_new_summary(manager)
            end
        end
    else
        summary = create_new_summary(manager)
    end
    
    # Extract key metrics for summary
    summary_entry = Dict{String, Any}(
        "timestamp" => result_entry["timestamp"],
        "experiment_name" => result_entry["experiment_name"],
        "eval_mode" => result_entry["eval_mode"],
        "training_method" => get(result_entry, "training_method", "unknown"),
        "is_multi_config" => get(result_entry, "is_multi_config", false)
    )
    
    # Add config info
    if get(result_entry, "is_multi_config", false)
        summary_entry["num_configs"] = get(result_entry, "num_configs", 0)
    elseif haskey(result_entry, "domain_config")
        summary_entry["domain_config"] = result_entry["domain_config"]
    end
    
    # Add key metrics if available
    if haskey(result_entry, "results")
        results = result_entry["results"]
        
        # Handle both Symbol and String keys and NamedTuples
        if isa(results, NamedTuple)
            for (key, value) in pairs(results)
                key_str = string(key)
                if key_str in ["mean_return", "std_return", "mean_accuracy", "mean_actions", "stderr_return"]
                    summary_entry[key_str] = value
                end
            end
        else
            for (key_sym, key_str) in [
                (:mean_return, "mean_return"),
                (:std_return, "std_return"),
                (:stderr_return, "stderr_return"),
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
    end
    
    # Add to experiments list
    if !haskey(summary, "experiments")
        summary["experiments"] = Vector{Dict{String, Any}}()
    end
    push!(summary["experiments"], summary_entry)
    
    # Sort experiments by timestamp
    sort!(summary["experiments"], by=x->x["timestamp"], rev=true)
    
    # Calculate aggregate statistics grouped by training method
    update_aggregate_stats!(summary)
    
    # Save updated summary
    open(manager.summary_file, "w") do f
        JSON3.write(f, summary)
    end
end

"""
    save_results_csv(results, filename)

Save results to CSV for easy viewing.
"""
function save_results_csv(results::Dict{String, Any}, filename::String)
    df = DataFrame()
    
    # Handle string keys only (already converted)
    if haskey(results, "returns")
        returns = results["returns"]
        df.episode = 1:length(returns)
        df.returns = returns
    end
    
    if haskey(results, "accuracies")
        accuracies = results["accuracies"]
        if !isempty(accuracies)
            # Pad with missing if needed
            if length(accuracies) < nrow(df)
                accuracies = vcat(accuracies, fill(missing, nrow(df) - length(accuracies)))
            end
            df.accuracy = accuracies
        end
    end
    
    if haskey(results, "action_counts")
        action_counts = results["action_counts"]
        if length(action_counts) == nrow(df)
            df.action_counts = action_counts
        end
    end
    
    if nrow(df) > 0
        CSV.write(filename, df)
    end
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
    
    summary_json = JSON3.read(read(manager.summary_file, String))
    
    # Extract experiments safely
    experiments_data = if haskey(summary_json, :experiments)
        summary_json[:experiments]
    elseif haskey(summary_json, "experiments")
        summary_json["experiments"]
    else
        []
    end
    
    for exp in experiments_data
        # Convert exp to dictionary with string keys
        exp_dict = Dict{String, Any}()
        for (k, v) in pairs(exp)
            exp_dict[string(k)] = v
        end
        
        # Filter by criteria
        if !isempty(experiments) && !(get(exp_dict, "experiment_name", "") in experiments)
            continue
        end
        
        if !isempty(eval_modes) && !(get(exp_dict, "eval_mode", "") in eval_modes)
            continue
        end
        
        # Add to comparison
        row = Dict{Symbol, Any}(
            :experiment => get(exp_dict, "experiment_name", ""),
            :eval_mode => get(exp_dict, "eval_mode", ""),
            :timestamp => get(exp_dict, "timestamp", "")
        )
        
        # Add metrics
        for metric in ["mean_return", "std_return", "mean_accuracy", "mean_actions"]
            if haskey(exp_dict, metric)
                row[Symbol(metric)] = exp_dict[metric]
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
                summary_json = JSON3.read(read(summary_file, String))
                # Convert JSON3 object to proper Dict
                summary_dict = Dict{String, Any}()
                for (k, v) in pairs(summary_json)
                    key_str = string(k)
                    if key_str == "experiments" && isa(v, JSON3.Array)
                        experiments = Vector{Dict{String, Any}}()
                        for exp in v
                            exp_dict = Dict{String, Any}()
                            for (ek, ev) in pairs(exp)
                                exp_dict[string(ek)] = ev
                            end
                            push!(experiments, exp_dict)
                        end
                        summary_dict[key_str] = experiments
                    else
                        summary_dict[key_str] = v
                    end
                end
                push!(all_results, summary_dict)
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

function create_new_summary(manager::ResultsManager)
    training_method = get(manager.hyperparameters, "training_method", "supervised")
    is_multi_config = get(manager.hyperparameters, "multi_config", false)
    
    summary = Dict{String, Any}(
        "domain_name" => manager.domain_name,
        "training_method" => training_method,
        "is_multi_config" => is_multi_config,
        "hyperparameters" => manager.hyperparameters,
        "experiments" => Vector{Dict{String, Any}}()
    )
    
    if is_multi_config && haskey(manager.hyperparameters, "configs")
        summary["configs"] = manager.hyperparameters["configs"]
        summary["num_configs"] = length(manager.hyperparameters["configs"])
    end
    
    return summary
end

# NEW HELPER FUNCTION 2
function update_aggregate_stats!(summary::Dict{String, Any})
    if !haskey(summary, "experiments") || isempty(summary["experiments"])
        return
    end
    
    # Group by training method
    methods = unique([get(exp, "training_method", "unknown") for exp in summary["experiments"]])
    
    summary["aggregate_stats_by_method"] = Dict{String, Any}()
    
    for method in methods
        method_exps = filter(exp -> get(exp, "training_method", "") == method, summary["experiments"])
        
        all_returns = Float64[]
        all_accuracies = Float64[]
        
        for exp in method_exps
            if haskey(exp, "mean_return") && !isnothing(exp["mean_return"])
                val = exp["mean_return"]
                if isa(val, Number) && !isnan(val) && !isinf(val)
                    push!(all_returns, val)
                end
            end
            if haskey(exp, "mean_accuracy") && !isnothing(exp["mean_accuracy"])
                val = exp["mean_accuracy"]
                if isa(val, Number) && !isnan(val) && !isinf(val)
                    push!(all_accuracies, val)
                end
            end
        end
        
        method_stats = Dict{String, Any}("num_experiments" => length(method_exps))
        
        if !isempty(all_returns)
            method_stats["mean_return"] = mean(all_returns)
            method_stats["std_return"] = length(all_returns) > 1 ? std(all_returns) : 0.0
            method_stats["best_return"] = maximum(all_returns)
            method_stats["worst_return"] = minimum(all_returns)
        end
        
        if !isempty(all_accuracies)
            method_stats["mean_accuracy"] = mean(all_accuracies)
            method_stats["best_accuracy"] = maximum(all_accuracies)
        end
        
        summary["aggregate_stats_by_method"][method] = method_stats
    end
    
    # Also keep overall stats
    all_returns = Float64[]
    all_accuracies = Float64[]
    
    for exp in summary["experiments"]
        if haskey(exp, "mean_return") && !isnothing(exp["mean_return"])
            val = exp["mean_return"]
            if isa(val, Number) && !isnan(val) && !isinf(val)
                push!(all_returns, val)
            end
        end
        if haskey(exp, "mean_accuracy") && !isnothing(exp["mean_accuracy"])
            val = exp["mean_accuracy"]
            if isa(val, Number) && !isnan(val) && !isinf(val)
                push!(all_accuracies, val)
            end
        end
    end
    
    if !isempty(all_returns) || !isempty(all_accuracies)
        summary["aggregate_stats_overall"] = Dict{String, Any}()
        
        if !isempty(all_returns)
            summary["aggregate_stats_overall"]["mean_return"] = mean(all_returns)
            summary["aggregate_stats_overall"]["std_return"] = length(all_returns) > 1 ? std(all_returns) : 0.0
            summary["aggregate_stats_overall"]["best_return"] = maximum(all_returns)
            summary["aggregate_stats_overall"]["worst_return"] = minimum(all_returns)
        end
        
        if !isempty(all_accuracies)
            summary["aggregate_stats_overall"]["mean_accuracy"] = mean(all_accuracies)
            summary["aggregate_stats_overall"]["best_accuracy"] = maximum(all_accuracies)
        end
    end
end