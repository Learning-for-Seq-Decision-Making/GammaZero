# src/data_manager.jl
# Data management system for GammaZero with dataset versioning

using JLD2
using JSON3
using SHA
using Dates

export DataManager
export save_dataset, load_dataset, get_dataset_info
export get_all_datasets

"""
    DataManager

Manages dataset saving and loading with versioning.
"""
mutable struct DataManager
    base_dir::String
    domain_name::String
    collection_params::Dict{String, Any}
    ignore_defaults::Dict{String, Any}
    dataset_dir::String
    metadata_file::String
end

function DataManager(;
    base_dir::String = "data",
    domain_name::String = "",
    collection_params::Dict{String, Any} = Dict{String, Any}(),
    ignore_defaults::Dict{String, Any} = Dict{String, Any}()
)
    mkpath(base_dir)
    
    # Create domain-specific directory
    domain_dir = joinpath(base_dir, domain_name)
    mkpath(domain_dir)
    
    # Get dataset directory based on collection parameters
    dataset_dir = get_dataset_dir(domain_dir, collection_params, ignore_defaults)
    metadata_file = joinpath(dataset_dir, "metadata.json")
    
    return DataManager(
        base_dir,
        domain_name,
        collection_params,
        ignore_defaults,
        dataset_dir,
        metadata_file
    )
end

"""
    get_collection_hash(collection_params, ignore_defaults)

Generate hash for collection parameters.
"""
function get_collection_hash(collection_params::Dict{String, Any},
                            ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    # Filter out default parameters
    filtered_params = Dict{String, Any}()
    for (k, v) in collection_params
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


# In data_manager.jl, add this function:
function get_multi_config_identifier(configs::Vector{Dict{Symbol, Any}})
    # Sort configs for consistent hashing
    sorted_configs = sort(configs, by=c->string(c))
    
    # Create a compact representation
    config_strs = String[]
    for config in sorted_configs
        if haskey(config, :grid_size) && haskey(config, :n_rocks)
            push!(config_strs, "g$(config[:grid_size][1])x$(config[:grid_size][2])r$(config[:n_rocks])")
        elseif haskey(config, :light_loc)
            push!(config_strs, "l$(config[:light_loc])")
        end
    end
    
    # Create folder name
    if length(config_strs) <= 3
        # For few configs, list them all
        return "multi_" * join(config_strs, "_")
    else
        # For many configs, use hash + count
        hash_str = bytes2hex(sha256(string(sorted_configs)))[1:8]
        return "multi_$(length(configs))configs_$(hash_str)"
    end
end


function find_matching_multi_config_dataset(base_dir::String, domain_name::String,
                                           configs::Vector{Dict{Symbol, Any}},
                                           collection_params::Dict{String, Any})
    datasets = get_all_datasets(base_dir, domain_name)
    
    for dataset in datasets
        if get(dataset, "multi_config", false)
            # Check if configs match
            saved_configs = get(dataset, "configs", [])
            if configs_match(saved_configs, configs)
                return dataset
            end
        end
    end
    
    return nothing
end

# NEW FUNCTION 3
function configs_match(configs1::Vector, configs2::Vector)
    if length(configs1) != length(configs2)
        return false
    end
    
    # Sort and compare
    sorted1 = sort(string.(configs1))
    sorted2 = sort(string.(configs2))
    
    return sorted1 == sorted2
end

"""
    get_readable_dataset_name(collection_params, ignore_defaults)

Generate human-readable dataset name from collection parameters.
"""
#=
function get_readable_dataset_name(collection_params::Dict{String, Any},
                                  ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    param_strs = String[]
    
    # Priority parameters that should come first
    priority_params = ["n_samples", "n_episodes", "n_mcts_iterations", "n_collect"]
    
    # Add priority parameters first
    for param in priority_params
        if haskey(collection_params, param)
            v = collection_params[param]
            if !haskey(ignore_defaults, param) || v != ignore_defaults[param]
                push!(param_strs, "$(param)_$(v)")
            end
        end
    end
    
    # Add remaining parameters
    for (k, v) in sort(collect(collection_params), by=x->x[1])
        if k in priority_params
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
    
    dataset_name = join(param_strs, "_")
    
    # Clean up problematic characters
    dataset_name = replace(dataset_name, r"[^a-zA-Z0-9_-]" => "_")
    
    return dataset_name
end
=#

function get_readable_dataset_name(collection_params::Dict{String, Any},
                                  ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    param_strs = String[]
    
    # Check if this is multi-config data
    if haskey(collection_params, "multi_config") && collection_params["multi_config"]
        if haskey(collection_params, "configs")
            configs = collection_params["configs"]
            multi_config_id = get_multi_config_identifier(configs)
            push!(param_strs, multi_config_id)
        else
            push!(param_strs, "multi_config")
        end
    else
        # Single config - use domain params
        domain_params = filter(k -> startswith(string(k), "domain_"), keys(collection_params))
        for param in sort(collect(domain_params))
            v = collection_params[param]
            clean_param = replace(string(param), "domain_" => "")
            push!(param_strs, "$(clean_param)_$(v)")
        end
    end
    
    # Add collection params
    priority_params = ["n_collect", "n_mcts_iterations"]
    for param in priority_params
        if haskey(collection_params, param)
            v = collection_params[param]
            if !haskey(ignore_defaults, param) || v != ignore_defaults[param]
                push!(param_strs, "$(param)_$(v)")
            end
        end
    end
    
    # Add remaining non-domain params
    for (k, v) in sort(collect(collection_params), by=x->x[1])
        k_str = string(k)
        if startswith(k_str, "domain_") || k_str in ["multi_config", "configs", "num_configs"]
            continue
        end
        if k_str in priority_params
            continue
        end
        
        # Skip if at default value
        if haskey(ignore_defaults, k_str) && v == ignore_defaults[k_str]
            continue
        end
        
        # Format parameter
        if isa(v, Float64) || isa(v, Float32)
            if v < 0.01
                param_str = "$(k_str)$(Printf.@sprintf("%.0e", v))"
            else
                param_str = "$(k_str)$(v)"
            end
        else
            param_str = "$(k_str)$(v)"
        end
        
        push!(param_strs, param_str)
    end
    
    # Join all parts
    dataset_name = join(param_strs, "_")
    return replace(dataset_name, r"[^a-zA-Z0-9_-]" => "_")
end

"""
    get_dataset_dir(domain_dir, collection_params, ignore_defaults)

Get or create directory for specific dataset configuration.
"""
function get_dataset_dir(domain_dir::String, collection_params::Dict{String, Any},
                        ignore_defaults::Dict{String, Any})
    dataset_name = get_readable_dataset_name(collection_params, ignore_defaults)
    dataset_dir = joinpath(domain_dir, dataset_name)
    mkpath(dataset_dir)
    return dataset_dir
end

"""
    save_dataset(manager, dataset, graph_buffer; additional_info)

Save dataset and associated metadata.
"""
#=
function save_dataset(manager::DataManager, dataset, graph_buffer=nothing;
                     additional_info::Dict{String, Any} = Dict{String, Any}())
    # Generate timestamp
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    
    # Save main dataset
    dataset_file = joinpath(manager.dataset_dir, "dataset_$(timestamp).jld2")
    JLD2.save(dataset_file, 
             "dataset", dataset,
             "graph_buffer", graph_buffer,
             "timestamp", timestamp)
    
    # Create metadata
    metadata = Dict(
        "domain_name" => manager.domain_name,
        "collection_params" => manager.collection_params,
        "dataset_file" => dataset_file,
        "timestamp" => timestamp,
        "creation_date" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
        "dataset_hash" => get_collection_hash(manager.collection_params, 
                                             manager.ignore_defaults),
        "dataset_stats" => Dict(
            "n_samples" => length(dataset.data),
            "n_train" => length(dataset.train_idx),
            "n_valid" => length(dataset.valid_idx)
        )
    )
    
    # Add any additional info
    for (k, v) in additional_info
        metadata[string(k)] = v
    end

    # Save metadata
    open(manager.metadata_file, "w") do f
        JSON3.write(f, metadata)
    end
    
    @info "Saved dataset to $(dataset_file)"
    @info "Dataset stats: $(metadata["dataset_stats"])"
    
    return dataset_file
end
=#

function save_dataset(manager::DataManager, dataset, graph_buffer=nothing;
                     additional_info::Dict{String, Any} = Dict{String, Any}())
    # Generate timestamp
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    
    # Save main dataset
    dataset_file = joinpath(manager.dataset_dir, "dataset_$(timestamp).jld2")
    JLD2.save(dataset_file, 
             "dataset", dataset,
             "graph_buffer", graph_buffer,
             "timestamp", timestamp)
    
    # Create metadata
    metadata = Dict(
        "domain_name" => manager.domain_name,
        "collection_params" => manager.collection_params,
        "dataset_file" => dataset_file,
        "timestamp" => timestamp,
        "creation_date" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
        "dataset_hash" => get_collection_hash(manager.collection_params, 
                                             manager.ignore_defaults),
        "dataset_stats" => Dict(
            "n_samples" => length(dataset.data),
            "n_train" => length(dataset.train_idx),
            "n_valid" => length(dataset.valid_idx)
        )
    )
    
    # Add any additional info
    for (k, v) in additional_info
        metadata[string(k)] = v
    end
    
    # Save metadata
    open(manager.metadata_file, "w") do f
        JSON3.write(f, metadata)
    end
    
    # For multi-config, save detailed config info
    if get(additional_info, "multi_config", false)
        configs_file = joinpath(manager.dataset_dir, "configs_detail.json")
        configs_detail = Dict(
            "configs" => get(additional_info, "configs", []),
            "num_configs" => get(additional_info, "num_configs", 0),
            "samples_per_config" => get(additional_info, "config_distribution", Dict()),
            "total_samples" => length(dataset.data),
            "training_mode" => get(additional_info, "training_mode", "supervised")
        )
        
        open(configs_file, "w") do f
            JSON3.write(f, configs_detail)
        end
    end
    
    @info "Saved dataset to $(dataset_file)"
    @info "Dataset stats: $(metadata["dataset_stats"])"
    
    return dataset_file
end

"""
    load_dataset(manager; version)

Load dataset from disk. By default loads the most recent version.
"""
#=
function load_dataset(manager::DataManager; version::Union{Nothing, String} = nothing)
    if !isfile(manager.metadata_file)
        @warn "No metadata file found at $(manager.metadata_file)"
        return nothing, nothing
    end
    
    # Load metadata as JSON3.Object
    metadata_json = JSON3.read(read(manager.metadata_file, String))
    
    # Convert to mutable Dict with proper type conversion
    metadata = Dict{String, Any}()
    for (k, v) in metadata_json
        metadata[string(k)] = v  # Convert Symbol keys to String
    end
    
    # Determine which dataset file to load
    if isnothing(version)
        # Load the most recent dataset
        dataset_files = filter(f -> startswith(f, "dataset_") && endswith(f, ".jld2"),
                             readdir(manager.dataset_dir))
        
        if isempty(dataset_files)
            @warn "No dataset files found in $(manager.dataset_dir)"
            return nothing, nothing
        end
        
        # Sort by timestamp and get the latest
        sort!(dataset_files)
        dataset_file = joinpath(manager.dataset_dir, dataset_files[end])
    else
        # Load specific version
        dataset_file = joinpath(manager.dataset_dir, "dataset_$(version).jld2")
    end
    
    if !isfile(dataset_file)
        @error "Dataset file not found: $(dataset_file)"
        return nothing, nothing
    end
    
    # Load dataset
    @info "Loading dataset from $(dataset_file)"
    data = JLD2.load(dataset_file)
    
    dataset = data["dataset"]
    graph_buffer = get(data, "graph_buffer", nothing)
    
    # Now we can update the mutable Dict metadata
    metadata["last_loaded"] = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    metadata["loaded_file"] = dataset_file
    
    @info "Loaded dataset with $(length(dataset.data)) samples"
    @info "Train/Valid split: $(length(dataset.train_idx))/$(length(dataset.valid_idx))"
    
    return dataset, metadata
end
=#

function load_dataset(manager::DataManager; version::Union{Nothing, String} = nothing)
    if !isfile(manager.metadata_file)
        @warn "No metadata file found at $(manager.metadata_file)"
        return nothing, nothing
    end
    
    # Load metadata as JSON3.Object
    metadata_json = JSON3.read(read(manager.metadata_file, String))
    
    # Convert to mutable Dict with proper type conversion
    metadata = Dict{String, Any}()
    for (k, v) in metadata_json
        metadata[string(k)] = v
    end
    
    # Determine which dataset file to load
    if isnothing(version)
        # Load the most recent dataset
        dataset_files = filter(f -> startswith(f, "dataset_") && endswith(f, ".jld2"),
                             readdir(manager.dataset_dir))
        
        if isempty(dataset_files)
            @warn "No dataset files found in $(manager.dataset_dir)"
            return nothing, nothing
        end
        
        # Sort by timestamp and get the latest
        sort!(dataset_files)
        dataset_file = joinpath(manager.dataset_dir, dataset_files[end])
    else
        # Load specific version
        dataset_file = joinpath(manager.dataset_dir, "dataset_$(version).jld2")
    end
    
    if !isfile(dataset_file)
        @error "Dataset file not found: $(dataset_file)"
        return nothing, nothing
    end
    
    # Load dataset
    @info "Loading dataset from $(dataset_file)"
    data = JLD2.load(dataset_file)
    
    dataset = data["dataset"]
    graph_buffer = get(data, "graph_buffer", nothing)
    
    # Load additional multi-config information if present
    configs_detail_file = joinpath(manager.dataset_dir, "configs_detail.json")
    if isfile(configs_detail_file)
        configs_detail = JSON3.read(read(configs_detail_file, String))
        metadata["configs_detail"] = configs_detail
        metadata["multi_config"] = true
        metadata["configs"] = configs_detail["configs"]
        metadata["config_distribution"] = configs_detail["samples_per_config"]
        metadata["training_mode"] = get(configs_detail, "training_mode", "unknown")
    end
    
    # Update metadata with loading info
    metadata["last_loaded"] = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    metadata["loaded_file"] = dataset_file
    
    # Print loading summary
    @info "Loaded dataset with $(length(dataset.data)) samples"
    @info "Train/Valid split: $(length(dataset.train_idx))/$(length(dataset.valid_idx))"
    
    if get(metadata, "multi_config", false)
        @info "Multi-config dataset with $(get(metadata, "num_configs", 0)) configurations"
        if haskey(metadata, "training_mode")
            @info "Training mode: $(metadata["training_mode"])"
        end
    end
    
    return dataset, metadata
end

"""
    get_dataset_info(manager)

Get information about available datasets.
"""
#=
function get_dataset_info(manager::DataManager)
    if !isfile(manager.metadata_file)
        return Dict{String, Any}()
    end
    
    metadata_json = JSON3.read(read(manager.metadata_file, String))
    
    # Convert to mutable Dict with proper type conversion
    metadata = Dict{String, Any}()
    for (k, v) in metadata_json
        metadata[string(k)] = v
    end
    
    # Get all dataset files
    dataset_files = filter(f -> startswith(f, "dataset_") && endswith(f, ".jld2"),
                         readdir(manager.dataset_dir))
    
    # Extract versions (timestamps)
    versions = String[]
    for file in dataset_files
        # Extract timestamp from filename
        m = match(r"dataset_(\d{8}_\d{6})\.jld2", file)
        if !isnothing(m)
            push!(versions, m.captures[1])
        end
    end
    
    metadata["available_versions"] = versions
    metadata["num_versions"] = length(versions)
    
    return metadata
end
=#

function get_dataset_info(manager::DataManager)
    if !isfile(manager.metadata_file)
        return Dict{String, Any}()
    end
    
    metadata_json = JSON3.read(read(manager.metadata_file, String))
    
    # Convert to mutable Dict with proper type conversion
    metadata = Dict{String, Any}()
    for (k, v) in metadata_json
        metadata[string(k)] = v
    end
    
    # Get all dataset files
    dataset_files = filter(f -> startswith(f, "dataset_") && endswith(f, ".jld2"),
                         readdir(manager.dataset_dir))
    
    # Extract versions (timestamps)
    versions = String[]
    for file in dataset_files
        # Extract timestamp from filename
        m = match(r"dataset_(\d{8}_\d{6})\.jld2", file)
        if !isnothing(m)
            push!(versions, m.captures[1])
        end
    end
    
    metadata["available_versions"] = versions
    metadata["num_versions"] = length(versions)
    
    # Load additional multi-config information if present
    configs_detail_file = joinpath(manager.dataset_dir, "configs_detail.json")
    if isfile(configs_detail_file)
        configs_detail = JSON3.read(read(configs_detail_file, String))
        metadata["multi_config"] = true
        metadata["configs"] = configs_detail["configs"]
        metadata["num_configs"] = length(configs_detail["configs"])
        metadata["config_distribution"] = configs_detail["samples_per_config"]
        metadata["training_mode"] = get(configs_detail, "training_mode", "unknown")
    end
    
    return metadata
end

"""
    get_all_datasets(base_dir, domain_name)

Get information about all datasets for a domain.
"""
function get_all_datasets(base_dir::String, domain_name::String)
    domain_dir = joinpath(base_dir, domain_name)
    
    if !isdir(domain_dir)
        @warn "Domain directory not found: $(domain_dir)"
        return Vector{Dict{String, Any}}()
    end
    
    datasets = Vector{Dict{String, Any}}()
    
    # Iterate through all subdirectories
    for dataset_dir in readdir(domain_dir, join=true)
        if !isdir(dataset_dir)
            continue
        end
        
        metadata_file = joinpath(dataset_dir, "metadata.json")
        
        if isfile(metadata_file)
            try
                metadata_json = JSON3.read(read(metadata_file, String))
                # Convert properly with type conversion
                metadata = Dict{String, Any}()
                for (k, v) in metadata_json
                    metadata[string(k)] = v
                end
                push!(datasets, metadata)
            catch e
                @warn "Error reading metadata from $(metadata_file): $e"
            end
        end
    end
    
    # Sort by creation date
    sort!(datasets, by=d->get(d, "creation_date", ""), rev=true)
    
    return datasets
end

"""
    find_matching_dataset(base_dir, domain_name, collection_params, ignore_defaults)

Find an existing dataset matching the given collection parameters.
"""
function find_matching_dataset(base_dir::String, domain_name::String,
                              collection_params::Dict{String, Any},
                              ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    target_hash = get_collection_hash(collection_params, ignore_defaults)
    
    datasets = get_all_datasets(base_dir, domain_name)
    
    for dataset in datasets
        if get(dataset, "dataset_hash", "") == target_hash
            return dataset
        end
    end
    
    return nothing
end