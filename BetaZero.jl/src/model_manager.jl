# src/model_manager.jl
# Model management system for GammaZero with persistent tracking

using Dates
using JSON3
using SHA
using BSON
using JLD2
using DataStructures
using Printf

export ModelManager, ModelCheckpoint
export save_checkpoint, get_best_model_info, load_best_models
export get_all_saved_configs

"""
    ModelCheckpoint

Stores model checkpoint information.
"""
struct ModelCheckpoint
    epoch::Int
    validation_loss::Float64
    training_loss::Float64
    combined_loss::Float64
    save_path::String
    hyperparameters::Dict{String, Any}
    timestamp::String
end

function ModelCheckpoint(epoch, val_loss, train_loss, save_path, hyperparameters)
    ModelCheckpoint(
        epoch,
        val_loss,
        train_loss,
        val_loss + train_loss,
        save_path,
        hyperparameters,
        Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    )
end

"""
    ModelManager

Manages model saving and loading with persistent tracking.
"""
mutable struct ModelManager
    base_dir::String
    max_checkpoints_per_metric::Int
    hyperparameters::Dict{String, Any}
    ignore_defaults::Dict{String, Any}
    model_dir::String
    tracking_file::String
    best_models::Dict{String, Dict{String, Vector{Tuple{Float64, ModelCheckpoint}}}}
end

function ModelManager(;
    base_dir::String = "models",
    max_checkpoints_per_metric::Int = 3,
    hyperparameters::Dict{String, Any} = Dict{String, Any}(),
    domain_name::String = "",
    seed::Int = 0,
    ignore_defaults::Dict{String, Any} = Dict{String, Any}()
)
    mkpath(base_dir)
    
    # Get model directory based on configuration
    model_dir = get_model_dir(base_dir, domain_name, seed, hyperparameters, ignore_defaults)
    tracking_file = joinpath(model_dir, "model_tracking.json")
    
    manager = ModelManager(
        base_dir,
        max_checkpoints_per_metric,
        hyperparameters,
        ignore_defaults,
        model_dir,
        tracking_file,
        Dict{String, Dict{String, Vector{Tuple{Float64, ModelCheckpoint}}}}()
    )
    
    # Load existing tracking data
    load_tracking_data!(manager)
    
    # Save configuration info
    save_config_info(manager, domain_name, seed)
    
    return manager
end

"""
    get_config_hash(domain_name, seed, hyperparameters, ignore_defaults)

Generate hash for configuration tracking.
"""
function get_config_hash(domain_name::String, seed::Int, 
                        hyperparameters::Dict{String, Any},
                        ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    # Filter out parameters at default values
    filtered_params = Dict{String, Any}()
    for (k, v) in hyperparameters
        if !haskey(ignore_defaults, k) || v != ignore_defaults[k]
            filtered_params[k] = v
        end
    end
    
    # Sort parameters for consistent hashing
    sorted_params = sort(collect(filtered_params), by=x->x[1])
    
    # Create config string
    config_str = "$(domain_name)_$(seed)_"
    for (k, v) in sorted_params
        config_str *= "$(k)_$(v)_"
    end
    
    # Return first 10 characters of hash
    return bytes2hex(sha256(config_str))[1:10]
end

"""
    get_readable_folder_name(domain_name, seed, hyperparameters, ignore_defaults)

Generate human-readable folder name from configuration.
"""
function get_readable_folder_name(domain_name::String, seed::Int,
                                hyperparameters::Dict{String, Any},
                                ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    # Start with domain, training method, and seed
    training_method = get(hyperparameters, "training_method", "supervised")
    folder_name = "$(domain_name)_$(training_method)_seed$(seed)"
    
    # Add hyperparameters, skipping defaults and training_method
    param_strs = String[]
    for (k, v) in sort(collect(hyperparameters), by=x->x[1])
        # Skip training_method as it's already in the prefix
        if k == "training_method"
            continue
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
    get_model_dir(base_dir, domain_name, seed, hyperparameters, ignore_defaults)

Get or create directory for specific configuration.
"""
function get_model_dir(base_dir::String, domain_name::String, seed::Int,
                      hyperparameters::Dict{String, Any},
                      ignore_defaults::Dict{String, Any})
    folder_name = get_readable_folder_name(domain_name, seed, hyperparameters, ignore_defaults)
    model_dir = joinpath(base_dir, folder_name)
    mkpath(model_dir)
    return model_dir
end

"""
    save_config_info(manager, domain_name, seed)

Save configuration information in the model directory.
"""
function save_config_info(manager::ModelManager, domain_name::String, seed::Int)
    info_file = joinpath(manager.model_dir, "config_info.json")
    
    info = Dict(
        "domain_name" => domain_name,
        "seed" => seed,
        "hyperparameters" => manager.hyperparameters,
        "config_hash" => get_config_hash(domain_name, seed, 
                                        manager.hyperparameters, 
                                        manager.ignore_defaults),
        "last_updated" => Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    )
    
    open(info_file, "w") do f
        JSON3.write(f, info)
    end
end


"""
    save_tracking_data(manager)

Save tracking data to disk.
"""
function save_tracking_data(manager::ModelManager)
    try
        tracking_data = Dict{String, Any}()
        
        for (config_hash, metrics) in manager.best_models
            tracking_data[config_hash] = Dict{String, Any}()
            
            for (metric, checkpoints) in metrics
                tracking_data[config_hash][metric] = [
                    Dict(
                        "loss" => loss,
                        "checkpoint" => Dict(
                            "epoch" => ckpt.epoch,
                            "validation_loss" => ckpt.validation_loss,
                            "training_loss" => ckpt.training_loss,
                            "combined_loss" => ckpt.combined_loss,
                            "save_path" => ckpt.save_path,
                            "hyperparameters" => ckpt.hyperparameters,
                            "timestamp" => ckpt.timestamp
                        )
                    )
                    for (loss, ckpt) in sort(checkpoints, by=x->x[1])
                ]
            end
        end
        
        open(manager.tracking_file, "w") do f
            #println("currently saving tracking data to file: $(tracking_data)")
            JSON3.write(f, tracking_data)
        end
        
        @debug "Saved tracking data successfully"
    catch e
        @error "Error saving tracking data: $e"
    end
end

"""
    initialize_best_models!(manager, config_hash)

Initialize tracking for a new configuration.
"""
function initialize_best_models!(manager::ModelManager, config_hash::String)
    if !haskey(manager.best_models, config_hash)
        manager.best_models[config_hash] = Dict(
            "validation" => Vector{Tuple{Float64, ModelCheckpoint}}(),
            "training" => Vector{Tuple{Float64, ModelCheckpoint}}(),
            "combined" => Vector{Tuple{Float64, ModelCheckpoint}}()
        )
    end
end


#=
"""
    update_best_models!(manager, checkpoint, config_hash)

Update best models tracking for all metrics.
"""
function update_best_models!(manager::ModelManager, checkpoint::ModelCheckpoint, 
                            config_hash::String)
    metrics_updated = String[]
    
    # Update validation loss models (lower is better, so we use positive loss)
    if update_metric_models!(manager.best_models[config_hash]["validation"],
                            checkpoint, checkpoint.validation_loss,
                            manager.max_checkpoints_per_metric)
        push!(metrics_updated, "validation")
    end
    
    # Update training loss models (lower is better, so we use positive loss)
    if update_metric_models!(manager.best_models[config_hash]["training"],
                            checkpoint, checkpoint.training_loss,
                            manager.max_checkpoints_per_metric)
        push!(metrics_updated, "training")
    end
    
    # Update combined loss models (lower is better, so we use positive loss)
    if update_metric_models!(manager.best_models[config_hash]["combined"],
                            checkpoint, checkpoint.combined_loss,
                            manager.max_checkpoints_per_metric)
        push!(metrics_updated, "combined")
    end

    println("Metrics updated: ", metrics_updated)
    
    return metrics_updated
end

"""
    update_metric_models!(model_list, checkpoint, key_value, max_checkpoints)

Update models for a specific metric. Lower loss values are better.
"""
function update_metric_models!(model_list::Vector{Tuple{Float64, ModelCheckpoint}},
                              checkpoint::ModelCheckpoint, key_value::Float64,
                              max_checkpoints::Int)
    # Check if this model is better than the worst saved model
    if length(model_list) >= max_checkpoints
        # Since we sort ascending (best/lowest first), the worst is at the end
        worst_loss = model_list[end][1]
        if key_value >= worst_loss  # New loss is worse or equal
            return false
        end
    end
    
    # Add new checkpoint with its actual loss value
    push!(model_list, (key_value, checkpoint))
    
    # Sort by loss (ascending - best/lowest first)
    sort!(model_list, by=x->x[1])
    
    # Keep only the best ones
    while length(model_list) > max_checkpoints
        removed = pop!(model_list)  # Remove the worst (highest loss)
        # Delete the file of the removed model
        if isfile(removed[2].save_path)
            rm(removed[2].save_path)
            @debug "Removed checkpoint with loss $(removed[1]): $(removed[2].save_path)"
        end
    end
    
    return true
end

"""
    save_checkpoint(manager, model, optimizer, epoch, domain_name, seed, losses)

Save model checkpoint if it's among the best.
"""
function save_checkpoint(manager::ModelManager, model, optimizer, epoch::Int,
                       domain_name::String, seed::Int,
                       losses::Dict{String, Float64})

    model = model |> cpu  # Ensure model is on CPU for saving

    # Get config hash
    config_hash = get_config_hash(domain_name, seed, 
                                 manager.hyperparameters, 
                                 manager.ignore_defaults)
    
    # Initialize tracking if needed
    initialize_best_models!(manager, config_hash)
    
    # Generate save path
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    save_path = joinpath(manager.model_dir, "model_e$(epoch)_$(timestamp).bson")
    
    # Create checkpoint object
    checkpoint = ModelCheckpoint(
        epoch,
        losses["val"],
        losses["train"],
        save_path,
        manager.hyperparameters
    )
    
    # Update best models tracking
    metrics_updated = update_best_models!(manager, checkpoint, config_hash)
    
    if !isempty(metrics_updated)
        # Save model state
        BSON.@save save_path model=model optimizer=optimizer epoch=epoch hyperparameters=manager.hyperparameters losses=losses
        
        # Save tracking data
        save_tracking_data(manager)
        
        # Concise logging
        best_val = manager.best_models[config_hash]["validation"][1][1]
        @info "Epoch $epoch: Saved best $(join(metrics_updated, "/")) | Best val: $(@sprintf("%.4f", best_val))"
    end
    
    return !isempty(metrics_updated) ? save_path : nothing
end
=#
"""
    update_best_models!(manager, checkpoint, config_hash)

Update best models tracking for all metrics.
"""
function update_best_models!(manager::ModelManager, checkpoint::ModelCheckpoint, 
                            config_hash::String)
    metrics_updated = String[]
    files_to_remove = Set{String}()
    
    # Update validation loss models (lower is better, so we use positive loss)
    removed_files = update_metric_models!(manager.best_models[config_hash]["validation"],
                            checkpoint, checkpoint.validation_loss,
                            manager.max_checkpoints_per_metric)
    if !isnothing(removed_files)
        push!(metrics_updated, "validation")
        union!(files_to_remove, removed_files)
    end
    
    # Update training loss models (lower is better, so we use positive loss)
    removed_files = update_metric_models!(manager.best_models[config_hash]["training"],
                            checkpoint, checkpoint.training_loss,
                            manager.max_checkpoints_per_metric)
    if !isnothing(removed_files)
        push!(metrics_updated, "training")
        union!(files_to_remove, removed_files)
    end
    
    # Update combined loss models (lower is better, so we use positive loss)
    removed_files = update_metric_models!(manager.best_models[config_hash]["combined"],
                            checkpoint, checkpoint.combined_loss,
                            manager.max_checkpoints_per_metric)
    if !isnothing(removed_files)
        push!(metrics_updated, "combined")
        union!(files_to_remove, removed_files)
    end

    #println("Metrics updated: ", metrics_updated)
    
    # Now delete files that are not referenced by ANY metric list
    delete_unreferenced_files!(manager, config_hash, files_to_remove)
    
    return metrics_updated
end

"""
    update_metric_models!(model_list, checkpoint, key_value, max_checkpoints)

Update models for a specific metric. Lower loss values are better.
Returns a set of file paths that were removed from this list (but not deleted yet).
"""
function update_metric_models!(model_list::Vector{Tuple{Float64, ModelCheckpoint}},
                              checkpoint::ModelCheckpoint, key_value::Float64,
                              max_checkpoints::Int)
    # Check if this model is better than the worst saved model
    if length(model_list) >= max_checkpoints
        # Since we sort ascending (best/lowest first), the worst is at the end
        worst_loss = model_list[end][1]
        if key_value >= worst_loss  # New loss is worse or equal
            return nothing
        end
    end
    
    # Add new checkpoint with its actual loss value
    push!(model_list, (key_value, checkpoint))
    
    # Sort by loss (ascending - best/lowest first)
    sort!(model_list, by=x->x[1])
    
    # Collect files that will be removed from this list
    removed_files = Set{String}()
    while length(model_list) > max_checkpoints
        removed = pop!(model_list)  # Remove the worst (highest loss)
        push!(removed_files, removed[2].save_path)
        @debug "Removed from list (loss $(removed[1])): $(removed[2].save_path)"
    end
    
    return isempty(removed_files) ? nothing : removed_files
end

"""
    delete_unreferenced_files!(manager, config_hash, candidate_files)

Delete files that are in candidate_files but NOT referenced by any metric list.
This ensures we don't delete a file that's still needed by another metric.
"""
function delete_unreferenced_files!(manager::ModelManager, config_hash::String, 
                                   candidate_files::Set{String})
    if isempty(candidate_files)
        return
    end
    
    # Collect all files that ARE still referenced by any metric
    referenced_files = Set{String}()
    for (metric, model_list) in manager.best_models[config_hash]
        for (loss, ckpt) in model_list
            push!(referenced_files, ckpt.save_path)
        end
    end
    
    # Delete files that are candidates for removal AND not referenced anymore
    for filepath in candidate_files
        if !(filepath in referenced_files)
            if isfile(filepath)
                try
                    rm(filepath)
                    @debug "Deleted unreferenced checkpoint: $filepath"
                catch e
                    @warn "Failed to delete file $filepath: $e"
                end
            end
        else
            @debug "Keeping file (still referenced by another metric): $filepath"
        end
    end
end

"""
    save_checkpoint(manager, model, optimizer, epoch, domain_name, seed, losses)

Save model checkpoint if it's among the best.
"""
function save_checkpoint(manager::ModelManager, model, optimizer, epoch::Int,
                       domain_name::String, seed::Int,
                       losses::Dict{String, Float64})

    model = model |> cpu  # Ensure model is on CPU for saving

    # Get config hash
    config_hash = get_config_hash(domain_name, seed, 
                                 manager.hyperparameters, 
                                 manager.ignore_defaults)
    
    # Initialize tracking if needed
    initialize_best_models!(manager, config_hash)
    
    # Generate save path
    timestamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    save_path = joinpath(manager.model_dir, "model_e$(epoch)_$(timestamp).bson")
    
    # Create checkpoint object
    checkpoint = ModelCheckpoint(
        epoch,
        losses["val"],
        losses["train"],
        save_path,
        manager.hyperparameters
    )
    
    # Update best models tracking (this handles file deletion internally)
    metrics_updated = update_best_models!(manager, checkpoint, config_hash)
    
    if !isempty(metrics_updated)
        # Save model state
        BSON.@save save_path model=model optimizer=optimizer epoch=epoch hyperparameters=manager.hyperparameters losses=losses
        
        # Save tracking data
        save_tracking_data(manager)
        
        # Concise logging
        if !isempty(manager.best_models[config_hash]["validation"])
            best_val = manager.best_models[config_hash]["validation"][1][1]
            @info "Epoch $epoch: Saved best $(join(metrics_updated, "/")) | Best val: $(@sprintf("%.4f", best_val))"
        end
    end
    
    return !isempty(metrics_updated) ? save_path : nothing
end

"""
    load_tracking_data!(manager)

Load existing tracking data from disk.
"""
function load_tracking_data!(manager::ModelManager)
    if isfile(manager.tracking_file)
        try
            tracking_data = JSON3.read(read(manager.tracking_file, String))
            
            # Reconstruct best_models dictionary
            for (config_hash, metrics) in tracking_data
                manager.best_models[string(config_hash)] = Dict(
                    "validation" => Vector{Tuple{Float64, ModelCheckpoint}}(),
                    "training" => Vector{Tuple{Float64, ModelCheckpoint}}(),
                    "combined" => Vector{Tuple{Float64, ModelCheckpoint}}()
                )
                
                for (metric, checkpoints) in metrics
                    for ckpt_data in checkpoints
                        # Use the actual loss value from the saved data
                        loss_value = ckpt_data["loss"]
                        
                        checkpoint = ModelCheckpoint(
                            ckpt_data["checkpoint"]["epoch"],
                            ckpt_data["checkpoint"]["validation_loss"],
                            ckpt_data["checkpoint"]["training_loss"],
                            ckpt_data["checkpoint"]["save_path"],
                            Dict{String, Any}(ckpt_data["checkpoint"]["hyperparameters"])
                        )
                        
                        push!(manager.best_models[string(config_hash)][string(metric)],
                             (loss_value, checkpoint))
                    end
                    
                    # Sort by loss (ascending - best first)
                    sort!(manager.best_models[string(config_hash)][string(metric)], 
                         by=x->x[1])
                    
                    # Ensure we don't have more than max_checkpoints
                    while length(manager.best_models[string(config_hash)][string(metric)]) > manager.max_checkpoints_per_metric
                        pop!(manager.best_models[string(config_hash)][string(metric)])
                    end
                end
            end
            
            @info "Loaded tracking data for $(length(manager.best_models)) configurations"
            
            # Log what was loaded
            for (config_hash, metrics) in manager.best_models
                @debug "Config $config_hash:"
                for (metric, checkpoints) in metrics
                    if !isempty(checkpoints)
                        @debug "  $metric: $(length(checkpoints)) models, best loss: $(checkpoints[1][1])"
                    end
                end
            end
            
        catch e
            @error "Error loading tracking data: $e"
            manager.best_models = Dict{String, Dict{String, Vector{Tuple{Float64, ModelCheckpoint}}}}()
        end
    end
end

"""
    get_best_model_info(manager, domain_name, seed, hyperparameters, ignore_defaults)

Get information about best models for a configuration.
"""
function get_best_model_info(manager::ModelManager, domain_name::String, seed::Int,
                           hyperparameters::Dict{String, Any},
                           ignore_defaults::Dict{String, Any} = Dict{String, Any}())
    if !isfile(manager.tracking_file)
        @warn "No tracking file found"
        return Dict{String, Any}()
    end
    
    try
        tracking_data = JSON3.read(read(manager.tracking_file, String))
        config_hash = get_config_hash(domain_name, seed, hyperparameters, ignore_defaults)
        
        if !haskey(tracking_data, config_hash)
            @warn "No models found for configuration $config_hash"
            return Dict{String, Any}()
        end
        
        info = Dict{String, Any}()
        for metric in ["validation", "training", "combined"]
            info[metric] = [
                Dict(
                    "epoch" => ckpt["checkpoint"]["epoch"],
                    "validation_loss" => ckpt["checkpoint"]["validation_loss"],
                    "training_loss" => ckpt["checkpoint"]["training_loss"],
                    "combined_loss" => ckpt["checkpoint"]["combined_loss"],
                    "save_path" => ckpt["checkpoint"]["save_path"],
                    "timestamp" => get(ckpt["checkpoint"], "timestamp", "")
                )
                for ckpt in sort(tracking_data[config_hash][metric], 
                               by=x->x["loss"])
            ]
        end
        
        return info
    catch e
        @error "Error reading tracking data: $e"
        return Dict{String, Any}()
    end
end

"""
    load_best_models(manager, domain_name, seed, hyperparameters; metric, device, ignore_defaults, additional_epochs)
Load best models for a configuration, with option to load specific additional epochs.
"""
function load_best_models(manager::ModelManager, domain_name::String, seed::Int,
                        hyperparameters::Dict{String, Any};
                        metric::String = "validation",
                        ignore_defaults::Dict{String, Any} = Dict{String, Any}(),
                        additional_epochs::Union{Int, Vector{Int}, Nothing} = nothing)
    
    model_info = get_best_model_info(manager, domain_name, seed, 
                                    hyperparameters, ignore_defaults)
    
    if isempty(model_info) || !haskey(model_info, metric)
        return Vector{Dict{String, Any}}()
    end
    
    results = Vector{Dict{String, Any}}()
    model_dir = ""  # Will store the directory path
    
    # Load the best models first
    for model in model_info[metric]
        try
            if !isfile(model["save_path"])
                @warn "Model file not found: $(model["save_path"])"
                continue
            end
            
            # Extract directory path from the first valid model
            if isempty(model_dir)
                model_dir = dirname(model["save_path"])
            end
            
            data = BSON.load(model["save_path"])
            
            push!(results, Dict(
                "epoch" => model["epoch"],
                "model" => data[:model],
                "optimizer" => get(data, :optimizer, nothing),
                "validation_loss" => model["validation_loss"],
                "training_loss" => model["training_loss"],
                "combined_loss" => model["combined_loss"],
                "save_path" => model["save_path"],
                "timestamp" => model["timestamp"]
            ))
            
        catch e
            @error "Error loading model from $(model["save_path"]): $e"
            continue
        end
    end
    
    # Load additional epochs if specified
    if !isnothing(additional_epochs)
        # Convert single epoch to vector for uniform handling
        epochs_to_load = isa(additional_epochs, Int) ? [additional_epochs] : additional_epochs
        
        # If we couldn't get model_dir from existing models, try to construct it
        if isempty(model_dir) && !isempty(results)
            model_dir = dirname(results[1]["save_path"])
        end
        
        if !isempty(model_dir)
            for epoch in epochs_to_load
                # Find files matching the epoch pattern
                pattern = Regex("model_e$(epoch)_\\d{8}_\\d{6}\\.bson\$")
                
                try
                    # List all files in the directory
                    files = readdir(model_dir)
                    matching_files = filter(f -> occursin(pattern, f), files)
                    
                    if isempty(matching_files)
                        @warn "No model file found for epoch $epoch in $model_dir"
                        continue
                    end
                    
                    # If multiple matches (shouldn't happen usually), take the latest
                    model_file = if length(matching_files) > 1
                        sort(matching_files)[end]
                    else
                        matching_files[1]
                    end
                    
                    filepath = joinpath(model_dir, model_file)
                    
                    if !isfile(filepath)
                        @warn "Model file not found: $filepath"
                        continue
                    end
                    
                    data = BSON.load(filepath)
                    
                    # Extract timestamp from filename
                    timestamp_match = match(r"_(\d{8}_\d{6})\.bson", model_file)
                    timestamp = timestamp_match !== nothing ? timestamp_match[1] : "unknown"
                    
                    push!(results, Dict(
                        "epoch" => epoch,
                        "model" => data[:model],
                        "optimizer" => get(data, :optimizer, nothing),
                        "validation_loss" => get(data, :validation_loss, NaN),  # Use NaN if not available
                        "training_loss" => get(data, :training_loss, NaN),
                        "combined_loss" => get(data, :combined_loss, NaN),
                        "save_path" => filepath,
                        "timestamp" => timestamp,
                        "additional_load" => true  # Flag to indicate this was additionally loaded
                    ))
                    
                    @info "Successfully loaded additional model from epoch $epoch"
                    
                catch e
                    @error "Error loading model for epoch $epoch: $e"
                    continue
                end
            end
        else
            @warn "Could not determine model directory. Please ensure at least one model exists in the standard location."
        end
    end
    
    return results
end

"""
    get_all_saved_configs(manager)

Get information about all saved configurations.
"""
function get_all_saved_configs(manager::ModelManager)
    try
        if !isfile(manager.tracking_file)
            @warn "No tracking file found"
            return Vector{Dict{String, Any}}()
        end
        
        tracking_data = JSON3.read(read(manager.tracking_file, String))
        
        configs = Vector{Dict{String, Any}}()
        for (config_hash, metrics) in tracking_data
            if !isempty(metrics["validation"])
                sample_checkpoint = metrics["validation"][1]["checkpoint"]
                push!(configs, Dict(
                    "config_hash" => config_hash,
                    "hyperparameters" => sample_checkpoint["hyperparameters"],
                    "num_models" => Dict(
                        metric => length(checkpoints)
                        for (metric, checkpoints) in metrics
                    )
                ))
            end
        end
        
        return configs
    catch e
        @error "Error reading tracking data: $e"
        return Vector{Dict{String, Any}}()
    end
end