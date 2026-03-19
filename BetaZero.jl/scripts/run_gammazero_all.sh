#!/bin/bash

# Display usage information
show_usage() {
    echo "Usage: $0 <domain> [options]"
    echo ""
    echo "Arguments:"
    echo "  <domain>             Domain name (lightdark, rocksample, lasertag)"
    echo ""
    echo "Options:"
    echo "  --training-type      Training type: supervised, selfplay, curriculum (default: supervised)"
    echo "  --lr                 Learning rates to sweep (comma-separated, default: 0.0001,0.0005)"
    echo "  --heads              Number of attention heads (comma-separated, default: 4,8)"
    echo "  --attn-drop         Attention dropout rates (comma-separated, default: 0.1,0.2)"
    echo "  --dropout           Dropout rates (comma-separated, default: 0.1)"
    echo "  --gnn-rounds        GNN rounds (comma-separated, default: 5)"
    echo "  --epochs            Number of epochs (single value, default: 100)"
    echo "  --n-obs             Raw value n_obs values (comma-separated, default: 5,10,15)"
    echo "  --n-eval            Eval episodes (comma-separated, default: 10,100)"
    echo "  --eval-modes        Eval modes (comma-separated, default: RAW_POLICY,RAW_VALUE)"
    echo "  --output-dir        Output directory (default: sweep_results)"
    echo "  --parallel          Number of parallel jobs (default: 1)"
    echo "  --dry-run           Print commands without executing"
    echo "  --mode              Execution mode: train_test, train_only, test_only (default: train_test)"
    echo ""
    echo "Quick test options:"
    echo "  --quick-test        Run minimal configuration for testing"
    echo "  --single-run        Run single configuration with specified params"
    echo ""
    echo "Examples:"
    echo "  $0 rocksample --lr 0.001 --heads 8 --quick-test"
    echo "  $0 lasertag --training-type curriculum --parallel 4"
    echo "  $0 lightdark --n-obs 5,10,15 --n-eval 10,100,1000"
    exit 1
}

# Check for minimum required arguments
if [ "$#" -lt 1 ]; then
    show_usage
fi

# Parse arguments
DOMAIN=$1
shift 1

# Default values
TRAINING_TYPE="supervised"
LR_VALUES="0.0001,0.0005"
HEAD_VALUES="4,8"
ATTN_DROP_VALUES="0.1,0.2"
DROPOUT_VALUES="0.1"
GNN_ROUNDS="5"
EPOCHS="100"
N_OBS_VALUES="5,10,15"
N_EVAL_VALUES="10,100"
EVAL_MODES="RAW_POLICY,RAW_VALUE"
OUTPUT_DIR="sweep_results"
PARALLEL_JOBS=1
DRY_RUN=false
QUICK_TEST=false
SINGLE_RUN=false
EXEC_MODE="train_test"

# Additional override parameters
OVERRIDE_N_COLLECT=""
OVERRIDE_MAX_STEPS=""
OVERRIDE_MAX_STEPS_EVAL=""
OVERRIDE_BATCH_SIZE=""

# Parse optional arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)
            EXEC_MODE="$2"
            shift 2
            ;;
        --training-type)
            TRAINING_TYPE="$2"
            shift 2
            ;;
        --lr)
            LR_VALUES="$2"
            shift 2
            ;;
        --heads)
            HEAD_VALUES="$2"
            shift 2
            ;;
        --attn-drop)
            ATTN_DROP_VALUES="$2"
            shift 2
            ;;
        --dropout)
            DROPOUT_VALUES="$2"
            shift 2
            ;;
        --gnn-rounds)
            GNN_ROUNDS="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --n-obs)
            N_OBS_VALUES="$2"
            shift 2
            ;;
        --n-eval)
            N_EVAL_VALUES="$2"
            shift 2
            ;;
        --eval-modes)
            EVAL_MODES="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --parallel)
            PARALLEL_JOBS="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift 1
            ;;
        --quick-test)
            QUICK_TEST=true
            # Override with minimal values for quick testing
            LR_VALUES="0.001"
            HEAD_VALUES="4"
            ATTN_DROP_VALUES="0.1"
            DROPOUT_VALUES="0.1"
            GNN_ROUNDS="3"
            EPOCHS="5"
            N_OBS_VALUES="5"
            N_EVAL_VALUES="2"
            OVERRIDE_N_COLLECT="10"
            OVERRIDE_MAX_STEPS="20"
            OVERRIDE_MAX_STEPS_EVAL="20"
            OVERRIDE_BATCH_SIZE="4"
            shift 1
            ;;
        --single-run)
            SINGLE_RUN=true
            shift 1
            ;;
        # Additional overrides
        --n-collect)
            OVERRIDE_N_COLLECT="$2"
            shift 2
            ;;
        --max-steps)
            OVERRIDE_MAX_STEPS="$2"
            shift 2
            ;;
        --max-steps-eval)
            OVERRIDE_MAX_STEPS_EVAL="$2"
            shift 2
            ;;
        --batch-size)
            OVERRIDE_BATCH_SIZE="$2"
            shift 2
            ;;
        --*)
            echo "Unknown option: $1"
            show_usage
            ;;
        *)
            echo "Unknown argument: $1"
            show_usage
            ;;
    esac
done

# Convert comma-separated values to arrays
IFS=',' read -r -a LR_ARRAY <<< "$LR_VALUES"
IFS=',' read -r -a HEAD_ARRAY <<< "$HEAD_VALUES"
IFS=',' read -r -a ATTN_DROP_ARRAY <<< "$ATTN_DROP_VALUES"
IFS=',' read -r -a DROPOUT_ARRAY <<< "$DROPOUT_VALUES"
IFS=',' read -r -a GNN_ROUNDS_ARRAY <<< "$GNN_ROUNDS"
IFS=',' read -r -a N_OBS_ARRAY <<< "$N_OBS_VALUES"
IFS=',' read -r -a N_EVAL_ARRAY <<< "$N_EVAL_VALUES"

# Create output directory
mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"
mkdir -p "$OUTPUT_DIR/results"

# Create commands file for parallel execution
COMMANDS_FILE="$OUTPUT_DIR/commands.txt"
> "$COMMANDS_FILE"

# Generate timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "=" 
echo "GammaZero Hyperparameter Sweep"
echo "="
echo "Domain: $DOMAIN"
echo "Training Type: $TRAINING_TYPE"
echo "Output Directory: $OUTPUT_DIR"
echo ""

# Function to build command
build_command() {
    local lr=$1
    local heads=$2
    local attn_drop=$3
    local dropout=$4
    local gnn_rounds=$5
    local n_obs=$6
    local n_eval=$7
    
    cmd="julia scripts/run_gammazero_curriculum.jl"
    cmd="$cmd --domain $DOMAIN"
    cmd="$cmd --training-type $TRAINING_TYPE"
    cmd="$cmd --mode $EXEC_MODE"  # Add this line
    cmd="$cmd --lr $lr"
    cmd="$cmd --n-heads $heads"
    cmd="$cmd --attn-dropout $attn_drop"
    cmd="$cmd --dropout $dropout"
    cmd="$cmd --gnn-rounds $gnn_rounds"
    cmd="$cmd --n-epochs $EPOCHS"
    cmd="$cmd --run-raw-value-n-obs $n_obs"
    cmd="$cmd --n-eval-episodes $n_eval"
    cmd="$cmd --eval-modes $EVAL_MODES"
    cmd="$cmd --output-dir $OUTPUT_DIR/results"
    
    # Add overrides if specified
    [ -n "$OVERRIDE_N_COLLECT" ] && cmd="$cmd --n-collect $OVERRIDE_N_COLLECT"
    [ -n "$OVERRIDE_MAX_STEPS" ] && cmd="$cmd --max-steps $OVERRIDE_MAX_STEPS"
    [ -n "$OVERRIDE_MAX_STEPS_EVAL" ] && cmd="$cmd --max-steps-eval $OVERRIDE_MAX_STEPS_EVAL"
    [ -n "$OVERRIDE_BATCH_SIZE" ] && cmd="$cmd --batch-size $OVERRIDE_BATCH_SIZE"
    
    echo "$cmd"
}

# Generate all combinations
total_configs=0
for lr in "${LR_ARRAY[@]}"; do
    for heads in "${HEAD_ARRAY[@]}"; do
        for attn_drop in "${ATTN_DROP_ARRAY[@]}"; do
            for dropout in "${DROPOUT_ARRAY[@]}"; do
                for gnn_rounds in "${GNN_ROUNDS_ARRAY[@]}"; do
                    for n_obs in "${N_OBS_ARRAY[@]}"; do
                        for n_eval in "${N_EVAL_ARRAY[@]}"; do
                            cmd=$(build_command "$lr" "$heads" "$attn_drop" "$dropout" "$gnn_rounds" "$n_obs" "$n_eval")
                            
                            # Create log filename
                            log_file="$OUTPUT_DIR/logs/${DOMAIN}_${TRAINING_TYPE}_lr${lr}_h${heads}_ad${attn_drop}_d${dropout}_gnn${gnn_rounds}_nobs${n_obs}_neval${n_eval}_${TIMESTAMP}.log"
                            
                            # Add command with logging
                            echo "$cmd > $log_file 2>&1" >> "$COMMANDS_FILE"
                            total_configs=$((total_configs + 1))
                            
                            # For single run mode, only generate one command
                            if [ "$SINGLE_RUN" = true ]; then
                                break 7
                            fi
                        done
                    done
                done
            done
        done
    done
done

echo "Total configurations to run: $total_configs"
echo ""

# Execute commands
if [ "$DRY_RUN" = true ]; then
    echo "DRY RUN - Commands to be executed:"
    echo "-"
    cat "$COMMANDS_FILE"
else
    echo "Starting execution..."
    echo ""
    
    if [ "$PARALLEL_JOBS" -gt 1 ]; then
        # Parallel execution
        echo "Running $PARALLEL_JOBS parallel jobs..."
        cat "$COMMANDS_FILE" | xargs -I {} -P "$PARALLEL_JOBS" bash -c "{}"
    else
        # Sequential execution
        echo "Running sequentially..."
        while IFS= read -r cmd; do
            echo "Executing: ${cmd%%>*}"
            eval "$cmd"
        done < "$COMMANDS_FILE"
    fi
    
    echo ""
    echo "=" 
    echo "Sweep completed!"
    echo "Results saved in: $OUTPUT_DIR"
    echo "=" 
fi

# Generate summary script
SUMMARY_SCRIPT="$OUTPUT_DIR/generate_summary.jl"
cat > "$SUMMARY_SCRIPT" << 'EOF'
using CSV
using DataFrames
using Statistics

# Read all result CSV files
result_files = filter(x -> endswith(x, ".csv"), readdir("results", join=true))

if !isempty(result_files)
    all_results = DataFrame[]
    for file in result_files
        push!(all_results, CSV.read(file, DataFrame))
    end
    
    combined = vcat(all_results...)
    
    # Generate summary statistics
    summary = combine(
        groupby(combined, [:training, :eval_mode]),
        :mean_return => mean => :avg_return,
        :mean_return => std => :std_return,
        :mean_accuracy => mean => :avg_accuracy
    )
    
    CSV.write("summary_all_runs.csv", summary)
    println("Summary saved to summary_all_runs.csv")
    println(summary)
else
    println("No result files found")
end
EOF

echo ""
echo "To generate summary statistics, run:"
echo "  cd $OUTPUT_DIR && julia generate_summary.jl"