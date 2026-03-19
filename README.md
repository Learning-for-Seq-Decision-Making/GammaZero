# GammaZero: Graph Neural Network-based POMDP Solver

## Overview

GammaZero is a framework for training and evaluating Graph Neural Network (GNN) based policies for Partially Observable Markov Decision Processes (POMDPs). It combines Monte Carlo Tree Search (MCTS) with learned value and policy networks to solve complex sequential decision-making problems.

The framework supports multiple training paradigms:
- **Supervised Learning**: Learning from expert demonstrations
- **Self-Play**: Learning through self-improvement
- **Curriculum Learning**: Progressive training on increasingly complex configurations

## Supported Domains

- **LightDark**: A navigation task with partial observability
- **RockSample**: A rover exploration problem with rock sampling
- **LaserTag**: A pursuit-evasion game with partial observability

## Installation

### Prerequisites

- Julia 1.8 or higher
- Python 3.8+ (for baseline comparisons)
- CUDA toolkit (optional, for GPU acceleration)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd gammazero
```

2. Install Julia dependencies:
```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## Usage

### Quick Start

Run with default configuration:
```bash
julia scripts/run_gammazero_curriculum.jl --domain rocksample
```

### Command Line Interface

#### Basic Execution

```bash
julia scripts/run_gammazero_curriculum.jl [options]
```

#### Important Parameters

##### Core Options
- `--domain`: Domain to evaluate (`lightdark`, `rocksample`, `lasertag`)
- `--mode`: Execution mode (`train_test`, `train_only`, `test_only`)
- `--training-type`: Training paradigm (`supervised`, `selfplay`, `curriculum`, `compare_all`)
- `--seed`: Random seed for reproducibility (default: 42)
- `--output-dir`: Directory for saving results (default: `comparison_results`)

##### Training Parameters
- `--n-epochs`: Number of training epochs
- `--batch-size`: Batch size for training
- `--lr`, `--learning-rate`: Learning rate
- `--weight-decay`, `--wd`: Weight decay for regularization
- `--device`: Device to use (`cpu` or `gpu`)

##### GNN Architecture
- `--hidden-dim`: Hidden dimension size
- `--gnn-rounds`: Number of message passing rounds
- `--n-heads`: Number of attention heads
- `--dropout`: Dropout rate
- `--attn-dropout`, `--ad`: Attention dropout rate
- `--num-mlp-layers`: Number of MLP layers
- `--use-global-node`: Whether to use global node (true/false)

##### Data Collection
- `--n-collect`: Number of episodes to collect for training
- `--n-mcts-iterations`: MCTS iterations for data collection
- `--max-steps`: Maximum steps per episode (training)
- `--max-steps-eval`: Maximum steps per episode (evaluation)
- `--exploration-constant`: Exploration constant for MCTS

##### Evaluation
- `--n-eval-episodes`: Number of evaluation episodes
- `--eval-modes`: Evaluation modes (comma-separated: `RAW_POLICY,RAW_VALUE,VALUE_AND_POLICY`)
- `--run-raw-value-n-obs`: Number of observations for raw value evaluation

##### Curriculum Learning
- `--enable-curriculum`: Enable curriculum learning
- `--curriculum-mode`: Curriculum mode (`sequential` or `mixed`)
- `--use-multi-config`: Use multi-configuration training/evaluation

### Hyperparameter Sweeps

The framework includes a bash script for automated hyperparameter sweeps:

```bash
./scripts/run_gammazero_sweep.sh <domain> [options]
```

#### Sweep Options

- `--lr`: Learning rates to sweep (comma-separated)
- `--heads`: Number of attention heads (comma-separated)
- `--attn-drop`: Attention dropout rates (comma-separated)
- `--dropout`: Dropout rates (comma-separated)
- `--gnn-rounds`: GNN rounds (comma-separated)
- `--n-obs`: Raw value n_obs values (comma-separated)
- `--n-eval`: Evaluation episodes (comma-separated)
- `--parallel`: Number of parallel jobs
- `--dry-run`: Print commands without executing

#### Examples

##### Quick Test
Test the setup with minimal configuration:
```bash
./scripts/run_gammazero_sweep.sh rocksample --quick-test
```

##### Single Configuration
Run a single specific configuration:
```bash
./scripts/run_gammazero_sweep.sh lasertag \
    --training-type curriculum \
    --lr 0.0005 \
    --heads 8 \
    --single-run
```

##### Full Hyperparameter Sweep
Run comprehensive sweep with parallel execution:
```bash
./scripts/run_gammazero_sweep.sh rocksample \
    --lr 0.0001,0.0005,0.001 \
    --heads 4,8 \
    --attn-drop 0.1,0.2 \
    --n-obs 5,10,15 \
    --n-eval 10,100,1000 \
    --parallel 4
```

##### Training Only
Train models without evaluation:
```bash
./scripts/run_gammazero_sweep.sh rocksample \
    --mode train_only \
    --lr 0.001 \
    --epochs 100
```

##### Evaluation Only
Evaluate pre-trained models:
```bash
./scripts/run_gammazero_sweep.sh rocksample \
    --mode test_only \
    --n-eval 100,1000 \
    --n-obs 5,10,15
```

### Configuration Hierarchy

The framework uses a 3-tiered configuration system:

1. **Global Defaults**: Base configuration values
2. **Domain-Specific Defaults**: Override global defaults per domain
3. **Command-Line Arguments**: Override all defaults

Priority: Command-line > Domain-specific > Global defaults

### Output Structure

```
output_dir/
├── results/           # Training/evaluation results
│   ├── training_comparison.csv
│   └── summary_stats.csv
├── logs/              # Execution logs
│   └── [domain]_[config]_[timestamp].log
└── generate_summary.jl  # Script to generate summary statistics
```

## Evaluation Modes

### RAW_POLICY
Uses the policy network directly without search:
- Fast inference
- No MCTS overhead
- Tests pure policy learning

### RAW_VALUE
Greedy action selection based on value estimates:
- Uses value network to evaluate actions
- Samples observations to estimate Q-values
- Controlled by `--run-raw-value-n-obs` parameter

### VALUE_AND_POLICY
Combines both value and policy networks with MCTS:
- Full AlphaZero-style approach
- Most computationally expensive
- Generally best performance

## Domain-Specific Notes

### RockSample
- Supports variable grid sizes and rock counts
- Multi-configuration training available
- Default: 15x15 grid with 8 rocks

### LaserTag
- Configurable obstacle layouts
- Option for known/unknown robot position
- Default: 7x11 grid with 8 obstacles

### LightDark
- Variable light location parameter
- Simple domain for testing
- Default: light_loc = 5

## Advanced Usage

### Custom Domain Configuration

Modify domain-specific parameters in `src/training_config.jl`:

```julia
"your_domain" => Dict{Symbol, Any}(
    :custom_param => value,
    :n_epochs => 200,
    :learning_rate => 0.0001,
    # ... other parameters
)
```

### Multi-Configuration Training

Train on multiple domain configurations simultaneously:
```bash
julia scripts/run_gammazero_curriculum.jl \
    --domain rocksample \
    --use-multi-config true \
    --training-type supervised
```

### Comparing Training Methods

Compare all training paradigms:
```bash
julia scripts/run_gammazero_curriculum.jl \
    --domain rocksample \
    --training-type compare_all
```

## Troubleshooting

### Out of Memory Errors
- Reduce `--batch-size`
- Reduce `--n-eval-episodes`
- Use CPU instead of GPU with `--device cpu`

### Slow Training
- Decrease `--gnn-rounds`
- Reduce `--hidden-dim`
- Use fewer `--n-mcts-iterations`

### Poor Performance
- Increase `--n-epochs`
- Try different `--lr` values
- Increase `--n-collect` for more training data
- Experiment with `--attn-dropout` rates

## Citation

If you use this code in your research, please cite:
```
```

## License