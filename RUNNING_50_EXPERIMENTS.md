# Running 50 Vanilla DQN Experiments

## Quick Start

### Option 1: Use the Shell Script (Recommended)
```bash
./run_50_vanilla_experiments.sh
```

### Option 2: Run Manually
```bash
source venv/bin/activate
python experiments/run_multiple_experiments.py \
    --config configs/scenario1_vanilla.yaml \
    --num_runs 50 \
    --eval_episodes 100 \
    --save_dir multiple_runs
```

## What Will Happen

The script will run **50 independent experiments** of Vanilla DQN, each with a different random seed (1000-1049).

### For Each Run (1-50):

1. **Training Phase** (~10-20 minutes per run):
   - Train agent for 10,000 episodes
   - Track learning history:
     * Episode rewards
     * Episode lengths
     * Training losses
     * Epsilon values
   - Print progress every 500 episodes
   - Save model weights

2. **Evaluation Phase** (~2-5 minutes per run):
   - Test trained agent for 100 episodes
   - Use greedy policy (no exploration)
   - Calculate performance statistics
   - Print progress every 10 episodes

3. **Save Results**:
   - Individual run results: `run_X_results.pkl`
   - Trained model: `run_X_model.pt`

### After All Runs Complete:

- Aggregated results saved to: `aggregated_results.pkl`
- Summary statistics calculated
- Ready for analysis

## Expected Runtime

- **Per run**: ~15-25 minutes (depending on hardware)
- **Total for 50 runs**: ~12-20 hours

**Tip**: Run overnight or in the background!

## Monitoring Progress

The script will print updates like:
```
######################################################################
# Run 1/50 (Seed: 1000)
######################################################################

Training for 10000 episodes...
  Episode 500/10000: Avg Reward = 0.050, Success Rate = 8.00%, Epsilon = 0.950
  Episode 1000/10000: Avg Reward = 0.080, Success Rate = 12.00%, Epsilon = 0.900
  ...

Evaluating trained agent...
  Episodes 1-10: Avg Reward = 0.100
  Episodes 11-20: Avg Reward = 0.150
  ...

Run 1 completed!
  Training Success Rate: 15.23%
  Evaluation Success Rate: 18.00%
  Evaluation Mean Reward: 0.180
  Saved: multiple_runs/Scenario1_VanillaDQN_20250105_180000/run_0_results.pkl
```

## Output Directory Structure

```
multiple_runs/
└── Scenario1_VanillaDQN_YYYYMMDD_HHMMSS/
    ├── config.yaml                    # Configuration used
    │
    ├── run_0_results.pkl              # Complete results from run 0
    ├── run_0_model.pt                 # Trained model from run 0
    │
    ├── run_1_results.pkl              # Complete results from run 1
    ├── run_1_model.pt                 # Trained model from run 1
    │
    ├── ... (run_2 through run_48)
    │
    ├── run_49_results.pkl             # Complete results from run 49
    ├── run_49_model.pt                # Trained model from run 49
    │
    └── aggregated_results.pkl         # Summary statistics from all runs
```

## What's Saved in Each File

### Individual Run Results (`run_X_results.pkl`)

Each pickle file contains a dictionary with:

```python
{
    'run_id': 0,
    'seed': 1000,

    # Complete training history
    'training_history': {
        'episode_rewards': [0.0, 0.0, 1.0, ...],      # 10,000 values
        'episode_lengths': [100, 95, 80, ...],         # 10,000 values
        'episode_intrinsic_rewards': [0.0, ...],       # 10,000 values
        'losses': [0.15, 0.14, ...],                   # ~10,000 values
        'epsilon_history': [1.0, 0.99, ...],           # 10,000 values
        'success_episodes': [42, 156, 289, ...]        # Episodes with reward > 0
    },

    # Training statistics
    'training_success_rate': 0.1523,  # 15.23%
    'final_epsilon': 0.1,

    # Evaluation results
    'eval_results': {
        'episode_rewards': [0.2, 0.0, 0.5, ...],      # 100 values
        'episode_lengths': [45, 100, 30, ...],         # 100 values
        'mean_reward': 0.180,
        'std_reward': 0.25,
        'min_reward': 0.0,
        'max_reward': 1.0,
        'mean_length': 65.3,
        'std_length': 28.5,
        'success_rate': 0.18,                          # 18%
        'num_episodes': 100
    },
    'eval_success_rate': 0.18,
    'eval_mean_reward': 0.180,
    'eval_std_reward': 0.25,

    # Configuration
    'config': {...}  # Full config dictionary
}
```

### Aggregated Results (`aggregated_results.pkl`)

Contains all runs plus summary statistics:

```python
{
    'num_runs': 50,
    'scenario_name': 'Scenario1_VanillaDQN',
    'config': {...},

    'all_runs': [
        run_0_results,
        run_1_results,
        ...,
        run_49_results
    ],

    'summary_stats': {
        'training_success_rate': {
            'mean': 0.152,    # Mean across 50 runs
            'std': 0.034,     # Standard deviation
            'min': 0.089,     # Worst run
            'max': 0.235      # Best run
        },
        'eval_success_rate': {
            'mean': 0.175,
            'std': 0.041,
            'min': 0.08,
            'max': 0.28
        },
        'eval_mean_reward': {
            'mean': 0.182,
            'std': 0.052,
            'min': 0.075,
            'max': 0.315
        }
    }
}
```

## After Completion: Analyze Results

Once all 50 runs complete, analyze the results:

```bash
# Replace YYYYMMDD_HHMMSS with your actual timestamp
python experiments/analyze_multiple_runs.py \
    --results_dir multiple_runs/Scenario1_VanillaDQN_YYYYMMDD_HHMMSS
```

This generates:
1. **learning_curves.png** - Learning curves with mean ± std
2. **evaluation_results.png** - Distribution of final performance
3. **report.txt** - Detailed text report

## Analyzing Results in Python

### Load and Inspect Results

```python
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load aggregated results
with open('multiple_runs/Scenario1_VanillaDQN_YYYYMMDD_HHMMSS/aggregated_results.pkl', 'rb') as f:
    results = pickle.load(f)

# Print summary
stats = results['summary_stats']
print(f"Training Success Rate: {stats['training_success_rate']['mean']:.2%} ± {stats['training_success_rate']['std']:.2%}")
print(f"Eval Success Rate: {stats['eval_success_rate']['mean']:.2%} ± {stats['eval_success_rate']['std']:.2%}")
print(f"Eval Mean Reward: {stats['eval_mean_reward']['mean']:.3f} ± {stats['eval_mean_reward']['std']:.3f}")

# Find best and worst runs
all_runs = results['all_runs']
eval_success_rates = [run['eval_success_rate'] for run in all_runs]

best_idx = np.argmax(eval_success_rates)
worst_idx = np.argmin(eval_success_rates)

print(f"\nBest run: {best_idx}, Success Rate: {eval_success_rates[best_idx]:.2%}")
print(f"Worst run: {worst_idx}, Success Rate: {eval_success_rates[worst_idx]:.2%}")
```

### Plot Learning Curves

```python
# Plot learning curve for a specific run
run_5 = all_runs[5]
rewards = run_5['training_history']['episode_rewards']

plt.figure(figsize=(12, 5))

# Raw rewards
plt.subplot(1, 2, 1)
plt.plot(rewards, alpha=0.3)
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Raw Rewards - Run 5')
plt.grid(True, alpha=0.3)

# Smoothed rewards
plt.subplot(1, 2, 2)
window = 100
smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
plt.plot(smoothed)
plt.xlabel('Episode')
plt.ylabel('Reward (smoothed)')
plt.title(f'Smoothed Rewards - Run 5 (window={window})')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

### Plot All Runs Together

```python
# Plot all 50 learning curves
plt.figure(figsize=(12, 6))

for i, run in enumerate(all_runs):
    rewards = run['training_history']['episode_rewards']
    # Smooth
    window = 100
    smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
    plt.plot(smoothed, alpha=0.2, color='blue')

# Calculate mean curve
min_length = min(len(run['training_history']['episode_rewards']) for run in all_runs)
all_rewards = np.array([run['training_history']['episode_rewards'][:min_length] for run in all_runs])
mean_rewards = np.mean(all_rewards, axis=0)
smoothed_mean = np.convolve(mean_rewards, np.ones(window)/window, mode='valid')

plt.plot(smoothed_mean, color='red', linewidth=3, label='Mean')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Learning Curves - All 50 Runs')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

### Compare Training vs Evaluation

```python
training_sr = [run['training_success_rate'] for run in all_runs]
eval_sr = [run['eval_success_rate'] for run in all_runs]

plt.figure(figsize=(10, 6))
plt.scatter(training_sr, eval_sr, alpha=0.6)
plt.plot([0, 1], [0, 1], 'r--', label='Perfect correlation')
plt.xlabel('Training Success Rate')
plt.ylabel('Evaluation Success Rate')
plt.title('Training vs Evaluation Performance')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.xlim([0, max(max(training_sr), max(eval_sr)) * 1.1])
plt.ylim([0, max(max(training_sr), max(eval_sr)) * 1.1])
plt.show()
```

## Troubleshooting

### Script Interrupted
If the script is interrupted, you can restart it. Runs are independent, so you can:
- Check which runs completed
- Modify the script to start from the last completed run
- Run remaining runs separately

### Out of Disk Space
Each run uses ~1-5 MB. For 50 runs: ~50-250 MB total.

### Taking Too Long
Reduce `num_episodes` in `configs/scenario1_vanilla.yaml`:
```yaml
num_episodes: 5000  # Instead of 10000
```

Or reduce number of runs:
```bash
python experiments/run_multiple_experiments.py \
    --config configs/scenario1_vanilla.yaml \
    --num_runs 20  # Instead of 50
```

## Next Steps

After completing 50 Vanilla DQN runs:

1. **Analyze Results**
   ```bash
   python experiments/analyze_multiple_runs.py --results_dir [YOUR_RESULTS_DIR]
   ```

2. **Run Other Scenarios** (optional)
   ```bash
   # Scenario 2: Intrinsic Motivation
   python experiments/run_multiple_experiments.py \
       --config configs/scenario2_intrinsic.yaml --num_runs 50

   # Scenario 3: Disentangled DQN
   python experiments/run_multiple_experiments.py \
       --config configs/scenario3_disentangled.yaml --num_runs 50
   ```

3. **Compare Scenarios**
   - Load all aggregated results
   - Create comparison plots
   - Statistical significance tests

## Questions?

See `MULTIPLE_RUNS_README.md` for more details!
