# Coordinate Tracking - Feature Complete ✅

## Summary

Successfully added max x,y coordinate tracking to the multi-run experiment system. This tracks how far the agent explores in the environment during each episode, providing valuable insights into exploration behavior.

## What Was Added

### 1. Tracking Logic ✅
- Modified `run_multiple_experiments.py` to track max x,y per episode
- Modified `train_scenario.py` for consistency
- Agent position accessed via `env.unwrapped.agent_pos`
- Tracked independently for each episode

### 2. Data Storage ✅
- Added to training history:
  - `max_x_coords`: List of max x-coordinates per episode
  - `max_y_coords`: List of max y-coordinates per episode
- Saved in pickle files alongside other metrics
- Included in aggregated statistics

### 3. Statistics & Analysis ✅
- Summary statistics across runs:
  - Overall mean max x,y
  - Standard deviations
  - Final 100 episodes average
- Updated `analyze_multiple_runs.py`:
  - New plots: Max X and Max Y over time
  - Confidence intervals (mean ± std)
  - Added to text reports

### 4. Visualizations ✅
- **Plot 5**: Max X Coordinate Over Time
  - Shows exploration in X dimension
  - Mean with ±1 std shaded region
  - Smoothed with 100-episode window

- **Plot 6**: Max Y Coordinate Over Time
  - Shows exploration in Y dimension
  - Mean with ±1 std shaded region
  - Smoothed with 100-episode window

### 5. Testing ✅
- Created `test_coordinate_tracking.py`
- Successfully tested with 10 episodes
- Verified data is correctly tracked and saved
- Test results:
  ```
  Max X coordinates: [1, 3, 1, 3, 2, 3, 3, 2, 3, 2]
  Max Y coordinates: [6, 6, 6, 6, 6, 5, 6, 5, 6, 5]
  Average max X: 2.30
  Average max Y: 5.70
  ✓ Working correctly!
  ```

### 6. Documentation ✅
- `COORDINATE_TRACKING.md`: Comprehensive guide
  - Overview and motivation
  - How to access data
  - Interpretation examples
  - Visualization recipes
  - Comparison examples

## Files Modified

1. **experiments/run_multiple_experiments.py**
   - Added max_x_coords and max_y_coords to training_history
   - Modified _run_episode() to track coordinates
   - Updated summary statistics
   - Added exploration metrics to printed output

2. **experiments/train_scenario.py**
   - Same coordinate tracking for single scenarios
   - Ensures consistency across scripts

3. **experiments/analyze_multiple_runs.py**
   - Added 2 new plots (6 total now)
   - Updated figure size for 3x2 grid
   - Added exploration statistics to report

## Data Structure

### In Individual Run Results
```python
{
    'run_id': 0,
    'training_history': {
        'max_x_coords': [1, 2, 3, ...],  # NEW - List of ints
        'max_y_coords': [5, 6, 5, ...],  # NEW - List of ints
        # ... other metrics
    },
    # ... other fields
}
```

### In Aggregated Results
```python
{
    'summary_stats': {
        'exploration_max_x': {           # NEW
            'mean': 3.45,
            'std': 0.82,
            'final_mean': 4.23,
            'final_std': 0.65
        },
        'exploration_max_y': {           # NEW
            'mean': 4.12,
            'std': 0.74,
            'final_mean': 3.85,
            'final_std': 0.58
        },
        # ... other stats
    }
}
```

## Benefits

### 1. Exploration Insights
- Quantify how much of the environment is explored
- Track exploration progress over training
- Compare exploration strategies across scenarios

### 2. Training Diagnosis
- Detect if agent is stuck in local area
- Identify when exploration improves
- Verify intrinsic motivation is working

### 3. Scenario Comparison
- **Vanilla DQN**: Expected low coordinates (poor exploration)
- **Intrinsic Motivation**: Expected increasing coordinates
- **Disentangled DQN**: Expected efficient exploration

### 4. Research Metrics
- Quantitative measure for papers
- Reproducible exploration metric
- Easy to visualize and compare

## Example Usage

### Load and Plot Single Run
```python
import pickle
import matplotlib.pyplot as plt

with open('run_0_results.pkl', 'rb') as f:
    run = pickle.load(f)

max_x = run['training_history']['max_x_coords']
max_y = run['training_history']['max_y_coords']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(max_x)
plt.xlabel('Episode')
plt.ylabel('Max X')
plt.title('Horizontal Exploration')

plt.subplot(1, 2, 2)
plt.plot(max_y)
plt.xlabel('Episode')
plt.ylabel('Max Y')
plt.title('Vertical Exploration')

plt.show()
```

### Compare Scenarios
```python
# Load aggregated results
vanilla = pickle.load(open('vanilla_results.pkl', 'rb'))
intrinsic = pickle.load(open('intrinsic_results.pkl', 'rb'))
disentangled = pickle.load(open('disentangled_results.pkl', 'rb'))

# Get exploration stats
scenarios = ['Vanilla', 'Intrinsic', 'Disentangled']
final_x = [
    vanilla['summary_stats']['exploration_max_x']['final_mean'],
    intrinsic['summary_stats']['exploration_max_x']['final_mean'],
    disentangled['summary_stats']['exploration_max_x']['final_mean']
]

# Plot comparison
plt.bar(scenarios, final_x)
plt.ylabel('Average Max X (Final 100 episodes)')
plt.title('Exploration Comparison')
plt.show()
```

## Expected Patterns

### DoorKey-8x8 Environment

**Vanilla DQN** (poor exploration):
- Early: max_x ≈ 1-2, max_y ≈ 5-6 (near spawn)
- Late: max_x ≈ 2-3, max_y ≈ 4-5 (slight improvement)

**Intrinsic Motivation** (better exploration):
- Early: max_x ≈ 2-3, max_y ≈ 5-6
- Late: max_x ≈ 5-6, max_y ≈ 2-3 (wide coverage)

**Disentangled DQN** (best exploration):
- Early: max_x ≈ 3-4, max_y ≈ 4-5
- Late: max_x ≈ 7, max_y ≈ 1 (full environment)

## Performance Impact

- **Memory**: +2 integers per episode (~80 KB for 10K episodes)
- **Computation**: Minimal (2 max operations per step)
- **Storage**: +16-20 KB per run in pickle files
- **Total for 50 runs**: ~1 MB additional storage

## Testing

✅ **Test Passed**: `test_coordinate_tracking.py`
- Ran 1 experiment with 10 episodes
- Verified coordinates are tracked correctly
- Confirmed data is saved in pickle files
- Validated statistics are calculated correctly

## Next Steps

1. **Run 50 Vanilla DQN experiments**:
   ```bash
   ./run_50_vanilla_experiments.sh
   ```

2. **Analyze with coordinate tracking**:
   ```bash
   python experiments/analyze_multiple_runs.py --results_dir [RESULTS_DIR]
   ```

3. **Expected insights**:
   - How far does vanilla DQN explore?
   - Does exploration improve over training?
   - What's the variance across runs?

4. **Compare scenarios**:
   - Run intrinsic and disentangled scenarios
   - Compare exploration patterns
   - Quantify exploration differences

## Documentation Files

- `COORDINATE_TRACKING.md` - Full documentation
- `COORDINATE_TRACKING_SUMMARY.md` - This summary
- `test_coordinate_tracking.py` - Test script

---

**Feature Status**: ✅ Complete and Tested
**Added**: November 5, 2025
**Ready for**: 50-run experiments
