#!/bin/bash
# Run 20 vanilla DQN experiments in parallel batches of 4
# Each experiment runs with a different seed

# Activate virtual environment
source venv/bin/activate

# Configuration
CONFIG="configs/scenario1_vanilla_fast.yaml"
TOTAL_RUNS=20
PARALLEL_JOBS=4
SAVE_DIR="vanilla_20runs"
EVAL_EPISODES=100

# Create save directory
mkdir -p "$SAVE_DIR"

echo "======================================================================="
echo "Running 20 Vanilla DQN experiments in batches of 4"
echo "Config: $CONFIG"
echo "Save directory: $SAVE_DIR"
echo "======================================================================="
echo ""

# Run experiments in batches
for ((batch_start=0; batch_start<TOTAL_RUNS; batch_start+=PARALLEL_JOBS)); do
    batch_end=$((batch_start + PARALLEL_JOBS - 1))
    if [ $batch_end -ge $TOTAL_RUNS ]; then
        batch_end=$((TOTAL_RUNS - 1))
    fi

    echo "Starting batch: runs $batch_start to $batch_end"

    # Start parallel jobs
    for ((run_id=batch_start; run_id<=batch_end; run_id++)); do
        seed=$((run_id + 1000))
        echo "  Starting run $run_id (seed $seed) in background..."

        # Run experiment in background, save output to log file
        python experiments/run_single_experiment.py \
            --config "$CONFIG" \
            --run_id $run_id \
            --seed $seed \
            --eval_episodes $EVAL_EPISODES \
            --save_dir "$SAVE_DIR" \
            > "$SAVE_DIR/run_${run_id}.log" 2>&1 &
    done

    # Wait for all jobs in this batch to complete
    echo "  Waiting for batch to complete..."
    wait
    echo "  Batch complete!"
    echo ""
done

echo "======================================================================="
echo "All 20 experiments completed!"
echo "Results saved to: $SAVE_DIR"
echo "======================================================================="
echo ""

# Aggregate results
echo "Aggregating results..."
python experiments/aggregate_results.py --results_dir "$SAVE_DIR" --num_runs $TOTAL_RUNS

echo "Done! Run analysis with:"
echo "  python experiments/analyze_multiple_runs.py --results_dir $SAVE_DIR"
