#!/bin/bash

# Script to run 50 experiments of Vanilla DQN
# Each run has a different random seed and results are saved

echo "=========================================="
echo "Running 50 Vanilla DQN Experiments"
echo "=========================================="
echo ""

# Activate virtual environment
source venv/bin/activate

# Run experiments
python experiments/run_multiple_experiments.py \
    --config configs/scenario1_vanilla.yaml \
    --num_runs 50 \
    --eval_episodes 100 \
    --save_dir multiple_runs

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
