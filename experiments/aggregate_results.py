"""
Aggregate results from multiple independent runs.
"""

import os
import pickle
import argparse
import numpy as np


def aggregate_results(results_dir, num_runs):
    """Aggregate results from all runs."""

    print(f"\n{'=' * 70}")
    print(f"Aggregating results from {num_runs} runs")
    print(f"Directory: {results_dir}")
    print(f"{'=' * 70}\n")

    # Load all results
    all_results = []
    for run_id in range(num_runs):
        result_file = os.path.join(results_dir, f'run_{run_id}_results.pkl')
        if os.path.exists(result_file):
            with open(result_file, 'rb') as f:
                results = pickle.load(f)
                all_results.append(results)
                print(f"Loaded run {run_id}")
        else:
            print(f"Warning: Missing results for run {run_id}")

    if not all_results:
        print("Error: No results found!")
        return

    # Calculate summary statistics
    summary_stats = calculate_summary_stats(all_results)

    # Get scenario name and config from first run
    scenario_name = all_results[0]['config'].get('scenario_name', 'Unknown')
    config = all_results[0]['config']

    # Create aggregated results
    aggregated = {
        'num_runs': len(all_results),
        'scenario_name': scenario_name,
        'config': config,
        'all_runs': all_results,
        'summary_stats': summary_stats
    }

    # Save aggregated results
    output_file = os.path.join(results_dir, 'aggregated_results.pkl')
    with open(output_file, 'wb') as f:
        pickle.dump(aggregated, f)

    print(f"\nAggregated results saved: {output_file}")

    # Print summary
    print_summary(summary_stats)


def calculate_summary_stats(all_results):
    """Calculate summary statistics across all runs."""
    training_success_rates = [r['training_success_rate'] for r in all_results]
    eval_success_rates = [r['eval_success_rate'] for r in all_results]
    eval_mean_rewards = [r['eval_mean_reward'] for r in all_results]

    # Calculate exploration metrics
    avg_max_x = [np.mean(r['training_history']['max_x_coords']) for r in all_results]
    avg_max_y = [np.mean(r['training_history']['max_y_coords']) for r in all_results]
    final_max_x = [np.mean(r['training_history']['max_x_coords'][-100:]) for r in all_results]
    final_max_y = [np.mean(r['training_history']['max_y_coords'][-100:]) for r in all_results]

    return {
        'training_success_rate': {
            'mean': np.mean(training_success_rates),
            'std': np.std(training_success_rates),
            'min': np.min(training_success_rates),
            'max': np.max(training_success_rates)
        },
        'eval_success_rate': {
            'mean': np.mean(eval_success_rates),
            'std': np.std(eval_success_rates),
            'min': np.min(eval_success_rates),
            'max': np.max(eval_success_rates)
        },
        'eval_mean_reward': {
            'mean': np.mean(eval_mean_rewards),
            'std': np.std(eval_mean_rewards),
            'min': np.min(eval_mean_rewards),
            'max': np.max(eval_mean_rewards)
        },
        'exploration_max_x': {
            'mean': np.mean(avg_max_x),
            'std': np.std(avg_max_x),
            'final_mean': np.mean(final_max_x),
            'final_std': np.std(final_max_x)
        },
        'exploration_max_y': {
            'mean': np.mean(avg_max_y),
            'std': np.std(avg_max_y),
            'final_mean': np.mean(final_max_y),
            'final_std': np.std(final_max_y)
        }
    }


def print_summary(stats):
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    print("\nTraining Success Rate:")
    print(f"  Mean: {stats['training_success_rate']['mean']:.2%} "
          f"± {stats['training_success_rate']['std']:.2%}")
    print(f"  Range: [{stats['training_success_rate']['min']:.2%}, "
          f"{stats['training_success_rate']['max']:.2%}]")

    print("\nEvaluation Success Rate:")
    print(f"  Mean: {stats['eval_success_rate']['mean']:.2%} "
          f"± {stats['eval_success_rate']['std']:.2%}")
    print(f"  Range: [{stats['eval_success_rate']['min']:.2%}, "
          f"{stats['eval_success_rate']['max']:.2%}]")

    print("\nEvaluation Mean Reward:")
    print(f"  Mean: {stats['eval_mean_reward']['mean']:.3f} "
          f"± {stats['eval_mean_reward']['std']:.3f}")
    print(f"  Range: [{stats['eval_mean_reward']['min']:.3f}, "
          f"{stats['eval_mean_reward']['max']:.3f}]")

    print("\nExploration (Avg Max X Coordinate):")
    print(f"  Overall Mean: {stats['exploration_max_x']['mean']:.2f} "
          f"± {stats['exploration_max_x']['std']:.2f}")
    print(f"  Final 100 Episodes: {stats['exploration_max_x']['final_mean']:.2f} "
          f"± {stats['exploration_max_x']['final_std']:.2f}")

    print("\nExploration (Avg Max Y Coordinate):")
    print(f"  Overall Mean: {stats['exploration_max_y']['mean']:.2f} "
          f"± {stats['exploration_max_y']['std']:.2f}")
    print(f"  Final 100 Episodes: {stats['exploration_max_y']['final_mean']:.2f} "
          f"± {stats['exploration_max_y']['final_std']:.2f}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description='Aggregate results from multiple runs')
    parser.add_argument('--results_dir', type=str, required=True,
                       help='Directory containing result files')
    parser.add_argument('--num_runs', type=int, required=True,
                       help='Expected number of runs')

    args = parser.parse_args()

    aggregate_results(args.results_dir, args.num_runs)


if __name__ == '__main__':
    main()
