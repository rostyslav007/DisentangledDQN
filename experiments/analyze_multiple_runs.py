"""
Analyze and visualize results from multiple experimental runs.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from glob import glob


def load_results(results_dir):
    """Load all run results from directory."""
    # Load aggregated results
    agg_path = os.path.join(results_dir, 'aggregated_results.pkl')
    if os.path.exists(agg_path):
        with open(agg_path, 'rb') as f:
            aggregated = pickle.load(f)
        return aggregated
    else:
        # Load individual runs if aggregated not found
        run_files = sorted(glob(os.path.join(results_dir, 'run_*_results.pkl')))
        all_runs = []
        for run_file in run_files:
            with open(run_file, 'rb') as f:
                all_runs.append(pickle.load(f))
        return {'all_runs': all_runs}


def plot_learning_curves(results, save_path=None):
    """Plot learning curves with confidence intervals."""
    all_runs = results['all_runs']
    num_runs = len(all_runs)

    # Find minimum length across all runs
    min_length = min(len(run['training_history']['episode_rewards']) for run in all_runs)

    # Collect all learning curves
    all_rewards = np.array([
        run['training_history']['episode_rewards'][:min_length]
        for run in all_runs
    ])

    all_lengths = np.array([
        run['training_history']['episode_lengths'][:min_length]
        for run in all_runs
    ])

    # Calculate statistics
    episodes = np.arange(min_length)
    mean_rewards = np.mean(all_rewards, axis=0)
    std_rewards = np.std(all_rewards, axis=0)
    mean_lengths = np.mean(all_lengths, axis=0)
    std_lengths = np.std(all_lengths, axis=0)

    # Smooth the curves
    window = 100
    if min_length > window:
        smooth_mean_rewards = np.convolve(mean_rewards, np.ones(window)/window, mode='valid')
        smooth_std_rewards = np.convolve(std_rewards, np.ones(window)/window, mode='valid')
        smooth_mean_lengths = np.convolve(mean_lengths, np.ones(window)/window, mode='valid')
        smooth_std_lengths = np.convolve(std_lengths, np.ones(window)/window, mode='valid')
        smooth_episodes = episodes[:len(smooth_mean_rewards)]
    else:
        smooth_episodes = episodes
        smooth_mean_rewards = mean_rewards
        smooth_std_rewards = std_rewards
        smooth_mean_lengths = mean_lengths
        smooth_std_lengths = std_lengths

    # Create plots
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))

    # Plot 1: Episode Rewards
    axes[0, 0].plot(smooth_episodes, smooth_mean_rewards, linewidth=2, label='Mean')
    axes[0, 0].fill_between(smooth_episodes,
                            smooth_mean_rewards - smooth_std_rewards,
                            smooth_mean_rewards + smooth_std_rewards,
                            alpha=0.3, label='±1 Std')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title(f'Episode Rewards (n={num_runs} runs, smoothed)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Episode Lengths
    axes[0, 1].plot(smooth_episodes, smooth_mean_lengths, linewidth=2, label='Mean')
    axes[0, 1].fill_between(smooth_episodes,
                            smooth_mean_lengths - smooth_std_lengths,
                            smooth_mean_lengths + smooth_std_lengths,
                            alpha=0.3, label='±1 Std')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Episode Length')
    axes[0, 1].set_title(f'Episode Lengths (n={num_runs} runs, smoothed)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Success Rate Over Time
    success_rates = []
    for i in range(window, min_length):
        window_rewards = all_rewards[:, i-window:i]
        success_rate = np.mean(window_rewards > 0, axis=(0, 1))
        success_rates.append(success_rate)

    if len(success_rates) > 0:
        axes[1, 0].plot(episodes[window:], success_rates, linewidth=2)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Success Rate')
        axes[1, 0].set_title(f'Success Rate Over Time (rolling {window} episodes)')
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Distribution of Final Performance
    final_rewards = [run['training_history']['episode_rewards'][-100:] for run in all_runs]
    final_mean_rewards = [np.mean(rewards) for rewards in final_rewards]

    axes[1, 1].hist(final_mean_rewards, bins=20, alpha=0.7, edgecolor='black')
    axes[1, 1].axvline(np.mean(final_mean_rewards), color='red', linestyle='--',
                      linewidth=2, label=f'Mean: {np.mean(final_mean_rewards):.3f}')
    axes[1, 1].set_xlabel('Mean Reward (last 100 episodes)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution of Final Training Performance')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    # Plot 5: Max X Coordinate Over Time (Exploration)
    all_max_x = np.array([
        run['training_history']['max_x_coords'][:min_length]
        for run in all_runs
    ])
    mean_max_x = np.mean(all_max_x, axis=0)
    std_max_x = np.std(all_max_x, axis=0)

    if min_length > window:
        smooth_mean_x = np.convolve(mean_max_x, np.ones(window)/window, mode='valid')
        smooth_std_x = np.convolve(std_max_x, np.ones(window)/window, mode='valid')
        smooth_eps_x = smooth_episodes
    else:
        smooth_mean_x = mean_max_x
        smooth_std_x = std_max_x
        smooth_eps_x = episodes

    axes[2, 0].plot(smooth_eps_x, smooth_mean_x, linewidth=2, label='Mean')
    axes[2, 0].fill_between(smooth_eps_x,
                            smooth_mean_x - smooth_std_x,
                            smooth_mean_x + smooth_std_x,
                            alpha=0.3, label='±1 Std')
    axes[2, 0].set_xlabel('Episode')
    axes[2, 0].set_ylabel('Max X Coordinate')
    axes[2, 0].set_title(f'Exploration: Max X Coordinate Reached (n={num_runs} runs)')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    # Plot 6: Max Y Coordinate Over Time (Exploration)
    all_max_y = np.array([
        run['training_history']['max_y_coords'][:min_length]
        for run in all_runs
    ])
    mean_max_y = np.mean(all_max_y, axis=0)
    std_max_y = np.std(all_max_y, axis=0)

    if min_length > window:
        smooth_mean_y = np.convolve(mean_max_y, np.ones(window)/window, mode='valid')
        smooth_std_y = np.convolve(std_max_y, np.ones(window)/window, mode='valid')
    else:
        smooth_mean_y = mean_max_y
        smooth_std_y = std_max_y

    axes[2, 1].plot(smooth_eps_x, smooth_mean_y, linewidth=2, label='Mean', color='green')
    axes[2, 1].fill_between(smooth_eps_x,
                            smooth_mean_y - smooth_std_y,
                            smooth_mean_y + smooth_std_y,
                            alpha=0.3, label='±1 Std', color='green')
    axes[2, 1].set_xlabel('Episode')
    axes[2, 1].set_ylabel('Max Y Coordinate')
    axes[2, 1].set_title(f'Exploration: Max Y Coordinate Reached (n={num_runs} runs)')
    axes[2, 1].legend()
    axes[2, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Learning curves saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_evaluation_results(results, save_path=None):
    """Plot evaluation results distribution."""
    all_runs = results['all_runs']
    num_runs = len(all_runs)

    # Extract evaluation metrics
    eval_success_rates = [run['eval_success_rate'] for run in all_runs]
    eval_mean_rewards = [run['eval_mean_reward'] for run in all_runs]
    eval_mean_lengths = [run['eval_results']['mean_length'] for run in all_runs]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Success Rate Distribution
    axes[0].hist(eval_success_rates, bins=20, alpha=0.7, edgecolor='black')
    axes[0].axvline(np.mean(eval_success_rates), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(eval_success_rates):.2%}')
    axes[0].set_xlabel('Success Rate')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'Evaluation Success Rate Distribution (n={num_runs})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # Plot 2: Mean Reward Distribution
    axes[1].hist(eval_mean_rewards, bins=20, alpha=0.7, edgecolor='black', color='green')
    axes[1].axvline(np.mean(eval_mean_rewards), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(eval_mean_rewards):.3f}')
    axes[1].set_xlabel('Mean Reward')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'Evaluation Mean Reward Distribution (n={num_runs})')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    # Plot 3: Mean Length Distribution
    axes[2].hist(eval_mean_lengths, bins=20, alpha=0.7, edgecolor='black', color='orange')
    axes[2].axvline(np.mean(eval_mean_lengths), color='red', linestyle='--',
                   linewidth=2, label=f'Mean: {np.mean(eval_mean_lengths):.1f}')
    axes[2].set_xlabel('Mean Episode Length')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title(f'Evaluation Mean Length Distribution (n={num_runs})')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Evaluation results saved: {save_path}")
    else:
        plt.show()

    plt.close()


def generate_report(results, save_path=None):
    """Generate a text report of the results."""
    all_runs = results['all_runs']
    num_runs = len(all_runs)

    # Calculate statistics
    training_success_rates = [run['training_success_rate'] for run in all_runs]
    eval_success_rates = [run['eval_success_rate'] for run in all_runs]
    eval_mean_rewards = [run['eval_mean_reward'] for run in all_runs]

    # Exploration statistics
    avg_max_x = [np.mean(run['training_history']['max_x_coords']) for run in all_runs]
    avg_max_y = [np.mean(run['training_history']['max_y_coords']) for run in all_runs]
    final_max_x = [np.mean(run['training_history']['max_x_coords'][-100:]) for run in all_runs]
    final_max_y = [np.mean(run['training_history']['max_y_coords'][-100:]) for run in all_runs]

    report = []
    report.append("=" * 80)
    report.append(f"MULTI-RUN EXPERIMENT REPORT")
    report.append("=" * 80)
    report.append(f"\nScenario: {results.get('scenario_name', 'Unknown')}")
    report.append(f"Number of runs: {num_runs}")
    report.append(f"\n{'-' * 80}")

    report.append("\nTRAINING RESULTS:")
    report.append(f"  Success Rate:")
    report.append(f"    Mean:   {np.mean(training_success_rates):.4f} ({np.mean(training_success_rates)*100:.2f}%)")
    report.append(f"    Std:    {np.std(training_success_rates):.4f}")
    report.append(f"    Min:    {np.min(training_success_rates):.4f}")
    report.append(f"    Max:    {np.max(training_success_rates):.4f}")
    report.append(f"    Median: {np.median(training_success_rates):.4f}")

    report.append("\nEVALUATION RESULTS:")
    report.append(f"  Success Rate:")
    report.append(f"    Mean:   {np.mean(eval_success_rates):.4f} ({np.mean(eval_success_rates)*100:.2f}%)")
    report.append(f"    Std:    {np.std(eval_success_rates):.4f}")
    report.append(f"    Min:    {np.min(eval_success_rates):.4f}")
    report.append(f"    Max:    {np.max(eval_success_rates):.4f}")
    report.append(f"    Median: {np.median(eval_success_rates):.4f}")

    report.append(f"\n  Mean Reward:")
    report.append(f"    Mean:   {np.mean(eval_mean_rewards):.4f}")
    report.append(f"    Std:    {np.std(eval_mean_rewards):.4f}")
    report.append(f"    Min:    {np.min(eval_mean_rewards):.4f}")
    report.append(f"    Max:    {np.max(eval_mean_rewards):.4f}")
    report.append(f"    Median: {np.median(eval_mean_rewards):.4f}")

    report.append("\nEXPLORATION STATISTICS:")
    report.append(f"  Average Max X Coordinate:")
    report.append(f"    Overall Mean: {np.mean(avg_max_x):.4f}")
    report.append(f"    Overall Std:  {np.std(avg_max_x):.4f}")
    report.append(f"    Final 100 ep: {np.mean(final_max_x):.4f} ± {np.std(final_max_x):.4f}")

    report.append(f"\n  Average Max Y Coordinate:")
    report.append(f"    Overall Mean: {np.mean(avg_max_y):.4f}")
    report.append(f"    Overall Std:  {np.std(avg_max_y):.4f}")
    report.append(f"    Final 100 ep: {np.mean(final_max_y):.4f} ± {np.std(final_max_y):.4f}")

    report.append(f"\n{'-' * 80}")
    report.append("\nBEST RUN:")
    best_run_idx = np.argmax(eval_success_rates)
    best_run = all_runs[best_run_idx]
    report.append(f"  Run ID: {best_run['run_id']}")
    report.append(f"  Seed: {best_run['seed']}")
    report.append(f"  Training Success Rate: {best_run['training_success_rate']:.2%}")
    report.append(f"  Eval Success Rate: {best_run['eval_success_rate']:.2%}")
    report.append(f"  Eval Mean Reward: {best_run['eval_mean_reward']:.3f}")

    report.append(f"\n{'-' * 80}")
    report.append("\nWORST RUN:")
    worst_run_idx = np.argmin(eval_success_rates)
    worst_run = all_runs[worst_run_idx]
    report.append(f"  Run ID: {worst_run['run_id']}")
    report.append(f"  Seed: {worst_run['seed']}")
    report.append(f"  Training Success Rate: {worst_run['training_success_rate']:.2%}")
    report.append(f"  Eval Success Rate: {worst_run['eval_success_rate']:.2%}")
    report.append(f"  Eval Mean Reward: {worst_run['eval_mean_reward']:.3f}")

    report.append(f"\n{'=' * 80}\n")

    report_text = '\n'.join(report)

    if save_path:
        with open(save_path, 'w') as f:
            f.write(report_text)
        print(f"Report saved: {save_path}")

    print(report_text)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Analyze multiple run results')
    parser.add_argument('--results_dir', type=str, required=True,
                       help='Directory containing results')

    args = parser.parse_args()

    print(f"Loading results from: {args.results_dir}")
    results = load_results(args.results_dir)

    print(f"\nGenerating visualizations and report...")

    # Generate plots
    plot_learning_curves(results, os.path.join(args.results_dir, 'learning_curves.png'))
    plot_evaluation_results(results, os.path.join(args.results_dir, 'evaluation_results.png'))

    # Generate report
    generate_report(results, os.path.join(args.results_dir, 'report.txt'))

    print(f"\nAnalysis complete!")


if __name__ == '__main__':
    main()
