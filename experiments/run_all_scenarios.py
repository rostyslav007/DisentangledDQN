"""
Run all three scenarios sequentially and compare results.
"""

import sys
import os
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.train_scenario import ScenarioTrainer


def run_all_scenarios(save_dir="results"):
    """Run all three experimental scenarios."""
    # Config paths
    config_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'configs')
    configs = [
        ('Scenario 1: Vanilla DQN', os.path.join(config_dir, 'scenario1_vanilla.yaml')),
        ('Scenario 2: Intrinsic Motivation', os.path.join(config_dir, 'scenario2_intrinsic.yaml')),
        ('Scenario 3: Disentangled DQN', os.path.join(config_dir, 'scenario3_disentangled.yaml'))
    ]

    results = {}

    # Run each scenario
    for name, config_path in configs:
        print(f"\n{'#' * 70}")
        print(f"# Running {name}")
        print(f"{'#' * 70}\n")

        trainer = ScenarioTrainer(config_path, save_dir)
        trainer.train()

        # Store results for comparison
        results[name] = {
            'rewards': trainer.episode_rewards,
            'lengths': trainer.episode_lengths,
            'intrinsic_rewards': trainer.episode_intrinsic_rewards,
            'success_rate': trainer.success_count / len(trainer.episode_rewards),
            'config': trainer.config
        }

    # Create comparison plots
    create_comparison_plots(results, save_dir)

    print(f"\n{'=' * 70}")
    print("All scenarios completed!")
    print(f"Results saved to: {save_dir}")
    print(f"{'=' * 70}\n")

    # Print summary
    print_summary(results)


def create_comparison_plots(results, save_dir):
    """Create comparison plots for all scenarios."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    colors = ['blue', 'orange', 'green']
    window = 100

    for (name, data), color in zip(results.items(), colors):
        rewards = data['rewards']
        lengths = data['lengths']

        # Smoothed rewards
        if len(rewards) > window:
            smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(smoothed_rewards, label=name, color=color, linewidth=2)

        # Smoothed lengths
        if len(lengths) > window:
            smoothed_lengths = np.convolve(lengths, np.ones(window)/window, mode='valid')
            axes[0, 1].plot(smoothed_lengths, label=name, color=color, linewidth=2)

        # Success rate over time
        success_rate = []
        for i in range(len(rewards)):
            start = max(0, i - window)
            successes = sum(1 for r in rewards[start:i+1] if r > 0)
            success_rate.append(successes / (i - start + 1))
        axes[1, 0].plot(success_rate, label=name, color=color, linewidth=2)

        # Final success rates (bar chart)
        axes[1, 1].bar(name.split(':')[0], data['success_rate'], color=color, alpha=0.7)

    # Configure plots
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title(f'Episode Rewards (smoothed, window={window})')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Episode Length')
    axes[0, 1].set_title(f'Episode Lengths (smoothed, window={window})')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Success Rate')
    axes[1, 0].set_title(f'Success Rate Over Time (rolling {window} ep)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_ylabel('Final Success Rate')
    axes[1, 1].set_title('Final Success Rate Comparison')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    comparison_path = os.path.join(save_dir, 'scenario_comparison.png')
    plt.savefig(comparison_path, dpi=150)
    plt.close()
    print(f"\nComparison plots saved: {comparison_path}")


def print_summary(results):
    """Print summary statistics for all scenarios."""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)

    for name, data in results.items():
        print(f"\n{name}")
        print("-" * 70)
        print(f"  Final Success Rate:     {data['success_rate']:.2%}")
        print(f"  Avg Reward (last 100):  {np.mean(data['rewards'][-100:]):.3f}")
        print(f"  Avg Length (last 100):  {np.mean(data['lengths'][-100:]):.1f}")
        print(f"  Max Reward:             {np.max(data['rewards']):.3f}")
        print(f"  Total Episodes:         {len(data['rewards'])}")

    print("\n" + "=" * 70)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Run all three scenarios')
    parser.add_argument('--save_dir', type=str, default='results',
                       help='Directory to save results')
    args = parser.parse_args()

    run_all_scenarios(args.save_dir)


if __name__ == '__main__':
    main()
