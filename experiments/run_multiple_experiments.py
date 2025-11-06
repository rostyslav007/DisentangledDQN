"""
Run multiple experiments with the same configuration but different seeds.
Saves learning history and evaluation results for each run.
"""

import sys
import os
import yaml
import torch
import pickle
import numpy as np
import gymnasium as gym
from datetime import datetime
from collections import deque

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import VanillaDQNAgent, IntrinsicDQNAgent, DisentangledDQNAgent
from preprocessing import process_image
from experiments.evaluate_agent import evaluate_agent


class MultiRunExperiment:
    """Run multiple experiments with different seeds."""

    def __init__(self, config_path, num_runs=50, save_dir="multiple_runs"):
        """
        Args:
            config_path: Path to YAML config file
            num_runs: Number of independent runs
            save_dir: Directory to save results
        """
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.num_runs = num_runs
        self.scenario_name = self.config.get('scenario_name', 'Unknown')

        # Create timestamped save directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.save_dir = os.path.join(save_dir, f"{self.scenario_name}_{timestamp}")
        os.makedirs(self.save_dir, exist_ok=True)

        # Save config
        config_save_path = os.path.join(self.save_dir, 'config.yaml')
        with open(config_save_path, 'w') as f:
            yaml.dump(self.config, f)

        print(f"\n{'=' * 70}")
        print(f"Multi-Run Experiment: {self.scenario_name}")
        print(f"Number of runs: {num_runs}")
        print(f"Save directory: {self.save_dir}")
        print(f"{'=' * 70}\n")

    def run_all_experiments(self, eval_episodes=100):
        """
        Run all experiments.

        Args:
            eval_episodes: Number of episodes for post-training evaluation
        """
        all_results = []

        for run in range(self.num_runs):
            seed = run + 1000  # Start from 1000 to avoid low seeds
            print(f"\n{'#' * 70}")
            print(f"# Run {run + 1}/{self.num_runs} (Seed: {seed})")
            print(f"{'#' * 70}\n")

            # Run single experiment
            run_results = self._run_single_experiment(run, seed, eval_episodes)

            # Save individual run results
            self._save_run_results(run, run_results)

            all_results.append(run_results)

            # Print progress
            print(f"\nRun {run + 1} completed!")
            print(f"  Training Success Rate: {run_results['training_success_rate']:.2%}")
            print(f"  Evaluation Success Rate: {run_results['eval_success_rate']:.2%}")
            print(f"  Evaluation Mean Reward: {run_results['eval_mean_reward']:.3f}")

        # Save aggregated results
        self._save_aggregated_results(all_results)

        print(f"\n{'=' * 70}")
        print(f"All {self.num_runs} experiments completed!")
        print(f"Results saved to: {self.save_dir}")
        print(f"{'=' * 70}\n")

        # Print summary statistics
        self._print_summary(all_results)

    def _run_single_experiment(self, run_id, seed, eval_episodes):
        """Run a single experiment with given seed."""
        # Set random seeds
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Create environment
        from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
        from gymnasium.wrappers import TimeLimit
        env = gym.make(self.config['env_name'], render_mode='rgb_array')

        # Apply max_steps if specified in config
        max_steps = self.config.get('max_steps', None)
        if max_steps is not None:
            env = TimeLimit(env, max_episode_steps=max_steps)

        env = RGBImgPartialObsWrapper(env)
        env = ImgObsWrapper(env)
        env.reset(seed=seed)

        # Create agent
        input_shape = (5, 7, 7)
        agent = self._create_agent(input_shape)

        # Training parameters
        num_episodes = self.config.get('num_episodes', 10000)
        target_update = self.config.get('target_update', 50)

        # Training history
        training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'episode_intrinsic_rewards': [],
            'losses': [],
            'epsilon_history': [],
            'success_episodes': [],
            'max_x_coords': [],  # Max x coordinate reached per episode
            'max_y_coords': [],  # Max y coordinate reached per episode
            'coordinate_trajectories': [],  # Full (x,y) trajectory per episode
            'episode_losses': []  # Loss values per episode (instead of mixed)
        }

        # Training loop
        print(f"Training for {num_episodes} episodes...")
        for episode in range(num_episodes):
            episode_reward, episode_length, episode_intrinsic, episode_loss, max_x, max_y, trajectory = \
                self._run_episode(env, agent, target_update)

            # Store training history
            training_history['episode_rewards'].append(episode_reward)
            training_history['episode_lengths'].append(episode_length)
            training_history['episode_intrinsic_rewards'].append(episode_intrinsic)
            training_history['epsilon_history'].append(agent.epsilon)
            training_history['max_x_coords'].append(max_x)
            training_history['max_y_coords'].append(max_y)
            training_history['coordinate_trajectories'].append(trajectory)

            if episode_reward > 0:
                training_history['success_episodes'].append(episode)

            # Store losses per episode (not all mixed together)
            if episode_loss:
                training_history['episode_losses'].append(episode_loss)
                training_history['losses'].extend(episode_loss)  # Keep for backward compatibility

            # Print progress
            if (episode + 1) % 500 == 0:
                avg_reward = np.mean(training_history['episode_rewards'][-100:])
                success_rate = len([r for r in training_history['episode_rewards'][-100:] if r > 0]) / 100
                print(f"  Episode {episode + 1}/{num_episodes}: "
                      f"Avg Reward = {avg_reward:.3f}, "
                      f"Success Rate = {success_rate:.2%}, "
                      f"Epsilon = {agent.epsilon:.3f}")

        env.close()

        # Calculate training statistics
        training_success_rate = len(training_history['success_episodes']) / num_episodes

        # Evaluate trained agent
        print(f"\nEvaluating trained agent...")
        eval_results = evaluate_agent(agent, self.config['env_name'],
                                      num_episodes=eval_episodes, seed=seed)

        # Combine results
        results = {
            'run_id': run_id,
            'seed': seed,
            'training_history': training_history,
            'training_success_rate': training_success_rate,
            'eval_results': eval_results,
            'eval_success_rate': eval_results['success_rate'],
            'eval_mean_reward': eval_results['mean_reward'],
            'eval_std_reward': eval_results['std_reward'],
            'final_epsilon': agent.epsilon,
            'config': self.config
        }

        # Save model
        model_path = os.path.join(self.save_dir, f'run_{run_id}_model.pt')
        torch.save(agent.policy_net.state_dict(), model_path)

        return results

    def _run_episode(self, env, agent, target_update):
        """Run a single training episode and track full trajectory."""
        obs, info = env.reset()
        state = process_image(obs)

        episode_reward = 0.0
        episode_intrinsic_reward = 0.0
        episode_length = 0
        episode_losses = []
        done = False

        # Track coordinates
        max_x = 0
        max_y = 0
        trajectory = []  # List of (x, y) tuples for full path

        # Get unwrapped environment to access agent position
        unwrapped_env = env.unwrapped

        while not done:
            # Track agent position
            agent_pos = unwrapped_env.agent_pos
            x, y = agent_pos[0], agent_pos[1]

            # Record position
            trajectory.append((int(x), int(y)))
            max_x = max(max_x, x)
            max_y = max(max_y, y)

            # Select action
            action = agent.select_action(state)

            # Take step
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_state = process_image(next_obs)

            # Store transition
            intrinsic_reward = agent.store_transition(state, action, reward, next_state, done)

            # Update agent
            loss = agent.update()
            if loss is not None:
                if isinstance(loss, dict):
                    episode_losses.append(loss['total_loss'])
                else:
                    episode_losses.append(loss)

            # Update target network
            if agent.step_count % target_update == 0:
                agent.update_target_network()

            episode_reward += reward
            episode_intrinsic_reward += intrinsic_reward
            episode_length += 1
            state = next_state

        return episode_reward, episode_length, episode_intrinsic_reward, episode_losses, max_x, max_y, trajectory

    def _create_agent(self, input_shape):
        """Create agent based on scenario."""
        scenario_name = self.scenario_name.lower()
        num_actions = self.config['num_actions']

        if 'vanilla' in scenario_name or 'scenario1' in scenario_name:
            return VanillaDQNAgent(input_shape, num_actions, self.config)
        elif 'intrinsic' in scenario_name or 'scenario2' in scenario_name:
            return IntrinsicDQNAgent(input_shape, num_actions, self.config)
        elif 'disentangled' in scenario_name or 'scenario3' in scenario_name:
            return DisentangledDQNAgent(input_shape, num_actions, self.config)
        else:
            raise ValueError(f"Unknown scenario: {self.scenario_name}")

    def _save_run_results(self, run_id, results):
        """Save results for a single run as pickle."""
        filename = os.path.join(self.save_dir, f'run_{run_id}_results.pkl')
        with open(filename, 'wb') as f:
            pickle.dump(results, f)
        print(f"  Saved: {filename}")

    def _save_aggregated_results(self, all_results):
        """Save aggregated results from all runs."""
        aggregated = {
            'num_runs': self.num_runs,
            'scenario_name': self.scenario_name,
            'config': self.config,
            'all_runs': all_results,
            'summary_stats': self._calculate_summary_stats(all_results)
        }

        # Save as pickle
        filename = os.path.join(self.save_dir, 'aggregated_results.pkl')
        with open(filename, 'wb') as f:
            pickle.dump(aggregated, f)
        print(f"\nAggregated results saved: {filename}")

    def _calculate_summary_stats(self, all_results):
        """Calculate summary statistics across all runs."""
        training_success_rates = [r['training_success_rate'] for r in all_results]
        eval_success_rates = [r['eval_success_rate'] for r in all_results]
        eval_mean_rewards = [r['eval_mean_reward'] for r in all_results]

        # Calculate exploration metrics (average max coords across episodes)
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

    def _print_summary(self, all_results):
        """Print summary statistics."""
        stats = self._calculate_summary_stats(all_results)

        print("\nSUMMARY STATISTICS ACROSS ALL RUNS")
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


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Run multiple experiments with different seeds')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--num_runs', type=int, default=50,
                       help='Number of independent runs (default: 50)')
    parser.add_argument('--eval_episodes', type=int, default=100,
                       help='Number of episodes for evaluation (default: 100)')
    parser.add_argument('--save_dir', type=str, default='multiple_runs',
                       help='Directory to save results')

    args = parser.parse_args()

    experiment = MultiRunExperiment(args.config, args.num_runs, args.save_dir)
    experiment.run_all_experiments(args.eval_episodes)


if __name__ == '__main__':
    main()
