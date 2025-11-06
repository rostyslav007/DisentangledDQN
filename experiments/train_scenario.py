"""
Training script for a single scenario.
Can be used to train Scenario 1, 2, or 3 independently.
"""

import sys
import os
import yaml
import torch
import gymnasium as gym
import numpy as np
from collections import deque
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import VanillaDQNAgent, IntrinsicDQNAgent, DisentangledDQNAgent
from preprocessing import process_image


class ScenarioTrainer:
    """Trainer for running a single experiment scenario."""

    def __init__(self, config_path, save_dir="results"):
        """
        Args:
            config_path: Path to YAML config file
            save_dir: Directory to save results
        """
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.scenario_name = self.config.get('scenario_name', 'Unknown')
        self.save_dir = os.path.join(save_dir, self.scenario_name)
        os.makedirs(self.save_dir, exist_ok=True)

        # Create environment with wrappers
        from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
        self.env = gym.make(self.config['env_name'], render_mode='rgb_array')
        self.env = RGBImgPartialObsWrapper(self.env)  # Get 64x64 RGB image
        self.env = ImgObsWrapper(self.env)  # Only keep image observation
        self.input_shape = (5, 7, 7)  # Custom preprocessing output shape

        # Create agent based on scenario
        self.agent = self._create_agent()

        # Training parameters
        self.num_episodes = self.config.get('num_episodes', 10000)
        self.target_update = self.config.get('target_update', 50)
        self.print_interval = 100
        self.save_interval = 1000

        # Metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_intrinsic_rewards = []
        self.losses = []
        self.success_count = 0
        self.max_x_coords = []
        self.max_y_coords = []
        self.coordinate_trajectories = []
        self.episode_losses = []

    def _create_agent(self):
        """Create the appropriate agent based on config."""
        scenario_name = self.scenario_name.lower()

        if 'vanilla' in scenario_name or 'scenario1' in scenario_name:
            return VanillaDQNAgent(self.input_shape, self.config['num_actions'], self.config)
        elif 'intrinsic' in scenario_name or 'scenario2' in scenario_name:
            return IntrinsicDQNAgent(self.input_shape, self.config['num_actions'], self.config)
        elif 'disentangled' in scenario_name or 'scenario3' in scenario_name:
            return DisentangledDQNAgent(self.input_shape, self.config['num_actions'], self.config)
        else:
            raise ValueError(f"Unknown scenario: {self.scenario_name}")

    def train(self):
        """Run the training loop."""
        print(f"\n{'=' * 60}")
        print(f"Starting Training: {self.scenario_name}")
        print(f"Description: {self.config.get('description', 'N/A')}")
        print(f"Environment: {self.config['env_name']}")
        print(f"Episodes: {self.num_episodes}")
        print(f"{'=' * 60}\n")

        for episode in range(self.num_episodes):
            episode_reward, episode_length, episode_intrinsic, max_x, max_y, trajectory, episode_loss = self._run_episode()

            # Store metrics
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(episode_length)
            self.episode_intrinsic_rewards.append(episode_intrinsic)
            self.max_x_coords.append(max_x)
            self.max_y_coords.append(max_y)
            self.coordinate_trajectories.append(trajectory)

            # Store losses
            if episode_loss:
                self.episode_losses.append(episode_loss)
                self.losses.extend(episode_loss)

            if episode_reward > 0:
                self.success_count += 1

            # Print progress
            if (episode + 1) % self.print_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                avg_length = np.mean(self.episode_lengths[-100:])
                success_rate = self.success_count / (episode + 1)
                exploration_stats = self.agent.get_exploration_stats()

                print(f"Episode {episode + 1}/{self.num_episodes}")
                print(f"  Avg Reward (last 100): {avg_reward:.3f}")
                print(f"  Avg Length (last 100): {avg_length:.1f}")
                print(f"  Success Rate: {success_rate:.2%}")
                print(f"  Epsilon: {self.agent.epsilon:.3f}")
                print(f"  Unique States: {exploration_stats['unique_states']}")
                print()

            # Save checkpoint
            if (episode + 1) % self.save_interval == 0:
                self._save_checkpoint(episode + 1)

        # Final save
        self._save_results()
        print(f"\nTraining completed! Results saved to {self.save_dir}")

    def _run_episode(self):
        """Run a single episode and track full trajectory."""
        obs, info = self.env.reset()
        state = process_image(obs)  # obs is now the image directly thanks to ImgObsWrapper

        episode_reward = 0.0
        episode_intrinsic_reward = 0.0
        episode_length = 0
        episode_losses = []
        done = False

        # Track coordinates
        max_x = 0
        max_y = 0
        trajectory = []  # Full path of (x,y) positions
        unwrapped_env = self.env.unwrapped

        while not done:
            # Track agent position
            agent_pos = unwrapped_env.agent_pos
            x, y = agent_pos[0], agent_pos[1]

            # Record position
            trajectory.append((int(x), int(y)))
            max_x = max(max_x, x)
            max_y = max(max_y, y)

            # Select action
            action = self.agent.select_action(state)

            # Take step in environment
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            next_state = process_image(next_obs)  # next_obs is now the image directly

            # Store transition and get intrinsic reward
            intrinsic_reward = self.agent.store_transition(state, action, reward, next_state, done)

            # Update agent
            loss = self.agent.update()
            if loss is not None:
                if isinstance(loss, dict):
                    episode_losses.append(loss['total_loss'])
                else:
                    episode_losses.append(loss)

            # Update target network
            if self.agent.step_count % self.target_update == 0:
                self.agent.update_target_network()

            episode_reward += reward
            episode_intrinsic_reward += intrinsic_reward
            episode_length += 1
            state = next_state

        return episode_reward, episode_length, episode_intrinsic_reward, max_x, max_y, trajectory, episode_losses

    def _save_checkpoint(self, episode):
        """Save training checkpoint."""
        checkpoint = {
            'episode': episode,
            'policy_net_state': self.agent.policy_net.state_dict(),
            'target_net_state': self.agent.target_net.state_dict(),
            'optimizer_state': self.agent.optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'config': self.config
        }
        path = os.path.join(self.save_dir, f'checkpoint_ep{episode}.pt')
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

    def _save_results(self):
        """Save final results and plots."""
        # Save metrics
        results = {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'episode_intrinsic_rewards': self.episode_intrinsic_rewards,
            'losses': self.losses,
            'episode_losses': self.episode_losses,
            'max_x_coords': self.max_x_coords,
            'max_y_coords': self.max_y_coords,
            'coordinate_trajectories': self.coordinate_trajectories,
            'config': self.config,
            'final_success_rate': self.success_count / len(self.episode_rewards)
        }
        results_path = os.path.join(self.save_dir, 'results.pt')
        torch.save(results, results_path)

        # Plot learning curves
        self._plot_learning_curves()

        # Save final model
        model_path = os.path.join(self.save_dir, 'final_model.pt')
        torch.save(self.agent.policy_net.state_dict(), model_path)

    def _plot_learning_curves(self):
        """Plot and save learning curves."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Episode rewards
        axes[0, 0].plot(self.episode_rewards, alpha=0.3, label='Raw')
        if len(self.episode_rewards) > 100:
            smoothed = np.convolve(self.episode_rewards, np.ones(100)/100, mode='valid')
            axes[0, 0].plot(smoothed, label='Smoothed (100 ep)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Episode lengths
        axes[0, 1].plot(self.episode_lengths, alpha=0.3, label='Raw')
        if len(self.episode_lengths) > 100:
            smoothed = np.convolve(self.episode_lengths, np.ones(100)/100, mode='valid')
            axes[0, 1].plot(smoothed, label='Smoothed (100 ep)')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Length')
        axes[0, 1].set_title('Episode Lengths')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Training loss
        if self.losses:
            axes[1, 0].plot(self.losses, alpha=0.3)
            if len(self.losses) > 100:
                smoothed = np.convolve(self.losses, np.ones(100)/100, mode='valid')
                axes[1, 0].plot(smoothed, label='Smoothed')
            axes[1, 0].set_xlabel('Update Step')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title('Training Loss')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True)

        # Success rate over time
        window = 100
        success_rate = []
        for i in range(len(self.episode_rewards)):
            start = max(0, i - window)
            successes = sum(1 for r in self.episode_rewards[start:i+1] if r > 0)
            success_rate.append(successes / (i - start + 1))
        axes[1, 1].plot(success_rate)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Success Rate')
        axes[1, 1].set_title(f'Success Rate (rolling {window} ep)')
        axes[1, 1].grid(True)

        plt.tight_layout()
        plot_path = os.path.join(self.save_dir, 'learning_curves.png')
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Learning curves saved: {plot_path}")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description='Train a single scenario')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--save_dir', type=str, default='results',
                       help='Directory to save results')

    args = parser.parse_args()

    trainer = ScenarioTrainer(args.config, args.save_dir)
    trainer.train()


if __name__ == '__main__':
    main()
