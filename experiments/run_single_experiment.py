"""
Run a single experiment with specified run_id and seed.
Used for parallel execution.
"""

import sys
import os
import yaml
import torch
import pickle
import numpy as np
import gymnasium as gym
from datetime import datetime
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import VanillaDQNAgent, IntrinsicDQNAgent, DisentangledDQNAgent
from preprocessing import process_image
from experiments.evaluate_agent import evaluate_agent


def run_experiment(config_path, run_id, seed, eval_episodes, save_dir):
    """Run a single experiment."""

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    scenario_name = config.get('scenario_name', 'Unknown')

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"Run {run_id} (Seed: {seed})")
    print(f"Scenario: {scenario_name}")
    print(f"{'=' * 70}\n")

    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create environment
    from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper
    from gymnasium.wrappers import TimeLimit
    env = gym.make(config['env_name'], render_mode='rgb_array')

    # Apply max_steps if specified
    max_steps = config.get('max_steps', None)
    if max_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_steps)

    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)
    env.reset(seed=seed)

    # Create agent
    input_shape = (5, 7, 7)
    agent = create_agent(scenario_name, input_shape, config)

    # Training parameters
    num_episodes = config.get('num_episodes', 10000)
    target_update = config.get('target_update', 50)

    # Training history
    training_history = {
        'episode_rewards': [],
        'episode_lengths': [],
        'episode_intrinsic_rewards': [],
        'losses': [],
        'epsilon_history': [],
        'success_episodes': [],
        'max_x_coords': [],
        'max_y_coords': [],
        'coordinate_trajectories': [],
        'episode_losses': []
    }

    # Training loop
    print(f"Training for {num_episodes} episodes...")
    for episode in range(num_episodes):
        episode_reward, episode_length, episode_intrinsic, episode_loss, max_x, max_y, trajectory = \
            run_episode(env, agent, target_update)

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

        # Store losses per episode
        if episode_loss:
            training_history['episode_losses'].append(episode_loss)
            training_history['losses'].extend(episode_loss)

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
    eval_results = evaluate_agent(agent, config['env_name'],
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
        'config': config
    }

    # Save results
    result_file = os.path.join(save_dir, f'run_{run_id}_results.pkl')
    with open(result_file, 'wb') as f:
        pickle.dump(results, f)

    # Save model
    model_file = os.path.join(save_dir, f'run_{run_id}_model.pt')
    torch.save(agent.policy_net.state_dict(), model_file)

    print(f"\nRun {run_id} completed!")
    print(f"  Training Success Rate: {training_success_rate:.2%}")
    print(f"  Evaluation Success Rate: {eval_results['success_rate']:.2%}")
    print(f"  Evaluation Mean Reward: {eval_results['mean_reward']:.3f}")
    print(f"  Saved to: {result_file}")

    return results


def run_episode(env, agent, target_update):
    """Run a single training episode."""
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
    trajectory = []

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


def create_agent(scenario_name, input_shape, config):
    """Create agent based on scenario."""
    scenario_lower = scenario_name.lower()
    num_actions = config['num_actions']

    if 'vanilla' in scenario_lower or 'scenario1' in scenario_lower:
        return VanillaDQNAgent(input_shape, num_actions, config)
    elif 'intrinsic' in scenario_lower or 'scenario2' in scenario_lower:
        return IntrinsicDQNAgent(input_shape, num_actions, config)
    elif 'disentangled' in scenario_lower or 'scenario3' in scenario_lower:
        return DisentangledDQNAgent(input_shape, num_actions, config)
    else:
        raise ValueError(f"Unknown scenario: {scenario_name}")


def main():
    parser = argparse.ArgumentParser(description='Run single experiment')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--run_id', type=int, required=True,
                       help='Run ID')
    parser.add_argument('--seed', type=int, required=True,
                       help='Random seed')
    parser.add_argument('--eval_episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--save_dir', type=str, required=True,
                       help='Directory to save results')

    args = parser.parse_args()

    run_experiment(args.config, args.run_id, args.seed, args.eval_episodes, args.save_dir)


if __name__ == '__main__':
    main()
