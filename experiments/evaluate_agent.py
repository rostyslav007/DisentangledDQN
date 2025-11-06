"""
Evaluation script for testing trained agents.
"""

import sys
import os
import torch
import gymnasium as gym
import numpy as np
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import process_image


def evaluate_agent(agent, env_name, num_episodes=100, max_steps=1000, render=False, seed=None):
    """
    Evaluate a trained agent.

    Args:
        agent: Trained agent with select_action method
        env_name: Environment name
        num_episodes: Number of evaluation episodes
        max_steps: Maximum steps per episode
        render: Whether to render the environment
        seed: Random seed for reproducibility

    Returns:
        dict: Evaluation results with metrics
    """
    # Create environment
    render_mode = 'human' if render else 'rgb_array'
    env = gym.make(env_name, render_mode=render_mode)
    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)

    if seed is not None:
        env.reset(seed=seed)

    # Store results
    episode_rewards = []
    episode_lengths = []
    success_count = 0

    # Set agent to evaluation mode (no exploration)
    original_epsilon = agent.epsilon
    agent.epsilon = 0.0  # Greedy policy for evaluation

    print(f"\nEvaluating agent for {num_episodes} episodes...")

    for episode in range(num_episodes):
        obs, info = env.reset()
        state = process_image(obs)

        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done and episode_length < max_steps:
            # Select action (greedy)
            action = agent.select_action(state)

            # Take step
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_state = process_image(next_obs)

            episode_reward += reward
            episode_length += 1
            state = next_state

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        if episode_reward > 0:
            success_count += 1

        # Print progress every 10 episodes
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"  Episodes {episode-9}-{episode+1}: Avg Reward = {avg_reward:.3f}")

    # Restore original epsilon
    agent.epsilon = original_epsilon

    env.close()

    # Calculate statistics
    results = {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'min_reward': np.min(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'mean_length': np.mean(episode_lengths),
        'std_length': np.std(episode_lengths),
        'success_rate': success_count / num_episodes,
        'num_episodes': num_episodes
    }

    print(f"\nEvaluation Results:")
    print(f"  Mean Reward: {results['mean_reward']:.3f} ± {results['std_reward']:.3f}")
    print(f"  Mean Length: {results['mean_length']:.1f} ± {results['std_length']:.1f}")
    print(f"  Success Rate: {results['success_rate']:.2%}")

    return results


def load_and_evaluate(model_path, agent_class, config, env_name, num_episodes=100):
    """
    Load a trained model and evaluate it.

    Args:
        model_path: Path to saved model
        agent_class: Agent class to instantiate
        config: Configuration dict
        env_name: Environment name
        num_episodes: Number of evaluation episodes

    Returns:
        dict: Evaluation results
    """
    # Create agent
    input_shape = (5, 7, 7)
    num_actions = config.get('num_actions', 4)
    agent = agent_class(input_shape, num_actions, config)

    # Load trained weights
    agent.policy_net.load_state_dict(torch.load(model_path))
    agent.policy_net.eval()

    # Evaluate
    results = evaluate_agent(agent, env_name, num_episodes)

    return results
