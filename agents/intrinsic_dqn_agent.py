"""
DQN Agent with Intrinsic Motivation (Scenario 2).
Uses combined reward: r_total = r_extrinsic + beta * r_intrinsic
"""

import torch
import random
import torch.optim as optim
import torch.nn.functional as F
from models import DQNBase
from utils import ReplayBuffer, CountBasedExploration


class IntrinsicDQNAgent:
    """
    DQN Agent with count-based intrinsic motivation.
    Trains a single Q-network on combined extrinsic + intrinsic rewards.
    """

    def __init__(self, input_shape, num_actions, config):
        # Use GPU if available (CUDA or Apple Silicon MPS)
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        print(f"Using device: {self.device}")
        self.num_actions = num_actions

        # Networks (policy and target)
        self.policy_net = DQNBase(input_shape, num_actions).to(self.device)
        self.target_net = DQNBase(input_shape, num_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(),
                                   lr=float(config.get("learning_rate", 1e-4)))

        # Hyperparameters
        self.gamma = config.get("gamma", 0.99)
        self.batch_size = config.get("batch_size", 32)
        self.epsilon = config.get("epsilon_start", 1.0)
        self.epsilon_end = config.get("epsilon_end", 0.1)
        self.epsilon_decay = config.get("epsilon_decay", 10000)
        self.step_count = 0

        # Intrinsic motivation parameters
        self.intrinsic_weight = config.get("intrinsic_weight", 0.5)
        bonus_scale = config.get("intrinsic_bonus_scale", 1.0)
        self.intrinsic_module = CountBasedExploration(bonus_scale=bonus_scale)

        # Replay buffer
        capacity = config.get("buffer_size", 10000)
        self.replay_buffer = ReplayBuffer(capacity)

    def select_action(self, state):
        """Select action using epsilon-greedy policy."""
        self.step_count += 1
        self.epsilon = max(self.epsilon_end,
                          self.epsilon - (1.0 - self.epsilon_end) / self.epsilon_decay)

        if random.random() < self.epsilon:
            return random.randrange(self.num_actions)
        else:
            with torch.no_grad():
                q_values = self.policy_net(state.unsqueeze(0).to(self.device))
                return q_values.argmax().item()

    def store_transition(self, state, action, extrinsic_reward, next_state, done):
        """
        Store transition with combined reward.
        Computes intrinsic reward and combines with extrinsic reward.
        """
        # Compute intrinsic reward based on state visitation
        intrinsic_reward = self.intrinsic_module.get_intrinsic_reward(next_state)

        # Combine rewards: r_total = r_e + beta * r_i
        total_reward = extrinsic_reward + self.intrinsic_weight * intrinsic_reward

        # Store transition with combined reward
        self.replay_buffer.push(state, action, total_reward, next_state, done)

        return intrinsic_reward  # Return for logging purposes

    def update(self):
        """Update the Q-network using experience replay."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # Compute Q-values for current states
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q-values using target network
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + self.gamma * next_q_values * (~dones)

        # Compute loss
        loss = F.mse_loss(q_values, target_q_values)

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def update_target_network(self):
        """Hard update of target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def get_exploration_stats(self):
        """Get intrinsic motivation statistics."""
        return self.intrinsic_module.get_stats()

    def reset_exploration(self):
        """Reset intrinsic motivation counts (for new episode/experiment)."""
        self.intrinsic_module.reset()
