"""
Replay buffer for experience replay in DQN.
"""

import torch
from collections import deque
import random


class ReplayBuffer:
    """
    Simple replay buffer for storing and sampling transitions.
    """

    def __init__(self, capacity):
        """
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def push(self, state, action, reward, next_state, done):
        """
        Store a transition in the buffer.

        Args:
            state: Current state (tensor)
            action: Action taken (int)
            reward: Reward received (float or tensor)
            next_state: Next state (tensor)
            done: Whether episode ended (bool)
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors
        states = torch.stack(states).to(self.device)
        actions = torch.tensor(actions, dtype=torch.long).to(self.device)
        next_states = torch.stack(next_states).to(self.device)
        dones = torch.tensor(dones, dtype=torch.bool).to(self.device)

        # Handle rewards (might be scalar or tensor)
        if isinstance(rewards[0], torch.Tensor):
            rewards = torch.stack(rewards).to(self.device)
        else:
            rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        """Return current size of buffer."""
        return len(self.buffer)
