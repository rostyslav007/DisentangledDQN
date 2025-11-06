"""
Base DQN network architecture.
Used for Scenario 1 (Vanilla) and Scenario 2 (Intrinsic Motivation).
"""

import torch
import torch.nn as nn
import numpy as np


class DQNBase(nn.Module):
    """
    Standard DQN network with convolutional layers and fully connected layers.
    """

    def __init__(self, input_shape=(5, 7, 7), num_actions=4):
        """
        Args:
            input_shape: Shape of preprocessed input (channels, height, width)
            num_actions: Number of possible actions
        """
        super(DQNBase, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Convolutional layers
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten()
        ).to(self.device)

        # Calculate output size of conv layers
        conv_out_size = self._get_conv_out(input_shape)

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions)
        ).to(self.device)

    def _get_conv_out(self, shape):
        """Calculate output size of convolutional layers."""
        with torch.no_grad():
            o = self.conv(torch.zeros(1, *shape, device=self.device))
        return int(np.prod(o.size()))

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: Input state tensor

        Returns:
            Q-values for each action
        """
        x = x.to(self.device).contiguous()  # Ensure contiguous for MPS compatibility
        x = self.conv(x)
        y = self.fc(x)
        return y
