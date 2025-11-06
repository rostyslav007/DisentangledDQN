"""
Disentangled DQN network with shared body and two separate heads.
Based on the "Never Give Up" paper architecture.
"""

import torch
import torch.nn as nn
import numpy as np


class DisentangledDQN(nn.Module):
    """
    Disentangled DQN with shared CNN body and two separate heads:
    - Qe head: Learns from extrinsic reward only
    - Qi head: Learns from intrinsic reward only
    """

    def __init__(self, input_shape=(5, 7, 7), num_actions=4, hidden_size=128):
        """
        Args:
            input_shape: Shape of preprocessed input (channels, height, width)
            num_actions: Number of possible actions
            hidden_size: Size of hidden layer in each head
        """
        super(DisentangledDQN, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_actions = num_actions

        # Shared CNN body (feature extractor)
        self.shared_body = nn.Sequential(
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

        # Qe head: Conservative head for extrinsic reward
        self.qe_head = nn.Sequential(
            nn.Linear(conv_out_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions)
        ).to(self.device)

        # Qi head: Curious head for intrinsic reward
        self.qi_head = nn.Sequential(
            nn.Linear(conv_out_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions)
        ).to(self.device)

    def _get_conv_out(self, shape):
        """Calculate output size of convolutional layers."""
        with torch.no_grad():
            o = self.shared_body(torch.zeros(1, *shape, device=self.device))
        return int(np.prod(o.size()))

    def forward(self, x, return_separate=False):
        """
        Forward pass through the network.

        Args:
            x: Input state tensor
            return_separate: If True, returns (qe, qi) separately.
                           If False, returns combined Q-values.

        Returns:
            If return_separate=True: (qe_values, qi_values)
            If return_separate=False: (qe_values, qi_values) - both returned
        """
        x = x.to(self.device).contiguous()  # Ensure contiguous for MPS compatibility

        # Shared feature extraction
        features = self.shared_body(x)

        # Compute Q-values from both heads
        qe_values = self.qe_head(features)
        qi_values = self.qi_head(features)

        # Always return both (combination happens in agent)
        return qe_values, qi_values

    def get_qe(self, x):
        """Get only extrinsic Q-values."""
        x = x.to(self.device)
        features = self.shared_body(x)
        return self.qe_head(features)

    def get_qi(self, x):
        """Get only intrinsic Q-values."""
        x = x.to(self.device)
        features = self.shared_body(x)
        return self.qi_head(features)
