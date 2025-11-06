"""
Count-based intrinsic motivation module.
Provides exploration bonuses based on state visitation counts.
"""

import numpy as np
import torch


class CountBasedExploration:
    """
    Count-based intrinsic motivation.
    Rewards visiting novel/rare states with bonus proportional to 1/sqrt(count).
    """

    def __init__(self, state_hash_fn=None, bonus_scale=1.0):
        """
        Args:
            state_hash_fn: Function to hash states for counting. If None, uses default.
            bonus_scale: Scaling factor for intrinsic reward.
        """
        self.state_counts = {}
        self.state_hash_fn = state_hash_fn or self._default_hash
        self.bonus_scale = bonus_scale
        self.total_states_visited = 0

    def _default_hash(self, state):
        """
        Default hash function for states.
        Converts tensor/array to tuple for hashing.
        """
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()

        # Flatten and round to avoid floating point issues
        state_flat = state.flatten()
        # Convert to tuple of ints (multiply by 100 and round for float states)
        state_tuple = tuple((state_flat * 100).astype(np.int32))
        return state_tuple

    def get_intrinsic_reward(self, state):
        """
        Compute intrinsic reward for a state based on visitation count.

        Args:
            state: Current state (tensor or numpy array)

        Returns:
            intrinsic_reward: float, bonus for visiting this state
        """
        state_hash = self.state_hash_fn(state)

        # Get current count
        count = self.state_counts.get(state_hash, 0)

        # Update count
        self.state_counts[state_hash] = count + 1
        self.total_states_visited += 1

        # Intrinsic reward: bonus_scale / sqrt(count + 1)
        # +1 to avoid division by zero on first visit
        intrinsic_reward = self.bonus_scale / np.sqrt(count + 1)

        return intrinsic_reward

    def get_count(self, state):
        """Get visitation count for a state."""
        state_hash = self.state_hash_fn(state)
        return self.state_counts.get(state_hash, 0)

    def reset(self):
        """Reset all counts."""
        self.state_counts = {}
        self.total_states_visited = 0

    def get_stats(self):
        """Get exploration statistics."""
        return {
            'unique_states': len(self.state_counts),
            'total_visits': self.total_states_visited,
            'avg_visits_per_state': self.total_states_visited / max(1, len(self.state_counts))
        }
