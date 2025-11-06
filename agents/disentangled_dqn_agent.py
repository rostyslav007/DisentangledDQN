"""
Disentangled DQN Agent (Scenario 3).
Two separate Q-learning heads:
- Qe head: trained on extrinsic reward only
- Qi head: trained on intrinsic reward only
Action selection: argmax(Qe + beta * Qi)
"""

import torch
import random
import torch.optim as optim
import torch.nn.functional as F
from models import DisentangledDQN
from utils import ReplayBuffer, CountBasedExploration


class DisentangledDQNAgent:
    """
    Disentangled DQN Agent with separate heads for extrinsic and intrinsic rewards.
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

        # Disentangled networks (policy and target)
        hidden_size = config.get("hidden_size", 128)
        self.policy_net = DisentangledDQN(input_shape, num_actions, hidden_size).to(self.device)
        self.target_net = DisentangledDQN(input_shape, num_actions, hidden_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer (trains all parameters: shared body + both heads)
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
        self.beta = config.get("beta", 0.5)  # Weight for combining Qe and Qi
        bonus_scale = config.get("intrinsic_bonus_scale", 1.0)
        self.intrinsic_module = CountBasedExploration(bonus_scale=bonus_scale)

        # Replay buffer - stores separate extrinsic and intrinsic rewards
        capacity = config.get("buffer_size", 10000)
        self.replay_buffer = ReplayBuffer(capacity)

    def select_action(self, state):
        """
        Select action using epsilon-greedy on combined Q-values.
        Q_total = Qe + beta * Qi
        """
        self.step_count += 1
        self.epsilon = max(self.epsilon_end,
                          self.epsilon - (1.0 - self.epsilon_end) / self.epsilon_decay)

        if random.random() < self.epsilon:
            return random.randrange(self.num_actions)
        else:
            with torch.no_grad():
                qe_values, qi_values = self.policy_net(state.unsqueeze(0).to(self.device))
                # Combine Q-values: Qe + beta * Qi
                q_total = qe_values + self.beta * qi_values
                return q_total.argmax().item()

    def store_transition(self, state, action, extrinsic_reward, next_state, done):
        """
        Store transition with both extrinsic and intrinsic rewards separately.
        """
        # Compute intrinsic reward
        intrinsic_reward = self.intrinsic_module.get_intrinsic_reward(next_state)

        # Store both rewards as a tuple in the reward field
        # We'll pack them together: [r_e, r_i]
        combined_reward = torch.tensor([extrinsic_reward, intrinsic_reward],
                                       dtype=torch.float32)

        self.replay_buffer.push(state, action, combined_reward, next_state, done)

        return intrinsic_reward  # Return for logging

    def update(self):
        """
        Update both Qe and Qi heads separately.
        Loss_total = Loss_e + Loss_i
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        # Sample from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # Unpack rewards: rewards is (batch_size, 2) with [r_e, r_i]
        r_extrinsic = rewards[:, 0]
        r_intrinsic = rewards[:, 1]

        # Get Q-values from policy network
        qe_values, qi_values = self.policy_net(states)
        qe_current = qe_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        qi_current = qi_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Get target Q-values using target network
        with torch.no_grad():
            qe_next, qi_next = self.target_net(next_states)
            qe_next_max = qe_next.max(1)[0]
            qi_next_max = qi_next.max(1)[0]

            # Separate targets for each head
            target_qe = r_extrinsic + self.gamma * qe_next_max * (~dones)
            target_qi = r_intrinsic + self.gamma * qi_next_max * (~dones)

        # Compute losses for both heads
        loss_e = F.mse_loss(qe_current, target_qe)
        loss_i = F.mse_loss(qi_current, target_qi)

        # Total loss: sum of both losses
        total_loss = loss_e + loss_i

        # Backpropagation
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'loss_e': loss_e.item(),
            'loss_i': loss_i.item()
        }

    def update_target_network(self):
        """Hard update of target network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def get_exploration_stats(self):
        """Get intrinsic motivation statistics."""
        return self.intrinsic_module.get_stats()

    def reset_exploration(self):
        """Reset intrinsic motivation counts."""
        self.intrinsic_module.reset()
