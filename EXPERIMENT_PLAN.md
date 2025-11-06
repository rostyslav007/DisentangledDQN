# Never Give Up Experiments - Implementation Plan

## Overview
Implementation of three experimental scenarios inspired by DeepMind's "Never Give Up" paper (https://arxiv.org/pdf/2002.06038).

## Goal
Compare different approaches to exploration in hard-exploration MiniGrid environments using:
1. Vanilla DQN (baseline - expected to fail)
2. DQN with intrinsic motivation (single network)
3. Disentangled DQN (split heads architecture)

## Environments
- **Initial**: MiniGrid-DoorKey-8x8-v0
- **Advanced**: MiniGrid-MultiRoom-N6-v0 (if DoorKey succeeds)

## Three Experimental Scenarios

### Scenario 1: Vanilla DQN (Baseline)
- **Architecture**: Single Q-network (existing DQNBase)
- **Reward**: Only extrinsic reward (re)
- **Update**: `Target = re + γ * max Q(s',a')`
- **Expected Result**: Likely to fail on hard exploration tasks
- **Implementation**: Use existing `DQNAgentBase` from codebase

### Scenario 2: DQN with Intrinsic Motivation
- **Architecture**: Single Q-network (existing DQNBase)
- **Reward**: Combined reward `r_total = re + 0.5 * ri`
  - re: extrinsic reward (from environment)
  - ri: intrinsic reward (count-based exploration bonus)
  - 0.5: weighting coefficient
- **Update**: `Target = (re + 0.5*ri) + γ * max Q(s',a')`
- **Expected Result**: Better exploration than vanilla DQN
- **Implementation**: New agent that extends DQNAgentBase with intrinsic module

### Scenario 3: Disentangled DQN (Split Heads)
- **Architecture**:
  - Shared CNN body (feature extraction)
  - Two separate heads:
    - **Qe head**: Conservative head for extrinsic reward
    - **Qi head**: Curious head for intrinsic reward
- **Training**: Two separate Q-learning updates
  - Qe loss: `Loss_e = (Qe(s,a) - (re + γ * max Qe(s',a')))^2`
  - Qi loss: `Loss_i = (Qi(s,a) - (ri + γ * max Qi(s',a')))^2`
  - Total loss: `Loss_total = Loss_e + Loss_i`
- **Action Selection**: `Q_total(s,a) = Qe(s,a) + 0.5 * Qi(s,a)`
- **Expected Result**: Best performance - disentangled learning objectives
- **Implementation**: New network architecture and agent

## Intrinsic Motivation Mechanism

### Count-Based Exploration
- **Method**: Track state visitation counts
- **Intrinsic Reward**: `ri = bonus_scale / sqrt(count + 1)`
  - Higher reward for rarely visited states
  - Decreases as state is visited more often
- **State Hashing**: Hash preprocessed states for counting
- **Bonus Scale**: Configurable (default: 1.0)

## Architecture Details (Scenario 3)

### Shared Body (CNN)
```
Input: (5, 7, 7) - preprocessed MiniGrid state
  ↓
Conv2d(5 → 32, kernel=3, stride=1, padding=1) + ReLU
  ↓
Conv2d(32 → 64, kernel=3, stride=2, padding=1) + ReLU
  ↓
Conv2d(64 → 64, kernel=3, stride=1, padding=1) + ReLU
  ↓
Flatten()
  ↓
Feature vector (shared representation)
```

### Two Heads
```
Feature vector
    ├─→ Qe Head (Extrinsic)
    │   Linear(features → 128) + ReLU
    │   Linear(128 → num_actions)
    │   Output: Q-values for extrinsic reward
    │
    └─→ Qi Head (Intrinsic)
        Linear(features → 128) + ReLU
        Linear(128 → num_actions)
        Output: Q-values for intrinsic reward
```

## Implementation Components

### New Files to Create

1. **Intrinsic Motivation Module**
   - `utils/count_based_exploration.py`
   - Count-based intrinsic reward computation
   - State hashing and tracking

2. **Disentangled DQN Network**
   - `models/disentangled_dqn.py`
   - Shared CNN body + 2 separate heads
   - Forward pass returns both Qe and Qi

3. **Scenario 2 Agent**
   - `agents/dqn_agent_intrinsic.py`
   - Extends DQNAgentBase
   - Integrates count-based exploration
   - Uses combined reward (re + 0.5*ri)

4. **Scenario 3 Agent**
   - `agents/disentangled_dqn_agent.py`
   - Uses DisentangledDQN network
   - Separate training for each head
   - Combined action selection

5. **Experiment Runner**
   - `experiments/never_give_up/train_all_scenarios.py`
   - Runs all three scenarios
   - Unified logging and comparison
   - Saves results for analysis

6. **Configuration Files**
   - `configs/scenario1_vanilla.yaml`
   - `configs/scenario2_intrinsic.yaml`
   - `configs/scenario3_disentangled.yaml`

### Existing Components to Reuse

- **DQNBase network**: `models/dqn_base.py`
- **DQNAgentBase**: `agents/dqn_agent_base.py`
- **Replay buffers**: `utils/replay_buffer.py`
- **Preprocessing**: `preprocessing/custom_preprocess.py`
- **Training loop structure**: `experiments/dqn/train.py`

## Hyperparameters

### Common Parameters
```yaml
env_name: "MiniGrid-DoorKey-8x8-v0"
num_actions: 4
preprocessing_pipeline: "custom"
learning_rate: 0.0001
gamma: 0.99
batch_size: 32
buffer_size: 10000
target_update: 50
num_episodes: 10000
epsilon_start: 1.0
epsilon_end: 0.1
epsilon_decay: 10000
```

### Intrinsic Motivation Parameters
```yaml
intrinsic_bonus_scale: 1.0  # Scaling for count-based bonus
intrinsic_weight: 0.5       # Weight for combining rewards (b coefficient)
beta: 0.5                   # Weight for combining Q-values in Scenario 3
```

## Evaluation Metrics

1. **Episode Rewards**: Total extrinsic reward per episode
2. **Episode Length**: Steps to reach goal (or max steps)
3. **Success Rate**: % of episodes reaching goal
4. **Exploration Coverage**: Number of unique states visited
5. **Learning Curve**: Reward over episodes (smoothed)
6. **Training Stability**: Variance in performance

## Expected Results

- **Scenario 1** (Vanilla): Low success rate, poor exploration
- **Scenario 2** (Intrinsic): Improved exploration, moderate success
- **Scenario 3** (Disentangled): Best performance, efficient exploration

## References

- Never Give Up Paper: https://arxiv.org/pdf/2002.06038
- Architecture Description: `architecture_description.txt`
- Existing DQN Implementation: `Deep-Reinforcement-Learning-Minigrid/`
- PyTorch DQN Tutorial: https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html
