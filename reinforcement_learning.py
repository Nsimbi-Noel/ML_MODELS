# ============================================================
# Reinforcement Learning — CartPole-v1 (Q-Learning)
# Required packages: pip install gymnasium pygame numpy matplotlib pandas
# ============================================================

import gymnasium as gym
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import random
import pandas as pd

print('Libraries loaded!')
print('Environment: CartPole-v1')
print('This is REINFORCEMENT LEARNING:')
print('  - No dataset')
print('  - No labels')
print('  - Agent learns from REWARDS only!')


# ============================================================
# SECTION 2: Explore CartPole Environment
# ============================================================

env = gym.make('CartPole-v1')
state, info = env.reset(seed=42)

print('=== CartPole-v1 Environment ===')
print(f'\nState space size: {env.observation_space.shape[0]} values')
print(f'These 4 values are:')
print(f'  [0] Cart Position:        {state[0]:.4f}')
print(f'  [1] Cart Velocity:        {state[1]:.4f}')
print(f'  [2] Pole Angle:           {state[2]:.4f}')
print(f'  [3] Pole Angular Velocity:{state[3]:.4f}')

print(f'\nAction space: {env.action_space.n} possible actions')
print(f'  Action 0 = Push cart LEFT')
print(f'  Action 1 = Push cart RIGHT')

print(f'\nReward system:')
print(f'  +1 for every timestep pole stays balanced')
print(f'   0 when pole falls — episode ends')

print(f'\nNo labels anywhere!')
print(f'Agent learns purely from reward signals!')


# ============================================================
# SECTION 3: Random Agent — No Learning Yet
# ============================================================

print('=== RANDOM AGENT (No Learning) ===')
print('Agent picks random LEFT or RIGHT — no strategy!\n')

random_scores = []

for episode in range(10):
    state, _ = env.reset()
    total_reward = 0

    for step in range(500):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward

        if terminated or truncated:
            break
        state = next_state

    random_scores.append(total_reward)
    print(f'Episode {episode+1}: survived {int(total_reward)} steps')

print(f'\nAverage steps survived: {np.mean(random_scores):.1f}')
print(f'Best episode:           {max(random_scores):.0f} steps')
print(f'Worst episode:          {min(random_scores):.0f} steps')
print(f'\nRandom agent is terrible — no learning happening!')


# ============================================================
# SECTION 4: Train Q-Learning Agent
# ============================================================

def discretize(state, bins=10):
    """Convert continuous state to discrete buckets"""
    bounds = [(-4.8, 4.8), (-3, 3), (-0.42, 0.42), (-3, 3)]
    state_idx = []
    for i, (lo, hi) in enumerate(bounds):
        clipped = np.clip(state[i], lo, hi)
        idx = int((clipped - lo) / (hi - lo) * (bins - 1))
        state_idx.append(idx)
    return tuple(state_idx)

# Learning settings
Q = {}
alpha         = 0.1
gamma         = 0.99
epsilon       = 1.0
epsilon_decay = 0.995
epsilon_min   = 0.01

episode_rewards = []

print('=== TRAINING Q-LEARNING AGENT ===')
print('Watch the agent improve over 500 episodes!\n')

for episode in range(500):
    state, _ = env.reset()
    state_d  = discretize(state)
    total_r  = 0

    for _ in range(500):
        if random.random() < epsilon or state_d not in Q:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state_d])

        next_state, reward, terminated, truncated, _ = env.step(action)
        next_d = discretize(next_state)
        total_r += reward

        if state_d not in Q: Q[state_d] = [0.0, 0.0]
        if next_d  not in Q: Q[next_d]  = [0.0, 0.0]

        best_next = max(Q[next_d])
        Q[state_d][action] += alpha * (
            reward + gamma * best_next - Q[state_d][action]
        )

        state_d = next_d
        if terminated or truncated:
            break

    epsilon = max(epsilon * epsilon_decay, epsilon_min)
    episode_rewards.append(total_r)

    if (episode + 1) % 100 == 0:
        avg = np.mean(episode_rewards[-100:])
        print(f'Episode {episode+1}/500 | '
              f'Avg Reward: {avg:.1f} | '
              f'Epsilon: {epsilon:.3f}')

print('\nTraining complete!')


# ============================================================
# SECTION 5: Visualize How Agent Improved Over Time
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Learning Curve
axes[0].plot(episode_rewards, alpha=0.3, color='blue', label='Reward per episode')
rolling = pd.Series(episode_rewards).rolling(20).mean()
axes[0].plot(rolling, color='red', linewidth=2, label='20-episode average')
axes[0].set_xlabel('Episode', fontsize=12)
axes[0].set_ylabel('Total Reward (steps survived)', fontsize=12)
axes[0].set_title('CartPole — Agent Learning Curve\n(Higher = pole balanced longer = better!)', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[0].annotate('Early: random\nactions = bad',
                 xy=(10, episode_rewards[10]),
                 xytext=(50, 30),
                 arrowprops=dict(arrowstyle='->', color='black'),
                 fontsize=9, color='darkred')
axes[0].annotate('Later: learned\nstrategy = good!',
                 xy=(400, episode_rewards[400]),
                 xytext=(300, max(episode_rewards) * 0.7),
                 arrowprops=dict(arrowstyle='->', color='black'),
                 fontsize=9, color='darkgreen')

# Plot 2: Random vs Trained Comparison
categories = ['Random Agent\n(no learning)', 'Trained Agent\n(after 500 episodes)']
scores     = [np.mean(random_scores), np.mean(episode_rewards[-50:])]
colors_bar = ['red', 'green']

bars = axes[1].bar(categories, scores, color=colors_bar, alpha=0.7, width=0.4)
axes[1].set_ylabel('Average Steps Survived', fontsize=12)
axes[1].set_title('Random Agent vs Trained Agent\nPerformance Comparison', fontsize=12)
axes[1].grid(True, alpha=0.3, axis='y')

for bar, score in zip(bars, scores):
    axes[1].text(bar.get_x() + bar.get_width() / 2.,
                 bar.get_height() + 1,
                 f'{score:.1f} steps',
                 ha='center', fontsize=11, fontweight='bold')

plt.suptitle('Reinforcement Learning — CartPole-v1 Results', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('reinforcement_learning_results.png', dpi=150, bbox_inches='tight')
print('Graph saved: reinforcement_learning_results.png')
plt.show()

print('\n=== Final Results ===')
print(f'Random agent average:  {np.mean(random_scores):.1f} steps')
print(f'Trained agent average: {np.mean(episode_rewards[-50:]):.1f} steps')
print(f'Improvement:           {np.mean(episode_rewards[-50:]) / np.mean(random_scores):.1f}x better!')
print(f'\nREINFORCEMENT LEARNING confirmed:')
print(f'   No labels used — learned from +1 rewards only!')
print(f'   Agent improved through trial and error!')
