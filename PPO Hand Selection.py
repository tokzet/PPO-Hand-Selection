!pip install stable-baselines3[extra] --quiet
!pip install 'shimmy>=2.0'

import gym
import numpy as np
import torch
from stable_baselines3 import PPO

# Define custom environment for flashlight assembly
class FlashlightAssemblyEnv(gym.Env):
    def __init__(self):
        super(FlashlightAssemblyEnv, self).__init__()
        self.action_space = gym.spaces.Discrete(2)  # 0 = Left hand, 1 = Right hand
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(5,), dtype=np.float32)
        self.state = np.zeros(5)
        self.step_count = 0

    def reset(self):
        self.state = np.zeros(5)
        self.step_count = 0
        return self.state

    def step(self, action):
        reward = 1.0
        if action == 0:
            reward += 0.5
        else:
            reward += 0.5
        if self.step_count % 2 == 0 and action == 1:
            reward -= 0.2
        self.step_count += 1
        done = self.step_count > 18
        return self.state, reward, done, {}

# Train PPO agent
env = FlashlightAssemblyEnv()
model = PPO("MlpPolicy", env, learning_rate=0.0003, gamma=0.99,
            clip_range=0.2, batch_size=64, ent_coef=0.01, verbose=1)
model.learn(total_timesteps=50000)

# Evaluate policy
obs = env.reset()
for i in range(20):
    action, _states = model.predict(obs)
    obs, rewards, done, info = env.step(action)
    print(f"Step {i}: Action={action}, Reward={rewards}")