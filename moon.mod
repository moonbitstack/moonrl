name = "moonbitstack/moonrl"

version = "0.1.0"

readme = "README.md"

repository = "https://github.com/moonbitstack/moonrl"

license = "Apache-2.0"

keywords = [
  "reinforcement-learning",
  "rl",
  "ppo",
  "dqn",
  "sac",
  "gae",
  "offline-rl",
  "moonbit",
]

description = "Reinforcement Learning framework in MoonBit over moondl and moonjax: Env/VecEnv contracts, Replay/PER/GAE buffers, DQN/PPO/A2C/SAC/TD3/DDPG, and offline RL (CQL/IQL/BCQ/DT)."

import {
  "moonbitstack/moondl@0.1.0",
  "moonbitstack/moonjax@0.1.0",
  "moonbitstack/moondask@0.1.2",
  "moonbitstack/moonvec@0.2.1",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonopt@0.1.0",
}

source = "src"
