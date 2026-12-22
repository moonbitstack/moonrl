name = "moonbitstack/moonrl"

version = "0.3.0"

readme = "README.md"

repository = "https://github.com/moonbitstack/moonrl"

license = "Apache-2.0"

keywords = [
  "reinforcement-learning",
  "gymnasium",
  "pettingzoo",
  "stable-baselines3",
  "cleanrl",
  "torchrl",
  "ppo",
  "dqn",
  "sac",
  "grpo",
  "dapo",
  "rloo",
  "gae",
  "dreamerv3",
  "muzero",
  "cfr",
  "offline-rl",
  "marl",
]

description = "Reinforcement learning over moondl and moonjax: unified multi-space Env/ParallelEnv/AecEnv, Replay/PER/HER/GAE, Runner, PPO/V-trace/GRPO/RLOO/DAPO/SAC/RND/ICM, PRM/ORM, ReBRAC, DreamerV3 symlog, QMIX/CFR+/TrueSkill."

import {
  "moonbitstack/moondask@0.1.6",
  "moonbitstack/moondata@0.3.2",
  "moonbitstack/moondl@0.3.0",
  "moonbitstack/moonjax@0.3.0",
  "moonbitstack/moonknob@0.3.1",
  "moonbitstack/moonopt@0.2.2",
  "moonbitstack/moonrand@0.2.3",
  "moonbitstack/moonstat@0.2.2",
  "moonbitstack/moonvec@0.2.5",
}

source = "src"
