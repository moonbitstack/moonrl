---
name: moonrl
description: Reinforcement Learning framework in MoonBit over moondl and moonjax (Env/VecEnv, PER/GAE buffers, PPO/DQN, and offline IQL/CQL).
---

# moonrl

Use `moonbitstack/moonrl` for reinforcement learning environments, GAE/PER buffers, PPO/DQN, and offline RL.

```mbt
test "skill gae" {
  let (adv, ret) = @moonrl.compute_gae([1.0, 1.0], [0.5, 0.5], [false, true])
  assert_eq(adv.length(), 2)
  assert_eq(ret.length(), 2)
}
```
