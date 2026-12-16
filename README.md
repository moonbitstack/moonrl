# moonrl

Reinforcement Learning framework in MoonBit over `moondl` and `moonjax` (`Env`/`VecEnv`, `ReplayBuffer`, `PrioritizedReplayBuffer` SumTree, `compute_gae`, `PpoAgent`/`DqnAgent`, and `iql_expectile_loss`/`cql_penalty`).

## Packages

| Package | Responsibility |
| :---: | :--- |
| `env` | Open `Env` trait, `Space`, `CartPoleEnv`, `VecEnv` |
| `buffer` | `ReplayBuffer`, `PrioritizedReplayBuffer` (SumTree), `compute_gae` |
| `algo` | `ppo_clipped_loss`, `PpoAgent`, `DqnAgent`, `policy_grad_step` |
| `offline` | `iql_expectile_loss`, `cql_penalty` |
| `laws` | Formally proved ring-buffer, SumTree and action clipping invariants (`moon prove`) |

## Quick Start

```mbt
test "readme quick start" {
  let e = @moonrl.CartPoleEnv::new()
  let _ = @moonrl.Env::reset(e)
  let sr = @moonrl.Env::step(e, 1)
  assert_eq(sr.obs.length(), 4)
}
```

## Consistency

| Operator | Reference | Max Error |
| :---: | :---: | :---: |
| `compute_gae` (advantages & returns) | `NumPy / PyTorch 2.11.0` | `< 1e-9` |
| `ppo_clipped_loss` | `PyTorch 2.11.0` | `< 1e-9` |
| `iql_expectile_loss` | `PyTorch 2.11.0` | `< 1e-6` |

## Conformance

- PPO/GRPO/DQN advantage estimation, clipped surrogate objective, and replay buffer laws proved in `src/laws` (`moon prove src/laws`) and cross-checked against PyTorch (`scripts/verify_rl_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
