<p><img src="docs/assets/logo.svg" alt="moonrl" width="56" height="56"></p>

# moonrl

Reinforcement Learning framework in MoonBit over `moondl` and `moonjax`: deterministic `Env`/`VecEnv` (`step_autoreset`), Kleisli wrappers (`TimeLimit`/`NormalizeObs`/`NormalizeReward`/`FrameStack`/`RecordEpisodeStats`), benchmark suites (`CartPole`, `Bandit`, `GridWorld`, `MountainCar`, `Pendulum`, `MatrixGame`), `ReplayBuffer`/`PrioritizedReplayBuffer` (SumTree `sample` + `update_priority`), `NStepBuffer`, `HerBuffer`, `GaeRolloutBuffer`, `@moondata/dataset.TrajectoryDataset` adapters, `@moonstat/metrics.iqm_bootstrap_ci`, bandits (`UCB1`, `ThompsonSampling`, `LinUCB`), tabular DP (`value_iteration`, `Q-Learning`, `ExpectedSARSA`), discrete value (`DQN`, `Double`, `Dueling`, `C51`, `Rainbow`), policy gradient & continuous control (`A2C`, `PPO`, `GroupRelativePolicy`, `DDPG`, `TD3`, `SAC`), safe CMDP (`PpoLagrangian`, `cpo_project_step`), offline/IRL (`BehaviorCloning`, `td3_bc_policy_loss`, `CqlAgent`, `IqlAgent`, `DecisionTransformer`, `GailDiscriminator`, `iq_learn_loss`), model-based & tree search (`EnsembleWorldModel`, `RssmDreamer` over `&SequenceLayer`, `CemPlanner`, `MppiPlanner`, `Mcts`), MARL (`VDN`, monotonic `QmixMixer`, `MappoCritic`, `PfspLeague`), and `auto` (`PbtPopulation`, `tune_ppo_hparams_pso`, `tune_rl_iqm_tpe_asha`, `maml_rl_adapt`, `Rl2Policy`).

[Homepage](https://moonbitstack.github.io/moonrl/) · [Guide](https://moonbitstack.github.io/moonrl/guide.html) · [API reference](https://moonbitstack.github.io/moonrl/api.html) · [mooncakes](https://mooncakes.io/docs/moonbitstack/moonrl) · [Live demo](https://moonbitstack.github.io/moonrl/demo.html)

## Architecture

| Package | Responsibility |
| :---: | :---: |
| `env` | `Env`, `Space`, `StepResult`, `VecEnv` (`step_autoreset`), Kleisli wrappers, benchmark envs |
| `buffer` | `ReplayBuffer`, `PrioritizedReplayBuffer`, `NStepBuffer`, `HerBuffer`, `GaeRolloutBuffer`, `compute_gae`, `TrajectoryDataset` adapters, `eval_iqm_ci` |
| `algo` | Bandits, tabular DP/TD, `DQN`/`Double`/`Dueling`/`C51`/`Rainbow`, `A2C`/`PPO`/`GroupRelativePolicy`, `DDPG`/`TD3`/`SAC`, `PpoLagrangian`/`cpo_project_step` |
| `offline` | `BehaviorCloning`, `td3_bc_policy_loss`, `cql_penalty`/`CqlAgent`, `iql_expectile_loss`/`IqlAgent`, `DecisionTransformer`, `GailDiscriminator`, `iq_learn_loss` |
| `mb` | `EnsembleWorldModel`, `RssmDreamer`, `CemPlanner`, `MppiPlanner`, `Mcts` |
| `marl` | `MultiEnv`, `vdn_mix`, `QmixMixer`, `MappoCritic`, `PfspLeague` |
| `auto` | `PbtPopulation`, `tune_ppo_hparams_pso`, `tune_rl_iqm_tpe_asha`, `maml_rl_adapt`, `Rl2Policy` |
| `laws` | Formally proved ring-buffer, SumTree, action-clamp, QMIX, GRPO, Lagrange and truncation invariants (`moon prove`) |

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
| `compute_gae` | Analytical recursion | `< 1e-10` |
| `ppo_clipped_loss` | `CleanRL` surrogate | `< 1e-10` |
| `value_iteration` | Exact Bellman fixed point | `< 1e-6` |
| `QmixMixer` | Individual-Global-Max monotonicity | Exact (`>= 0`) |

## Conformance

- Replay buffer, SumTree, action clipping, QMIX non-negativity, GRPO, Lagrange multiplier, and episode truncation invariants proved in `src/laws` (`moon prove src/laws`) and numerically verified (`scripts/verify_rl_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
