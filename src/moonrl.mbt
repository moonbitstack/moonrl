///|
pub using @env {
  clip_action,
  type BanditEnv,
  type CartPoleEnv,
  type FrameStackEnv,
  type GridWorldEnv,
  type MatrixGameEnv,
  type MountainCarEnv,
  type NormalizeObsEnv,
  type NormalizeRewardEnv,
  type PendulumEnv,
  type RecordEpisodeStatsEnv,
  type Space,
  type StepResult,
  type TimeLimitEnv,
  type VecEnv,
  trait Env,
}

///|
pub using @buffer {
  compute_gae,
  eval_iqm_ci,
  from_trajectory_dataset,
  to_trajectory_dataset,
  trajectory_windows,
  type GaeRolloutBuffer,
  type GoalTransition,
  type HerBuffer,
  type NStepBuffer,
  type PrioritizedReplayBuffer,
  type ReplayBuffer,
  type Transition,
}

///|
pub using @algo {
  cpo_project_step,
  policy_grad_step,
  ppo_clipped_loss,
  value_iteration,
  type A2cAgent,
  type C51CategoricalDqn,
  type DdpgAgent,
  type DoubleDqn,
  type DqnAgent,
  type DuelingDqn,
  type ExpectedSarsa,
  type GroupRelativePolicy,
  type LinUcb,
  type PpoAgent,
  type PpoLagrangian,
  type QLearning,
  type RainbowAgent,
  type SacAgent,
  type Td3Agent,
  type ThompsonSampling,
  type Ucb1,
}

///|
pub using @offline {
  cql_penalty,
  iq_learn_loss,
  iql_expectile_loss,
  td3_bc_policy_loss,
  type BehaviorCloning,
  type CqlAgent,
  type DecisionTransformer,
  type GailDiscriminator,
  type IqlAgent,
}

///|
pub using @mb {
  type CemPlanner,
  type EnsembleWorldModel,
  type Mcts,
  type MppiPlanner,
  type RssmDreamer,
}

///|
pub using @marl {
  vdn_mix,
  type MappoCritic,
  type PfspLeague,
  type PlayerRating,
  type QmixMixer,
  trait MultiEnv,
}

///|
pub using @auto {
  maml_rl_adapt,
  tune_ppo_hparams_pso,
  tune_rl_iqm_tpe_asha,
  type AutoRlResult,
  type PbtMember,
  type PbtPopulation,
  type Rl2Policy,
}

///|
pub fn default_linear_policy(
  obs_dim : Int32,
  act_dim : Int32,
) -> @dl_nn.Linear raise @jax_spec.Refused {
  @dl_nn.Linear::new(obs_dim, act_dim)
}
