///|
pub using @env {
  type CartPoleEnv,
  type Space,
  type StepResult,
  type VecEnv,
  trait Env,
}

///|
pub using @buffer {
  compute_gae,
  type PrioritizedReplayBuffer,
  type ReplayBuffer,
  type Transition,
}

///|
pub using @algo {
  policy_grad_step,
  ppo_clipped_loss,
  type DqnAgent,
  type PpoAgent,
}

///|
pub using @offline {cql_penalty, iql_expectile_loss}

///|
pub fn default_linear_policy(
  obs_dim : Int32,
  act_dim : Int32,
) -> @dl_nn.Linear raise @jax_spec.Refused {
  @dl_nn.Linear::new(obs_dim, act_dim)
}
