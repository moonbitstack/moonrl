///|
/// GAIL adversarial discriminator providing surrogate imitation rewards `-log(1 - D(s, a))`.
pub struct GailDiscriminator {
  net : @dl_nn.Linear
}

///|
pub fn GailDiscriminator::new(
  obs_dim : Int32,
  act_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> GailDiscriminator raise @jax_spec.Refused {
  { net: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed~), }
}

///|
pub fn GailDiscriminator::imitation_rewards(
  self : GailDiscriminator,
  obs : @jax_spec.Tensor,
  act : @jax_spec.Tensor,
) -> Array[Double] raise @jax_spec.Refused {
  let sa = @jax_spec.concat([obs, act], axis=1)
  let probs = @dl_mod.Module::forward(self.net, sa).sigmoid().to_doubles()
  let out : Array[Double] = []
  for p in probs {
    let c = if p > 0.9999 { 0.9999 } else { p }
    out.push(-@math.ln(1.0 - c))
  }
  out
}

///|
/// Discriminator-free Inverse Soft-Q Learning (`IQ-Learn`) objective.
pub fn iq_learn_loss(
  expert_q : @jax_spec.Tensor,
  expert_next_v : @jax_spec.Tensor,
  policy_v : @jax_spec.Tensor,
  policy_next_v : @jax_spec.Tensor,
  gamma~ : Double = 0.99,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let g = @jax_spec.Tensor::scalar(gamma)
  let expert_term = expert_q - expert_next_v * g
  let policy_term = policy_v - policy_next_v * g
  policy_term.sum() - expert_term.sum()
}

///|
/// Adversarial Inverse RL (`AIRL`) disentangled reward-plus-potential-shaping evaluator.
pub fn airl_shaped_reward(
  state_reward : Double,
  phi_next : Double,
  phi_cur : Double,
  gamma~ : Double = 0.99,
) -> Double {
  state_reward + gamma * phi_next - phi_cur
}
