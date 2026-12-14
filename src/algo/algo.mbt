///|
/// Clipped PPO surrogate objective `-mean(min(ratio * adv, clip(ratio, 1-eps, 1+eps) * adv))`.
pub fn ppo_clipped_loss(
  logp_new : @jax_spec.Tensor,
  logp_old : @jax_spec.Tensor,
  adv : @jax_spec.Tensor,
  clip_eps~ : Double = 0.2,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let ratio = (logp_new - logp_old).exp()
  let surr1 = ratio * adv
  let lo = @jax_spec.Tensor::scalar(1.0 - clip_eps)
  let hi = @jax_spec.Tensor::scalar(1.0 + clip_eps)
  let rv = ratio.to_doubles()
  let clipped_vals : Array[Double] = []
  let lo_v = 1.0 - clip_eps
  let hi_v = 1.0 + clip_eps
  for v in rv {
    clipped_vals.push(if v < lo_v { lo_v } else if v > hi_v { hi_v } else { v })
  }
  let _ = (lo, hi)
  let clipped_ratio = @jax_spec.Tensor::from_array(
    clipped_vals,
    shape=ratio.shape(),
  )
  let surr2 = clipped_ratio * adv
  let s1v = surr1.to_doubles()
  let s2v = surr2.to_doubles()
  let mins : Array[Double] = []
  for i = 0; i < s1v.length(); i = i + 1 {
    mins.push(if s1v[i] < s2v[i] { s1v[i] } else { s2v[i] })
  }
  -@jax_spec.Tensor::from_array(mins, shape=adv.shape()).mean()
}

///|
pub struct PpoAgent {
  actor : @dl_nn.Linear
  critic : @dl_nn.Linear
}

///|
pub fn PpoAgent::new(
  obs_dim : Int32,
  num_actions : Int32,
  seed~ : UInt64 = 42UL,
) -> PpoAgent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, num_actions, seed~),
    critic: @dl_nn.Linear::new(obs_dim, 1, seed=seed + 1UL),
  }
}

///|
pub fn PpoAgent::select_action(
  self : PpoAgent,
  obs : Array[Double],
) -> (Int32, Double) raise @jax_spec.Refused {
  let x = @jax_spec.Tensor::from_array(obs, shape=[1, obs.length()])
  let logits = @dl_mod.Module::forward(self.actor, x).to_doubles()
  let val = @dl_mod.Module::forward(self.critic, x).item()
  let mut best_a : Int32 = 0
  let mut best_v = logits[0]
  for i = 1; i < logits.length(); i = i + 1 {
    if logits[i] > best_v {
      best_v = logits[i]
      best_a = i
    }
  }
  (best_a, val)
}

///|
pub struct DqnAgent {
  q_net : @dl_nn.Linear
}

///|
pub fn DqnAgent::new(
  obs_dim : Int32,
  num_actions : Int32,
  seed~ : UInt64 = 42UL,
) -> DqnAgent raise @jax_spec.Refused {
  { q_net: @dl_nn.Linear::new(obs_dim, num_actions, seed~), }
}

///|
pub fn DqnAgent::td_loss(
  self : DqnAgent,
  obs : @jax_spec.Tensor,
  target_q : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let q = @dl_mod.Module::forward(self.q_net, obs)
  let diff = q - target_q
  (diff * diff).mean()
}

///|
pub fn policy_grad_step(
  w : @jax_spec.Tensor,
  obs : @jax_spec.Tensor,
  adv : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @moonjax.grad(ww => (obs.matmul(ww) * adv).mean(), w)
}
