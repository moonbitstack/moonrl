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
  let rv = ratio.to_doubles()
  let clipped_vals : Array[Double] = []
  let lo_v = 1.0 - clip_eps
  let hi_v = 1.0 + clip_eps
  for v in rv {
    clipped_vals.push(if v < lo_v { lo_v } else if v > hi_v { hi_v } else { v })
  }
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
/// Proximal Policy Optimization (`PPO`) actor-critic agent.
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
pub impl Agent for PpoAgent with fn act(self, obs, deterministic~) {
  let _ = deterministic
  let (a, _) = self.select_action(obs) catch { _ => (0, 0.0) }
  a
}

///|
pub impl Agent for PpoAgent with fn learn_step(_self, _tr) {
  ()
}

///|
/// Advantage Actor-Critic (`A2C`) loss container.
pub struct A2cAgent {
  actor : @dl_nn.Linear
  critic : @dl_nn.Linear
}

///|
pub fn A2cAgent::new(
  obs_dim : Int32,
  n_actions : Int32,
  seed~ : UInt64 = 42UL,
) -> A2cAgent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, n_actions, seed~),
    critic: @dl_nn.Linear::new(obs_dim, 1, seed=seed + 1UL),
  }
}

///|
pub fn A2cAgent::loss(
  self : A2cAgent,
  obs : @jax_spec.Tensor,
  returns : @jax_spec.Tensor,
  adv : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let logits = @dl_mod.Module::forward(self.actor, obs)
  let logp = @dl_nn.softmax(logits)
  let vals = @dl_mod.Module::forward(self.critic, obs)
  let v_diff = vals - returns
  let critic_loss = (v_diff * v_diff).sum()
  let pg_loss = -(logp * adv.broadcast_to(logp.shape())).sum()
  pg_loss + critic_loss * @jax_spec.Tensor::scalar(0.5)
}

///|
/// Phasic Policy Gradient (`PPG`) auxiliary phase objective combining value loss and KL behavior lock.
pub fn ppg_aux_loss(
  pred_values : @jax_spec.Tensor,
  target_values : @jax_spec.Tensor,
  logp_new : @jax_spec.Tensor,
  logp_old : @jax_spec.Tensor,
  beta_clone~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let v_diff = pred_values - target_values
  let v_loss = (v_diff * v_diff).mean() * @jax_spec.Tensor::scalar(0.5)
  let diff = logp_old - logp_new
  let kl = (diff.exp() - diff - @jax_spec.Tensor::scalar(1.0)).mean()
  v_loss + kl * @jax_spec.Tensor::scalar(beta_clone)
}

///|
/// Compute a single policy gradient direction with respect to linear weights `w`.
pub fn policy_grad_step(
  w : @jax_spec.Tensor,
  obs : @jax_spec.Tensor,
  adv : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @moonjax.grad(ww => (obs.matmul(ww) * adv).mean(), w)
}

///|
/// IMPALA `V-trace` off-policy importance-truncated value targets (matches multi-step Bellman when `rhos == 1`).
pub fn vtrace_targets(
  rewards : ArrayView[Double],
  values : ArrayView[Double],
  next_value : Double,
  rhos : ArrayView[Double],
  cs : ArrayView[Double],
  gamma~ : Double = 0.99,
  rho_bar~ : Double = 1.0,
  c_bar~ : Double = 1.0,
) -> Array[Double] raise @jax_spec.Refused {
  let t = rewards.length()
  if t == 0 || values.length() != t || rhos.length() != t || cs.length() != t {
    raise @jax_spec.ShapeMismatch("vtrace_targets: length mismatch")
  }
  let vs = Array::make(t, 0.0)
  let mut v_next = next_value
  let mut vs_next = next_value
  for i = t - 1; i >= 0; i = i - 1 {
    let rho_t = if rhos[i] < rho_bar { rhos[i] } else { rho_bar }
    let c_t = if cs[i] < c_bar { cs[i] } else { c_bar }
    let delta = rho_t * (rewards[i] + gamma * v_next - values[i])
    let v_s = values[i] + delta + gamma * c_t * (vs_next - v_next)
    vs[i] = v_s
    v_next = values[i]
    vs_next = v_s
  }
  vs
}
