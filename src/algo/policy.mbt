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

///|
/// Select a discrete action with legality masking, returning `(action, logp, value)`.
pub fn PpoAgent::act_masked(
  self : PpoAgent,
  obs : Array[Double],
  mask~ : ArrayView[Bool],
) -> (Int32, Double, Double) raise @jax_spec.Refused {
  let x = @jax_spec.Tensor::from_array(obs, shape=[1, obs.length()])
  let logits = @dl_mod.Module::forward(self.actor, x).to_doubles()
  if mask.length() != logits.length() {
    raise @jax_spec.ShapeMismatch("PpoAgent::act_masked mask length mismatch")
  }
  let mut max_l = -1.0e308
  for i = 0; i < logits.length(); i = i + 1 {
    if mask[i] && logits[i] > max_l {
      max_l = logits[i]
    }
  }
  if max_l <= -1.0e300 {
    raise @jax_spec.InvalidArgument("PpoAgent::act_masked: all actions masked")
  }
  let mut sum_exp = 0.0
  let mut best_a : Int32 = 0
  let mut best_l = -1.0e308
  for i = 0; i < logits.length(); i = i + 1 {
    if mask[i] {
      sum_exp = sum_exp + @math.exp(logits[i] - max_l)
      if logits[i] > best_l {
        best_l = logits[i]
        best_a = i
      }
    }
  }
  let logp = best_l - max_l - @math.ln(sum_exp)
  let val = @dl_mod.Module::forward(self.critic, x).item()
  (best_a, logp, val)
}

///|
/// Compute PPO clipped surrogate + clipped value + entropy bonus loss with target-KL early stop.
pub fn ppo_full_loss(
  logp_new : ArrayView[Double],
  logp_old : ArrayView[Double],
  adv : ArrayView[Double],
  values : ArrayView[Double],
  old_values : ArrayView[Double],
  returns : ArrayView[Double],
  clip_eps~ : Double = 0.2,
  vf_clip_eps~ : Double = 0.2,
  ent_coef~ : Double = 0.01,
  vf_coef~ : Double = 0.5,
  target_kl~ : Double = 0.02,
) -> (Double, Double, Bool) raise @jax_spec.Refused {
  let n = logp_new.length()
  if n == 0 ||
    logp_old.length() != n ||
    adv.length() != n ||
    values.length() != n ||
    old_values.length() != n ||
    returns.length() != n {
    raise @jax_spec.ShapeMismatch("ppo_full_loss length mismatch")
  }
  let mut pg = 0.0
  let mut vf = 0.0
  let mut ent = 0.0
  let mut kl = 0.0
  for i = 0; i < n; i = i + 1 {
    let diff = logp_new[i] - logp_old[i]
    let r = @math.exp(diff)
    let rc = if r < 1.0 - clip_eps {
      1.0 - clip_eps
    } else if r > 1.0 + clip_eps {
      1.0 + clip_eps
    } else {
      r
    }
    let s1 = r * adv[i]
    let s2 = rc * adv[i]
    pg = pg - (if s1 < s2 { s1 } else { s2 })
    let dv = values[i] - old_values[i]
    let vc = old_values[i] +
      (if dv < -vf_clip_eps {
        -vf_clip_eps
      } else if dv > vf_clip_eps {
        vf_clip_eps
      } else {
        dv
      })
    let e1 = (values[i] - returns[i]) * (values[i] - returns[i])
    let e2 = (vc - returns[i]) * (vc - returns[i])
    vf = vf + (if e1 > e2 { e1 } else { e2 })
    ent = ent - logp_new[i]
    kl = kl + (r - 1.0 - diff)
  }
  let inv = 1.0 / n.to_double()
  let approx_kl = kl * inv
  let loss = (pg + vf_coef * 0.5 * vf - ent_coef * ent) * inv
  (loss, approx_kl, approx_kl > target_kl)
}

///|
/// Continuous bounded-Box PPO policy using squashed-tanh Gaussian action with Jacobian log-prob.
pub struct ContinuousPpo {
  mean_head : @dl_nn.Linear
  log_std : @jax_spec.Tensor
  critic : @dl_nn.Linear
}

///|
pub fn ContinuousPpo::new(
  obs_dim : Int32,
  act_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> ContinuousPpo raise @jax_spec.Refused {
  {
    mean_head: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    log_std: @jax_spec.Tensor::zeros([act_dim]),
    critic: @dl_nn.Linear::new(obs_dim, 1, seed=seed + 1UL),
  }
}

///|
/// Compute squashed-tanh action, Jacobian-corrected Gaussian log-prob, and state value.
pub fn ContinuousPpo::act_box(
  self : ContinuousPpo,
  obs : Array[Double],
  noise~ : ArrayView[Double],
) -> (Array[Double], Double, Double) raise @jax_spec.Refused {
  let x = @jax_spec.Tensor::from_array(obs, shape=[1, obs.length()])
  let mu = @dl_mod.Module::forward(self.mean_head, x).to_doubles()
  let ls = self.log_std.to_doubles()
  let act : Array[Double] = []
  let mut logp = 0.0
  let log_2pi = @math.ln(2.0 * 3.141592653589793)
  for i = 0; i < mu.length(); i = i + 1 {
    let std = @math.exp(ls[i])
    let eps = if i < noise.length() { noise[i] } else { 0.0 }
    let u = mu[i] + std * eps
    let a = @math.tanh(u)
    act.push(a)
    let gauss = -0.5 * (eps * eps + log_2pi) - ls[i]
    let jac = @math.ln(1.0 - a * a + 1.0e-6)
    logp = logp + gauss - jac
  }
  let val = @dl_mod.Module::forward(self.critic, x).item()
  (act, logp, val)
}

///|
fn dot_vec(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let mut s = 0.0
  for i = 0; i < a.length(); i = i + 1 {
    s = s + a[i] * b[i]
  }
  s
}

///|
/// Trust Region Policy Optimization (`TRPO`) update using `@moonjax.hvp` conjugate gradient
/// and backtracking line search over `max_kl`.
pub fn trpo_step(
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  kl_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  theta : @jax_spec.Tensor,
  max_kl~ : Double = 0.01,
  cg_iters~ : Int32 = 8,
  backtrack_iters~ : Int32 = 8,
  damping~ : Double = 0.1,
) -> (@jax_spec.Tensor, Double, Bool) raise @jax_spec.Refused {
  let shape = theta.shape()
  let loss0 = loss_fn(theta).item()
  let g = @moonjax.grad(loss_fn, theta).to_doubles()
  let fvp = fn(v : Array[Double]) -> Array[Double] raise @jax_spec.Refused {
    let vt = @jax_spec.Tensor::from_array(v, shape~)
    let hv = @moonjax.hvp(kl_fn, theta, vt).to_doubles()
    let out : Array[Double] = []
    for i = 0; i < v.length(); i = i + 1 {
      out.push(hv[i] + damping * v[i])
    }
    out
  }
  // Solve (H + damping * I) x = g via conjugate gradient
  let x = Array::make(g.length(), 0.0)
  let r = g.copy()
  let p = g.copy()
  let mut rdotr = dot_vec(r[:], r[:])
  for _iter = 0; _iter < cg_iters; _iter = _iter + 1 {
    if rdotr < 1.0e-12 {
      break
    }
    let hp = fvp(p)
    let denom = dot_vec(p[:], hp[:])
    if denom.abs() < 1.0e-12 {
      break
    }
    let alpha = rdotr / denom
    for i = 0; i < x.length(); i = i + 1 {
      x[i] = x[i] + alpha * p[i]
      r[i] = r[i] - alpha * hp[i]
    }
    let new_rdotr = dot_vec(r[:], r[:])
    let beta = new_rdotr / rdotr
    for i = 0; i < p.length(); i = i + 1 {
      p[i] = r[i] + beta * p[i]
    }
    rdotr = new_rdotr
  }
  let fx = fvp(x)
  let shs = 0.5 * dot_vec(x[:], fx[:])
  let step_scale = if shs > 1.0e-12 { (max_kl / shs).sqrt() } else { 0.0 }
  let th = theta.to_doubles()
  let mut frac = 1.0
  for _k = 0; _k < backtrack_iters; _k = _k + 1 {
    let cand : Array[Double] = []
    for i = 0; i < th.length(); i = i + 1 {
      cand.push(th[i] - frac * step_scale * x[i])
    }
    let ct = @jax_spec.Tensor::from_array(cand, shape~)
    let c_loss = loss_fn(ct).item()
    let c_kl = kl_fn(ct).item()
    if c_loss <= loss0 && c_kl <= max_kl * 1.5 {
      return (ct, c_kl, true)
    }
    frac = frac * 0.5
  }
  (theta, 0.0, false)
}
