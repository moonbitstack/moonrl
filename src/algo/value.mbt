///|
/// Deep Q-Network (`DQN`) agent with MSE TD loss.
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
/// Double-DQN decoupled action selection / evaluation target computation.
pub struct DoubleDqn {
  online : @dl_nn.Linear
  target : @dl_nn.Linear
}

///|
pub fn DoubleDqn::new(
  obs_dim : Int32,
  n_actions : Int32,
  seed~ : UInt64 = 42UL,
) -> DoubleDqn raise @jax_spec.Refused {
  {
    online: @dl_nn.Linear::new(obs_dim, n_actions, seed~),
    target: @dl_nn.Linear::new(obs_dim, n_actions, seed~),
  }
}

///|
pub fn DoubleDqn::soft_update(
  self : DoubleDqn,
  tau~ : Double = 0.01,
) -> DoubleDqn raise @jax_spec.Refused {
  let s_on = @dl_mod.Module::split(self.online, prefix="")
  let s_tg = @dl_mod.Module::split(self.target, prefix="")
  let merged = @dl_opt.ema_weights(s_tg, s_on, decay=1.0 - tau)
  {
    online: self.online,
    target: @dl_mod.Module::merge(self.target, merged, prefix=""),
  }
}

///|
pub fn DoubleDqn::td_target(
  self : DoubleDqn,
  next_obs : @jax_spec.Tensor,
  reward : Double,
  done : Bool,
  gamma~ : Double = 0.99,
) -> Double raise @jax_spec.Refused {
  if done {
    return reward
  }
  let q_on = @dl_mod.Module::forward(self.online, next_obs).to_doubles()
  let q_tg = @dl_mod.Module::forward(self.target, next_obs).to_doubles()
  let mut best_a = 0
  for i = 1; i < q_on.length(); i = i + 1 {
    if q_on[i] > q_on[best_a] {
      best_a = i
    }
  }
  reward + gamma * q_tg[best_a]
}

///|
/// Dueling DQN decomposing `Q(s, a) = V(s) + (A(s, a) - mean(A(s, .)))`.
pub struct DuelingDqn {
  val_head : @dl_nn.Linear
  adv_head : @dl_nn.Linear
}

///|
pub fn DuelingDqn::new(
  obs_dim : Int32,
  n_actions : Int32,
  seed~ : UInt64 = 42UL,
) -> DuelingDqn raise @jax_spec.Refused {
  {
    val_head: @dl_nn.Linear::new(obs_dim, 1, seed~),
    adv_head: @dl_nn.Linear::new(obs_dim, n_actions, seed=seed + 1UL),
  }
}

///|
pub fn DuelingDqn::q_values(
  self : DuelingDqn,
  obs : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let v = @dl_mod.Module::forward(self.val_head, obs)
  let a = @dl_mod.Module::forward(self.adv_head, obs)
  let na = a.shape()[1]
  let a_mean = a.sum() *
    @jax_spec.Tensor::scalar(1.0 / (a.shape()[0] * na).to_double())
  v.broadcast_to(a.shape()) + (a - a_mean)
}

///|
/// C51 categorical distributional value projection onto `[v_min, v_max]` atoms.
pub struct C51CategoricalDqn {
  n_atoms : Int32
  v_min : Double
  v_max : Double
}

///|
pub fn C51CategoricalDqn::new(
  n_atoms~ : Int32 = 11,
  v_min~ : Double = -10.0,
  v_max~ : Double = 10.0,
) -> C51CategoricalDqn {
  { n_atoms, v_min, v_max, }
}

///|
pub fn C51CategoricalDqn::project_distribution(
  self : C51CategoricalDqn,
  next_probs : Array[Double],
  reward : Double,
  done : Bool,
  gamma~ : Double = 0.99,
) -> Array[Double] {
  let m = self.n_atoms.to_int()
  let dz = (self.v_max - self.v_min) / (m - 1).to_double()
  let proj = Array::make(m, 0.0)
  for j = 0; j < m; j = j + 1 {
    let z = self.v_min + j.to_double() * dz
    let raw_tz = if done { reward } else { reward + gamma * z }
    let tz = if raw_tz < self.v_min {
      self.v_min
    } else if raw_tz > self.v_max {
      self.v_max
    } else {
      raw_tz
    }
    let b = (tz - self.v_min) / dz
    let l = b.floor().to_int()
    let u = b.ceil().to_int()
    let ll = if l < 0 { 0 } else if l >= m { m - 1 } else { l }
    let uu = if u < 0 { 0 } else if u >= m { m - 1 } else { u }
    proj[ll] = proj[ll] + next_probs[j] * (uu.to_double() - b).abs()
    if ll == uu {
      proj[ll] = proj[ll] + next_probs[j] * (1.0 - (uu.to_double() - b).abs())
    } else {
      proj[uu] = proj[uu] + next_probs[j] * (b - ll.to_double())
    }
  }
  proj
}

///|
/// Quantile Regression DQN (`QR-DQN`) Huber quantile loss computation.
pub fn qr_huber_loss(
  quantiles : ArrayView[Double],
  targets : ArrayView[Double],
  kappa~ : Double = 1.0,
) -> Double {
  let n = quantiles.length()
  let m = targets.length()
  if n == 0 || m == 0 {
    return 0.0
  }
  let mut total = 0.0
  for i = 0; i < n; i = i + 1 {
    let tau = (i.to_double() + 0.5) / n.to_double()
    for j = 0; j < m; j = j + 1 {
      let u = targets[j] - quantiles[i]
      let au = u.abs()
      let huber = if au <= kappa {
        0.5 * u * u
      } else {
        kappa * (au - 0.5 * kappa)
      }
      let w = if u < 0.0 { 1.0 - tau } else { tau }
      total = total + w * huber
    }
  }
  total / (n * m).to_double()
}

///|
/// Integrated Rainbow discrete agent combining Double, Dueling, C51 and EMA target sync.
pub struct RainbowAgent {
  dueling : DuelingDqn
  target_double : DoubleDqn
  c51 : C51CategoricalDqn
}

///|
pub fn RainbowAgent::new(
  obs_dim : Int32,
  n_actions : Int32,
  n_atoms~ : Int32 = 11,
  seed~ : UInt64 = 42UL,
) -> RainbowAgent raise @jax_spec.Refused {
  {
    dueling: DuelingDqn::new(obs_dim, n_actions, seed~),
    target_double: DoubleDqn::new(obs_dim, n_actions, seed=seed + 10UL),
    c51: C51CategoricalDqn::new(n_atoms~),
  }
}

///|
pub fn RainbowAgent::q_values(
  self : RainbowAgent,
  obs : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  self.dueling.q_values(obs)
}
