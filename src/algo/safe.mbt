///|
/// Safe CMDP `PPO-Lagrangian` controller maintaining a non-negative dual multiplier `lambda`.
pub struct PpoLagrangian {
  clip_eps : Double
  cost_limit : Double
  lr_lambda : Double
  mut lambda : Double
}

///|
pub fn PpoLagrangian::new(
  cost_limit~ : Double = 0.1,
  lr_lambda~ : Double = 0.05,
  init_lambda~ : Double = 0.1,
  clip_eps~ : Double = 0.2,
) -> PpoLagrangian {
  {
    clip_eps,
    cost_limit,
    lr_lambda,
    lambda: if init_lambda < 0.0 {
      0.0
    } else {
      init_lambda
    },
  }
}

///|
pub fn PpoLagrangian::multiplier(self : PpoLagrangian) -> Double {
  self.lambda
}

///|
pub fn PpoLagrangian::update_multiplier(
  self : PpoLagrangian,
  mean_cost : Double,
) -> Double {
  let next = self.lambda + self.lr_lambda * (mean_cost - self.cost_limit)
  self.lambda = if next < 0.0 { 0.0 } else { next }
  self.lambda
}

///|
pub fn PpoLagrangian::combined_advantage(
  self : PpoLagrangian,
  reward_adv : Array[Double],
  cost_adv : Array[Double],
) -> Array[Double] {
  let out : Array[Double] = []
  let denom = 1.0 + self.lambda
  for i = 0; i < reward_adv.length(); i = i + 1 {
    out.push((reward_adv[i] - self.lambda * cost_adv[i]) / denom)
  }
  out
}

///|
/// Constrained Policy Optimization (`CPO`) linearized trust-region step projection.
pub fn cpo_project_step(
  reward_grad : Array[Double],
  cost_grad : Array[Double],
  cost_violation : Double,
  step_size~ : Double = 0.1,
) -> Array[Double] {
  let d = reward_grad.length()
  let mut gg = 0.0
  let mut gb = 0.0
  for i = 0; i < d; i = i + 1 {
    gg = gg + cost_grad[i] * cost_grad[i]
    gb = gb + reward_grad[i] * cost_grad[i]
  }
  let dir = reward_grad.copy()
  if cost_violation > 0.0 && gg > 1.0e-12 {
    // Project step to reduce constraint violation along -cost_grad
    let proj = if gb > 0.0 { gb / gg } else { 0.0 }
    let corr = cost_violation / (gg * step_size + 1.0e-12)
    for i = 0; i < d; i = i + 1 {
      dir[i] = reward_grad[i] - (proj + corr) * cost_grad[i]
    }
  }
  let mut norm2 = 0.0
  for v in dir {
    norm2 = norm2 + v * v
  }
  let scale = if norm2 > 1.0e-12 { step_size / norm2.sqrt() } else { 0.0 }
  let out : Array[Double] = []
  for v in dir {
    out.push(v * scale)
  }
  out
}
