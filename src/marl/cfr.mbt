///|
/// Simplified `CFR+` regret-matching solver for zero-sum normal-form matrix games.
pub struct CfrSolver {
  n_actions_p0 : Int32
  n_actions_p1 : Int32
  regret_p0 : Array[Double]
  regret_p1 : Array[Double]
  strat_sum_p0 : Array[Double]
  strat_sum_p1 : Array[Double]
}

///|
/// Create a `CfrSolver` for a payoff matrix of shape `[n_actions_p0, n_actions_p1]` (player 0 payoff).
pub fn CfrSolver::new(n_actions_p0 : Int32, n_actions_p1 : Int32) -> CfrSolver {
  {
    n_actions_p0,
    n_actions_p1,
    regret_p0: Array::make(n_actions_p0, 0.0),
    regret_p1: Array::make(n_actions_p1, 0.0),
    strat_sum_p0: Array::make(n_actions_p0, 0.0),
    strat_sum_p1: Array::make(n_actions_p1, 0.0),
  }
}

///|
fn regret_match(regrets : Array[Double]) -> Array[Double] {
  let mut pos_sum = 0.0
  let out = Array::make(regrets.length(), 0.0)
  for i = 0; i < regrets.length(); i = i + 1 {
    let p = if regrets[i] > 0.0 { regrets[i] } else { 0.0 }
    out[i] = p
    pos_sum += p
  }
  if pos_sum > 1.0e-12 {
    out.map(v => v / pos_sum)
  } else {
    Array::make(regrets.length(), 1.0 / regrets.length().to_double())
  }
}

///|
/// Run `iters` rounds of `CFR+` regret matching returning `(p0_avg_strategy, p1_avg_strategy)`.
pub fn CfrSolver::solve(
  self : CfrSolver,
  payoff : Array[Array[Double]],
  iters~ : Int32 = 200,
) -> (Array[Double], Array[Double]) {
  for _t = 0; _t < iters; _t = _t + 1 {
    let s0 = regret_match(self.regret_p0)
    let s1 = regret_match(self.regret_p1)
    let mut game_val = 0.0
    let u0 = Array::make(self.n_actions_p0, 0.0)
    let u1 = Array::make(self.n_actions_p1, 0.0)
    for a0 = 0; a0 < self.n_actions_p0; a0 = a0 + 1 {
      for a1 = 0; a1 < self.n_actions_p1; a1 = a1 + 1 {
        let pay = payoff[a0][a1]
        game_val += s0[a0] * s1[a1] * pay
        u0[a0] += s1[a1] * pay
        u1[a1] += s0[a0] * -pay
      }
    }
    for a0 = 0; a0 < self.n_actions_p0; a0 = a0 + 1 {
      let nr = self.regret_p0[a0] + (u0[a0] - game_val)
      self.regret_p0[a0] = if nr > 0.0 { nr } else { 0.0 }
      self.strat_sum_p0[a0] += s0[a0]
    }
    for a1 = 0; a1 < self.n_actions_p1; a1 = a1 + 1 {
      let nr = self.regret_p1[a1] + (u1[a1] + game_val)
      self.regret_p1[a1] = if nr > 0.0 { nr } else { 0.0 }
      self.strat_sum_p1[a1] += s1[a1]
    }
  }
  (regret_match(self.strat_sum_p0), regret_match(self.strat_sum_p1))
}

///|
/// Information-set regret node for extensive-form `CFR+`.
pub struct InfoSetNode {
  regret_sum : Array[Double]
  strategy_sum : Array[Double]
}

///|
pub fn InfoSetNode::new(n_actions : Int32) -> InfoSetNode {
  {
    regret_sum: Array::make(n_actions, 0.0),
    strategy_sum: Array::make(n_actions, 0.0),
  }
}

///|
/// Compute current regret-matched strategy for this information set.
pub fn InfoSetNode::strategy(
  self : InfoSetNode,
  reach_weight~ : Double = 0.0,
) -> Array[Double] {
  let strat = regret_match(self.regret_sum)
  if reach_weight > 0.0 {
    for i = 0; i < strat.length(); i = i + 1 {
      self.strategy_sum[i] = self.strategy_sum[i] + reach_weight * strat[i]
    }
  }
  strat
}

///|
/// Return the time-averaged equilibrium strategy for this information set.
pub fn InfoSetNode::average_strategy(self : InfoSetNode) -> Array[Double] {
  regret_match(self.strategy_sum)
}
