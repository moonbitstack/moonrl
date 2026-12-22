// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
/// Lightweight Bayesian skill update (`TrueSkill` style `(mu, sigma)`) for winner vs loser.
pub fn trueskill_update(
  win_mu : Double,
  win_sigma : Double,
  lose_mu : Double,
  lose_sigma : Double,
  beta~ : Double = 4.1667,
) -> ((Double, Double), (Double, Double)) {
  let c2 = 2.0 * beta * beta + win_sigma * win_sigma + lose_sigma * lose_sigma
  let c = c2.sqrt()
  let t = (win_mu - lose_mu) / c
  let p_win = 1.0 / (1.0 + @math.exp(-1.7 * t))
  let v = 1.0 - p_win
  let w_sig = win_sigma * win_sigma
  let l_sig = lose_sigma * lose_sigma
  let new_w_mu = win_mu + w_sig / c * v
  let new_l_mu = lose_mu - l_sig / c * v
  let shrink = 1.0 - 0.1 * v
  (
    (new_w_mu, win_sigma * shrink.sqrt()),
    (new_l_mu, lose_sigma * shrink.sqrt()),
  )
}
