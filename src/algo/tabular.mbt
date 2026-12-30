///|
/// UCB1 multi-armed bandit selector.
pub struct Ucb1 {
  counts : Array[Int32]
  values : Array[Double]
  mut total : Int32
  c : Double
}

///|
pub fn Ucb1::new(n_arms : Int32, c~ : Double = 1.41421356237) -> Ucb1 {
  {
    counts: Array::make(n_arms, 0),
    values: Array::make(n_arms, 0.0),
    total: 0,
    c,
  }
}

///|
pub fn Ucb1::select_arm(self : Ucb1) -> Int32 {
  for i = 0; i < self.counts.length(); i = i + 1 {
    if self.counts[i] == 0 {
      return i
    }
  }
  let log_t = @math.ln(self.total.to_double())
  let mut best = 0
  let mut best_ucb = -1.0e308
  for i = 0; i < self.counts.length(); i = i + 1 {
    let bonus = self.c * (log_t / self.counts[i].to_double()).sqrt()
    let u = self.values[i] + bonus
    if u > best_ucb {
      best_ucb = u
      best = i
    }
  }
  best
}

///|
pub fn Ucb1::update(self : Ucb1, arm : Int32, reward : Double) -> Unit {
  self.counts[arm] = self.counts[arm] + 1
  self.total = self.total + 1
  let n = self.counts[arm].to_double()
  self.values[arm] = self.values[arm] + (reward - self.values[arm]) / n
}

///|
/// Beta-Bernoulli Thompson Sampling bandit selector.
pub struct ThompsonSampling {
  alphas : Array[Double]
  betas : Array[Double]
  rng : @moonrand.StdRng
}

///|
pub fn ThompsonSampling::new(
  n_arms : Int32,
  seed~ : UInt64 = 42UL,
) -> ThompsonSampling {
  {
    alphas: Array::make(n_arms, 1.0),
    betas: Array::make(n_arms, 1.0),
    rng: @moonrand.seeded(@env.seed_bytes(seed)),
  }
}

///|
pub fn ThompsonSampling::select_arm(self : ThompsonSampling) -> Int32 {
  let mut best = 0
  let mut best_s = -1.0e308
  for i = 0; i < self.alphas.length(); i = i + 1 {
    let s = @moonrand.betavariate(self.rng, self.alphas[i], self.betas[i])
    if s > best_s {
      best_s = s
      best = i
    }
  }
  best
}

///|
pub fn ThompsonSampling::update(
  self : ThompsonSampling,
  arm : Int32,
  success : Bool,
) -> Unit {
  if success {
    self.alphas[arm] = self.alphas[arm] + 1.0
  } else {
    self.betas[arm] = self.betas[arm] + 1.0
  }
}

///|
/// Diagonal LinUCB contextual bandit for lightweight cross-target execution.
pub struct LinUcb {
  alpha : Double
  dim : Int32
  diag_a : Array[Array[Double]]
  b : Array[Array[Double]]
}

///|
pub fn LinUcb::new(
  n_arms : Int32,
  dim : Int32,
  alpha~ : Double = 0.5,
) -> LinUcb {
  let diag_a : Array[Array[Double]] = []
  let b : Array[Array[Double]] = []
  for _i = 0; _i < n_arms; _i = _i + 1 {
    diag_a.push(Array::make(dim, 1.0))
    b.push(Array::make(dim, 0.0))
  }
  { alpha, dim, diag_a, b, }
}

///|
pub fn LinUcb::select_arm(self : LinUcb, ctx : Array[Double]) -> Int32 {
  let mut best = 0
  let mut best_u = -1.0e308
  for a = 0; a < self.diag_a.length(); a = a + 1 {
    let mut mean = 0.0
    let mut var_ = 0.0
    for j = 0; j < self.dim; j = j + 1 {
      let inv_a = 1.0 / self.diag_a[a][j]
      let theta = inv_a * self.b[a][j]
      mean = mean + theta * ctx[j]
      var_ = var_ + ctx[j] * ctx[j] * inv_a
    }
    let u = mean + self.alpha * var_.sqrt()
    if u > best_u {
      best_u = u
      best = a
    }
  }
  best
}

///|
pub fn LinUcb::update(
  self : LinUcb,
  arm : Int32,
  ctx : Array[Double],
  reward : Double,
) -> Unit {
  for j = 0; j < self.dim; j = j + 1 {
    self.diag_a[arm][j] = self.diag_a[arm][j] + ctx[j] * ctx[j]
    self.b[arm][j] = self.b[arm][j] + reward * ctx[j]
  }
}

///|
/// Exact tabular Bellman Value Iteration returning `(values, greedy_policy)`.
pub fn value_iteration(
  n_states : Int32,
  n_actions : Int32,
  transition : (Int32, Int32) -> (Int32, Double, Bool),
  gamma~ : Double = 0.99,
  tol~ : Double = 1.0e-8,
  max_iter~ : Int32 = 1000,
) -> (Array[Double], Array[Int32]) {
  let v = Array::make(n_states, 0.0)
  let pol = Array::make(n_states, 0)
  for _it = 0; _it < max_iter; _it = _it + 1 {
    let mut max_delta = 0.0
    for s = 0; s < n_states; s = s + 1 {
      let mut best_q = -1.0e308
      let mut best_a = 0
      for a = 0; a < n_actions; a = a + 1 {
        let (ns, r, done) = transition(s, a)
        let q = if done { r } else { r + gamma * v[ns] }
        if q > best_q {
          best_q = q
          best_a = a
        }
      }
      let d = (best_q - v[s]).abs()
      if d > max_delta {
        max_delta = d
      }
      v[s] = best_q
      pol[s] = best_a
    }
    if max_delta < tol {
      break
    }
  }
  (v, pol)
}

///|
/// Exact tabular Policy Iteration alternating policy evaluation and greedy improvement.
pub fn policy_iter(
  n_states : Int32,
  n_actions : Int32,
  transition : (Int32, Int32) -> (Int32, Double, Bool),
  gamma~ : Double = 0.99,
  tol~ : Double = 1.0e-8,
  max_outer~ : Int32 = 100,
  max_eval~ : Int32 = 200,
) -> (Array[Double], Array[Int32]) {
  let v = Array::make(n_states, 0.0)
  let pol = Array::make(n_states, 0)
  for _outer = 0; _outer < max_outer; _outer = _outer + 1 {
    for _ev = 0; _ev < max_eval; _ev = _ev + 1 {
      let mut max_delta = 0.0
      for s = 0; s < n_states; s = s + 1 {
        let (ns, r, done) = transition(s, pol[s])
        let nv = if done { r } else { r + gamma * v[ns] }
        let d = (nv - v[s]).abs()
        if d > max_delta {
          max_delta = d
        }
        v[s] = nv
      }
      if max_delta < tol {
        break
      }
    }
    let mut stable = true
    for s = 0; s < n_states; s = s + 1 {
      let mut best_q = -1.0e308
      let mut best_a = pol[s]
      for a = 0; a < n_actions; a = a + 1 {
        let (ns, r, done) = transition(s, a)
        let q = if done { r } else { r + gamma * v[ns] }
        if q > best_q {
          best_q = q
          best_a = a
        }
      }
      if best_a != pol[s] {
        pol[s] = best_a
        stable = false
      }
    }
    if stable {
      break
    }
  }
  (v, pol)
}

///|
/// Tabular Q-Learning agent.
pub struct QLearning {
  q : Array[Array[Double]]
  lr : Double
  gamma : Double
}

///|
pub fn QLearning::new(
  n_states : Int32,
  n_actions : Int32,
  lr~ : Double = 0.1,
  gamma~ : Double = 0.99,
) -> QLearning {
  let q : Array[Array[Double]] = []
  for _s = 0; _s < n_states; _s = _s + 1 {
    q.push(Array::make(n_actions, 0.0))
  }
  { q, lr, gamma, }
}

///|
pub fn QLearning::update(
  self : QLearning,
  s : Int32,
  a : Int32,
  r : Double,
  ns : Int32,
  done : Bool,
) -> Unit {
  let mut max_nq = self.q[ns][0]
  for qv in self.q[ns] {
    if qv > max_nq {
      max_nq = qv
    }
  }
  let target = if done { r } else { r + self.gamma * max_nq }
  self.q[s][a] = self.q[s][a] + self.lr * (target - self.q[s][a])
}

///|
pub fn QLearning::greedy(self : QLearning, s : Int32) -> Int32 {
  let mut best = 0
  let mut bv = self.q[s][0]
  for a = 1; a < self.q[s].length(); a = a + 1 {
    if self.q[s][a] > bv {
      bv = self.q[s][a]
      best = a
    }
  }
  best
}

///|
/// On-policy tabular SARSA agent.
pub struct Sarsa {
  q : Array[Array[Double]]
  lr : Double
  gamma : Double
}

///|
pub fn Sarsa::new(
  n_states : Int32,
  n_actions : Int32,
  lr~ : Double = 0.1,
  gamma~ : Double = 0.99,
) -> Sarsa {
  let q : Array[Array[Double]] = []
  for _s = 0; _s < n_states; _s = _s + 1 {
    q.push(Array::make(n_actions, 0.0))
  }
  { q, lr, gamma, }
}

///|
pub fn Sarsa::update(
  self : Sarsa,
  s : Int32,
  a : Int32,
  r : Double,
  ns : Int32,
  na : Int32,
  done : Bool,
) -> Unit {
  let target = if done { r } else { r + self.gamma * self.q[ns][na] }
  self.q[s][a] = self.q[s][a] + self.lr * (target - self.q[s][a])
}

///|
/// Tabular Expected SARSA agent.
pub struct ExpectedSarsa {
  q : Array[Array[Double]]
  lr : Double
  gamma : Double
  eps : Double
}

///|
pub fn ExpectedSarsa::new(
  n_states : Int32,
  n_actions : Int32,
  lr~ : Double = 0.1,
  gamma~ : Double = 0.99,
  eps~ : Double = 0.1,
) -> ExpectedSarsa {
  let q : Array[Array[Double]] = []
  for _s = 0; _s < n_states; _s = _s + 1 {
    q.push(Array::make(n_actions, 0.0))
  }
  { q, lr, gamma, eps, }
}

///|
pub fn ExpectedSarsa::update(
  self : ExpectedSarsa,
  s : Int32,
  a : Int32,
  r : Double,
  ns : Int32,
  done : Bool,
) -> Unit {
  let na = self.q[ns].length().to_double()
  let mut max_nq = self.q[ns][0]
  let mut sum_nq = 0.0
  for qv in self.q[ns] {
    sum_nq = sum_nq + qv
    if qv > max_nq {
      max_nq = qv
    }
  }
  let exp_q = (1.0 - self.eps) * max_nq + self.eps * (sum_nq / na)
  let target = if done { r } else { r + self.gamma * exp_q }
  self.q[s][a] = self.q[s][a] + self.lr * (target - self.q[s][a])
}
