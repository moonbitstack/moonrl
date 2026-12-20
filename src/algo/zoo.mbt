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
/// Dueling DQN decomposing Q(s, a) = V(s) + (A(s, a) - mean(A(s, .))).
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
/// Continuous-control `DDPG` agent.
pub struct DdpgAgent {
  actor : @dl_nn.Linear
  critic : @dl_nn.Linear
}

///|
pub fn DdpgAgent::new(
  obs_dim : Int32,
  act_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> DdpgAgent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    critic: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 1UL),
  }
}

///|
pub fn DdpgAgent::act(
  self : DdpgAgent,
  obs : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_mod.Module::forward(self.actor, obs).tanh()
}

///|
/// Twin Delayed DDPG (`TD3`) agent with clipped double-Q minimum.
pub struct Td3Agent {
  actor : @dl_nn.Linear
  q1 : @dl_nn.Linear
  q2 : @dl_nn.Linear
  target_noise : Double
}

///|
pub fn Td3Agent::new(
  obs_dim : Int32,
  act_dim : Int32,
  target_noise~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> Td3Agent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    q1: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 1UL),
    q2: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 2UL),
    target_noise,
  }
}

///|
pub fn Td3Agent::min_q(
  self : Td3Agent,
  obs : @jax_spec.Tensor,
  act : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sa = @jax_spec.concat([obs, act], axis=1)
  let v1 = @dl_mod.Module::forward(self.q1, sa).to_doubles()
  let v2 = @dl_mod.Module::forward(self.q2, sa).to_doubles()
  let out : Array[Double] = []
  for i = 0; i < v1.length(); i = i + 1 {
    out.push(if v1[i] < v2[i] { v1[i] } else { v2[i] })
  }
  @jax_spec.Tensor::from_array(out, shape=[obs.shape()[0], 1])
}

///|
/// Soft Actor-Critic (`SAC`) agent with automatic entropy temperature `alpha` adjustment.
pub struct SacAgent {
  actor : @dl_nn.Linear
  q1 : @dl_nn.Linear
  q2 : @dl_nn.Linear
  mut log_alpha : Double
  target_entropy : Double
}

///|
pub fn SacAgent::new(
  obs_dim : Int32,
  act_dim : Int32,
  init_alpha~ : Double = 0.2,
  target_entropy~ : Double = -1.0,
  seed~ : UInt64 = 42UL,
) -> SacAgent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    q1: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 1UL),
    q2: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 2UL),
    log_alpha: @math.ln(init_alpha),
    target_entropy,
  }
}

///|
pub fn SacAgent::alpha(self : SacAgent) -> Double {
  @math.exp(self.log_alpha)
}

///|
pub fn SacAgent::update_alpha(
  self : SacAgent,
  mean_log_prob : Double,
  lr~ : Double = 0.01,
) -> Double {
  // When actual entropy (-mean_log_prob) is below |target_entropy|, mean_log_prob > target_entropy,
  // so alpha increases to encourage more exploration.
  let grad = -(mean_log_prob - self.target_entropy)
  self.log_alpha = self.log_alpha - lr * grad
  self.alpha()
}
