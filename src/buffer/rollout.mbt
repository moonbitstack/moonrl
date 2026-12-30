///|
/// Generalized Advantage Estimation `(advantages, returns)`.
pub fn compute_gae(
  rewards : Array[Double],
  values : Array[Double],
  dones : Array[Bool],
  next_value~ : Double = 0.0,
  gamma~ : Double = 0.99,
  lam~ : Double = 0.95,
) -> (Array[Double], Array[Double]) {
  let n = rewards.length()
  let adv = Array::make(n, 0.0)
  let ret = Array::make(n, 0.0)
  let mut gae = 0.0
  for t = n - 1; t >= 0; t = t - 1 {
    let nv = if dones[t] {
      0.0
    } else if t == n - 1 {
      next_value
    } else {
      values[t + 1]
    }
    let mask = if dones[t] { 0.0 } else { 1.0 }
    let delta = rewards[t] + gamma * nv * mask - values[t]
    gae = delta + gamma * lam * mask * gae
    adv[t] = gae
    ret[t] = gae + values[t]
  }
  (adv, ret)
}

///|
/// Split-mask GAE preserving value bootstrap on `truncated = true` while zeroing on `terminated = true`.
pub fn compute_gae_split(
  rewards : ArrayView[Double],
  values : ArrayView[Double],
  terminated : ArrayView[Bool],
  truncated : ArrayView[Bool],
  next_value~ : Double = 0.0,
  gamma~ : Double = 0.99,
  lam~ : Double = 0.95,
) -> (Array[Double], Array[Double]) {
  let n = rewards.length()
  let adv = Array::make(n, 0.0)
  let ret = Array::make(n, 0.0)
  let mut gae = 0.0
  for t = n - 1; t >= 0; t = t - 1 {
    let bootstrap_mask = if terminated[t] { 0.0 } else { 1.0 }
    let trace_mask = if terminated[t] || truncated[t] { 0.0 } else { 1.0 }
    let nv = if t == n - 1 { next_value } else { values[t + 1] }
    let delta = rewards[t] + gamma * nv * bootstrap_mask - values[t]
    gae = delta + gamma * lam * trace_mask * gae
    adv[t] = gae
    ret[t] = gae + values[t]
  }
  (adv, ret)
}

///|
/// On-policy rollout buffer storing values, log-probabilities, and split `terminated`/`truncated` masks.
pub struct GaeRolloutBuffer {
  obs : Array[Array[Double]]
  actions : Array[Int32]
  rewards : Array[Double]
  values : Array[Double]
  logprobs : Array[Double]
  dones : Array[Bool]
  terminated : Array[Bool]
  truncated : Array[Bool]
}

///|
pub fn GaeRolloutBuffer::new() -> GaeRolloutBuffer {
  {
    obs: [],
    actions: [],
    rewards: [],
    values: [],
    logprobs: [],
    dones: [],
    terminated: [],
    truncated: [],
  }
}

///|
pub fn GaeRolloutBuffer::push(
  self : GaeRolloutBuffer,
  obs : Array[Double],
  action : Int32,
  reward : Double,
  value : Double,
  logprob : Double,
  done : Bool,
) -> Unit {
  self.obs.push(obs)
  self.actions.push(action)
  self.rewards.push(reward)
  self.values.push(value)
  self.logprobs.push(logprob)
  self.dones.push(done)
  self.terminated.push(done)
  self.truncated.push(false)
}

///|
/// Push a rollout step preserving `terminated` vs `truncated` bootstrap semantics.
pub fn GaeRolloutBuffer::push_split(
  self : GaeRolloutBuffer,
  obs : Array[Double],
  action : Int32,
  reward : Double,
  value : Double,
  logprob : Double,
  terminated : Bool,
  truncated : Bool,
) -> Unit {
  self.obs.push(obs)
  self.actions.push(action)
  self.rewards.push(reward)
  self.values.push(value)
  self.logprobs.push(logprob)
  self.dones.push(terminated || truncated)
  self.terminated.push(terminated)
  self.truncated.push(truncated)
}

///|
pub fn GaeRolloutBuffer::compute_advantages(
  self : GaeRolloutBuffer,
  next_value~ : Double = 0.0,
  gamma~ : Double = 0.99,
  lam~ : Double = 0.95,
) -> (Array[Double], Array[Double]) {
  compute_gae_split(
    self.rewards[:],
    self.values[:],
    self.terminated[:],
    self.truncated[:],
    next_value~,
    gamma~,
    lam~,
  )
}
