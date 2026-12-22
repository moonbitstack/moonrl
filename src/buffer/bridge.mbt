///|
fn seed_bytes(seed : UInt64) -> Bytes {
  let mut s = seed ^ 0x9E3779B97F4A7C15UL
  let out : Array[Byte] = []
  for i = 0; i < 32; i = i + 1 {
    if i % 8 == 0 {
      s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9UL
      s = (s ^ (s >> 27)) * 0x94D049BB133111EBUL
      s = s ^ (s >> 31)
    }
    out.push(((s >> (i % 8 * 8)) & 0xFFUL).to_byte())
  }
  Bytes::from_array(out)
}

///|
/// Update a SumTree leaf priority at slot `data_idx` (`O(log N)`).
pub fn PrioritizedReplayBuffer::update_priority(
  self : PrioritizedReplayBuffer,
  data_idx : Int32,
  priority : Double,
) -> Unit {
  if data_idx < 0 || data_idx >= self.capacity {
    return
  }
  let p = if priority > 1.0e-8 { priority } else { 1.0e-8 }
  let leaf = data_idx + self.capacity - 1
  let delta = p - self.tree[leaf]
  let mut idx = leaf
  self.tree[idx] = p
  while idx > 0 {
    idx = (idx - 1) / 2
    self.tree[idx] = self.tree[idx] + delta
  }
}

///|
/// Proportional SumTree sampling returning `(data_indices, transitions, is_weights)`.
pub fn PrioritizedReplayBuffer::sample(
  self : PrioritizedReplayBuffer,
  batch_size : Int32,
  beta~ : Double = 0.4,
  seed~ : UInt64 = 42UL,
) -> (Array[Int32], Array[Transition], Array[Double]) {
  let total = self.tree[0]
  if self.count == 0 || total <= 0.0 || batch_size <= 0 {
    return ([], [], [])
  }
  let rng = @moonrand.seeded(seed_bytes(seed))
  let idxs : Array[Int32] = []
  let trs : Array[Transition] = []
  let ws : Array[Double] = []
  let seg = total / batch_size.to_double()
  let mut max_w = 0.0
  let n_f = self.count.to_double()
  for b = 0; b < batch_size; b = b + 1 {
    let target = (b.to_double() + @moonrand.random(rng)) * seg
    let mut idx = 0
    let mut rem = target
    while idx < self.capacity - 1 {
      let left = 2 * idx + 1
      let right = left + 1
      if rem <= self.tree[left] {
        idx = left
      } else {
        rem = rem - self.tree[left]
        idx = right
      }
    }
    let data_idx = idx - (self.capacity - 1)
    let prio = if self.tree[idx] > 1.0e-12 { self.tree[idx] } else { 1.0e-12 }
    let prob = prio / total
    let w = @math.pow(n_f * prob, -beta)
    if w > max_w {
      max_w = w
    }
    match self.items[data_idx] {
      Some(tr) => {
        idxs.push(data_idx)
        trs.push(tr)
        ws.push(w)
      }
      None => ()
    }
  }
  let norm_ws : Array[Double] = []
  let inv_max = if max_w > 1.0e-12 { 1.0 / max_w } else { 1.0 }
  for w in ws {
    norm_ws.push(w * inv_max)
  }
  (idxs, trs, norm_ws)
}

///|
/// N-step discounted return accumulator flushing on horizon `n` or terminal state.
pub struct NStepBuffer {
  n : Int32
  gamma : Double
  queue : Array[Transition]
}

///|
pub fn NStepBuffer::new(n~ : Int32 = 3, gamma~ : Double = 0.99) -> NStepBuffer {
  { n: if n < 1 { 1 } else { n }, gamma, queue: [], }
}

///|
pub fn NStepBuffer::push(self : NStepBuffer, tr : Transition) -> Transition? {
  self.queue.push(tr)
  if !tr.done && self.queue.length() < self.n {
    return None
  }
  let mut r_sum = 0.0
  let mut disc = 1.0
  for item in self.queue {
    r_sum = r_sum + disc * item.reward
    disc = disc * self.gamma
    if item.done {
      break
    }
  }
  let first = self.queue[0]
  let last = self.queue[self.queue.length() - 1]
  let out : Transition = {
    obs: first.obs,
    action: first.action,
    reward: r_sum,
    next_obs: last.next_obs,
    done: last.done,
  }
  if tr.done {
    self.queue.clear()
  } else {
    let _ = self.queue.remove(0)
  }
  Some(out)
}

///|
/// Goal-conditioned transition for Hindsight Experience Replay (`HER`).
pub(all) struct GoalTransition {
  obs : Array[Double]
  action : Int32
  achieved_goal : Array[Double]
  desired_goal : Array[Double]
  reward : Double
  done : Bool
}

///|
/// Hindsight Experience Replay buffer relabeling failed goals with achieved future goals.
pub struct HerBuffer {
  inner : ReplayBuffer
  k_relabel : Int32
}

///|
pub fn HerBuffer::new(
  capacity~ : Int32 = 1024,
  k_relabel~ : Int32 = 2,
) -> HerBuffer {
  { inner: ReplayBuffer::new(capacity~), k_relabel, }
}

///|
pub fn HerBuffer::push_episode(
  self : HerBuffer,
  episode : Array[GoalTransition],
) -> Unit {
  let n = episode.length()
  for t = 0; t < n; t = t + 1 {
    let gt = episode[t]
    self.inner.push({
      obs: gt.obs,
      action: gt.action,
      reward: gt.reward,
      next_obs: gt.achieved_goal,
      done: gt.done,
    })
    for k = 1; k <= self.k_relabel && t + k < n; k = k + 1 {
      let fut = episode[t + k].achieved_goal
      let mut dist2 = 0.0
      for i = 0; i < fut.length() && i < gt.achieved_goal.length(); i = i + 1 {
        let d = gt.achieved_goal[i] - fut[i]
        dist2 = dist2 + d * d
      }
      let relabeled_r = if dist2 < 1.0e-6 { 0.0 } else { -1.0 }
      self.inner.push({
        obs: gt.obs,
        action: gt.action,
        reward: relabeled_r,
        next_obs: fut,
        done: relabeled_r == 0.0,
      })
    }
  }
}

///|
pub fn HerBuffer::size(self : HerBuffer) -> Int32 {
  self.inner.items.length()
}

///|
/// On-policy rollout buffer storing values, log-probabilities and computing GAE.
pub struct GaeRolloutBuffer {
  obs : Array[Array[Double]]
  actions : Array[Int32]
  rewards : Array[Double]
  values : Array[Double]
  logprobs : Array[Double]
  dones : Array[Bool]
}

///|
pub fn GaeRolloutBuffer::new() -> GaeRolloutBuffer {
  { obs: [], actions: [], rewards: [], values: [], logprobs: [], dones: [], }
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
}

///|
pub fn GaeRolloutBuffer::compute_advantages(
  self : GaeRolloutBuffer,
  next_value~ : Double = 0.0,
  gamma~ : Double = 0.99,
  lam~ : Double = 0.95,
) -> (Array[Double], Array[Double]) {
  compute_gae(self.rewards, self.values, self.dones, next_value~, gamma~, lam~)
}

///|
/// Convert episode lists of `Transition` directly into `@moondata/dataset.TrajectoryDataset`.
pub fn to_trajectory_dataset(
  episodes : Array[Array[Transition]],
) -> @dataset.TrajectoryDataset {
  let converted : Array[Array[@dataset.Transition]] = []
  for ep in episodes {
    let out_ep : Array[@dataset.Transition] = []
    for tr in ep {
      out_ep.push(
        @dataset.Transition::new(
          tr.obs,
          [tr.action.to_double()],
          tr.reward,
          terminated=tr.done,
        ),
      )
    }
    converted.push(out_ep)
  }
  @dataset.TrajectoryDataset::new(converted)
}

///|
/// Convert a `@moondata/dataset.TrajectoryDataset` back into episode transition lists.
pub fn from_trajectory_dataset(
  ds : @dataset.TrajectoryDataset,
) -> Array[Array[Transition]] raise @col.Refused {
  let out : Array[Array[Transition]] = []
  for e = 0; e < ds.episode_count(); e = e + 1 {
    let raw_ep = ds.episode(e)
    let ep : Array[Transition] = []
    for i = 0; i < raw_ep.length(); i = i + 1 {
      let tr = raw_ep[i]
      let next_obs = if i + 1 < raw_ep.length() {
        raw_ep[i + 1].obs
      } else {
        tr.obs
      }
      let act = if tr.action.length() > 0 { tr.action[0].to_int() } else { 0 }
      ep.push({
        obs: tr.obs,
        action: act,
        reward: tr.reward,
        next_obs,
        done: tr.terminated || tr.truncated,
      })
    }
    out.push(ep)
  }
  out
}

///|
/// Extract fixed-length sliding trajectory windows from `@moondata/dataset.TrajectoryDataset`.
pub fn trajectory_windows(
  ds : @dataset.TrajectoryDataset,
  size~ : Int32,
  stride~ : Int32 = 1,
) -> Array[Array[@dataset.Transition]] raise @col.Refused {
  ds.window_slices(size~, stride~)
}

///|
/// Interquartile mean (IQM) with stratified bootstrap CI delegating to `@moonstat/metrics`.
pub fn eval_iqm_ci(
  runs : Array[Array[Double]],
  level~ : Double = 0.95,
  n_boot~ : Int32 = 200,
  seed~ : UInt64 = 42UL,
) -> (Double, Double, Double) {
  let res = @stat_metrics.iqm_bootstrap_ci(runs, level~, n_boot~, seed~) catch {
    _ => return (0.0, 0.0, 0.0)
  }
  (res.iqm, res.ci.lower, res.ci.upper)
}
