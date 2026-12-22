///|
pub(all) struct Transition {
  obs : Array[Double]
  action : Int32
  reward : Double
  next_obs : Array[Double]
  done : Bool
}

///|
pub struct ReplayBuffer {
  capacity : Int32
  items : Array[Transition]
  mut pos : Int32
}

///|
pub fn ReplayBuffer::new(capacity~ : Int32 = 1024) -> ReplayBuffer {
  { capacity, items: [], pos: 0, }
}

///|
pub fn ReplayBuffer::push(self : ReplayBuffer, tr : Transition) -> Unit {
  if self.items.length() < self.capacity {
    self.items.push(tr)
  } else {
    self.items[self.pos] = tr
  }
  self.pos = (self.pos + 1) % self.capacity
}

///|
pub fn ReplayBuffer::sample(
  self : ReplayBuffer,
  batch_size : Int32,
  seed~ : UInt64 = 42UL,
) -> Array[Transition] {
  let n = self.items.length()
  if n == 0 {
    return []
  }
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let out : Array[Transition] = []
  for _i = 0; _i < batch_size; _i = _i + 1 {
    let idx = @moonrand.randint(rng, 0L, (n - 1).to_int64()).to_int() % n
    out.push(self.items[idx])
  }
  out
}

///|
/// Prioritized Experience Replay (SumTree) buffer.
pub struct PrioritizedReplayBuffer {
  capacity : Int32
  tree : Array[Double]
  items : Array[Transition?]
  mut pos : Int32
  mut count : Int32
}

///|
pub fn PrioritizedReplayBuffer::new(
  capacity~ : Int32 = 256,
) -> PrioritizedReplayBuffer {
  {
    capacity,
    tree: Array::make(2 * capacity - 1, 0.0),
    items: Array::make(capacity, None),
    pos: 0,
    count: 0,
  }
}

///|
pub fn PrioritizedReplayBuffer::push(
  self : PrioritizedReplayBuffer,
  tr : Transition,
  priority : Double,
) -> Unit {
  let leaf = self.pos + self.capacity - 1
  self.items[self.pos] = Some(tr)
  let delta = priority - self.tree[leaf]
  let mut idx = leaf
  self.tree[idx] = priority
  while idx > 0 {
    idx = (idx - 1) / 2
    self.tree[idx] = self.tree[idx] + delta
  }
  self.pos = (self.pos + 1) % self.capacity
  if self.count < self.capacity {
    self.count = self.count + 1
  }
}

///|
pub fn PrioritizedReplayBuffer::total_priority(
  self : PrioritizedReplayBuffer,
) -> Double {
  self.tree[0]
}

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
