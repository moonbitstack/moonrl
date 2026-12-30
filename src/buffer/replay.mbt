///|
/// Single environment transition stored in replay buffers.
pub(all) struct Transition {
  obs : Array[Double]
  action : Int32
  reward : Double
  next_obs : Array[Double]
  done : Bool
}

///|
/// Uniform circular experience replay buffer.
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
  let rng = @moonrand.seeded(seed_bytes(seed))
  let out : Array[Transition] = []
  for _i = 0; _i < batch_size; _i = _i + 1 {
    let idx = @moonrand.randint(rng, 0L, (n - 1).to_int64()).to_int() % n
    out.push(self.items[idx])
  }
  out
}

///|
/// Prioritized Experience Replay (SumTree) buffer with `O(log N)` update and proportional sampling.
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
/// Return total priority mass stored at the SumTree root.
pub fn PrioritizedReplayBuffer::total_priority(
  self : PrioritizedReplayBuffer,
) -> Double {
  self.tree[0]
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
/// Bounded-cache lazy frame replay storage keeping at most `cache_limit` resident decoded frames.
pub struct LazyReplayStorage {
  capacity : Int32
  cache_limit : Int32
  frames : Array[Array[Double]]
  cache_order : Array[Int32]
  mut pos : Int32
}

///|
pub fn LazyReplayStorage::new(
  capacity~ : Int32 = 1024,
  cache_limit~ : Int32 = 64,
) -> LazyReplayStorage {
  {
    capacity,
    cache_limit: if cache_limit < 1 {
      1
    } else {
      cache_limit
    },
    frames: [],
    cache_order: [],
    pos: 0,
  }
}

///|
pub fn LazyReplayStorage::push(
  self : LazyReplayStorage,
  frame : Array[Double],
) -> Int32 {
  let slot = if self.frames.length() < self.capacity {
    let idx = self.frames.length()
    self.frames.push(frame.copy())
    idx
  } else {
    let idx = self.pos
    self.frames[idx] = frame.copy()
    idx
  }
  self.pos = (self.pos + 1) % self.capacity
  slot
}

///|
pub fn LazyReplayStorage::get_cached(
  self : LazyReplayStorage,
  idx : Int32,
) -> Array[Double]? {
  if idx < 0 || idx >= self.frames.length() {
    return None
  }
  if !self.cache_order.contains(idx) {
    if self.cache_order.length() >= self.cache_limit {
      let _ = self.cache_order.remove(0)
    }
    self.cache_order.push(idx)
  }
  Some(self.frames[idx])
}

///|
pub fn LazyReplayStorage::resident_count(self : LazyReplayStorage) -> Int32 {
  self.cache_order.length()
}
