///|
/// Vectorized step output preserving pre-reset `final_obs` on auto-reset transitions.
#derive(Eq, @debug.Debug)
pub(all) struct VecStepResult {
  obs : Array[Double]
  reward : Double
  terminated : Bool
  truncated : Bool
  final_obs : Array[Double]?
}

///|
/// Vectorized synchronous `VecEnv` running `N` parallel environments.
pub struct VecEnv[E] {
  envs : Array[E]
}

///|
pub fn[E] VecEnv::new(envs : Array[E]) -> VecEnv[E] {
  { envs, }
}

///|
pub fn[E : Env] VecEnv::reset_all(self : VecEnv[E]) -> Array[Array[Double]] {
  let out : Array[Array[Double]] = []
  for e in self.envs {
    out.push(Env::reset(e))
  }
  out
}

///|
pub fn[E : Env] VecEnv::step_all(
  self : VecEnv[E],
  actions : Array[Int32],
) -> Array[StepResult] {
  let out : Array[StepResult] = []
  for i = 0; i < self.envs.length(); i = i + 1 {
    let res = Env::step(self.envs[i], actions[i])
    if res.terminated || res.truncated {
      let _ = Env::reset(self.envs[i])
    }
    out.push(res)
  }
  out
}

///|
/// Step every vectorized sub-environment and automatically reset finished ones.
pub fn[E : Env] VecEnv::step_autoreset(
  self : VecEnv[E],
  actions : Array[Int32],
) -> Array[StepResult] {
  let out : Array[StepResult] = []
  for i = 0; i < self.envs.length(); i = i + 1 {
    let res = Env::step(self.envs[i], actions[i])
    if res.terminated || res.truncated {
      let reset_obs = Env::reset(self.envs[i])
      out.push({
        obs: reset_obs,
        reward: res.reward,
        terminated: res.terminated,
        truncated: res.truncated,
      })
    } else {
      out.push(res)
    }
  }
  out
}

///|
/// Step every vectorized sub-environment while preserving pre-reset `final_obs` on done lanes.
pub fn[E : Env] VecEnv::step_autoreset_final(
  self : VecEnv[E],
  actions : Array[Int32],
) -> Array[VecStepResult] {
  let out : Array[VecStepResult] = []
  for i = 0; i < self.envs.length(); i = i + 1 {
    let res = Env::step(self.envs[i], actions[i])
    if res.terminated || res.truncated {
      let final_obs = res.obs.copy()
      let reset_obs = Env::reset(self.envs[i])
      out.push({
        obs: reset_obs,
        reward: res.reward,
        terminated: res.terminated,
        truncated: res.truncated,
        final_obs: Some(final_obs),
      })
    } else {
      out.push({
        obs: res.obs,
        reward: res.reward,
        terminated: false,
        truncated: false,
        final_obs: None,
      })
    }
  }
  out
}

///|
/// Contiguous flat-buffer synchronous vectorized environment avoiding per-step nested allocations.
pub struct SyncVectorEnv[E] {
  envs : Array[E]
  obs_dim : Int32
  obs_buf : Array[Double]
  rew_buf : Array[Double]
  term_buf : Array[Bool]
  trunc_buf : Array[Bool]
  final_obs_buf : Array[Array[Double]?]
}

///|
pub fn[E] SyncVectorEnv::new(
  envs : Array[E],
  obs_dim : Int32,
) -> SyncVectorEnv[E] {
  let n = envs.length()
  {
    envs,
    obs_dim,
    obs_buf: Array::make(n * obs_dim, 0.0),
    rew_buf: Array::make(n, 0.0),
    term_buf: Array::make(n, false),
    trunc_buf: Array::make(n, false),
    final_obs_buf: Array::make(n, None),
  }
}

///|
pub fn[E] SyncVectorEnv::num_envs(self : SyncVectorEnv[E]) -> Int32 {
  self.envs.length()
}

///|
fn[E] SyncVectorEnv::write_obs(
  self : SyncVectorEnv[E],
  idx : Int32,
  obs : Array[Double],
) -> Unit {
  let base = idx * self.obs_dim
  for j = 0; j < self.obs_dim && j < obs.length(); j = j + 1 {
    self.obs_buf[base + j] = obs[j]
  }
}

///|
/// Reset all lanes into the flat observation buffer and return a `[N, obs_dim]` tensor.
pub fn[E : Env] SyncVectorEnv::reset_tensor(
  self : SyncVectorEnv[E],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  for i = 0; i < self.envs.length(); i = i + 1 {
    let obs = Env::reset(self.envs[i])
    self.write_obs(i, obs)
    self.rew_buf[i] = 0.0
    self.term_buf[i] = false
    self.trunc_buf[i] = false
    self.final_obs_buf[i] = None
  }
  @jax_spec.Tensor::from_array(self.obs_buf, shape=[
    self.envs.length(),
    self.obs_dim,
  ])
}

///|
/// Step all lanes in place with autoreset + `final_obs` capture, returning `(obs_tensor, rewards, terminated, truncated)`.
pub fn[E : Env] SyncVectorEnv::step_tensor(
  self : SyncVectorEnv[E],
  actions : ArrayView[Int32],
) -> (@jax_spec.Tensor, Array[Double], Array[Bool], Array[Bool]) raise @jax_spec.Refused {
  if actions.length() != self.envs.length() {
    raise @jax_spec.ShapeMismatch("SyncVectorEnv action count mismatch")
  }
  for i = 0; i < self.envs.length(); i = i + 1 {
    let res = Env::step(self.envs[i], actions[i])
    self.rew_buf[i] = res.reward
    self.term_buf[i] = res.terminated
    self.trunc_buf[i] = res.truncated
    if res.terminated || res.truncated {
      self.final_obs_buf[i] = Some(res.obs.copy())
      let reset_obs = Env::reset(self.envs[i])
      self.write_obs(i, reset_obs)
    } else {
      self.final_obs_buf[i] = None
      self.write_obs(i, res.obs)
    }
  }
  let obs_t = @jax_spec.Tensor::from_array(self.obs_buf, shape=[
    self.envs.length(),
    self.obs_dim,
  ])
  (obs_t, self.rew_buf.copy(), self.term_buf.copy(), self.trunc_buf.copy())
}

///|
/// Inspect the captured pre-reset observation for lane `idx` on the most recent step.
pub fn[E] SyncVectorEnv::final_obs_at(
  self : SyncVectorEnv[E],
  idx : Int32,
) -> Array[Double]? {
  if idx < 0 || idx >= self.final_obs_buf.length() {
    None
  } else {
    self.final_obs_buf[idx]
  }
}

///|
fn act_to_disc(a : Act) -> Int32 {
  match a {
    Disc(v) => v
    MultiDisc(xs) => if xs.length() > 0 { xs[0] } else { 0 }
    Cont(xs) => if xs.length() > 0 && xs[0] >= 0.0 { 1 } else { 0 }
  }
}

///|
/// Step every vectorized sub-environment using unified `Act` actions while preserving `final_obs`.
pub fn[E : Env] VecEnv::step_acts(
  self : VecEnv[E],
  actions : ArrayView[Act],
) -> Array[VecStepResult] {
  let out : Array[VecStepResult] = []
  for i = 0; i < self.envs.length(); i = i + 1 {
    let res = Env::step(self.envs[i], act_to_disc(actions[i]))
    if res.terminated || res.truncated {
      let final_obs = res.obs.copy()
      let reset_obs = Env::reset(self.envs[i])
      out.push({
        obs: reset_obs,
        reward: res.reward,
        terminated: res.terminated,
        truncated: res.truncated,
        final_obs: Some(final_obs),
      })
    } else {
      out.push({
        obs: res.obs,
        reward: res.reward,
        terminated: false,
        truncated: false,
        final_obs: None,
      })
    }
  }
  out
}

///|
/// Step `SyncVectorEnv` with unified `Act` actions into its flat buffer and return `(obs, rews, term, trunc)`.
pub fn[E : Env] SyncVectorEnv::step_acts_tensor(
  self : SyncVectorEnv[E],
  actions : ArrayView[Act],
) -> (@jax_spec.Tensor, Array[Double], Array[Bool], Array[Bool]) raise @jax_spec.Refused {
  if actions.length() != self.envs.length() {
    raise @jax_spec.ShapeMismatch("SyncVectorEnv action count mismatch")
  }
  let disc : Array[Int32] = []
  for a in actions {
    disc.push(act_to_disc(a))
  }
  self.step_tensor(disc[:])
}

///|
/// Double-buffered ping-pong asynchronous-style vectorized environment with per-lane split seeds.
pub struct AsyncVectorEnv[E] {
  envs : Array[E]
  obs_dim : Int32
  lane_seeds : Array[UInt64]
  buf_obs : Array[Array[Double]]
  buf_rew : Array[Array[Double]]
  buf_term : Array[Array[Bool]]
  buf_trunc : Array[Array[Bool]]
  final_obs_buf : Array[Array[Double]?]
  mut active : Int32
}

///|
pub fn[E] AsyncVectorEnv::new(
  envs : Array[E],
  obs_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> AsyncVectorEnv[E] {
  let n = envs.length()
  let rng = @moonrand.seeded(seed_bytes(seed))
  let lane_seeds : Array[UInt64] = []
  for i = 0; i < n; i = i + 1 {
    let raw = (@moonrand.random(rng) * 1.0e12)
      .to_int64()
      .reinterpret_as_uint64()
    lane_seeds.push(seed ^ raw ^ (i.to_uint64() * 0x9E3779B97F4A7C15UL))
  }
  {
    envs,
    obs_dim,
    lane_seeds,
    buf_obs: [Array::make(n * obs_dim, 0.0), Array::make(n * obs_dim, 0.0)],
    buf_rew: [Array::make(n, 0.0), Array::make(n, 0.0)],
    buf_term: [Array::make(n, false), Array::make(n, false)],
    buf_trunc: [Array::make(n, false), Array::make(n, false)],
    final_obs_buf: Array::make(n, None),
    active: 0,
  }
}

///|
pub fn[E] AsyncVectorEnv::num_envs(self : AsyncVectorEnv[E]) -> Int32 {
  self.envs.length()
}

///|
pub fn[E] AsyncVectorEnv::active_buffer(self : AsyncVectorEnv[E]) -> Int32 {
  self.active
}

///|
pub fn[E] AsyncVectorEnv::seed_of(
  self : AsyncVectorEnv[E],
  idx : Int32,
) -> UInt64 {
  if idx < 0 || idx >= self.lane_seeds.length() {
    0UL
  } else {
    self.lane_seeds[idx]
  }
}

///|
fn[E] AsyncVectorEnv::write_lane(
  self : AsyncVectorEnv[E],
  slot : Int32,
  idx : Int32,
  obs : Array[Double],
) -> Unit {
  let base = idx * self.obs_dim
  for j = 0; j < self.obs_dim && j < obs.length(); j = j + 1 {
    self.buf_obs[slot][base + j] = obs[j]
  }
}

///|
pub fn[E : Env] AsyncVectorEnv::reset_tensor(
  self : AsyncVectorEnv[E],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let next = 1 - self.active
  for i = 0; i < self.envs.length(); i = i + 1 {
    self.write_lane(next, i, Env::reset(self.envs[i]))
    self.buf_rew[next][i] = 0.0
    self.buf_term[next][i] = false
    self.buf_trunc[next][i] = false
    self.final_obs_buf[i] = None
  }
  self.active = next
  @jax_spec.Tensor::from_array(self.buf_obs[next], shape=[
    self.envs.length(),
    self.obs_dim,
  ])
}

///|
pub fn[E : Env] AsyncVectorEnv::step_tensor(
  self : AsyncVectorEnv[E],
  actions : ArrayView[Int32],
) -> (@jax_spec.Tensor, Array[Double], Array[Bool], Array[Bool]) raise @jax_spec.Refused {
  if actions.length() != self.envs.length() {
    raise @jax_spec.ShapeMismatch("AsyncVectorEnv action count mismatch")
  }
  let next = 1 - self.active
  for i = 0; i < self.envs.length(); i = i + 1 {
    let res = Env::step(self.envs[i], actions[i])
    self.buf_rew[next][i] = res.reward
    self.buf_term[next][i] = res.terminated
    self.buf_trunc[next][i] = res.truncated
    if res.terminated || res.truncated {
      self.final_obs_buf[i] = Some(res.obs.copy())
      self.write_lane(next, i, Env::reset(self.envs[i]))
    } else {
      self.final_obs_buf[i] = None
      self.write_lane(next, i, res.obs)
    }
  }
  self.active = next
  let obs_t = @jax_spec.Tensor::from_array(self.buf_obs[next], shape=[
    self.envs.length(),
    self.obs_dim,
  ])
  (
    obs_t,
    self.buf_rew[next].copy(),
    self.buf_term[next].copy(),
    self.buf_trunc[next].copy(),
  )
}

///|
pub fn[E : Env] AsyncVectorEnv::step_acts_tensor(
  self : AsyncVectorEnv[E],
  actions : ArrayView[Act],
) -> (@jax_spec.Tensor, Array[Double], Array[Bool], Array[Bool]) raise @jax_spec.Refused {
  if actions.length() != self.envs.length() {
    raise @jax_spec.ShapeMismatch("AsyncVectorEnv action count mismatch")
  }
  let disc : Array[Int32] = []
  for a in actions {
    disc.push(act_to_disc(a))
  }
  self.step_tensor(disc[:])
}

///|
pub fn[E] AsyncVectorEnv::final_obs_at(
  self : AsyncVectorEnv[E],
  idx : Int32,
) -> Array[Double]? {
  if idx < 0 || idx >= self.final_obs_buf.length() {
    None
  } else {
    self.final_obs_buf[idx]
  }
}
