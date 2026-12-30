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
