///|
/// Wraps any `Env`, enforcing a hard horizon limit via `truncated = true`.
pub struct TimeLimitEnv[E] {
  inner : E
  max_steps : Int32
  mut steps : Int32
}

///|
pub fn[E] TimeLimitEnv::new(
  inner : E,
  max_steps~ : Int32 = 100,
) -> TimeLimitEnv[E] {
  { inner, max_steps, steps: 0, }
}

///|
pub impl[E : Env] Env for TimeLimitEnv[E] with fn obs_space(self) {
  Env::obs_space(self.inner)
}

///|
pub impl[E : Env] Env for TimeLimitEnv[E] with fn act_space(self) {
  Env::act_space(self.inner)
}

///|
pub impl[E : Env] Env for TimeLimitEnv[E] with fn reset(self) {
  self.steps = 0
  Env::reset(self.inner)
}

///|
pub impl[E : Env] Env for TimeLimitEnv[E] with fn step(self, action) {
  let sr = Env::step(self.inner, action)
  self.steps = self.steps + 1
  let trunc = sr.truncated || (!sr.terminated && self.steps >= self.max_steps)
  {
    obs: sr.obs,
    reward: sr.reward,
    terminated: sr.terminated,
    truncated: trunc,
  }
}

///|
/// Online Welford mean/variance observation normalizer wrapper with training/eval freeze control.
pub struct NormalizeObsEnv[E] {
  inner : E
  mut count : Int32
  mut mean : Array[Double]
  mut m2 : Array[Double]
  mut training : Bool
}

///|
pub fn[E] NormalizeObsEnv::new(inner : E) -> NormalizeObsEnv[E] {
  { inner, count: 0, mean: [], m2: [], training: true, }
}

///|
/// Enable or freeze running observation mean/variance statistics (set `false` during evaluation).
pub fn[E] NormalizeObsEnv::set_training(
  self : NormalizeObsEnv[E],
  training : Bool,
) -> Unit {
  self.training = training
}

///|
fn[E] NormalizeObsEnv::normalize(
  self : NormalizeObsEnv[E],
  obs : Array[Double],
) -> Array[Double] {
  if self.mean.length() != obs.length() {
    self.mean = Array::make(obs.length(), 0.0)
    self.m2 = Array::make(obs.length(), 1.0)
  }
  if self.training {
    self.count = self.count + 1
    let c = self.count.to_double()
    for i = 0; i < obs.length(); i = i + 1 {
      let delta = obs[i] - self.mean[i]
      self.mean[i] = self.mean[i] + delta / c
      let delta2 = obs[i] - self.mean[i]
      self.m2[i] = self.m2[i] + delta * delta2
    }
  }
  let c = self.count.to_double()
  let out = Array::make(obs.length(), 0.0)
  for i = 0; i < obs.length(); i = i + 1 {
    let var_ = if self.count > 1 { self.m2[i] / (c - 1.0) } else { 1.0 }
    let sd = (var_ + 1.0e-8).sqrt()
    out[i] = (obs[i] - self.mean[i]) / sd
  }
  out
}

///|
pub impl[E : Env] Env for NormalizeObsEnv[E] with fn obs_space(self) {
  Env::obs_space(self.inner)
}

///|
pub impl[E : Env] Env for NormalizeObsEnv[E] with fn act_space(self) {
  Env::act_space(self.inner)
}

///|
pub impl[E : Env] Env for NormalizeObsEnv[E] with fn reset(self) {
  self.normalize(Env::reset(self.inner))
}

///|
pub impl[E : Env] Env for NormalizeObsEnv[E] with fn step(self, action) {
  let sr = Env::step(self.inner, action)
  {
    obs: self.normalize(sr.obs),
    reward: sr.reward,
    terminated: sr.terminated,
    truncated: sr.truncated,
  }
}

///|
/// Online discounted-return variance reward normalizer wrapper with training/eval freeze control.
pub struct NormalizeRewardEnv[E] {
  inner : E
  gamma : Double
  mut ret : Double
  mut count : Double
  mut mean : Double
  mut m2 : Double
  mut training : Bool
}

///|
pub fn[E] NormalizeRewardEnv::new(
  inner : E,
  gamma~ : Double = 0.99,
) -> NormalizeRewardEnv[E] {
  { inner, gamma, ret: 0.0, count: 0.0, mean: 0.0, m2: 1.0, training: true, }
}

///|
/// Enable or freeze running reward variance statistics (set `false` during evaluation).
pub fn[E] NormalizeRewardEnv::set_training(
  self : NormalizeRewardEnv[E],
  training : Bool,
) -> Unit {
  self.training = training
}

///|
pub impl[E : Env] Env for NormalizeRewardEnv[E] with fn obs_space(self) {
  Env::obs_space(self.inner)
}

///|
pub impl[E : Env] Env for NormalizeRewardEnv[E] with fn act_space(self) {
  Env::act_space(self.inner)
}

///|
pub impl[E : Env] Env for NormalizeRewardEnv[E] with fn reset(self) {
  self.ret = 0.0
  Env::reset(self.inner)
}

///|
pub impl[E : Env] Env for NormalizeRewardEnv[E] with fn step(self, action) {
  let sr = Env::step(self.inner, action)
  if self.training {
    self.ret = self.ret * self.gamma + sr.reward
    self.count = self.count + 1.0
    let d = self.ret - self.mean
    self.mean = self.mean + d / self.count
    self.m2 = self.m2 + d * (self.ret - self.mean)
  }
  let var_ = if self.count > 1.0 { self.m2 / (self.count - 1.0) } else { 1.0 }
  let scaled = sr.reward / (var_ + 1.0e-8).sqrt()
  if sr.terminated || sr.truncated {
    self.ret = 0.0
  }
  {
    obs: sr.obs,
    reward: scaled,
    terminated: sr.terminated,
    truncated: sr.truncated,
  }
}

///|
/// Stacks the most recent `k` observations into a single flat vector.
pub struct FrameStackEnv[E] {
  inner : E
  k : Int32
  mut frames : Array[Array[Double]]
}

///|
pub fn[E] FrameStackEnv::new(inner : E, k~ : Int32 = 3) -> FrameStackEnv[E] {
  { inner, k: if k < 1 { 1 } else { k }, frames: [], }
}

///|
fn[E] FrameStackEnv::flatten(self : FrameStackEnv[E]) -> Array[Double] {
  let out : Array[Double] = []
  for f in self.frames {
    for v in f {
      out.push(v)
    }
  }
  out
}

///|
pub impl[E : Env] Env for FrameStackEnv[E] with fn obs_space(self) {
  Env::obs_space(self.inner)
}

///|
pub impl[E : Env] Env for FrameStackEnv[E] with fn act_space(self) {
  Env::act_space(self.inner)
}

///|
pub impl[E : Env] Env for FrameStackEnv[E] with fn reset(self) {
  let obs = Env::reset(self.inner)
  self.frames = []
  for _i = 0; _i < self.k; _i = _i + 1 {
    self.frames.push(obs.copy())
  }
  self.flatten()
}

///|
pub impl[E : Env] Env for FrameStackEnv[E] with fn step(self, action) {
  let sr = Env::step(self.inner, action)
  if self.frames.length() >= self.k {
    let _ = self.frames.remove(0)
  }
  self.frames.push(sr.obs.copy())
  {
    obs: self.flatten(),
    reward: sr.reward,
    terminated: sr.terminated,
    truncated: sr.truncated,
  }
}

///|
/// Records cumulative episode returns and lengths without altering dynamics.
pub struct RecordEpisodeStatsEnv[E] {
  inner : E
  mut cur_ret : Double
  mut cur_len : Int32
  episode_returns : Array[Double]
  episode_lengths : Array[Int32]
}

///|
pub fn[E] RecordEpisodeStatsEnv::new(inner : E) -> RecordEpisodeStatsEnv[E] {
  { inner, cur_ret: 0.0, cur_len: 0, episode_returns: [], episode_lengths: [], }
}

///|
pub impl[E : Env] Env for RecordEpisodeStatsEnv[E] with fn obs_space(self) {
  Env::obs_space(self.inner)
}

///|
pub impl[E : Env] Env for RecordEpisodeStatsEnv[E] with fn act_space(self) {
  Env::act_space(self.inner)
}

///|
pub impl[E : Env] Env for RecordEpisodeStatsEnv[E] with fn reset(self) {
  self.cur_ret = 0.0
  self.cur_len = 0
  Env::reset(self.inner)
}

///|
pub impl[E : Env] Env for RecordEpisodeStatsEnv[E] with fn step(self, action) {
  let sr = Env::step(self.inner, action)
  self.cur_ret = self.cur_ret + sr.reward
  self.cur_len = self.cur_len + 1
  if sr.terminated || sr.truncated {
    self.episode_returns.push(self.cur_ret)
    self.episode_lengths.push(self.cur_len)
    self.cur_ret = 0.0
    self.cur_len = 0
  }
  sr
}

///|
/// Action-mask safety guard wrapper rejecting disallowed discrete actions before forwarding to `inner`.
pub struct MaskGuard[E] {
  inner : E
  mask_fn : () -> Array[Bool]
}

///|
pub fn[E] MaskGuard::new(
  inner : E,
  mask_fn : () -> Array[Bool],
) -> MaskGuard[E] {
  { inner, mask_fn, }
}

///|
/// Step the wrapped environment only after verifying `action` against the active legality mask.
#callsite(autofill(loc))
pub fn[E : Env] MaskGuard::step_checked(
  self : MaskGuard[E],
  action : Int32,
  loc~ : SourceLoc,
) -> StepResult raise @jax_spec.Refused {
  let mask = (self.mask_fn)()
  let safe = guard_masked_action(action, mask[:], loc~)
  Env::step(self.inner, safe)
}
