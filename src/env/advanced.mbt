///|
pub fn seed_bytes(seed : UInt64) -> Bytes {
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
/// Clip each continuous action element into `[low[i], high[i]]`.
pub fn clip_action(
  action : Array[Double],
  low : Array[Double],
  high : Array[Double],
) -> Array[Double] {
  let out : Array[Double] = []
  for i = 0; i < action.length(); i = i + 1 {
    let v = action[i]
    let lo = low[i]
    let hi = high[i]
    out.push(if v < lo { lo } else if v > hi { hi } else { v })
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
/// Online Welford mean/variance observation normalizer wrapper.
pub struct NormalizeObsEnv[E] {
  inner : E
  mut count : Int32
  mut mean : Array[Double]
  mut m2 : Array[Double]
}

///|
pub fn[E] NormalizeObsEnv::new(inner : E) -> NormalizeObsEnv[E] {
  { inner, count: 0, mean: [], m2: [], }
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
  self.count = self.count + 1
  let c = self.count.to_double()
  let out = Array::make(obs.length(), 0.0)
  for i = 0; i < obs.length(); i = i + 1 {
    let delta = obs[i] - self.mean[i]
    self.mean[i] = self.mean[i] + delta / c
    let delta2 = obs[i] - self.mean[i]
    self.m2[i] = self.m2[i] + delta * delta2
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
/// Online discounted-return variance reward normalizer wrapper.
pub struct NormalizeRewardEnv[E] {
  inner : E
  gamma : Double
  mut ret : Double
  mut count : Double
  mut mean : Double
  mut m2 : Double
}

///|
pub fn[E] NormalizeRewardEnv::new(
  inner : E,
  gamma~ : Double = 0.99,
) -> NormalizeRewardEnv[E] {
  { inner, gamma, ret: 0.0, count: 0.0, mean: 0.0, m2: 1.0, }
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
  self.ret = self.ret * self.gamma + sr.reward
  self.count = self.count + 1.0
  let d = self.ret - self.mean
  self.mean = self.mean + d / self.count
  self.m2 = self.m2 + d * (self.ret - self.mean)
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
/// Deterministic K-armed Gaussian bandit environment.
pub struct BanditEnv {
  means : Array[Double]
  sigma : Double
  rng : @moonrand.StdRng
}

///|
pub fn BanditEnv::new(
  means : Array[Double],
  sigma~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> BanditEnv {
  { means: means.copy(), sigma, rng: @moonrand.seeded(seed_bytes(seed)), }
}

///|
pub impl Env for BanditEnv with fn obs_space(_self) {
  Discrete(1)
}

///|
pub impl Env for BanditEnv with fn act_space(self) {
  Discrete(self.means.length())
}

///|
pub impl Env for BanditEnv with fn reset(_self) {
  [0.0]
}

///|
pub impl Env for BanditEnv with fn step(self, action) {
  let a = if action < 0 {
    0
  } else if action >= self.means.length() {
    self.means.length() - 1
  } else {
    action
  }
  let r = self.means[a] + @moonrand.gauss(self.rng, mu=0.0, sigma=self.sigma)
  { obs: [0.0], reward: r, terminated: true, truncated: false, }
}

///|
/// Deterministic gridworld environment with goal reward `+10.0` and step cost `-0.1`.
pub struct GridWorldEnv {
  width : Int32
  height : Int32
  max_steps : Int32
  mut x : Int32
  mut y : Int32
  mut steps : Int32
}

///|
pub fn GridWorldEnv::new(
  width~ : Int32 = 4,
  height~ : Int32 = 4,
  max_steps~ : Int32 = 50,
) -> GridWorldEnv {
  { width, height, max_steps, x: 0, y: 0, steps: 0, }
}

///|
pub impl Env for GridWorldEnv with fn obs_space(self) {
  Box(low=[0.0, 0.0], high=[
    (self.width - 1).to_double(),
    (self.height - 1).to_double(),
  ])
}

///|
pub impl Env for GridWorldEnv with fn act_space(_self) {
  Discrete(4)
}

///|
pub impl Env for GridWorldEnv with fn reset(self) {
  self.x = 0
  self.y = 0
  self.steps = 0
  [0.0, 0.0]
}

///|
pub impl Env for GridWorldEnv with fn step(self, action) {
  match action {
    0 => if self.y > 0 { self.y = self.y - 1 }
    1 => if self.y < self.height - 1 { self.y = self.y + 1 }
    2 => if self.x > 0 { self.x = self.x - 1 }
    _ => if self.x < self.width - 1 { self.x = self.x + 1 }
  }
  self.steps = self.steps + 1
  let goal = self.x == self.width - 1 && self.y == self.height - 1
  let trunc = !goal && self.steps >= self.max_steps
  {
    obs: [self.x.to_double(), self.y.to_double()],
    reward: if goal {
      10.0
    } else {
      -0.1
    },
    terminated: goal,
    truncated: trunc,
  }
}

///|
/// Classic MountainCar sparse-reward dynamics environment (`actions: 0=left, 1=coast, 2=right`).
pub struct MountainCarEnv {
  max_steps : Int32
  mut pos : Double
  mut vel : Double
  mut steps : Int32
}

///|
pub fn MountainCarEnv::new(max_steps~ : Int32 = 200) -> MountainCarEnv {
  { max_steps, pos: -0.5, vel: 0.0, steps: 0, }
}

///|
pub impl Env for MountainCarEnv with fn obs_space(_self) {
  Box(low=[-1.2, -0.07], high=[0.6, 0.07])
}

///|
pub impl Env for MountainCarEnv with fn act_space(_self) {
  Discrete(3)
}

///|
pub impl Env for MountainCarEnv with fn reset(self) {
  self.pos = -0.5
  self.vel = 0.0
  self.steps = 0
  [-0.5, 0.0]
}

///|
pub impl Env for MountainCarEnv with fn step(self, action) {
  let force = (action - 1).to_double() * 0.001
  let mut nv = self.vel + force - 0.0025 * @math.cos(3.0 * self.pos)
  if nv < -0.07 {
    nv = -0.07
  } else if nv > 0.07 {
    nv = 0.07
  }
  let mut np = self.pos + nv
  if np < -1.2 {
    np = -1.2
    nv = 0.0
  } else if np > 0.6 {
    np = 0.6
  }
  self.pos = np
  self.vel = nv
  self.steps = self.steps + 1
  let done = np >= 0.5
  let trunc = !done && self.steps >= self.max_steps
  {
    obs: [np, nv],
    reward: if done {
      0.0
    } else {
      -1.0
    },
    terminated: done,
    truncated: trunc,
  }
}

///|
/// Classic Pendulum inverted-pendulum environment supporting continuous and discretized torque.
pub struct PendulumEnv {
  max_steps : Int32
  mut theta : Double
  mut theta_dot : Double
  mut steps : Int32
}

///|
pub fn PendulumEnv::new(max_steps~ : Int32 = 200) -> PendulumEnv {
  { max_steps, theta: 1.0, theta_dot: 0.0, steps: 0, }
}

///|
pub fn PendulumEnv::step_continuous(
  self : PendulumEnv,
  torque : Double,
) -> StepResult {
  let u = if torque < -2.0 { -2.0 } else if torque > 2.0 { 2.0 } else { torque }
  let th = self.theta
  let thd = self.theta_dot
  let cost = th * th + 0.1 * thd * thd + 0.001 * u * u
  let dt = 0.05
  let new_thd = thd + (15.0 * @math.sin(th) + 3.0 * u) * dt
  let clamped_thd = if new_thd < -8.0 {
    -8.0
  } else if new_thd > 8.0 {
    8.0
  } else {
    new_thd
  }
  self.theta = th + clamped_thd * dt
  self.theta_dot = clamped_thd
  self.steps = self.steps + 1
  let trunc = self.steps >= self.max_steps
  {
    obs: [@math.cos(self.theta), @math.sin(self.theta), self.theta_dot],
    reward: -cost,
    terminated: false,
    truncated: trunc,
  }
}

///|
pub impl Env for PendulumEnv with fn obs_space(_self) {
  Box(low=[-1.0, -1.0, -8.0], high=[1.0, 1.0, 8.0])
}

///|
pub impl Env for PendulumEnv with fn act_space(_self) {
  Box(low=[-2.0], high=[2.0])
}

///|
pub impl Env for PendulumEnv with fn reset(self) {
  self.theta = 1.0
  self.theta_dot = 0.0
  self.steps = 0
  [@math.cos(1.0), @math.sin(1.0), 0.0]
}

///|
pub impl Env for PendulumEnv with fn step(self, action) {
  let u = match action {
    0 => -2.0
    1 => 0.0
    _ => 2.0
  }
  self.step_continuous(u)
}

///|
/// Two-player normal-form matrix payoff game (`payoffs[a0][a1]`).
pub struct MatrixGameEnv {
  payoffs : Array[Array[Double]]
}

///|
pub fn MatrixGameEnv::new(payoffs : Array[Array[Double]]) -> MatrixGameEnv {
  { payoffs, }
}

///|
pub fn MatrixGameEnv::step_joint(
  self : MatrixGameEnv,
  a0 : Int32,
  a1 : Int32,
) -> (Double, Double) {
  let r0 = self.payoffs[a0][a1]
  (r0, -r0)
}
