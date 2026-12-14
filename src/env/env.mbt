///|
#derive(Eq, @debug.Debug)
pub(all) enum Space {
  Discrete(Int32)
  Box(low~ : Array[Double], high~ : Array[Double])
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct StepResult {
  obs : Array[Double]
  reward : Double
  terminated : Bool
  truncated : Bool
}

///|
/// Open Gymnasium-style environment contract.
pub(open) trait Env {
  fn obs_space(Self) -> Space
  fn act_space(Self) -> Space
  fn reset(Self) -> Array[Double]
  fn step(Self, Int32) -> StepResult
}

///|
/// Classic CartPole-v1 continuous dynamics environment.
pub struct CartPoleEnv {
  mut state : Array[Double]
  mut steps : Int32
  max_steps : Int32
}

///|
pub fn CartPoleEnv::new(max_steps~ : Int32 = 200) -> CartPoleEnv {
  { state: [0.0, 0.0, 0.0, 0.0], steps: 0, max_steps, }
}

///|
pub impl Env for CartPoleEnv with fn obs_space(_self) {
  Box(low=[-4.8, -1.0e9, -0.418, -1.0e9], high=[4.8, 1.0e9, 0.418, 1.0e9])
}

///|
pub impl Env for CartPoleEnv with fn act_space(_self) {
  Discrete(2)
}

///|
pub impl Env for CartPoleEnv with fn reset(self) {
  self.state = [0.01, 0.0, -0.01, 0.0]
  self.steps = 0
  self.state.copy()
}

///|
pub impl Env for CartPoleEnv with fn step(self, action) {
  let x = self.state[0]
  let x_dot = self.state[1]
  let theta = self.state[2]
  let theta_dot = self.state[3]
  let force = if action == 1 { 10.0 } else { -10.0 }
  let g = 9.8
  let m_c = 1.0
  let m_p = 0.1
  let total_m = m_c + m_p
  let l = 0.5
  let polemass_l = m_p * l
  let cos_t = @math.cos(theta)
  let sin_t = @math.sin(theta)
  let temp = (force + polemass_l * theta_dot * theta_dot * sin_t) / total_m
  let theta_acc = (g * sin_t - cos_t * temp) /
    (l * (4.0 / 3.0 - m_p * cos_t * cos_t / total_m))
  let x_acc = temp - polemass_l * theta_acc * cos_t / total_m
  let tau = 0.02
  let nx = x + tau * x_dot
  let nx_dot = x_dot + tau * x_acc
  let nth = theta + tau * theta_dot
  let nth_dot = theta_dot + tau * theta_acc
  self.state = [nx, nx_dot, nth, nth_dot]
  self.steps = self.steps + 1
  let terminated = nx.abs() > 2.4 || nth.abs() > 0.20943951023931953
  let truncated = !terminated && self.steps >= self.max_steps
  {
    obs: self.state.copy(),
    reward: if terminated {
      0.0
    } else {
      1.0
    },
    terminated,
    truncated,
  }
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
