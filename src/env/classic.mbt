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
