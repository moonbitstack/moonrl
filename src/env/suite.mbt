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
/// Underactuated two-link Acrobot swing-up environment (`actions: 0=-1, 1=0, 2=+1` torque).
pub struct AcrobotEnv {
  max_steps : Int32
  mut th1 : Double
  mut th2 : Double
  mut dth1 : Double
  mut dth2 : Double
  mut steps : Int32
}

///|
pub fn AcrobotEnv::new(max_steps~ : Int32 = 200) -> AcrobotEnv {
  { max_steps, th1: 0.0, th2: 0.0, dth1: 0.0, dth2: 0.0, steps: 0, }
}

///|
pub impl Env for AcrobotEnv with fn obs_space(_self) {
  Box(low=[-1.0, -1.0, -1.0, -1.0, -12.56, -28.27], high=[
    1.0, 1.0, 1.0, 1.0, 12.56, 28.27,
  ])
}

///|
pub impl Env for AcrobotEnv with fn act_space(_self) {
  Discrete(3)
}

///|
pub impl Env for AcrobotEnv with fn reset(self) {
  self.th1 = 0.05
  self.th2 = -0.05
  self.dth1 = 0.0
  self.dth2 = 0.0
  self.steps = 0
  [
    @math.cos(self.th1),
    @math.sin(self.th1),
    @math.cos(self.th2),
    @math.sin(self.th2),
    0.0,
    0.0,
  ]
}

///|
pub impl Env for AcrobotEnv with fn step(self, action) {
  let torque = (action - 1).to_double()
  let dt = 0.05
  let ddth1 = -@math.sin(self.th1) - 0.1 * self.dth1
  let ddth2 = torque - @math.sin(self.th1 + self.th2) - 0.1 * self.dth2
  self.dth1 = self.dth1 + ddth1 * dt
  self.dth2 = self.dth2 + ddth2 * dt
  self.th1 = self.th1 + self.dth1 * dt
  self.th2 = self.th2 + self.dth2 * dt
  self.steps = self.steps + 1
  let tip_y = -@math.cos(self.th1) - @math.cos(self.th1 + self.th2)
  let terminated = tip_y > 1.0
  let truncated = !terminated && self.steps >= self.max_steps
  {
    obs: [
      @math.cos(self.th1),
      @math.sin(self.th1),
      @math.cos(self.th2),
      @math.sin(self.th2),
      self.dth1,
      self.dth2,
    ],
    reward: if terminated {
      0.0
    } else {
      -1.0
    },
    terminated,
    truncated,
  }
}

///|
/// Lightweight deterministic 2D lunar lander environment (`0=noop, 1=left, 2=main, 3=right`).
pub struct LanderEnv {
  max_steps : Int32
  mut x : Double
  mut y : Double
  mut vx : Double
  mut vy : Double
  mut steps : Int32
}

///|
pub fn LanderEnv::new(max_steps~ : Int32 = 200) -> LanderEnv {
  { max_steps, x: 0.0, y: 1.0, vx: 0.0, vy: 0.0, steps: 0, }
}

///|
pub impl Env for LanderEnv with fn obs_space(_self) {
  Box(low=[-2.0, 0.0, -4.0, -4.0], high=[2.0, 2.0, 4.0, 4.0])
}

///|
pub impl Env for LanderEnv with fn act_space(_self) {
  Discrete(4)
}

///|
pub impl Env for LanderEnv with fn reset(self) {
  self.x = 0.0
  self.y = 1.0
  self.vx = 0.0
  self.vy = 0.0
  self.steps = 0
  [0.0, 1.0, 0.0, 0.0]
}

///|
pub impl Env for LanderEnv with fn step(self, action) {
  let dt = 0.05
  let ax = match action {
    1 => -0.8
    3 => 0.8
    _ => 0.0
  }
  let ay = match action {
    2 => 1.6 - 1.0
    _ => -1.0
  }
  self.vx = self.vx + ax * dt
  self.vy = self.vy + ay * dt
  self.x = self.x + self.vx * dt
  self.y = self.y + self.vy * dt
  self.steps = self.steps + 1
  let landed = self.y <= 0.0
  let oob = self.x.abs() > 2.0 || self.y > 2.5
  let terminated = landed || oob
  let truncated = !terminated && self.steps >= self.max_steps
  let safe_land = landed && self.x.abs() < 0.3 && self.vy.abs() < 0.5
  let reward = if safe_land {
    100.0
  } else if landed || oob {
    -100.0
  } else {
    -0.05 - 0.1 * self.x.abs()
  }
  { obs: [self.x, self.y, self.vx, self.vy], reward, terminated, truncated, }
}
