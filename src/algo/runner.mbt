///|
/// Construct a default single-layer linear policy head.
pub fn default_linear_policy(
  obs_dim : Int32,
  act_dim : Int32,
) -> @dl_nn.Linear raise @jax_spec.Refused {
  @dl_nn.Linear::new(obs_dim, act_dim)
}

///|
/// Open agent contract decoupled from rollout collection and evaluation runners.
pub(open) trait Agent {
  fn act(Self, Array[Double], deterministic~ : Bool) -> Int32
  fn learn_step(Self, @buffer.Transition) -> Unit
}

///|
/// Summary metrics produced by `eval_policy`.
#derive(Eq, @debug.Debug)
pub(all) struct EvalReport {
  episodes : Int32
  mean_return : Double
  std_return : Double
  iqm : Double
  ci_low : Double
  ci_high : Double
  mean_length : Double
}

///|
/// Collect `n_steps` transitions from an `Env` using any `Agent`.
pub struct Collector[E, A] {
  env : E
  agent : A
  mut obs : Array[Double]
  mut total_steps : Int32
}

///|
pub fn[E : @env.Env, A] Collector::new(env : E, agent : A) -> Collector[E, A] {
  let obs = @env.Env::reset(env)
  { env, agent, obs, total_steps: 0, }
}

///|
/// Collect up to `n_steps` environment transitions and reset automatically on done.
pub fn[E : @env.Env, A : Agent] Collector::collect(
  self : Collector[E, A],
  n_steps : Int32,
  deterministic~ : Bool = false,
) -> Array[@buffer.Transition] {
  let out : Array[@buffer.Transition] = []
  for _i = 0; _i < n_steps; _i = _i + 1 {
    let action = Agent::act(self.agent, self.obs, deterministic~)
    let sr = @env.Env::step(self.env, action)
    let done = sr.terminated || sr.truncated
    out.push({
      obs: self.obs.copy(),
      action,
      reward: sr.reward,
      next_obs: sr.obs.copy(),
      done,
    })
    self.total_steps = self.total_steps + 1
    if done {
      self.obs = @env.Env::reset(self.env)
    } else {
      self.obs = sr.obs
    }
  }
  out
}

///|
/// Deterministic multi-episode policy evaluator returning summary statistics and IQM bootstrap CI.
pub fn[E : @env.Env, A : Agent] eval_policy(
  agent : A,
  env : E,
  episodes~ : Int32 = 5,
  max_steps~ : Int32 = 200,
  seed~ : UInt64 = 42UL,
) -> EvalReport {
  let rets : Array[Double] = []
  let mut len_sum = 0.0
  let n_eps = if episodes < 1 { 1 } else { episodes }
  for _ep = 0; _ep < n_eps; _ep = _ep + 1 {
    let mut obs = @env.Env::reset(env)
    let mut ep_ret = 0.0
    let mut ep_len = 0
    for _t = 0; _t < max_steps; _t = _t + 1 {
      let action = Agent::act(agent, obs, deterministic=true)
      let sr = @env.Env::step(env, action)
      ep_ret = ep_ret + sr.reward
      ep_len = ep_len + 1
      obs = sr.obs
      if sr.terminated || sr.truncated {
        break
      }
    }
    rets.push(ep_ret)
    len_sum = len_sum + ep_len.to_double()
  }
  let n_f = rets.length().to_double()
  let mut sum = 0.0
  for r in rets {
    sum = sum + r
  }
  let mean = sum / n_f
  let mut ss = 0.0
  for r in rets {
    let d = r - mean
    ss = ss + d * d
  }
  let sd = (ss / n_f).sqrt()
  let (iqm, ci_low, ci_high) = @buffer.eval_iqm_ci([rets], seed~)
  {
    episodes: n_eps,
    mean_return: mean,
    std_return: sd,
    iqm,
    ci_low,
    ci_high,
    mean_length: len_sum / n_f,
  }
}
