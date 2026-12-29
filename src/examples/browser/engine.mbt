///|
const Q_STATES : Int32 = 25

///|
const Q_ACTIONS : Int32 = 4

///|
fn make_ppo_agent(seed : UInt64) -> @moonrl.PpoAgent {
  @moonrl.PpoAgent::new(4, 2, seed~) catch {
    _ => abort("moonrl browser: cannot create PPO agent")
  }
}

///|
priv struct PpoState {
  env : @moonrl.CartPoleEnv
  mut agent : @moonrl.PpoAgent
  mut obs : Array[Double]
  mut episode : Int32
  mut ep_step : Int32
  mut total_steps : Int32
  mut ep_return : Double
  mut last_action : Int32
  mut last_value : Double
  mut last_reward : Double
  mut last_done : Bool
  mut last_adv0 : Double
  mut last_ret0 : Double
  mut next_seed : UInt64
  rewards : Array[Double]
  values : Array[Double]
  dones : Array[Bool]
  curve : Array[Double]
  buffer : @moonrl.ReplayBuffer
  per : @moonrl.PrioritizedReplayBuffer
}

///|
fn make_ppo_state(seed : UInt64) -> PpoState {
  let env = @moonrl.CartPoleEnv::new()
  let obs = @moonrl.Env::reset(env)
  {
    env,
    agent: make_ppo_agent(seed),
    obs,
    episode: 0,
    ep_step: 0,
    total_steps: 0,
    ep_return: 0.0,
    last_action: 0,
    last_value: 0.0,
    last_reward: 0.0,
    last_done: false,
    last_adv0: 0.0,
    last_ret0: 0.0,
    next_seed: seed + 7919UL,
    rewards: [],
    values: [],
    dones: [],
    curve: [],
    buffer: @moonrl.ReplayBuffer::new(capacity=512),
    per: @moonrl.PrioritizedReplayBuffer::new(capacity=64),
  }
}

///|
fn ppo_step_once(p : PpoState, override_action : Int32) -> Unit {
  let picked = p.agent.select_action(p.obs) catch { _ => (0, 0.0) }
  let (policy_action, value) = picked
  let action = if override_action == 0 || override_action == 1 {
    override_action
  } else {
    policy_action
  }
  let sr = @moonrl.Env::step(p.env, action)
  let done = sr.terminated || sr.truncated
  let tr : @moonrl.Transition = {
    obs: p.obs.copy(),
    action,
    reward: sr.reward,
    next_obs: sr.obs.copy(),
    done,
  }
  p.buffer.push(tr)
  p.per.push(tr, 1.0 + sr.reward.abs())
  p.rewards.push(sr.reward)
  p.values.push(value)
  p.dones.push(done)
  p.ep_return = p.ep_return + sr.reward
  p.last_action = action
  p.last_value = value
  p.last_reward = sr.reward
  p.last_done = done
  p.ep_step = p.ep_step + 1
  p.total_steps = p.total_steps + 1
  p.obs = sr.obs
  if done {
    let (adv, ret) = @moonrl.compute_gae(
      p.rewards,
      p.values,
      p.dones,
      gamma=0.99,
      lam=0.95,
    )
    p.last_adv0 = adv[0]
    p.last_ret0 = ret[0]
    p.curve.push(p.ep_return)
    p.episode = p.episode + 1
    p.ep_return = 0.0
    p.ep_step = 0
    p.rewards.clear()
    p.values.clear()
    p.dones.clear()
    p.obs = @moonrl.Env::reset(p.env)
    p.agent = make_ppo_agent(p.next_seed)
    p.next_seed = p.next_seed + 7919UL
  }
}

///|
priv struct DqnState {
  env : @moonrl.GridWorldEnv
  agent : @moonrl.QLearning
  mut epsilon : Double
  mut episode : Int32
  mut total_steps : Int32
  mut ep_step : Int32
  mut ep_return : Double
  curve : Array[Double]
  mut obs : Array[Double]
  mut view_x : Int32
  mut view_y : Int32
  mut last_action : Int32
  mut last_reward : Double
  mut last_done : Bool
  mut updates : Int32
  mut count : Int32
  mut rng : Int32
  mut sample_seed : UInt64
  buffer : @moonrl.ReplayBuffer
}

///|
fn make_dqn_state(rng_seed : Int32) -> DqnState {
  let env = @moonrl.GridWorldEnv::new(width=5, height=5, max_steps=32)
  let obs = @moonrl.Env::reset(env)
  {
    env,
    agent: @moonrl.QLearning::new(Q_STATES, Q_ACTIONS, lr=0.2, gamma=0.95),
    epsilon: 0.8,
    episode: 0,
    total_steps: 0,
    ep_step: 0,
    ep_return: 0.0,
    curve: [],
    obs,
    view_x: 0,
    view_y: 0,
    last_action: 0,
    last_reward: 0.0,
    last_done: false,
    updates: 0,
    count: 0,
    rng: rng_seed,
    sample_seed: 31UL,
    buffer: @moonrl.ReplayBuffer::new(capacity=512),
  }
}

///|
fn rand_below(d : DqnState, n : Int32) -> Int32 {
  d.rng = d.rng * 1103515245 + 12345
  let bits = (d.rng & 0x7fffffff) / 65536
  bits % n
}

///|
fn dqn_state_index(x : Double, y : Double) -> Int32 {
  let xi = x.to_int()
  let yi = y.to_int()
  yi * 5 + xi
}

///|
fn dqn_train_one(d : DqnState) -> Unit {
  let state = dqn_state_index(d.obs[0], d.obs[1])
  let mut action = 0
  if rand_below(d, 1000).to_double() / 1000.0 < d.epsilon {
    action = rand_below(d, Q_ACTIONS)
  } else {
    action = d.agent.greedy(state)
  }
  let sr = @moonrl.Env::step(d.env, action)
  let done = sr.terminated || sr.truncated
  let tr : @moonrl.Transition = {
    obs: d.obs.copy(),
    action,
    reward: sr.reward,
    next_obs: sr.obs.copy(),
    done,
  }
  d.buffer.push(tr)
  d.count = d.count + 1
  d.total_steps = d.total_steps + 1
  d.ep_step = d.ep_step + 1
  d.ep_return = d.ep_return + sr.reward
  d.last_action = action
  d.last_reward = sr.reward
  d.last_done = done
  d.view_x = sr.obs[0].to_int()
  d.view_y = sr.obs[1].to_int()
  if d.count >= 16 && d.total_steps % 2 == 0 {
    let batch = @moonrl.ReplayBuffer::sample(d.buffer, 16, seed=d.sample_seed)
    d.sample_seed = d.sample_seed + 1UL
    for i = 0; i < batch.length(); i = i + 1 {
      let item = batch[i]
      let s = dqn_state_index(item.obs[0], item.obs[1])
      let s2 = dqn_state_index(item.next_obs[0], item.next_obs[1])
      d.agent.update(s, item.action, item.reward, s2, item.done)
    }
    d.updates = d.updates + 1
  }
  if done {
    d.curve.push(d.ep_return)
    d.episode = d.episode + 1
    d.ep_return = 0.0
    d.ep_step = 0
    d.epsilon = if d.epsilon * 0.97 > 0.05 { d.epsilon * 0.97 } else { 0.05 }
    d.obs = @moonrl.Env::reset(d.env)
  } else {
    d.obs = sr.obs
  }
}

///|
priv struct Runtime {
  mut ppo : PpoState
  mut dqn : DqnState
  mut sample_seed : UInt64
}

///|
let runtime : Runtime = {
  ppo: make_ppo_state(17UL),
  dqn: make_dqn_state(20261228),
  sample_seed: 101UL,
}

///|
fn write_doubles(sb : StringBuilder, values : Array[Double]) -> Unit {
  sb.write_string("[")
  for i = 0; i < values.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(",")
    }
    sb.write_string(values[i].to_string())
  }
  sb.write_string("]")
}

///|
fn write_ppo_json(sb : StringBuilder, p : PpoState) -> Unit {
  sb.write_string("{\"obs\":")
  write_doubles(sb, p.obs)
  sb.write_string(",\"episode\":")
  sb.write_string(p.episode.to_string())
  sb.write_string(",\"ep_step\":")
  sb.write_string(p.ep_step.to_string())
  sb.write_string(",\"total_steps\":")
  sb.write_string(p.total_steps.to_string())
  sb.write_string(",\"ep_return\":")
  sb.write_string(p.ep_return.to_string())
  sb.write_string(",\"action\":")
  sb.write_string(p.last_action.to_string())
  sb.write_string(",\"value\":")
  sb.write_string(p.last_value.to_string())
  sb.write_string(",\"reward\":")
  sb.write_string(p.last_reward.to_string())
  sb.write_string(",\"done\":")
  sb.write_string(if p.last_done { "true" } else { "false" })
  sb.write_string(",\"adv0\":")
  sb.write_string(p.last_adv0.to_string())
  sb.write_string(",\"ret0\":")
  sb.write_string(p.last_ret0.to_string())
  sb.write_string(",\"priority_total\":")
  sb.write_string(p.per.total_priority().to_string())
  sb.write_string(",\"curve\":")
  write_doubles(sb, p.curve)
  sb.write_string("}")
}

///|
fn write_ints(sb : StringBuilder, values : Array[Int32]) -> Unit {
  sb.write_string("[")
  for i = 0; i < values.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(",")
    }
    sb.write_string(values[i].to_string())
  }
  sb.write_string("]")
}

///|
fn write_dqn_json(sb : StringBuilder, d : DqnState) -> Unit {
  let q_max : Array[Double] = []
  let q_best : Array[Int32] = []
  for s = 0; s < Q_STATES; s = s + 1 {
    let row = d.agent.q[s]
    let mut best_a : Int32 = 0
    let mut best_v = row[0]
    let mut min_v = row[0]
    for a = 1; a < Q_ACTIONS; a = a + 1 {
      let v = row[a]
      if v > best_v {
        best_v = v
        best_a = a
      }
      if v < min_v {
        min_v = v
      }
    }
    q_max.push(best_v)
    if (best_v - min_v).abs() < 0.000001 {
      q_best.push(-1)
    } else {
      q_best.push(best_a)
    }
  }
  sb.write_string("{\"x\":")
  sb.write_string(d.view_x.to_string())
  sb.write_string(",\"y\":")
  sb.write_string(d.view_y.to_string())
  sb.write_string(",\"episode\":")
  sb.write_string(d.episode.to_string())
  sb.write_string(",\"ep_step\":")
  sb.write_string(d.ep_step.to_string())
  sb.write_string(",\"total_steps\":")
  sb.write_string(d.total_steps.to_string())
  sb.write_string(",\"ep_return\":")
  sb.write_string(d.ep_return.to_string())
  sb.write_string(",\"epsilon\":")
  sb.write_string(d.epsilon.to_string())
  sb.write_string(",\"action\":")
  sb.write_string(d.last_action.to_string())
  sb.write_string(",\"reward\":")
  sb.write_string(d.last_reward.to_string())
  sb.write_string(",\"done\":")
  sb.write_string(if d.last_done { "true" } else { "false" })
  sb.write_string(",\"updates\":")
  sb.write_string(d.updates.to_string())
  sb.write_string(",\"buffer\":")
  sb.write_string(d.count.to_string())
  sb.write_string(",\"curve\":")
  write_doubles(sb, d.curve)
  sb.write_string(",\"q_max\":")
  write_doubles(sb, q_max)
  sb.write_string(",\"q_best\":")
  write_ints(sb, q_best)
  sb.write_string("}")
}

///|
#export_name("moonrl_boot")
pub fn boot_json() -> String {
  let sb = StringBuilder()
  sb.write_string("{\"ppo\":")
  write_ppo_json(sb, runtime.ppo)
  sb.write_string(",\"dqn\":")
  write_dqn_json(sb, runtime.dqn)
  sb.write_string("}")
  sb.to_string()
}

///|
#export_name("moonrl_ppo_step")
pub fn ppo_step_json(count : Int32, override_action : Int32) -> String {
  let mut n = count
  if n < 1 {
    n = 1
  }
  if n > 64 {
    n = 64
  }
  for _i = 0; _i < n; _i = _i + 1 {
    ppo_step_once(runtime.ppo, override_action)
  }
  let sb = StringBuilder()
  write_ppo_json(sb, runtime.ppo)
  sb.to_string()
}

///|
#export_name("moonrl_ppo_reset")
pub fn ppo_reset_json() -> String {
  runtime.sample_seed = runtime.sample_seed + 1UL
  runtime.ppo = make_ppo_state(17UL + runtime.sample_seed * 7919UL)
  let sb = StringBuilder()
  write_ppo_json(sb, runtime.ppo)
  sb.to_string()
}

///|
#export_name("moonrl_dqn_train")
pub fn dqn_train_json(steps : Int32) -> String {
  let mut n = steps
  if n < 1 {
    n = 1
  }
  if n > 64 {
    n = 64
  }
  for _i = 0; _i < n; _i = _i + 1 {
    dqn_train_one(runtime.dqn)
  }
  let sb = StringBuilder()
  write_dqn_json(sb, runtime.dqn)
  sb.to_string()
}

///|
#export_name("moonrl_dqn_reset")
pub fn dqn_reset_json() -> String {
  runtime.sample_seed = runtime.sample_seed + 1UL
  runtime.dqn = make_dqn_state(20261228 + runtime.sample_seed.to_int())
  let sb = StringBuilder()
  write_dqn_json(sb, runtime.dqn)
  sb.to_string()
}

///|
fn write_transition_json(sb : StringBuilder, tr : @moonrl.Transition) -> Unit {
  sb.write_string("{\"obs\":")
  write_doubles(sb, tr.obs)
  sb.write_string(",\"action\":")
  sb.write_string(tr.action.to_string())
  sb.write_string(",\"reward\":")
  sb.write_string(tr.reward.to_string())
  sb.write_string(",\"next\":")
  write_doubles(sb, tr.next_obs)
  sb.write_string(",\"done\":")
  sb.write_string(if tr.done { "true" } else { "false" })
  sb.write_string("}")
}

///|
#export_name("moonrl_sample")
pub fn sample_json(mode : String, count : Int32) -> String {
  let mut n = count
  if n < 1 {
    n = 1
  }
  if n > 8 {
    n = 8
  }
  let seed = runtime.sample_seed
  runtime.sample_seed = runtime.sample_seed + 1UL
  let batch = if mode == "dqn" {
    @moonrl.ReplayBuffer::sample(runtime.dqn.buffer, n, seed~)
  } else {
    @moonrl.ReplayBuffer::sample(runtime.ppo.buffer, n, seed~)
  }
  let sb = StringBuilder()
  sb.write_string("{\"samples\":[")
  for i = 0; i < batch.length(); i = i + 1 {
    if i > 0 {
      sb.write_string(",")
    }
    write_transition_json(sb, batch[i])
  }
  sb.write_string("],\"buffer_size\":")
  if mode == "dqn" {
    sb.write_string(runtime.dqn.count.to_string())
    sb.write_string(",\"priority_total\":0")
  } else {
    sb.write_string(runtime.ppo.total_steps.to_string())
    sb.write_string(",\"priority_total\":")
    sb.write_string(runtime.ppo.per.total_priority().to_string())
  }
  sb.write_string("}")
  sb.to_string()
}
