///|
fn main {
  try {
    let e = @moonrl.CartPoleEnv::new()
    let mut obs = @moonrl.Env::reset(e)
    let agent = @moonrl.PpoAgent::new(4, 2)
    let rewards : Array[Double] = []
    let values : Array[Double] = []
    let dones : Array[Bool] = []
    for _t = 0; _t < 5; _t = _t + 1 {
      let (act, val) = agent.select_action(obs)
      let sr = @moonrl.Env::step(e, act)
      rewards.push(sr.reward)
      values.push(val)
      dones.push(sr.terminated || sr.truncated)
      obs = sr.obs
    }
    let (adv, ret) = @moonrl.compute_gae(rewards, values, dones)
    println(
      "01-cartpole-ppo OK: steps=\{rewards.length()}, adv0=\{adv[0]}, ret0=\{ret[0]}",
    )
  } catch {
    _ => abort("01-cartpole-ppo failed")
  }
}
