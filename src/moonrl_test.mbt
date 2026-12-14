///|
fn assert_arr_close(
  got : Array[Double],
  want : Array[Double],
  tol : Double,
) -> Unit raise {
  assert_eq(got.length(), want.length())
  for i = 0; i < got.length(); i = i + 1 {
    let diff = (got[i] - want[i]).abs()
    if diff > tol {
      abort(
        "idx \{i}: expected \{want[i]}, got \{got[i]} (diff=\{diff} > \{tol})",
      )
    }
  }
}

///|
test "differential parity vs pytorch 2.11.0: gae, ppo_clipped_loss and iql_expectile_loss" {
  let rewards = [1.0, 1.0, 0.5, 1.0]
  let values = [0.5, 0.8, 1.2, 0.9]
  let dones = [false, false, false, true]
  let (adv, ret) = @moonrl.compute_gae(
    rewards,
    values,
    dones,
    gamma=0.99,
    lam=0.95,
  )
  assert_arr_close(
    adv,
    [2.8495521982625, 1.6560895249999996, 0.28505, 0.09999999999999998],
    1.0e-9,
  )
  assert_arr_close(
    ret,
    [3.3495521982625, 2.4560895249999994, 1.48505, 1.0],
    1.0e-9,
  )

  let logp_new = @jax_spec.Tensor::from_array([-0.5, -0.8, -0.3, -1.2], shape=[
    4,
  ])
  let logp_old = @jax_spec.Tensor::from_array([-0.6, -0.7, -0.5, -1.0], shape=[
    4,
  ])
  let adv_t = @jax_spec.Tensor::from_array([1.2, -0.8, 0.5, -1.5], shape=[4])
  let ppo_ls = @moonrl.ppo_clipped_loss(logp_new, logp_old, adv_t, clip_eps=0.2).item()
  assert_true((ppo_ls - 0.006440240588740931).abs() < 1.0e-9)

  let diff = @jax_spec.Tensor::from_array([1.0, -2.0, 0.5, -0.5], shape=[4])
  let iql_ls = @moonrl.iql_expectile_loss(diff, tau=0.7).item()
  assert_true((iql_ls - 0.5375).abs() < 1.0e-6)
}

///|
test "cartpole env, vecenv, replay buffer and sumtree per" {
  let vec = @moonrl.VecEnv::new([
    @moonrl.CartPoleEnv::new(),
    @moonrl.CartPoleEnv::new(),
  ])
  let obs0 = vec.reset_all()
  assert_eq(obs0.length(), 2)
  let s1 = vec.step_all([1, 0])
  assert_eq(s1.length(), 2)

  let per = @moonrl.PrioritizedReplayBuffer::new(capacity=8)
  per.push(
    { obs: [0.0], action: 1, reward: 1.0, next_obs: [0.1], done: false, },
    2.5,
  )
  per.push(
    { obs: [0.1], action: 0, reward: 1.0, next_obs: [0.2], done: false, },
    1.5,
  )
  assert_true((per.total_priority() - 4.0).abs() < 1.0e-9)
}
