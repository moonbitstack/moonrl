///|
test "cartpole resets and truncates at max_steps" {
  let env = @moonrl.CartPoleEnv::new(max_steps=1)
  let start = @moonrl.Env::reset(env)
  assert_eq(start.length(), 4)
  assert_eq(start[0], 0.01)
  let sr = @moonrl.Env::step(env, 1)
  assert_eq(sr.terminated, false)
  assert_eq(sr.truncated, true)
  assert_eq(sr.reward, 1.0)
  assert_eq(sr.obs.length(), 4)
  let again = @moonrl.Env::reset(env)
  assert_eq(again[0], 0.01)
}

///|
test "vecenv resets finished lanes automatically" {
  let vec = @moonrl.VecEnv::new([
    @moonrl.CartPoleEnv::new(max_steps=1),
    @moonrl.CartPoleEnv::new(max_steps=1),
  ])
  let starts = vec.reset_all()
  assert_eq(starts.length(), 2)
  let first = vec.step_all([1, 1])
  assert_eq(first.length(), 2)
  assert_eq(first[0].truncated, true)
  assert_eq(first[1].truncated, true)
  let second = vec.step_all([1, 1])
  assert_eq(second.length(), 2)
  assert_eq(second[0].truncated, true)
}

///|
test "replay buffer overwrites the oldest slot and samples deterministically" {
  let buf = @moonrl.ReplayBuffer::new(capacity=2)
  for reward in [1.0, 2.0, 3.0] {
    buf.push({
      obs: [reward],
      action: 0,
      reward,
      next_obs: [reward + 0.5],
      done: false,
    })
  }
  let batch = buf.sample(6, seed=7)
  assert_eq(batch.length(), 6)
  for item in batch {
    assert_true(item.reward >= 2.0)
  }
  let again = buf.sample(6, seed=7)
  for i = 0; i < batch.length(); i = i + 1 {
    assert_eq(batch[i].reward, again[i].reward)
  }
}

///|
test "prioritized buffer sums priorities and replaces leaves on wrap" {
  let per = @moonrl.PrioritizedReplayBuffer::new(capacity=2)
  let tr : @moonrl.Transition = {
    obs: [0.0],
    action: 1,
    reward: 1.0,
    next_obs: [1.0],
    done: false,
  }
  per.push(tr, 1.0)
  per.push(tr, 2.0)
  assert_true((per.total_priority() - 3.0).abs() < 1.0e-9)
  per.push(tr, 4.0)
  assert_true((per.total_priority() - 6.0).abs() < 1.0e-9)
  per.push(tr, 0.5)
  assert_true((per.total_priority() - 4.5).abs() < 1.0e-9)
}

///|
test "gae honours next_value and terminal masks" {
  let (adv, ret) = @moonrl.compute_gae(
    [1.0, 0.0],
    [0.5, 0.25],
    [false, false],
    next_value=1.0,
    gamma=0.9,
    lam=0.8,
  )
  assert_true((adv[0] - 1.193).abs() < 1.0e-9)
  assert_true((adv[1] - 0.65).abs() < 1.0e-9)
  assert_true((ret[0] - 1.693).abs() < 1.0e-9)
  assert_true((ret[1] - 0.9).abs() < 1.0e-9)
  let (adv_done, _ret_done) = @moonrl.compute_gae(
    [1.0, 0.0],
    [0.5, 0.25],
    [false, true],
    next_value=100.0,
    gamma=0.9,
    lam=0.8,
  )
  assert_true((adv_done[1] - -0.25).abs() < 1.0e-9)
}

///|
test "ppo clipping and expectile weighting edge cases" {
  let logp_new = @jax_spec.Tensor::from_array([1.0], shape=[1])
  let logp_old = @jax_spec.Tensor::from_array([0.0], shape=[1])
  let adv = @jax_spec.Tensor::from_array([2.0], shape=[1])
  let loss = @moonrl.ppo_clipped_loss(logp_new, logp_old, adv, clip_eps=0.2)
  assert_true((loss.item() - -2.4).abs() < 1.0e-9)

  let diff = @jax_spec.Tensor::from_array([2.0, -3.0], shape=[2])
  let iql = @moonrl.iql_expectile_loss(diff, tau=1.0)
  assert_true((iql.item() - 2.0).abs() < 1.0e-9)
}

///|
test "gridworld env moves and terminates at the goal" {
  let grid = @moonrl.GridWorldEnv::new(width=3, height=3, max_steps=10)
  let start = @moonrl.Env::reset(grid)
  assert_eq(start.length(), 2)
  assert_eq(start[0], 0.0)
  let s1 = @moonrl.Env::step(grid, 3)
  assert_eq(s1.obs[0], 1.0)
  assert_eq(s1.obs[1], 0.0)
  assert_eq(s1.reward, -0.1)
  assert_eq(s1.terminated, false)
  let _ = @moonrl.Env::step(grid, 1)
  let _ = @moonrl.Env::step(grid, 3)
  let goal = @moonrl.Env::step(grid, 1)
  assert_eq(goal.obs[0], 2.0)
  assert_eq(goal.obs[1], 2.0)
  assert_eq(goal.reward, 10.0)
  assert_eq(goal.terminated, true)
}

///|
test "q-learning greedy action and prioritized sample weights" {
  let q = @moonrl.QLearning::new(2, 2, lr=0.5, gamma=0.9)
  q.update(0, 1, 1.0, 1, true)
  assert_eq(q.greedy(0), 1)

  let per = @moonrl.PrioritizedReplayBuffer::new(capacity=4)
  let tr : @moonrl.Transition = {
    obs: [0.0],
    action: 0,
    reward: 1.0,
    next_obs: [1.0],
    done: false,
  }
  per.push(tr, 2.0)
  assert_true((per.total_priority() - 2.0).abs() < 1.0e-9)
  let (indices, batch, weights) = per.sample(2, beta=0.5, seed=3)
  assert_eq(indices.length(), 2)
  assert_eq(batch.length(), 2)
  assert_true(weights[0] > 0.0)
}
