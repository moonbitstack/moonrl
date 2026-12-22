// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn rl_approx(a : Double, b : Double, tol~ : Double = 1.0e-5) -> Bool {
  (a - b).abs() <= tol
}

///|
test "Wave7 moonrl: mask, vtrace, RLOO, DAPO, symlog, RND/ICM/Munchausen, ORM/PRM/ReBRAC, CFR+, TrueSkill" {
  // Action mask guard
  assert_eq(@env.guard_masked_action(1, [false, true, false]), 1)
  let denied : Result[Int32, @jax_spec.Refused] = Ok(
    @env.guard_masked_action(0, [false, true, false]),
  ) catch {
    e => Err(e)
  }
  assert_true(denied is Err(_))
  let _ = @env.Act::Cont([0.5, -0.5])

  // V-trace reduces to exact discounted return when rhos == 1 and cs == 1
  let vt = @algo.vtrace_targets(
    [1.0, 2.0],
    [1.0, 2.0],
    4.0,
    [1.0, 1.0],
    [1.0, 1.0],
    gamma=0.5,
  )
  assert_true(rl_approx(vt[1], 4.0) && rl_approx(vt[0], 3.0))

  // RLOO zero-mean advantages
  let rloo = @algo.rloo_advantages([1.0, 2.0, 6.0])
  assert_true(rl_approx(rloo[0] + rloo[1] + rloo[2], 0.0))

  // DAPO drops zero-variance group
  assert_true(@algo.dapo_advantages([1.0, 1.0, 1.0]) is None)
  assert_true(@algo.dapo_advantages([0.0, 1.0, 2.0]) is Some(_))

  // DreamerV3 symlog / symexp roundtrip
  assert_true(rl_approx(@algo.symexp(@algo.symlog(1000.0)), 1000.0, tol=1.0e-3))
  assert_true(rl_approx(@algo.symexp(@algo.symlog(-42.5)), -42.5, tol=1.0e-3))

  // Exploration RND / ICM / Munchausen
  let t1 = @jax_spec.Tensor::from_array([1.0, 2.0])
  let t2 = @jax_spec.Tensor::from_array([1.0, 4.0])
  assert_true(rl_approx(@algo.rnd_intrinsic_reward(t1, t2), 2.0))
  assert_true(rl_approx(@algo.icm_curiosity_reward(t1, t2), 2.0))
  assert_true(@algo.munchausen_reward(1.0, -2.0) < 1.0)

  // Offline ORM / PRM / ReBRAC
  assert_true(@offline.outcome_rm_loss(t2, t1).item() > 0.0)
  let prm = @offline.process_rm_loss(t1, @jax_spec.Tensor::ones([2]))
  assert_eq(prm.shape(), [2])
  let _ = @offline.rebrac_actor_loss(t1, t2, t1)

  // CFR+ on Rock-Paper-Scissors converges near uniform (1/3, 1/3, 1/3)
  let rps = [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]
  let (p0, p1) = @marl.CfrSolver::new(3, 3).solve(rps, iters=300)
  assert_true((p0[0] - 1.0 / 3.0).abs() < 0.08)
  assert_true((p1[0] - 1.0 / 3.0).abs() < 0.08)

  // TrueSkill winner gains mu, loser drops mu, both sigmas shrink
  let ((wm, ws), (lm, ls)) = @marl.trueskill_update(25.0, 8.33, 25.0, 8.33)
  assert_true(wm > 25.0 && lm < 25.0 && ws < 8.33 && ls < 8.33)
}
