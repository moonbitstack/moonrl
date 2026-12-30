// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wave9 env: VecEnv::step_acts and AsyncVectorEnv ping-pong double buffer" {
  let ve = @moonrl.VecEnv::new([
    @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=1),
    @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=1),
  ])
  let _ = ve.reset_all()
  let vr = ve.step_acts([@moonrl.Act::Disc(3), @moonrl.Act::MultiDisc([1])][:])
  assert_eq(vr.length(), 2)
  assert_true(vr[0].truncated && vr[1].truncated)
  assert_true(vr[0].final_obs is Some(_))

  let av = @moonrl.AsyncVectorEnv::new(
    [
      @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=1),
      @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=1),
    ],
    2,
    seed=99UL,
  )
  assert_true(av.seed_of(0) != av.seed_of(1))
  let o0 = av.reset_tensor()
  let b0 = av.active_buffer()
  assert_eq(o0.shape(), [2, 2])
  let (o1, _r, _t, tr) = av.step_acts_tensor(
    [@moonrl.Act::Disc(3), @moonrl.Act::Cont([1.0])][:],
  )
  assert_eq(o1.shape(), [2, 2])
  assert_true(av.active_buffer() != b0)
  assert_true(tr[0] && tr[1])
  assert_true(av.final_obs_at(0) is Some(_))
}

///|
test "Wave9 algo: PpoAgent::act_masked, ppo_full_loss, ContinuousPpo, trpo_step" {
  let ppo = @moonrl.PpoAgent::new(4, 3, seed=7UL)
  let (a, logp, _v) = ppo.act_masked(
    [0.1, -0.2, 0.3, 0.0],
    mask=[false, true, false][:],
  )
  assert_eq(a, 1)
  assert_true(logp.abs() < 1.0e-9)

  let (loss, kl, stop) = @moonrl.ppo_full_loss(
    [-0.1, -0.2][:],
    [-0.1, -0.2][:],
    [1.0, -1.0][:],
    [0.5, 0.5][:],
    [0.5, 0.5][:],
    [0.5, 0.5][:],
  )
  assert_true(kl.abs() < 1.0e-12 && !stop)
  assert_true(loss < 0.0)
  let (_, _, stop_big) = @moonrl.ppo_full_loss(
    [0.5][:],
    [-0.5][:],
    [1.0][:],
    [0.0][:],
    [0.0][:],
    [0.0][:],
    target_kl=0.01,
  )
  assert_true(stop_big)

  let cppo = @moonrl.ContinuousPpo::new(3, 2, seed=11UL)
  let (act, clogp, _cv) = cppo.act_box([0.2, -0.1, 0.4], noise=[0.3, -0.4][:])
  assert_eq(act.length(), 2)
  assert_true(act[0].abs() <= 1.0 && act[1].abs() <= 1.0)
  assert_true(clogp.is_finite())

  let theta0 = @jax_spec.Tensor::from_array([2.0], shape=[1])
  let loss_fn = fn(
    t : @jax_spec.Tensor,
  ) -> @jax_spec.Tensor raise @jax_spec.Refused {
    (t * t).sum()
  }
  let kl_fn = fn(
    t : @jax_spec.Tensor,
  ) -> @jax_spec.Tensor raise @jax_spec.Refused {
    let d = t - theta0
    (d * d).sum() * @jax_spec.Tensor::scalar(0.5)
  }
  let (theta1, step_kl, accepted) = @moonrl.trpo_step(
    loss_fn,
    kl_fn,
    theta0,
    max_kl=0.05,
  )
  assert_true(accepted)
  assert_true(step_kl <= 0.075)
  assert_true(theta1.item().abs() < theta0.item().abs())
}

///|
test "Wave9 knob: PpoConfig, SacConfig, GrpoConfig, DreamerConfig merge and validate" {
  let p = @moonrl.PpoConfig::preset()
  let pm = @moonrl.PpoConfig::merge(p, { ..p, clip_eps: 0.15, })
  assert_true((pm.clip_eps - 0.15).abs() < 1.0e-9)
  let bad_p : Result[Unit, @jax_spec.Refused] = Ok(
    { ..p, clip_eps: 1.5, }.validate(),
  ) catch {
    e => Err(e)
  }
  assert_true(bad_p is Err(_))

  let s = @moonrl.SacConfig::preset()
  assert_true((@moonrl.SacConfig::merge(s, s).tau - s.tau).abs() < 1.0e-9)
  let g = @moonrl.GrpoConfig::preset()
  assert_eq(@moonrl.GrpoConfig::merge(g, g).group_size, g.group_size)
  let d = @moonrl.DreamerConfig::preset()
  assert_eq(@moonrl.DreamerConfig::merge(d, d).n_bins, d.n_bins)
}
