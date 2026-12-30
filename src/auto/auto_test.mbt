///|
test "Pb2Population replaces worst member via ExactGp UCB" {
  let pb2 = @auto.Pb2Population::new([0.001, 0.005, 0.01, 0.05])
  let next1 = pb2.exploit_and_explore([1.0, 4.0, 9.0, 2.0][:])
  assert_eq(next1.length(), 4)
  assert_true(next1[0] >= 1.0e-5 && next1[0] <= 1.0e-1)
  let next2 = pb2.exploit_and_explore([5.0, 4.5, 9.5, 3.0][:])
  assert_eq(next2.length(), 4)
  assert_true(next2[3] >= 1.0e-5 && next2[3] <= 1.0e-1)
}

///|
test "tune_rl_iqm_ci_tpe_asha maximizes IQM bootstrap lower bound" {
  let eval_mat = fn(clip : Double, gamma : Double) -> Array[Array[Double]] {
    let dc = clip - 0.2
    let dg = gamma - 0.95
    let base = 10.0 - (dc * dc * 50.0 + dg * dg * 50.0)
    [[base, base + 0.2, base - 0.1], [base + 0.1, base, base + 0.3]]
  }
  let (clip, gamma, lcb) = @auto.tune_rl_iqm_ci_tpe_asha(
    eval_mat,
    n_trials=8,
    n_boot=32,
  )
  assert_true(clip >= 0.05 && clip <= 0.4)
  assert_true(gamma >= 0.85 && gamma <= 0.999)
  assert_true(lcb > 0.0)
}

///|
test "MamlRl adapts and performs outer meta_step via moondl/auto" {
  let maml = @auto.MamlRl::new(inner_lr=0.1, inner_steps=2, meta_lr=0.5)
  let theta = @jax_spec.Tensor::from_array([2.0], shape=[1])
  let t1 = fn(
    x : @jax_spec.Tensor,
  ) -> @jax_spec.Tensor raise @jax_spec.Refused {
    let d = x - @jax_spec.Tensor::from_array([0.0], shape=[1])
    (d * d).sum()
  }
  let adapted = maml.adapt(t1, theta)
  assert_true(adapted.item().abs() < theta.item().abs())
  let updated = maml.meta_step(theta, [t1][:])
  assert_true(updated.item().abs() < theta.item().abs())
}
