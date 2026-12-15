///|
test "tune_ppo_hparams_pso maximizes reward landscape via moonopt/bo" {
  let res = @algo.tune_ppo_hparams_pso(
    fn(clip : Double, gamma : Double) -> Double {
      let dc = clip - 0.2
      let dg = gamma - 0.95
      10.0 - 100.0 * dc * dc - 100.0 * dg * dg
    },
    n_particles=12,
    max_iter=20,
  )
  assert_true(res.best_clip_eps >= 0.05 && res.best_clip_eps <= 0.4)
  assert_true(res.best_gamma >= 0.85 && res.best_gamma <= 0.999)
  assert_true(res.best_score > 9.5)
}

///|
test "tune_ppo_hparams_pso rejects invalid bounds" {
  let r : Result[@algo.AutoRlResult, @jax_spec.Refused] = Ok(
    @algo.tune_ppo_hparams_pso(fn(c, g) { c + g }, clip_min=0.5, clip_max=0.2),
  ) catch {
    e => Err(e)
  }
  assert_true(r is Err(_))
}
