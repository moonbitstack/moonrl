///|
test "tune_ppo_hparams_pso finds PPO optimum via moonopt/bo" {
  let eval = fn(clip : Double, gamma : Double) -> Double {
    let dc = clip - 0.2
    let dg = gamma - 0.95
    10.0 - (dc * dc * 100.0 + dg * dg * 100.0)
  }
  let res = @auto.tune_ppo_hparams_pso(eval, n_particles=12, max_iter=20)
  assert_true((res.best_clip_eps - 0.2).abs() < 0.08)
  assert_true((res.best_gamma - 0.95).abs() < 0.08)
  assert_true(res.best_score > 9.5)
}
