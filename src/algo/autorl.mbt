///|
/// Result of AutoRL PPO hyperparameter optimization via `moonopt/bo::solve_pso`.
pub(all) struct AutoRlResult {
  best_clip_eps : Double
  best_gamma : Double
  best_score : Double
}

///|
/// Tunes PPO `(clip_eps, gamma)` maximizing `eval_policy(clip_eps, gamma)`
/// using `moonopt/bo::solve_pso`.
pub fn tune_ppo_hparams_pso(
  eval_policy : (Double, Double) -> Double,
  clip_min~ : Double = 0.05,
  clip_max~ : Double = 0.4,
  gamma_min~ : Double = 0.85,
  gamma_max~ : Double = 0.999,
  n_particles~ : Int32 = 8,
  max_iter~ : Int32 = 12,
  seed~ : UInt64 = 42UL,
) -> AutoRlResult raise @jax_spec.Refused {
  if clip_min <= 0.0 || clip_min >= clip_max {
    raise @jax_spec.InvalidArgument(
      "tune_ppo_hparams_pso: require 0 < clip_min < clip_max",
    )
  }
  if gamma_min <= 0.0 || gamma_min >= gamma_max {
    raise @jax_spec.InvalidArgument(
      "tune_ppo_hparams_pso: require 0 < gamma_min < gamma_max",
    )
  }
  let obj = fn(p : Array[Double]) -> Double { -eval_policy(p[0], p[1]) }
  let res = @bo.solve_pso(
    obj,
    [clip_min, gamma_min],
    [clip_max, gamma_max],
    n_particles~,
    max_iter~,
    seed~,
  )
  let c_raw = res.x[0]
  let g_raw = res.x[1]
  let best_clip_eps = if c_raw < clip_min {
    clip_min
  } else if c_raw > clip_max {
    clip_max
  } else {
    c_raw
  }
  let best_gamma = if g_raw < gamma_min {
    gamma_min
  } else if g_raw > gamma_max {
    gamma_max
  } else {
    g_raw
  }
  { best_clip_eps, best_gamma, best_score: -res.objective, }
}
