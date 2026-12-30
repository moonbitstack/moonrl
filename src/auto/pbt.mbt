///|
/// Result of AutoRL PPO hyperparameter optimization.
pub(all) struct AutoRlResult {
  best_clip_eps : Double
  best_gamma : Double
  best_score : Double
}

///|
/// Population member for Population-Based Training (`PBT`) / Bandits (`PB2`).
pub(all) struct PbtMember {
  mut lr : Double
  mut score : Double
}

///|
/// Evolutionary exploit-and-explore hyperparameter schedule (`PBT`).
pub struct PbtPopulation {
  members : Array[PbtMember]
  rng : @moonrand.StdRng
}

///|
pub fn PbtPopulation::new(
  init_lrs : Array[Double],
  seed~ : UInt64 = 42UL,
) -> PbtPopulation {
  let members : Array[PbtMember] = []
  for lr in init_lrs {
    members.push({ lr, score: 0.0, })
  }
  { members, rng: @moonrand.seeded(@env.seed_bytes(seed)), }
}

///|
pub fn PbtPopulation::exploit_and_explore(
  self : PbtPopulation,
  scores : Array[Double],
) -> Array[Double] {
  let n = self.members.length()
  let mut best_i = 0
  let mut worst_i = 0
  for i = 0; i < n; i = i + 1 {
    self.members[i].score = scores[i]
  }
  for i = 1; i < n; i = i + 1 {
    if self.members[i].score > self.members[best_i].score {
      best_i = i
    }
    if self.members[i].score < self.members[worst_i].score {
      worst_i = i
    }
  }
  if worst_i != best_i {
    let factor = if @moonrand.random(self.rng) < 0.5 { 0.8 } else { 1.2 }
    self.members[worst_i].lr = self.members[best_i].lr * factor
  }
  let out : Array[Double] = []
  for m in self.members {
    out.push(m.lr)
  }
  out
}

///|
/// Population-Based Bandits (`PB2`) guided by time-varying `@moonopt/bo.ExactGp`.
pub struct Pb2Population {
  members : Array[PbtMember]
  lr_min : Double
  lr_max : Double
  history_x : Array[Array[Double]]
  history_y : Array[Double]
  mut step : Int32
  beta : Double
}

///|
pub fn Pb2Population::new(
  init_lrs : Array[Double],
  lr_min~ : Double = 1.0e-5,
  lr_max~ : Double = 1.0e-1,
  beta~ : Double = 1.5,
) -> Pb2Population {
  let members : Array[PbtMember] = []
  for lr in init_lrs {
    members.push({ lr, score: 0.0, })
  }
  { members, lr_min, lr_max, history_x: [], history_y: [], step: 0, beta, }
}

///|
/// Record current population scores and replace the worst member via GP-UCB over `(t, log_lr)`.
pub fn Pb2Population::exploit_and_explore(
  self : Pb2Population,
  scores : ArrayView[Double],
) -> Array[Double] raise @jax_spec.Refused {
  let n = self.members.length()
  let t = self.step.to_double()
  let mut best_i = 0
  let mut worst_i = 0
  for i = 0; i < n; i = i + 1 {
    self.members[i].score = scores[i]
    let ll = @math.ln(
      if self.members[i].lr > 1.0e-12 {
        self.members[i].lr
      } else {
        1.0e-12
      },
    )
    self.history_x.push([t, ll])
    self.history_y.push(scores[i])
    if scores[i] > self.members[best_i].score {
      best_i = i
    }
    if scores[i] < self.members[worst_i].score {
      worst_i = i
    }
  }
  if worst_i != best_i && self.history_x.length() >= 2 {
    let gp = @bo.ExactGp::new(
      @bo.RbfKernel::new(length_scale=2.0),
      noise=1.0e-4,
    )
    @bo.Surrogate::fit(gp, self.history_x, self.history_y[:]) catch {
      _ => raise @jax_spec.InvalidArgument("Pb2Population GP fit failed")
    }
    let lo = @math.ln(self.lr_min)
    let hi = @math.ln(self.lr_max)
    let next_t = t + 1.0
    let mut best_ucb = -1.0e308
    let mut best_lr = self.members[best_i].lr
    let grid = 16
    for k = 0; k <= grid; k = k + 1 {
      let frac = k.to_double() / grid.to_double()
      let ll = lo + frac * (hi - lo)
      let (mean, variance) = @bo.Surrogate::predict(gp, [next_t, ll][:]) catch {
        _ => (0.0, 0.0)
      }
      let std = if variance > 0.0 { variance.sqrt() } else { 0.0 }
      let ucb = mean + self.beta * std
      if ucb > best_ucb {
        best_ucb = ucb
        best_lr = @math.exp(ll)
      }
    }
    self.members[worst_i].lr = best_lr
  }
  self.step = self.step + 1
  let out : Array[Double] = []
  for m in self.members {
    out.push(m.lr)
  }
  out
}

///|
/// Tune RL `(clip_eps, gamma)` maximizing multi-seed IQM via `@moonopt/bo` + `@moonstat/metrics.iqm`.
pub fn tune_rl_iqm_tpe_asha(
  eval_seeds : (Double, Double) -> Array[Double],
  n_trials~ : Int32 = 10,
  seed~ : UInt64 = 42UL,
) -> (Double, Double, Double) raise @jax_spec.Refused {
  let sp = @opt_spec.SearchSpace::new()
    .add_float("clip_eps", 0.05, 0.4)
    .add_float("gamma", 0.85, 0.999) catch {
      _ => raise @jax_spec.InvalidArgument("invalid RL search space")
    }
  let opt = @bo.TpeOptimizer::new(sp, seed~)
  let asha = @bo.AshaScheduler::new(min_resource=1.0, max_resource=4.0)
  let mut best_iqm = -1.0e308
  let mut best_clip = 0.2
  let mut best_gamma = 0.99
  for tid = 0; tid < n_trials; tid = tid + 1 {
    let params = @opt_spec.AskTellOptimizer::ask(opt)
    let clip = params.get("clip_eps").unwrap_or(0.2)
    let gamma = params.get("gamma").unwrap_or(0.99)
    let scores = eval_seeds(clip, gamma)
    let iqm = @stat_metrics.iqm(scores[:]) catch { _ => 0.0 }
    let loss = -iqm
    let _ = @opt_spec.MultiFidelityScheduler::should_prune(asha, tid, 1.0, loss)
    let tr = @opt_spec.Trial::complete(tid, params, [loss])
    @opt_spec.AskTellOptimizer::tell(opt, tr)
    if iqm > best_iqm {
      best_iqm = iqm
      best_clip = clip
      best_gamma = gamma
    }
  }
  (best_clip, best_gamma, best_iqm)
}

///|
/// Tune RL `(clip_eps, gamma)` maximizing `@moonstat/metrics.iqm_bootstrap_ci` lower bound via TPE+ASHA.
pub fn tune_rl_iqm_ci_tpe_asha(
  eval_matrix : (Double, Double) -> Array[Array[Double]],
  n_trials~ : Int32 = 8,
  n_boot~ : Int32 = 64,
  seed~ : UInt64 = 42UL,
) -> (Double, Double, Double) raise @jax_spec.Refused {
  let sp = @opt_spec.SearchSpace::new()
    .add_float("clip_eps", 0.05, 0.4)
    .add_float("gamma", 0.85, 0.999) catch {
      _ => raise @jax_spec.InvalidArgument("invalid RL search space")
    }
  let opt = @bo.TpeOptimizer::new(sp, seed~)
  let asha = @bo.AshaScheduler::new(min_resource=1.0, max_resource=4.0)
  let mut best_lcb = -1.0e308
  let mut best_clip = 0.2
  let mut best_gamma = 0.99
  for tid = 0; tid < n_trials; tid = tid + 1 {
    let params = @opt_spec.AskTellOptimizer::ask(opt)
    let clip = params.get("clip_eps").unwrap_or(0.2)
    let gamma = params.get("gamma").unwrap_or(0.99)
    let matrix = eval_matrix(clip, gamma)
    let res = @stat_metrics.iqm_bootstrap_ci(
      matrix,
      n_boot~,
      seed=seed + tid.to_uint64(),
    ) catch {
      _ => raise @jax_spec.InvalidArgument("iqm_bootstrap_ci failed")
    }
    let lcb = res.ci.lower
    let loss = -lcb
    let _ = @opt_spec.MultiFidelityScheduler::should_prune(asha, tid, 1.0, loss)
    let tr = @opt_spec.Trial::complete(tid, params, [loss])
    @opt_spec.AskTellOptimizer::tell(opt, tr)
    if lcb > best_lcb {
      best_lcb = lcb
      best_clip = clip
      best_gamma = gamma
    }
  }
  (best_clip, best_gamma, best_lcb)
}
