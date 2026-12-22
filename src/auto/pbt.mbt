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
  let res = @swarm.solve_pso(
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

///|
/// Population member for Population-Based Training (`PBT`).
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
/// MAML-RL inner-loop policy adaptation delegating directly to `@moondl/auto.maml_adapt`.
pub fn maml_rl_adapt(
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  theta : @jax_spec.Tensor,
  inner_lr~ : Double = 0.05,
  steps~ : Int32 = 3,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.maml_adapt(loss_fn, theta, inner_lr~, steps~)
}

///|
/// In-context recurrent meta-RL policy (`RL^2`) parameterized over any
/// `&@moondl/module.SequenceLayer` (e.g. `GruCell`, `Mamba2SsdBlock`, `RwkvBlock`).
pub struct Rl2Policy {
  seq_cell : &@dl_mod.SequenceLayer
  act_head : @dl_nn.Linear
}

///|
pub fn Rl2Policy::new(
  seq_cell : &@dl_mod.SequenceLayer,
  hidden_dim : Int32,
  n_actions : Int32,
  seed~ : UInt64 = 42UL,
) -> Rl2Policy raise @jax_spec.Refused {
  { seq_cell, act_head: @dl_nn.Linear::new(hidden_dim, n_actions, seed~), }
}

///|
pub fn Rl2Policy::init_state(
  self : Rl2Policy,
  batch_size~ : Int32 = 1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  self.seq_cell.init_state(batch_size)
}

///|
pub fn Rl2Policy::step(
  self : Rl2Policy,
  obs_prev_act_rew : @jax_spec.Tensor,
  state : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let (h, next_state) = self.seq_cell.step(obs_prev_act_rew, state)
  let logits = @dl_mod.Module::forward(self.act_head, h)
  (logits, next_state)
}
