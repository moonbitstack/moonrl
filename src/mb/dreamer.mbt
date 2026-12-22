///|
/// Epistemic uncertainty dynamics ensemble predicting `(next_obs_mean, next_obs_std, reward_mean)`.
pub struct EnsembleWorldModel {
  models : Array[@dl_nn.Linear]
  obs_dim : Int32
}

///|
pub fn EnsembleWorldModel::new(
  obs_dim : Int32,
  act_dim : Int32,
  n_models~ : Int32 = 3,
  seed~ : UInt64 = 42UL,
) -> EnsembleWorldModel raise @jax_spec.Refused {
  let models : Array[@dl_nn.Linear] = []
  for i = 0; i < n_models; i = i + 1 {
    models.push(
      @dl_nn.Linear::new(
        obs_dim + act_dim,
        obs_dim + 1,
        seed=seed + i.to_uint64(),
      ),
    )
  }
  { models, obs_dim, }
}

///|
pub fn EnsembleWorldModel::predict(
  self : EnsembleWorldModel,
  obs : @jax_spec.Tensor,
  act : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor, Double) raise @jax_spec.Refused {
  let inp = @jax_spec.concat([obs, act], axis=1)
  let od = self.obs_dim.to_int()
  let preds : Array[Array[Double]] = []
  let mut r_sum = 0.0
  for m in self.models {
    let p = @dl_mod.Module::forward(m, inp).to_doubles()
    preds.push(p)
    r_sum = r_sum + p[od]
  }
  let k = self.models.length().to_double()
  let mean = Array::make(od, 0.0)
  let std = Array::make(od, 0.0)
  for j = 0; j < od; j = j + 1 {
    let mut s = 0.0
    for p in preds {
      s = s + p[j]
    }
    let mu = s / k
    mean[j] = mu
    let mut ss = 0.0
    for p in preds {
      let d = p[j] - mu
      ss = ss + d * d
    }
    std[j] = (ss / k).sqrt()
  }
  (
    @jax_spec.Tensor::from_array(mean, shape=[1, self.obs_dim]),
    @jax_spec.Tensor::from_array(std, shape=[1, self.obs_dim]),
    r_sum / k,
  )
}

///|
/// Recurrent State-Space Model (`RssmDreamer`) parameterized over any
/// `&@moondl/module.SequenceLayer` (e.g. `GruCell`, `Mamba2SsdBlock`, `RwkvBlock`, `RetNetBlock`).
pub struct RssmDreamer {
  seq_cell : &@dl_mod.SequenceLayer
  reward_head : @dl_nn.Linear
  target_reward_head : @dl_nn.Linear
  hidden_dim : Int32
}

///|
pub fn RssmDreamer::new(
  seq_cell : &@dl_mod.SequenceLayer,
  hidden_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> RssmDreamer raise @jax_spec.Refused {
  {
    seq_cell,
    reward_head: @dl_nn.Linear::new(hidden_dim, 1, seed~),
    target_reward_head: @dl_nn.Linear::new(hidden_dim, 1, seed~),
    hidden_dim,
  }
}

///|
pub fn RssmDreamer::imagine(
  self : RssmDreamer,
  action_embs : Array[@jax_spec.Tensor],
  batch_size~ : Int32 = 1,
) -> (Array[@jax_spec.Tensor], @jax_spec.Tensor) raise @jax_spec.Refused {
  let h0 = self.seq_cell.init_state(batch_size)
  let (h_seq, h_last) = self.seq_cell.forward_seq(action_embs, h0)
  let rewards : Array[@jax_spec.Tensor] = []
  for h in h_seq {
    rewards.push(@dl_mod.Module::forward(self.reward_head, h))
  }
  (rewards, h_last)
}

///|
pub fn RssmDreamer::sync_target(
  self : RssmDreamer,
  tau~ : Double = 0.05,
) -> RssmDreamer raise @jax_spec.Refused {
  let s_on = @dl_mod.Module::split(self.reward_head, prefix="")
  let s_tg = @dl_mod.Module::split(self.target_reward_head, prefix="")
  let updated = @dl_opt.ema_weights(s_tg, s_on, decay=1.0 - tau)
  {
    seq_cell: self.seq_cell,
    reward_head: self.reward_head,
    target_reward_head: @dl_mod.Module::merge(
      self.target_reward_head,
      updated,
      prefix="",
    ),
    hidden_dim: self.hidden_dim,
  }
}

///|
/// Cross-Entropy Method (`CEM`) shooting planner for continuous action sequences.
pub struct CemPlanner {
  horizon : Int32
  n_samples : Int32
  n_elites : Int32
  n_iters : Int32
  seed : UInt64
}

///|
pub fn CemPlanner::new(
  horizon~ : Int32 = 5,
  n_samples~ : Int32 = 32,
  n_elites~ : Int32 = 6,
  n_iters~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> CemPlanner {
  { horizon, n_samples, n_elites, n_iters, seed, }
}

///|
pub fn CemPlanner::plan(
  self : CemPlanner,
  score_seq : (Array[Double]) -> Double,
  low~ : Double = -1.0,
  high~ : Double = 1.0,
) -> Array[Double] {
  let h = self.horizon.to_int()
  let mean = Array::make(h, 0.0)
  let std = Array::make(h, 0.5 * (high - low))
  let rng = @moonrand.seeded(@env.seed_bytes(self.seed))
  for _it = 0; _it < self.n_iters; _it = _it + 1 {
    let cands : Array[(Double, Array[Double])] = []
    for _s = 0; _s < self.n_samples; _s = _s + 1 {
      let seq = Array::make(h, 0.0)
      for t = 0; t < h; t = t + 1 {
        let raw = @moonrand.gauss(rng, mu=mean[t], sigma=std[t])
        seq[t] = if raw < low { low } else if raw > high { high } else { raw }
      }
      cands.push((score_seq(seq), seq))
    }
    cands.sort_by(fn(a, b) {
      if a.0 > b.0 {
        -1
      } else if a.0 < b.0 {
        1
      } else {
        0
      }
    })
    let k = if self.n_elites < cands.length() {
      self.n_elites
    } else {
      cands.length()
    }
    for t = 0; t < h; t = t + 1 {
      let mut s = 0.0
      for i = 0; i < k; i = i + 1 {
        s = s + cands[i].1[t]
      }
      let mu = s / k.to_double()
      mean[t] = mu
      let mut ss = 0.0
      for i = 0; i < k; i = i + 1 {
        let d = cands[i].1[t] - mu
        ss = ss + d * d
      }
      std[t] = (ss / k.to_double()).sqrt() + 1.0e-3
    }
  }
  mean
}

///|
/// Model Predictive Path Integral (`MPPI`) softmax-weighted trajectory planner.
pub struct MppiPlanner {
  horizon : Int32
  n_samples : Int32
  temperature : Double
  seed : UInt64
}

///|
pub fn MppiPlanner::new(
  horizon~ : Int32 = 5,
  n_samples~ : Int32 = 32,
  temperature~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> MppiPlanner {
  { horizon, n_samples, temperature, seed, }
}

///|
pub fn MppiPlanner::plan(
  self : MppiPlanner,
  score_seq : (Array[Double]) -> Double,
  noise_std~ : Double = 0.5,
) -> Array[Double] {
  let h = self.horizon.to_int()
  let rng = @moonrand.seeded(@env.seed_bytes(self.seed))
  let seqs : Array[Array[Double]] = []
  let scores : Array[Double] = []
  let mut max_s = -1.0e308
  for _s = 0; _s < self.n_samples; _s = _s + 1 {
    let seq = Array::make(h, 0.0)
    for t = 0; t < h; t = t + 1 {
      seq[t] = @moonrand.gauss(rng, mu=0.0, sigma=noise_std)
    }
    let sc = score_seq(seq)
    if sc > max_s {
      max_s = sc
    }
    seqs.push(seq)
    scores.push(sc)
  }
  let ws : Array[Double] = []
  let mut wsum = 0.0
  for sc in scores {
    let w = @math.exp((sc - max_s) / self.temperature)
    ws.push(w)
    wsum = wsum + w
  }
  let out = Array::make(h, 0.0)
  let inv = if wsum > 1.0e-12 { 1.0 / wsum } else { 1.0 }
  for i = 0; i < seqs.length(); i = i + 1 {
    let wi = ws[i] * inv
    for t = 0; t < h; t = t + 1 {
      out[t] = out[t] + wi * seqs[i][t]
    }
  }
  out
}

///|
/// Generic PUCT Monte Carlo Tree Search planner over deterministic transitions.
pub struct Mcts {
  n_actions : Int32
  n_simulations : Int32
  c_puct : Double
}

///|
pub fn Mcts::new(
  n_actions : Int32,
  n_simulations~ : Int32 = 32,
  c_puct~ : Double = 1.4,
) -> Mcts {
  { n_actions, n_simulations, c_puct, }
}

///|
pub fn Mcts::search(
  self : Mcts,
  root_eval : (Int32) -> (Double, Array[Double]),
) -> Int32 {
  let na = self.n_actions.to_int()
  let visits = Array::make(na, 0)
  let value_sum = Array::make(na, 0.0)
  let priors = Array::make(na, 1.0 / na.to_double())
  for _sim = 0; _sim < self.n_simulations; _sim = _sim + 1 {
    let mut total_v = 1.0
    for v in visits {
      total_v = total_v + v.to_double()
    }
    let sqrt_n = total_v.sqrt()
    let mut best_a = 0
    let mut best_score = -1.0e308
    for a = 0; a < na; a = a + 1 {
      let q = if visits[a] > 0 {
        value_sum[a] / visits[a].to_double()
      } else {
        0.0
      }
      let u = self.c_puct * priors[a] * sqrt_n / (1.0 + visits[a].to_double())
      if q + u > best_score {
        best_score = q + u
        best_a = a
      }
    }
    let (leaf_val, next_priors) = root_eval(best_a)
    visits[best_a] = visits[best_a] + 1
    value_sum[best_a] = value_sum[best_a] + leaf_val
    if next_priors.length() == na && _sim == 0 {
      for a = 0; a < na; a = a + 1 {
        priors[a] = next_priors[a]
      }
    }
  }
  let mut best_action = 0
  for a = 1; a < na; a = a + 1 {
    if visits[a] > visits[best_action] {
      best_action = a
    }
  }
  best_action
}
