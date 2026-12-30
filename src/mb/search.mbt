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
/// Run PUCT simulations and return the most-visited root action.
pub fn Mcts::search(
  self : Mcts,
  root_eval : (Int32) -> (Double, Array[Double]),
) -> Int32 {
  let (visits, _) = self.search_policy(root_eval)
  let mut best_action = 0
  for a = 1; a < visits.length(); a = a + 1 {
    if visits[a] > visits[best_action] {
      best_action = a
    }
  }
  best_action
}

///|
/// Run PUCT simulations and return `(visit_counts, normalized_visit_policy)`.
pub fn Mcts::search_policy(
  self : Mcts,
  root_eval : (Int32) -> (Double, Array[Double]),
) -> (Array[Int32], Array[Double]) {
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
  let mut vsum = 0.0
  for v in visits {
    vsum = vsum + v.to_double()
  }
  let inv = if vsum > 0.0 { 1.0 / vsum } else { 1.0 }
  let probs = visits.map(v => v.to_double() * inv)
  (visits, probs)
}
