///|
/// Open multi-agent environment contract for CTDE MARL.
pub(open) trait MultiEnv {
  fn num_agents(Self) -> Int32
  fn reset(Self) -> Array[Array[Double]]
  fn step(Self, Array[Int32]) -> (Array[Array[Double]], Array[Double], Bool)
}

///|
/// Value Decomposition Network (`VDN`): `Q_tot = sum_a Q_a`.
pub fn vdn_mix(agent_qs : Array[Double]) -> Double {
  let mut s = 0.0
  for q in agent_qs {
    s = s + q
  }
  s
}

///|
/// Monotonic `QMIX` mixing hypernetwork enforcing strictly non-negative mixing
/// weights via `abs()`, guaranteeing Individual-Global-Max monotonicity:
/// `d Q_tot / d Q_a >= 0` for every agent `a`.
pub struct QmixMixer {
  n_agents : Int32
  state_dim : Int32
  hidden_dim : Int32
  hyper_w1 : @dl_nn.Linear
  hyper_b1 : @dl_nn.Linear
  hyper_w2 : @dl_nn.Linear
  hyper_b2 : @dl_nn.Linear
}

///|
pub fn QmixMixer::new(
  n_agents : Int32,
  state_dim : Int32,
  hidden_dim~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> QmixMixer raise @jax_spec.Refused {
  {
    n_agents,
    state_dim,
    hidden_dim,
    hyper_w1: @dl_nn.Linear::new(state_dim, n_agents * hidden_dim, seed~),
    hyper_b1: @dl_nn.Linear::new(state_dim, hidden_dim, seed=seed + 1UL),
    hyper_w2: @dl_nn.Linear::new(state_dim, hidden_dim, seed=seed + 2UL),
    hyper_b2: @dl_nn.Linear::new(state_dim, 1, seed=seed + 3UL),
  }
}

///|
pub fn QmixMixer::mix(
  self : QmixMixer,
  agent_qs : Array[Double],
  state : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let n = self.n_agents.to_int()
  let h = self.hidden_dim.to_int()
  if agent_qs.length() != n {
    raise @jax_spec.ShapeMismatch("QmixMixer agent_qs length mismatch")
  }
  let w1_raw = @dl_mod.Module::forward(self.hyper_w1, state).to_doubles()
  let b1 = @dl_mod.Module::forward(self.hyper_b1, state).to_doubles()
  let w2_raw = @dl_mod.Module::forward(self.hyper_w2, state).to_doubles()
  let b2 = @dl_mod.Module::forward(self.hyper_b2, state).to_doubles()
  let hidden = Array::make(h, 0.0)
  for j = 0; j < h; j = j + 1 {
    let mut s = b1[j]
    for a = 0; a < n; a = a + 1 {
      let w = w1_raw[a * h + j].abs()
      s = s + agent_qs[a] * w
    }
    // ELU is strictly monotonically increasing
    hidden[j] = if s >= 0.0 { s } else { @math.exp(s) - 1.0 }
  }
  let mut q_tot = b2[0]
  for j = 0; j < h; j = j + 1 {
    let w = w2_raw[j].abs()
    q_tot = q_tot + hidden[j] * w
  }
  q_tot
}

///|
/// Centralized `MAPPO` value critic evaluating the global joint state.
pub struct MappoCritic {
  net : @dl_nn.Linear
}

///|
pub fn MappoCritic::new(
  global_state_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> MappoCritic raise @jax_spec.Refused {
  { net: @dl_nn.Linear::new(global_state_dim, 1, seed~), }
}

///|
pub fn MappoCritic::value(
  self : MappoCritic,
  global_state : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_mod.Module::forward(self.net, global_state)
}

///|
/// Player rating entry tracking both Elo and Bayesian `(mu, sigma)` skill.
pub(all) struct PlayerRating {
  id : String
  mut elo : Double
  mut mu : Double
  mut sigma : Double
  mut games : Int32
}

///|
/// Prioritized Fictitious Self-Play (`PFSP`) matchmaking league with Elo + Bayesian ratings.
pub struct PfspLeague {
  players : Array[PlayerRating]
  k_factor : Double
}

///|
pub fn PfspLeague::new(k_factor~ : Double = 32.0) -> PfspLeague {
  { players: [], k_factor, }
}

///|
pub fn PfspLeague::register(
  self : PfspLeague,
  id : String,
  elo~ : Double = 1000.0,
) -> Int32 {
  let idx = self.players.length()
  self.players.push({ id, elo, mu: 25.0, sigma: 8.333, games: 0, })
  idx
}

///|
/// Record a match between `i` and `j` (`score_i = 1.0` win, `0.5` draw, `0.0` loss).
pub fn PfspLeague::record_match(
  self : PfspLeague,
  i : Int32,
  j : Int32,
  score_i : Double,
) -> Unit {
  let pi = self.players[i]
  let pj = self.players[j]
  let exp_i = 1.0 / (1.0 + @math.pow(10.0, (pj.elo - pi.elo) / 400.0))
  let delta = self.k_factor * (score_i - exp_i)
  pi.elo = pi.elo + delta
  pj.elo = pj.elo - delta
  let mu_delta = (score_i - 0.5) * 1.5
  pi.mu = pi.mu + mu_delta
  pj.mu = pj.mu - mu_delta
  pi.sigma = if pi.sigma > 1.0 { pi.sigma * 0.96 } else { 1.0 }
  pj.sigma = if pj.sigma > 1.0 { pj.sigma * 0.96 } else { 1.0 }
  pi.games = pi.games + 1
  pj.games = pj.games + 1
}

///|
/// Return opponent selection probabilities weighted toward stronger/harder peers.
pub fn PfspLeague::match_probs(
  self : PfspLeague,
  hero_idx : Int32,
) -> Array[Double] {
  let hero_elo = self.players[hero_idx].elo
  let raw : Array[Double] = []
  let mut sum = 0.0
  for i = 0; i < self.players.length(); i = i + 1 {
    if i == hero_idx {
      raw.push(0.0)
    } else {
      let win_p = 1.0 /
        (1.0 + @math.pow(10.0, (self.players[i].elo - hero_elo) / 400.0))
      let w = (1.0 - win_p) * (1.0 - win_p) + 0.05
      raw.push(w)
      sum = sum + w
    }
  }
  let out : Array[Double] = []
  let inv = if sum > 1.0e-12 { 1.0 / sum } else { 1.0 }
  for w in raw {
    out.push(w * inv)
  }
  out
}
