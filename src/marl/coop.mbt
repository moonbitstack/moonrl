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
/// Duplex Dueling `QPLEX` mixing helper enforcing positive attention advantage weights.
pub fn qplex_mix(
  agent_vs : ArrayView[Double],
  agent_advs : ArrayView[Double],
  lambda_weights : ArrayView[Double],
) -> Double {
  let mut v_sum = 0.0
  for v in agent_vs {
    v_sum = v_sum + v
  }
  let mut a_sum = 0.0
  for i = 0; i < agent_advs.length() && i < lambda_weights.length(); i = i + 1 {
    let lam = if lambda_weights[i] < 0.0 { 0.0 } else { lambda_weights[i] }
    a_sum = a_sum + lam * agent_advs[i]
  }
  v_sum + a_sum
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
