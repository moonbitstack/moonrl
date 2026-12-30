///|
/// Continuous-control `DDPG` agent.
pub struct DdpgAgent {
  actor : @dl_nn.Linear
  critic : @dl_nn.Linear
}

///|
pub fn DdpgAgent::new(
  obs_dim : Int32,
  act_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> DdpgAgent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    critic: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 1UL),
  }
}

///|
pub fn DdpgAgent::act(
  self : DdpgAgent,
  obs : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_mod.Module::forward(self.actor, obs).tanh()
}

///|
/// Twin Delayed DDPG (`TD3`) agent with clipped double-Q minimum.
pub struct Td3Agent {
  actor : @dl_nn.Linear
  q1 : @dl_nn.Linear
  q2 : @dl_nn.Linear
  target_noise : Double
}

///|
pub fn Td3Agent::new(
  obs_dim : Int32,
  act_dim : Int32,
  target_noise~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> Td3Agent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    q1: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 1UL),
    q2: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 2UL),
    target_noise,
  }
}

///|
pub fn Td3Agent::min_q(
  self : Td3Agent,
  obs : @jax_spec.Tensor,
  act : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sa = @jax_spec.concat([obs, act], axis=1)
  let v1 = @dl_mod.Module::forward(self.q1, sa).to_doubles()
  let v2 = @dl_mod.Module::forward(self.q2, sa).to_doubles()
  let out : Array[Double] = []
  for i = 0; i < v1.length(); i = i + 1 {
    out.push(if v1[i] < v2[i] { v1[i] } else { v2[i] })
  }
  @jax_spec.Tensor::from_array(out, shape=[obs.shape()[0], 1])
}

///|
/// Soft Actor-Critic (`SAC`) agent with automatic entropy temperature `alpha` adjustment.
pub struct SacAgent {
  actor : @dl_nn.Linear
  q1 : @dl_nn.Linear
  q2 : @dl_nn.Linear
  mut log_alpha : Double
  target_entropy : Double
}

///|
pub fn SacAgent::new(
  obs_dim : Int32,
  act_dim : Int32,
  init_alpha~ : Double = 0.2,
  target_entropy~ : Double = -1.0,
  seed~ : UInt64 = 42UL,
) -> SacAgent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    q1: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 1UL),
    q2: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + 2UL),
    log_alpha: @math.ln(init_alpha),
    target_entropy,
  }
}

///|
pub fn SacAgent::alpha(self : SacAgent) -> Double {
  @math.exp(self.log_alpha)
}

///|
pub fn SacAgent::update_alpha(
  self : SacAgent,
  mean_log_prob : Double,
  lr~ : Double = 0.01,
) -> Double {
  // When actual entropy (-mean_log_prob) is below |target_entropy|, mean_log_prob > target_entropy,
  // so alpha increases to encourage more exploration.
  let grad = -(mean_log_prob - self.target_entropy)
  self.log_alpha = self.log_alpha - lr * grad
  self.alpha()
}

///|
/// Randomized Ensembled Double Q (`REDQ`) ensemble critic taking minimum over a random subset.
pub struct RedqCritic {
  critics : Array[@dl_nn.Linear]
  subset_size : Int32
}

///|
pub fn RedqCritic::new(
  obs_dim : Int32,
  act_dim : Int32,
  n_critics~ : Int32 = 5,
  subset_size~ : Int32 = 2,
  seed~ : UInt64 = 42UL,
) -> RedqCritic raise @jax_spec.Refused {
  let critics : Array[@dl_nn.Linear] = []
  for i = 0; i < n_critics; i = i + 1 {
    critics.push(
      @dl_nn.Linear::new(obs_dim + act_dim, 1, seed=seed + i.to_uint64()),
    )
  }
  { critics, subset_size, }
}

///|
pub fn RedqCritic::subset_min_q(
  self : RedqCritic,
  obs : @jax_spec.Tensor,
  act : @jax_spec.Tensor,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sa = @jax_spec.concat([obs, act], axis=1)
  let rng = @moonrand.seeded(@env.seed_bytes(seed))
  let n = self.critics.length()
  let k = if self.subset_size < 1 {
    1
  } else if self.subset_size > n {
    n
  } else {
    self.subset_size
  }
  let batch = obs.shape()[0]
  let mins = Array::make(batch, 1.0e308)
  for _s = 0; _s < k; _s = _s + 1 {
    let idx = @moonrand.randint(rng, 0L, (n - 1).to_int64()).to_int() % n
    let vals = @dl_mod.Module::forward(self.critics[idx], sa).to_doubles()
    for i = 0; i < batch; i = i + 1 {
      if vals[i] < mins[i] {
        mins[i] = vals[i]
      }
    }
  }
  @jax_spec.Tensor::from_array(mins, shape=[batch, 1])
}
