///|
/// Conservative Q-Learning (`CQL`) offline agent wrapper.
pub struct CqlAgent {
  q_net : @dl_nn.Linear
  alpha : Double
}

///|
pub fn CqlAgent::new(
  obs_dim : Int32,
  n_actions : Int32,
  alpha~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> CqlAgent raise @jax_spec.Refused {
  { q_net: @dl_nn.Linear::new(obs_dim, n_actions, seed~), alpha, }
}

///|
pub fn CqlAgent::loss(
  self : CqlAgent,
  obs : @jax_spec.Tensor,
  q_data : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let q_all = @dl_mod.Module::forward(self.q_net, obs)
  let diff = q_data - targets
  let bellman = (diff * diff).sum()
  bellman + cql_penalty(q_all, q_data, alpha=self.alpha)
}

///|
/// Implicit Q-Learning (`IQL`) agent combining expectile value loss and AWR weights.
pub struct IqlAgent {
  tau : Double
  beta : Double
}

///|
pub fn IqlAgent::new(tau~ : Double = 0.7, beta~ : Double = 3.0) -> IqlAgent {
  { tau, beta, }
}

///|
pub fn IqlAgent::value_loss(
  self : IqlAgent,
  q_minus_v : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  iql_expectile_loss(q_minus_v, tau=self.tau)
}

///|
pub fn IqlAgent::awr_weights(
  self : IqlAgent,
  advantages : Array[Double],
  max_weight~ : Double = 100.0,
) -> Array[Double] {
  let out : Array[Double] = []
  for a in advantages {
    let w = @math.exp(self.beta * a)
    out.push(if w > max_weight { max_weight } else { w })
  }
  out
}

///|
/// Return-to-go conditioned `DecisionTransformer` consuming `@moondata/dataset.TrajectoryDataset` windows.
pub struct DecisionTransformer {
  proj : @dl_nn.Linear
  context_len : Int32
}

///|
pub fn DecisionTransformer::new(
  obs_dim : Int32,
  act_dim : Int32,
  context_len~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> DecisionTransformer raise @jax_spec.Refused {
  { proj: @dl_nn.Linear::new(obs_dim + 1, act_dim, seed~), context_len, }
}

///|
pub fn DecisionTransformer::predict_from_dataset(
  self : DecisionTransformer,
  ds : @dataset.TrajectoryDataset,
  target_return : Double,
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  let windows = ds.window_slices(size=self.context_len, stride=1) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
  let preds : Array[@jax_spec.Tensor] = []
  for win in windows {
    let last = win[win.length() - 1]
    let feat = last.obs.copy()
    feat.push(target_return)
    let x = @jax_spec.Tensor::from_array(feat, shape=[1, feat.length()])
    preds.push(@dl_mod.Module::forward(self.proj, x))
  }
  preds
}

///|
/// `ReBRAC` decoupled actor-critic offline baseline agent.
pub struct RebracAgent {
  actor : @dl_nn.Linear
  beta_actor : Double
  beta_critic : Double
}

///|
pub fn RebracAgent::new(
  obs_dim : Int32,
  act_dim : Int32,
  beta_actor~ : Double = 0.05,
  beta_critic~ : Double = 0.01,
  seed~ : UInt64 = 42UL,
) -> RebracAgent raise @jax_spec.Refused {
  {
    actor: @dl_nn.Linear::new(obs_dim, act_dim, seed~),
    beta_actor,
    beta_critic,
  }
}

///|
pub fn RebracAgent::actor_loss(
  self : RebracAgent,
  obs : @jax_spec.Tensor,
  q_val : @jax_spec.Tensor,
  data_action : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pi_act = @dl_mod.Module::forward(self.actor, obs)
  rebrac_actor_loss(q_val, pi_act, data_action, beta=self.beta_actor)
}
