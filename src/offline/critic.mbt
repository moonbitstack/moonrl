///|
/// Behavior Cloning (`BC`) policy over continuous or discrete state-action pairs.
pub struct BehaviorCloning {
  policy : @dl_nn.Linear
}

///|
pub fn BehaviorCloning::new(
  obs_dim : Int32,
  act_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> BehaviorCloning raise @jax_spec.Refused {
  { policy: @dl_nn.Linear::new(obs_dim, act_dim, seed~), }
}

///|
pub fn BehaviorCloning::mse_loss(
  self : BehaviorCloning,
  obs : @jax_spec.Tensor,
  actions : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pred = @dl_mod.Module::forward(self.policy, obs)
  let diff = pred - actions
  (diff * diff).sum() *
  @jax_spec.Tensor::scalar(1.0 / obs.shape()[0].to_double())
}

///|
/// `TD3+BC` offline regularised policy objective.
pub fn td3_bc_policy_loss(
  q_vals : @jax_spec.Tensor,
  pred_actions : @jax_spec.Tensor,
  dataset_actions : @jax_spec.Tensor,
  alpha~ : Double = 2.5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let q_abs = q_vals.abs().to_doubles()
  let mut mean_abs = 0.0
  for v in q_abs {
    mean_abs = mean_abs + v
  }
  mean_abs = if q_abs.length() > 0 {
    mean_abs / q_abs.length().to_double()
  } else {
    1.0
  }
  let lam = alpha / (mean_abs + 1.0e-8)
  let diff = pred_actions - dataset_actions
  let bc = (diff * diff).sum()
  -q_vals.sum() * @jax_spec.Tensor::scalar(lam) + bc
}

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
/// GAIL adversarial discriminator providing surrogate imitation rewards `-log(1 - D(s, a))`.
pub struct GailDiscriminator {
  net : @dl_nn.Linear
}

///|
pub fn GailDiscriminator::new(
  obs_dim : Int32,
  act_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> GailDiscriminator raise @jax_spec.Refused {
  { net: @dl_nn.Linear::new(obs_dim + act_dim, 1, seed~), }
}

///|
pub fn GailDiscriminator::imitation_rewards(
  self : GailDiscriminator,
  obs : @jax_spec.Tensor,
  act : @jax_spec.Tensor,
) -> Array[Double] raise @jax_spec.Refused {
  let sa = @jax_spec.concat([obs, act], axis=1)
  let probs = @dl_mod.Module::forward(self.net, sa).sigmoid().to_doubles()
  let out : Array[Double] = []
  for p in probs {
    let c = if p > 0.9999 { 0.9999 } else { p }
    out.push(-@math.ln(1.0 - c))
  }
  out
}

///|
/// Discriminator-free Inverse Soft-Q Learning (`IQ-Learn`) objective.
pub fn iq_learn_loss(
  expert_q : @jax_spec.Tensor,
  expert_next_v : @jax_spec.Tensor,
  policy_v : @jax_spec.Tensor,
  policy_next_v : @jax_spec.Tensor,
  gamma~ : Double = 0.99,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let g = @jax_spec.Tensor::scalar(gamma)
  let expert_term = expert_q - expert_next_v * g
  let policy_term = policy_v - policy_next_v * g
  policy_term.sum() - expert_term.sum()
}
