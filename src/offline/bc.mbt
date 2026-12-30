///|
/// Implicit Q-Learning (IQL) asymmetric expectile regression loss `mean(|tau - 1_{u<0}| * u^2)`.
pub fn iql_expectile_loss(
  diff : @jax_spec.Tensor,
  tau~ : Double = 0.7,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let uv = diff.to_doubles()
  let w : Array[Double] = []
  for u in uv {
    w.push(if u >= 0.0 { tau } else { 1.0 - tau })
  }
  let wt = @jax_spec.Tensor::from_array(w, shape=diff.shape())
  (wt * (diff * diff)).mean()
}

///|
/// Conservative Q-Learning (CQL) log-sum-exp regularizer penalty.
pub fn cql_penalty(
  q_vals : @jax_spec.Tensor,
  q_data : @jax_spec.Tensor,
  alpha~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let lse = q_vals.exp().sum(axis=1).log().mean()
  @jax_spec.Tensor::scalar(alpha) * (lse - q_data.mean())
}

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
