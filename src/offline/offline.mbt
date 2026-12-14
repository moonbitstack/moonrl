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
  let lse = q_vals.exp().sum(axis=Some(1)).log().mean()
  @jax_spec.Tensor::scalar(alpha) * (lse - q_data.mean())
}
