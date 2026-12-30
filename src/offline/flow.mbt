///|
/// Conditional straight-line Flow Matching offline policy (`FlowQl`) supporting single- or multi-step Euler sampling.
pub struct FlowQl {
  velocity_net : @dl_nn.Linear
  act_dim : Int32
  bc_alpha : Double
}

///|
pub fn FlowQl::new(
  obs_dim : Int32,
  act_dim : Int32,
  bc_alpha~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> FlowQl raise @jax_spec.Refused {
  {
    velocity_net: @dl_nn.Linear::new(obs_dim + act_dim + 1, act_dim, seed~),
    act_dim,
    bc_alpha,
  }
}

///|
/// Compute straight-line flow matching MSE loss `||v_theta(a_t, t | s) - (a_1 - a_0)||^2`.
pub fn FlowQl::matching_loss(
  self : FlowQl,
  obs : @jax_spec.Tensor,
  a0 : @jax_spec.Tensor,
  a1 : @jax_spec.Tensor,
  t : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let batch = obs.shape()[0]
  let ts = @jax_spec.Tensor::scalar(t)
  let a_t = a0 * @jax_spec.Tensor::scalar(1.0 - t) + a1 * ts
  let t_col = @jax_spec.Tensor::from_array(Array::make(batch, t), shape=[
    batch, 1,
  ])
  let inp = @jax_spec.concat([obs, a_t, t_col], axis=1)
  let pred_v = @dl_mod.Module::forward(self.velocity_net, inp)
  let target_v = a1 - a0
  let diff = pred_v - target_v
  (diff * diff).mean() * @jax_spec.Tensor::scalar(self.bc_alpha)
}

///|
/// Integrate the learned velocity field from noise `a0` using `steps` Euler iterations.
pub fn FlowQl::sample_euler(
  self : FlowQl,
  obs : @jax_spec.Tensor,
  a0 : @jax_spec.Tensor,
  steps~ : Int32 = 2,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let k = if steps < 1 { 1 } else { steps }
  let dt = 1.0 / k.to_double()
  let batch = obs.shape()[0]
  let mut a = a0
  for s = 0; s < k; s = s + 1 {
    let t = s.to_double() * dt
    let t_col = @jax_spec.Tensor::from_array(Array::make(batch, t), shape=[
      batch, 1,
    ])
    let inp = @jax_spec.concat([obs, a, t_col], axis=1)
    let v = @dl_mod.Module::forward(self.velocity_net, inp)
    a = a + v * @jax_spec.Tensor::scalar(dt)
  }
  a
}
