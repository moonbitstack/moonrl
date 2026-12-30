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
/// Short-horizon `MBPO` uncertainty-penalized rollout returning predicted states and penalized rewards.
pub fn EnsembleWorldModel::mbpo_rollout(
  self : EnsembleWorldModel,
  start_obs : @jax_spec.Tensor,
  actions : ArrayView[@jax_spec.Tensor],
  uncertainty_beta~ : Double = 0.1,
) -> (Array[@jax_spec.Tensor], Array[Double]) raise @jax_spec.Refused {
  let states : Array[@jax_spec.Tensor] = []
  let rewards : Array[Double] = []
  let mut cur = start_obs
  for act in actions {
    let (next_mean, next_std, r_mean) = self.predict(cur, act)
    let pen = next_std.mean().item() * uncertainty_beta
    states.push(next_mean)
    rewards.push(r_mean - pen)
    cur = next_mean
  }
  (states, rewards)
}
