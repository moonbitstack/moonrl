///|
/// Random Network Distillation (`RND`) intrinsic curiosity reward `||pred - target||^2`.
pub fn rnd_intrinsic_reward(
  pred_embed : @jax_spec.Tensor,
  target_embed : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let diff = pred_embed - target_embed
  (diff * diff).mean().item()
}

///|
/// Intrinsic Curiosity Module (`ICM`) forward-dynamics prediction error reward.
pub fn icm_curiosity_reward(
  pred_next_phi : @jax_spec.Tensor,
  actual_next_phi : @jax_spec.Tensor,
  scale~ : Double = 0.5,
) -> Double raise @jax_spec.Refused {
  let diff = pred_next_phi - actual_next_phi
  scale * (diff * diff).sum().item()
}

///|
/// Munchausen RL shaped reward adding clipped current policy log-probability `r + alpha * clip(tau * log_pi, l0, 0)`.
pub fn munchausen_reward(
  reward : Double,
  log_pi : Double,
  alpha~ : Double = 0.9,
  tau~ : Double = 0.03,
  lo~ : Double = -1.0,
) -> Double {
  let raw = tau * log_pi
  let clipped = if raw < lo { lo } else if raw > 0.0 { 0.0 } else { raw }
  reward + alpha * clipped
}

///|
/// Stateful Random Network Distillation (`RND`) curiosity explorer with frozen target and online reward normalization.
pub struct RndExplorer {
  target : @dl_nn.Linear
  predictor : @dl_nn.Linear
  mut count : Double
  mut mean : Double
  mut m2 : Double
}

///|
pub fn RndExplorer::new(
  obs_dim : Int32,
  embed_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> RndExplorer raise @jax_spec.Refused {
  {
    target: @dl_nn.Linear::new(obs_dim, embed_dim, seed~),
    predictor: @dl_nn.Linear::new(obs_dim, embed_dim, seed=seed + 101UL),
    count: 0.0,
    mean: 0.0,
    m2: 1.0,
  }
}

///|
/// Compute normalized intrinsic curiosity reward for observation tensor `obs`.
pub fn RndExplorer::bonus(
  self : RndExplorer,
  obs : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let t_emb = @dl_mod.Module::forward(self.target, obs)
  let p_emb = @dl_mod.Module::forward(self.predictor, obs)
  let raw = rnd_intrinsic_reward(p_emb, t_emb)
  self.count = self.count + 1.0
  let d = raw - self.mean
  self.mean = self.mean + d / self.count
  self.m2 = self.m2 + d * (raw - self.mean)
  let var_ = if self.count > 1.0 { self.m2 / (self.count - 1.0) } else { 1.0 }
  raw / (var_ + 1.0e-8).sqrt()
}
