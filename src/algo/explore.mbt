// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
