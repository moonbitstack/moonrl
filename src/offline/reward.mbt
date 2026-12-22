// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Bradley-Terry pairwise Outcome Reward Model (`OutcomeRm`) loss `-log sigmoid(r_chosen - r_rejected)`.
pub fn outcome_rm_loss(
  r_chosen : @jax_spec.Tensor,
  r_rejected : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.softplus(-(r_chosen - r_rejected)).mean()
}

///|
/// Step-level Process Reward Model (`ProcessRm`) binary cross-entropy loss over step logits.
pub fn process_rm_loss(
  step_logits : @jax_spec.Tensor,
  step_labels : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.softplus(-step_logits) * step_labels +
  @jax_spec.softplus(step_logits) *
  (@jax_spec.Tensor::scalar(1.0) - step_labels)
}

///|
/// `ReBRAC` decoupled actor behavior-cloning penalty `-q_val + beta * ||pi_action - data_action||^2`.
pub fn rebrac_actor_loss(
  q_val : @jax_spec.Tensor,
  pi_action : @jax_spec.Tensor,
  data_action : @jax_spec.Tensor,
  beta~ : Double = 0.05,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let diff = pi_action - data_action
  let bc = (diff * diff).mean()
  -q_val.mean() + bc * @jax_spec.Tensor::scalar(beta)
}
