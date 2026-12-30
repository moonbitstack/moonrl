///|
/// MAML-RL inner-loop policy adaptation delegating directly to `@moondl/auto.maml_adapt`.
pub fn maml_rl_adapt(
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  theta : @jax_spec.Tensor,
  inner_lr~ : Double = 0.05,
  steps~ : Int32 = 3,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.maml_adapt(loss_fn, theta, inner_lr~, steps~)
}

///|
/// In-context recurrent meta-RL policy (`RL^2`) parameterized over any
/// `&@moondl/module.SequenceLayer` (e.g. `GruCell`, `Mamba2SsdBlock`, `RwkvBlock`).
pub struct Rl2Policy {
  seq_cell : &@dl_mod.SequenceLayer
  act_head : @dl_nn.Linear
}

///|
pub fn Rl2Policy::new(
  seq_cell : &@dl_mod.SequenceLayer,
  hidden_dim : Int32,
  n_actions : Int32,
  seed~ : UInt64 = 42UL,
) -> Rl2Policy raise @jax_spec.Refused {
  { seq_cell, act_head: @dl_nn.Linear::new(hidden_dim, n_actions, seed~), }
}

///|
pub fn Rl2Policy::init_state(
  self : Rl2Policy,
  batch_size~ : Int32 = 1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  self.seq_cell.init_state(batch_size)
}

///|
pub fn Rl2Policy::step(
  self : Rl2Policy,
  obs_prev_act_rew : @jax_spec.Tensor,
  state : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let (h, next_state) = self.seq_cell.step(obs_prev_act_rew, state)
  let logits = @dl_mod.Module::forward(self.act_head, h)
  (logits, next_state)
}
