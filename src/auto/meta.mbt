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
/// Stateful MAML-RL bi-level meta-learner delegating inner adaptation to `@moondl/auto.maml_adapt`.
pub struct MamlRl {
  inner_lr : Double
  inner_steps : Int32
  meta_lr : Double
}

///|
pub fn MamlRl::new(
  inner_lr~ : Double = 0.05,
  inner_steps~ : Int32 = 3,
  meta_lr~ : Double = 0.01,
) -> MamlRl {
  { inner_lr, inner_steps, meta_lr, }
}

///|
pub fn MamlRl::adapt(
  self : MamlRl,
  loss_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  theta : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @dl_auto.maml_adapt(
    loss_fn,
    theta,
    inner_lr=self.inner_lr,
    steps=self.inner_steps,
  )
}

///|
/// Perform one Reptile-style outer meta-update across adapted task parameter vectors.
pub fn MamlRl::meta_step(
  self : MamlRl,
  theta : @jax_spec.Tensor,
  task_losses : ArrayView[
    (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused,
  ],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if task_losses.length() == 0 {
    return theta
  }
  let base = theta.to_doubles()
  let acc = Array::make(base.length(), 0.0)
  for loss_fn in task_losses {
    let adapted = self.adapt(loss_fn, theta).to_doubles()
    for i = 0; i < base.length(); i = i + 1 {
      acc[i] = acc[i] + (adapted[i] - base[i])
    }
  }
  let scale = self.meta_lr / task_losses.length().to_double()
  let next : Array[Double] = []
  for i = 0; i < base.length(); i = i + 1 {
    next.push(base[i] + scale * acc[i])
  }
  @jax_spec.Tensor::from_array(next, shape=theta.shape())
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

///|
/// Select greedy discrete action from recurrent logits while advancing hidden state.
pub fn Rl2Policy::select_action(
  self : Rl2Policy,
  obs_prev_act_rew : @jax_spec.Tensor,
  state : @jax_spec.Tensor,
) -> (Int32, @jax_spec.Tensor) raise @jax_spec.Refused {
  let (logits, next_state) = self.step(obs_prev_act_rew, state)
  let lv = logits.to_doubles()
  let mut best_a : Int32 = 0
  let mut best_v = lv[0]
  for i = 1; i < lv.length(); i = i + 1 {
    if lv[i] > best_v {
      best_v = lv[i]
      best_a = i
    }
  }
  (best_a, next_state)
}

///|
/// Unroll an in-context sequence of `(obs, prev_act, prev_rew, done)` inputs without gradient updates.
pub fn Rl2Policy::rollout_episode(
  self : Rl2Policy,
  inputs : ArrayView[@jax_spec.Tensor],
  init_state? : @jax_spec.Tensor,
) -> (Array[Int32], @jax_spec.Tensor) raise @jax_spec.Refused {
  let mut st = match init_state {
    Some(s) => s
    None => self.init_state(batch_size=1)
  }
  let actions : Array[Int32] = []
  for x in inputs {
    let (a, next_st) = self.select_action(x, st)
    actions.push(a)
    st = next_st
  }
  (actions, st)
}
