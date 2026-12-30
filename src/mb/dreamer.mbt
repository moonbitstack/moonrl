///|
/// `DreamerV3` scale-invariant symmetric logarithm `sign(x) * ln(|x| + 1)`.
pub fn symlog(x : Double) -> Double {
  let a = x.abs()
  let mag = @math.ln(a + 1.0)
  if x < 0.0 {
    -mag
  } else {
    mag
  }
}

///|
/// Inverse of `symlog`: `sign(x) * (exp(|x|) - 1)`.
pub fn symexp(x : Double) -> Double {
  let mag = @math.exp(x.abs()) - 1.0
  if x < 0.0 {
    -mag
  } else {
    mag
  }
}

///|
/// `DreamerV3` two-hot encoding of scalar `x` onto `n_bins` evenly spaced bins in `[lo, hi]`.
pub fn two_hot_encode(
  x : Double,
  n_bins~ : Int32 = 21,
  lo~ : Double = -20.0,
  hi~ : Double = 20.0,
) -> Array[Double] {
  let m = if n_bins < 2 { 2 } else { n_bins }
  let out = Array::make(m, 0.0)
  let clamped = if x < lo { lo } else if x > hi { hi } else { x }
  let step = (hi - lo) / (m - 1).to_double()
  let pos = (clamped - lo) / step
  let idx_lo = pos.floor().to_int()
  let l = if idx_lo < 0 { 0 } else if idx_lo >= m - 1 { m - 1 } else { idx_lo }
  if l == m - 1 {
    out[m - 1] = 1.0
  } else {
    let frac = pos - l.to_double()
    out[l] = 1.0 - frac
    out[l + 1] = frac
  }
  out
}

///|
/// Recurrent State-Space Model (`RssmDreamer`) parameterized over any
/// `&@moondl/module.SequenceLayer` (e.g. `GruCell`, `Mamba2SsdBlock`, `RwkvBlock`, `RetNetBlock`).
pub struct RssmDreamer {
  seq_cell : &@dl_mod.SequenceLayer
  reward_head : @dl_nn.Linear
  target_reward_head : @dl_nn.Linear
  hidden_dim : Int32
}

///|
pub fn RssmDreamer::new(
  seq_cell : &@dl_mod.SequenceLayer,
  hidden_dim : Int32,
  seed~ : UInt64 = 42UL,
) -> RssmDreamer raise @jax_spec.Refused {
  {
    seq_cell,
    reward_head: @dl_nn.Linear::new(hidden_dim, 1, seed~),
    target_reward_head: @dl_nn.Linear::new(hidden_dim, 1, seed~),
    hidden_dim,
  }
}

///|
pub fn RssmDreamer::imagine(
  self : RssmDreamer,
  action_embs : Array[@jax_spec.Tensor],
  batch_size~ : Int32 = 1,
) -> (Array[@jax_spec.Tensor], @jax_spec.Tensor) raise @jax_spec.Refused {
  let h0 = self.seq_cell.init_state(batch_size)
  let (h_seq, h_last) = self.seq_cell.forward_seq(action_embs, h0)
  let rewards : Array[@jax_spec.Tensor] = []
  for h in h_seq {
    rewards.push(@dl_mod.Module::forward(self.reward_head, h))
  }
  (rewards, h_last)
}

///|
pub fn RssmDreamer::sync_target(
  self : RssmDreamer,
  tau~ : Double = 0.05,
) -> RssmDreamer raise @jax_spec.Refused {
  let s_on = @dl_mod.Module::split(self.reward_head, prefix="")
  let s_tg = @dl_mod.Module::split(self.target_reward_head, prefix="")
  let updated = @dl_opt.ema_weights(s_tg, s_on, decay=1.0 - tau)
  {
    seq_cell: self.seq_cell,
    reward_head: self.reward_head,
    target_reward_head: @dl_mod.Module::merge(
      self.target_reward_head,
      updated,
      prefix="",
    ),
    hidden_dim: self.hidden_dim,
  }
}
