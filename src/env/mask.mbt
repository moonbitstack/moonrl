// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Unified multi-space action carrier supporting discrete, multi-discrete, and continuous control.
pub(all) enum Act {
  Disc(Int32)
  MultiDisc(Array[Int32])
  Cont(Array[Double])
}

///|
/// Guard a discrete action against an optional boolean legality mask, raising `Refused` when masked out.
pub fn guard_masked_action(
  act : Int32,
  mask : ArrayView[Bool],
) -> Int32 raise @jax_spec.Refused {
  if act < 0 || act >= mask.length() {
    raise @jax_spec.InvalidArgument("action index out of mask range")
  }
  if !mask[act] {
    raise @jax_spec.InvalidArgument("action forbidden by legality mask")
  }
  act
}
