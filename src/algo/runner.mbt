// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// IMPALA `V-trace` off-policy importance-truncated value targets (matches multi-step Bellman when `rhos == 1`).
pub fn vtrace_targets(
  rewards : ArrayView[Double],
  values : ArrayView[Double],
  next_value : Double,
  rhos : ArrayView[Double],
  cs : ArrayView[Double],
  gamma~ : Double = 0.99,
  rho_bar~ : Double = 1.0,
  c_bar~ : Double = 1.0,
) -> Array[Double] raise @jax_spec.Refused {
  let t = rewards.length()
  if t == 0 || values.length() != t || rhos.length() != t || cs.length() != t {
    raise @jax_spec.ShapeMismatch("vtrace_targets: length mismatch")
  }
  let vs = Array::make(t, 0.0)
  let mut v_next = next_value
  let mut vs_next = next_value
  for i = t - 1; i >= 0; i = i - 1 {
    let rho_t = if rhos[i] < rho_bar { rhos[i] } else { rho_bar }
    let c_t = if cs[i] < c_bar { cs[i] } else { c_bar }
    let delta = rho_t * (rewards[i] + gamma * v_next - values[i])
    let v_s = values[i] + delta + gamma * c_t * (vs_next - v_next)
    vs[i] = v_s
    v_next = values[i]
    vs_next = v_s
  }
  vs
}

///|
/// Leave-One-Out (`RLOO`) unbiased critic-free policy advantages with exact zero mean.
pub fn rloo_advantages(rewards : ArrayView[Double]) -> Array[Double] {
  let g = rewards.length()
  if g <= 1 {
    return Array::make(g, 0.0)
  }
  let mut sum = 0.0
  for r in rewards {
    sum += r
  }
  let denom = (g - 1).to_double()
  Array::makei(g, i => rewards[i] - (sum - rewards[i]) / denom)
}

///|
/// `DAPO` asymmetric decoupled clipping and dynamic zero-variance group filtering.
/// Returns `None` when the group reward variance is effectively zero.
pub fn dapo_advantages(
  rewards : ArrayView[Double],
  min_std~ : Double = 1.0e-8,
) -> Array[Double]? {
  let g = rewards.length()
  if g < 2 {
    return None
  }
  let mut mean = 0.0
  for r in rewards {
    mean += r
  }
  mean /= g.to_double()
  let mut var_ = 0.0
  for r in rewards {
    let d = r - mean
    var_ += d * d
  }
  let sd = (var_ / g.to_double()).sqrt()
  if sd <= min_std {
    return None
  }
  Some(Array::makei(g, i => (rewards[i] - mean) / sd))
}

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
