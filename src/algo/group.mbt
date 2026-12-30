///|
/// Open deterministic verifier reward contract for critic-free RLVR reasoning/tool training.
pub(open) trait VerifierReward {
  fn score(Self, prompt : String, response : String) -> Double
}

///|
/// Group Relative Policy Optimization (`GRPO`): computes zero-mean unit-variance
/// group-normalized relative advantages plus clipped surrogate and KL penalty.
pub struct GroupRelativePolicy {
  clip_eps : Double
  kl_beta : Double
  eps : Double
}

///|
pub fn GroupRelativePolicy::new(
  clip_eps~ : Double = 0.2,
  kl_beta~ : Double = 0.04,
  eps~ : Double = 1.0e-8,
) -> GroupRelativePolicy {
  { clip_eps, kl_beta, eps, }
}

///|
pub fn GroupRelativePolicy::group_advantages(
  self : GroupRelativePolicy,
  rewards : Array[Double],
) -> Array[Double] {
  let n = rewards.length()
  if n == 0 {
    return []
  }
  let mut sum = 0.0
  for r in rewards {
    sum = sum + r
  }
  let mu = sum / n.to_double()
  let mut ss = 0.0
  for r in rewards {
    let d = r - mu
    ss = ss + d * d
  }
  let sd = (ss / n.to_double()).sqrt() + self.eps
  let out : Array[Double] = []
  for r in rewards {
    out.push((r - mu) / sd)
  }
  out
}

///|
pub fn GroupRelativePolicy::loss(
  self : GroupRelativePolicy,
  log_probs : Array[Double],
  old_log_probs : Array[Double],
  ref_log_probs : Array[Double],
  rewards : Array[Double],
) -> Double raise @jax_spec.Refused {
  let n = rewards.length()
  if n == 0 ||
    log_probs.length() != n ||
    old_log_probs.length() != n ||
    ref_log_probs.length() != n {
    raise @jax_spec.ShapeMismatch("GroupRelativePolicy array length mismatch")
  }
  let adv = self.group_advantages(rewards)
  let mut total = 0.0
  for i = 0; i < n; i = i + 1 {
    let ratio = @math.exp(log_probs[i] - old_log_probs[i])
    let clipped = if ratio < 1.0 - self.clip_eps {
      1.0 - self.clip_eps
    } else if ratio > 1.0 + self.clip_eps {
      1.0 + self.clip_eps
    } else {
      ratio
    }
    let s1 = ratio * adv[i]
    let s2 = clipped * adv[i]
    let surr = if s1 < s2 { s1 } else { s2 }
    // Schulman unbiased non-negative KL estimator: exp(ref - cur) - (ref - cur) - 1
    let diff = ref_log_probs[i] - log_probs[i]
    let kl = @math.exp(diff) - diff - 1.0
    total = total + (-surr + self.kl_beta * kl)
  }
  total / n.to_double()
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
/// `Dr.GRPO` length- and std-bias-free centered advantages with exact zero sum.
pub fn drgrpo_advantages(rewards : ArrayView[Double]) -> Array[Double] {
  let g = rewards.length()
  if g == 0 {
    return []
  }
  let mut sum = 0.0
  for r in rewards {
    sum += r
  }
  let mu = sum / g.to_double()
  Array::makei(g, i => rewards[i] - mu)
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
/// Critic-free RLVR engine supporting `GRPO`, `Dr.GRPO`, `DAPO`, and `RLOO` with decoupled asymmetric clipping.
pub struct RlvrEngine {
  clip_low : Double
  clip_high : Double
  kl_beta : Double
}

///|
pub fn RlvrEngine::new(
  clip_low~ : Double = 0.2,
  clip_high~ : Double = 0.28,
  kl_beta~ : Double = 0.04,
) -> RlvrEngine {
  { clip_low, clip_high, kl_beta, }
}

///|
/// Score a group of candidate responses with a `VerifierReward` and return `Dr.GRPO` advantages.
pub fn[V : VerifierReward] RlvrEngine::score_group(
  _self : RlvrEngine,
  verifier : V,
  prompt : String,
  responses : ArrayView[String],
) -> (Array[Double], Array[Double]) {
  let rewards : Array[Double] = []
  for resp in responses {
    rewards.push(VerifierReward::score(verifier, prompt, resp))
  }
  (rewards, drgrpo_advantages(rewards[:]))
}

///|
/// Compute decoupled asymmetric-clip surrogate loss (`1 - clip_low`, `1 + clip_high`) with Schulman `k_3` KL penalty.
pub fn RlvrEngine::loss(
  self : RlvrEngine,
  log_probs : ArrayView[Double],
  old_log_probs : ArrayView[Double],
  ref_log_probs : ArrayView[Double],
  advantages : ArrayView[Double],
) -> Double raise @jax_spec.Refused {
  let n = advantages.length()
  if n == 0 ||
    log_probs.length() != n ||
    old_log_probs.length() != n ||
    ref_log_probs.length() != n {
    raise @jax_spec.ShapeMismatch("RlvrEngine array length mismatch")
  }
  let lo = 1.0 - self.clip_low
  let hi = 1.0 + self.clip_high
  let mut total = 0.0
  for i = 0; i < n; i = i + 1 {
    let ratio = @math.exp(log_probs[i] - old_log_probs[i])
    let clipped = if ratio < lo { lo } else if ratio > hi { hi } else { ratio }
    let s1 = ratio * advantages[i]
    let s2 = clipped * advantages[i]
    let surr = if s1 < s2 { s1 } else { s2 }
    let diff = ref_log_probs[i] - log_probs[i]
    let kl = @math.exp(diff) - diff - 1.0
    total = total + (-surr + self.kl_beta * kl)
  }
  total / n.to_double()
}
