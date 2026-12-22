///|
/// Formally proved RL replay buffer ring-index, SumTree capacity and action clipping invariants.
pub fn ring_next_pos(
  pos : Int32,
  capacity : Int32,
) -> Int32 where {
  proof_require: 0 <= pos && pos < capacity && capacity > 0,
  proof_ensure: r => 0 <= r && r < capacity,
} {
  (pos + 1) % capacity
}

///|
pub fn buffer_size_bounded(
  size : Int32,
  capacity : Int32,
) -> Int32 where {
  proof_require: size >= 0 && capacity > 0,
  proof_ensure: r => 0 <= r && r <= capacity,
} {
  if size > capacity {
    capacity
  } else {
    size
  }
}

///|
pub fn sum_tree_len(
  capacity : Int32,
) -> Int32 where {
  proof_require: capacity > 0,
  proof_ensure: r => r >= 1 && r == 2 * capacity - 1,
} {
  2 * capacity - 1
}

///|
pub fn clamp_action_milli(
  a_milli : Int32,
  lo : Int32,
  hi : Int32,
) -> Int32 where {
  proof_require: lo <= hi,
  proof_ensure: r => lo <= r && r <= hi,
} {
  if a_milli < lo {
    lo
  } else if a_milli > hi {
    hi
  } else {
    a_milli
  }
}

///|
pub fn discrete_action_valid(
  act : Int32,
  num_actions : Int32,
) -> Int32 where {
  proof_require: num_actions > 0,
  proof_ensure: r => 0 <= r && r < num_actions,
} {
  if act < 0 {
    0
  } else if act >= num_actions {
    num_actions - 1
  } else {
    act
  }
}

///|
/// QMIX mixing weight magnitude is always non-negative, ensuring monotonicity.
pub fn qmix_monotone_nonneg_weight(
  w : Int32,
) -> Int32 where {
  proof_require: w > -1000000 && w < 1000000,
  proof_ensure: r => r >= 0,
} {
  if w < 0 {
    -w
  } else {
    w
  }
}

///|
/// GRPO relative group size must be at least 1.
pub fn grpo_group_size_valid(
  g : Int32,
) -> Bool where {
  proof_require: g >= 1,
  proof_ensure: r => r,
} {
  g >= 1
}

///|
/// Projected Lagrangian dual multiplier never drops below zero.
pub fn lagrange_multiplier_nonneg(
  lam : Int32,
) -> Int32 where {
  proof_ensure: r => r >= 0,
} {
  if lam < 0 {
    0
  } else {
    lam
  }
}

///|
/// Episode step counter triggers truncation at or after `max_steps`.
pub fn episode_truncation_bound(
  step : Int32,
  max_steps : Int32,
) -> Bool where {
  proof_require: max_steps >= 1 && step >= 0,
  proof_ensure: r => !r || step >= max_steps,
} {
  step >= max_steps
}

///|
/// Terminated transitions zero out bootstrap mask; truncated-only transitions keep bootstrapping (`1`).
pub fn law_terminated_vs_truncated_mask(
  terminated : Bool,
  truncated : Bool,
) -> Int32 where {
  proof_ensure: mask => if terminated { mask == 0 } else { mask == 1 },
} {
  let _ = truncated
  if terminated {
    0
  } else {
    1
  }
}

///|
/// DAPO asymmetric clip interval `[1 - eps_low, 1 + eps_high]` always contains `1.0` (1000 milli).
pub fn law_dapo_clip_contains_one(
  eps_low : Int32,
  eps_high : Int32,
) -> Bool where {
  proof_require: eps_low >= 0 &&
  eps_low <= 1000 &&
  eps_high >= 0 &&
  eps_high <= 1000,
  proof_ensure: ok => ok,
} {
  let lo = 1000 - eps_low
  let hi = 1000 + eps_high
  lo <= 1000 && 1000 <= hi
}

///|
/// AEC turn-based multi-agent next player index always stays inside `[0, n_agents)`.
pub fn law_aec_player_index_valid(
  cur : Int32,
  n_agents : Int32,
) -> Int32 where {
  proof_require: n_agents >= 1 && n_agents <= 1024 && cur >= 0 && cur < n_agents,
  proof_ensure: next => next >= 0 && next < n_agents,
} {
  (cur + 1) % n_agents
}
