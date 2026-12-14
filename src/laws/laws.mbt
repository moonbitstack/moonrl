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
