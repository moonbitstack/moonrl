///|
/// Unified multi-space descriptor supporting discrete, multi-discrete, continuous box, and dict spaces.
#derive(Eq, @debug.Debug)
pub(all) enum Space {
  Discrete(Int32)
  MultiDiscrete(Array[Int32])
  Box(low~ : Array[Double], high~ : Array[Double])
  Dict(Map[String, Space])
}

///|
/// Unified multi-space action carrier supporting discrete, multi-discrete, and continuous control.
#derive(Eq, @debug.Debug)
pub(all) enum Act {
  Disc(Int32)
  MultiDisc(Array[Int32])
  Cont(Array[Double])
}

///|
/// Single environment transition result separating true termination from horizon truncation.
#derive(Eq, @debug.Debug)
pub(all) struct StepResult {
  obs : Array[Double]
  reward : Double
  terminated : Bool
  truncated : Bool
}

///|
/// Open Gymnasium-style environment contract.
pub(open) trait Env {
  fn obs_space(Self) -> Space
  fn act_space(Self) -> Space
  fn reset(Self) -> Array[Double]
  fn step(Self, Int32) -> StepResult
}

///|
/// Guard a discrete action against an optional boolean legality mask, raising `Refused` when masked out.
#callsite(autofill(loc))
pub fn guard_masked_action(
  act : Int32,
  mask : ArrayView[Bool],
  loc~ : SourceLoc,
) -> Int32 raise @jax_spec.Refused {
  let _ = loc
  if act < 0 || act >= mask.length() {
    raise @jax_spec.InvalidArgument("action index out of mask range")
  }
  if !mask[act] {
    raise @jax_spec.InvalidArgument("action forbidden by legality mask")
  }
  act
}

///|
/// Guard a multi-discrete action vector against per-dimension legality masks.
#callsite(autofill(loc))
pub fn guard_masked_multi_action(
  acts : ArrayView[Int32],
  masks : ArrayView[Array[Bool]],
  loc~ : SourceLoc,
) -> Array[Int32] raise @jax_spec.Refused {
  let _ = loc
  if acts.length() != masks.length() {
    raise @jax_spec.ShapeMismatch("multi-discrete action/mask length mismatch")
  }
  let out : Array[Int32] = []
  for i = 0; i < acts.length(); i = i + 1 {
    out.push(guard_masked_action(acts[i], masks[i][:]))
  }
  out
}

///|
/// Derive 32 deterministic seed bytes from a 64-bit integer seed.
pub fn seed_bytes(seed : UInt64) -> Bytes {
  let mut s = seed ^ 0x9E3779B97F4A7C15UL
  let out : Array[Byte] = []
  for i = 0; i < 32; i = i + 1 {
    if i % 8 == 0 {
      s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9UL
      s = (s ^ (s >> 27)) * 0x94D049BB133111EBUL
      s = s ^ (s >> 31)
    }
    out.push(((s >> (i % 8 * 8)) & 0xFFUL).to_byte())
  }
  Bytes::from_array(out)
}

///|
/// Clip each continuous action element into `[low[i], high[i]]`.
pub fn clip_action(
  action : Array[Double],
  low : Array[Double],
  high : Array[Double],
) -> Array[Double] {
  let out : Array[Double] = []
  for i = 0; i < action.length(); i = i + 1 {
    let v = action[i]
    let lo = low[i]
    let hi = high[i]
    out.push(if v < lo { lo } else if v > hi { hi } else { v })
  }
  out
}

///|
/// Zero-glue adapter wrapping any headless deterministic game or physics world step closure as an `Env`.
pub struct GameEnv[S] {
  mut state : S
  obs_sp : Space
  act_sp : Space
  reset_fn : () -> (S, Array[Double])
  step_fn : (S, Int32) -> (S, StepResult)
}

///|
/// Wrap a headless deterministic `(reset, step)` closure pair into a standard `Env`.
pub fn[S] from_game(
  obs_space : Space,
  act_space : Space,
  reset_fn : () -> (S, Array[Double]),
  step_fn : (S, Int32) -> (S, StepResult),
) -> GameEnv[S] {
  let (s0, _) = reset_fn()
  { state: s0, obs_sp: obs_space, act_sp: act_space, reset_fn, step_fn, }
}

///|
pub impl[S] Env for GameEnv[S] with fn obs_space(self) {
  self.obs_sp
}

///|
pub impl[S] Env for GameEnv[S] with fn act_space(self) {
  self.act_sp
}

///|
pub impl[S] Env for GameEnv[S] with fn reset(self) {
  let (s0, obs) = (self.reset_fn)()
  self.state = s0
  obs
}

///|
pub impl[S] Env for GameEnv[S] with fn step(self, action) {
  let (next_state, res) = (self.step_fn)(self.state, action)
  self.state = next_state
  res
}
