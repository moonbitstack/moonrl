///|
/// Open multi-agent environment contract for CTDE MARL.
pub(open) trait MultiEnv {
  fn num_agents(Self) -> Int32
  fn reset(Self) -> Array[Array[Double]]
  fn step(Self, Array[Int32]) -> (Array[Array[Double]], Array[Double], Bool)
}

///|
/// Open synchronous parallel multi-agent environment contract (`PettingZoo ParallelEnv` style).
pub(open) trait ParallelEnv {
  fn n_agents(Self) -> Int32
  fn reset_all(Self) -> Array[Array[Double]]
  fn step_all(Self, Array[Int32]) -> (
    Array[Array[Double]],
    Array[Double],
    Array[Bool],
    Array[Bool],
  )
}

///|
/// Open turn-based Agent-Environment-Cycle multi-agent contract (`PettingZoo AECEnv` style).
pub(open) trait AecEnv {
  fn n_players(Self) -> Int32
  fn current_player(Self) -> Int32
  fn legal_mask(Self) -> Array[Bool]
  fn reset_game(Self) -> Array[Double]
  fn step_player(Self, Int32) -> (Array[Double], Array[Double], Bool)
}

///|
/// Classic two-player zero-sum imperfect-information Kuhn Poker (`AecEnv`).
pub struct KuhnPoker {
  mut cards : Array[Int32]
  mut history : Array[Int32]
  mut player : Int32
  mut seed : UInt64
}

///|
pub fn KuhnPoker::new(seed~ : UInt64 = 42UL) -> KuhnPoker {
  { cards: [0, 1], history: [], player: 0, seed, }
}

///|
fn kuhn_deal(seed : UInt64) -> Array[Int32] {
  let c0 = (seed % 3UL).to_int()
  let offset = (seed / 3UL % 2UL).to_int() + 1
  let c1 = (c0 + offset) % 3
  [c0, c1]
}

///|
pub impl AecEnv for KuhnPoker with fn n_players(_self) {
  2
}

///|
pub impl AecEnv for KuhnPoker with fn current_player(self) {
  self.player
}

///|
pub impl AecEnv for KuhnPoker with fn legal_mask(_self) {
  [true, true]
}

///|
pub impl AecEnv for KuhnPoker with fn reset_game(self) {
  self.seed = self.seed + 1UL
  self.cards = kuhn_deal(self.seed)
  self.history = []
  self.player = 0
  [self.cards[0].to_double(), 0.0]
}

///|
pub impl AecEnv for KuhnPoker with fn step_player(self, action) {
  let a = if action == 0 { 0 } else { 1 }
  self.history.push(a)
  let h = self.history
  let c0 = self.cards[0]
  let c1 = self.cards[1]
  let mut done = false
  let mut r0 = 0.0
  if h.length() == 2 {
    if h[0] == 0 && h[1] == 0 {
      done = true
      r0 = if c0 > c1 { 1.0 } else { -1.0 }
    } else if h[0] == 1 && h[1] == 0 {
      done = true
      r0 = 1.0
    } else if h[0] == 1 && h[1] == 1 {
      done = true
      r0 = if c0 > c1 { 2.0 } else { -2.0 }
    }
  } else if h.length() == 3 {
    done = true
    if h[2] == 0 {
      r0 = -1.0
    } else {
      r0 = if c0 > c1 { 2.0 } else { -2.0 }
    }
  }
  self.player = (self.player + 1) % 2
  let obs = [self.cards[self.player].to_double(), h.length().to_double()]
  (obs, [r0, -r0], done)
}
