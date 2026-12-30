///|
/// N-step discounted return accumulator flushing on horizon `n` or terminal state.
pub struct NStepBuffer {
  n : Int32
  gamma : Double
  queue : Array[Transition]
}

///|
pub fn NStepBuffer::new(n~ : Int32 = 3, gamma~ : Double = 0.99) -> NStepBuffer {
  { n: if n < 1 { 1 } else { n }, gamma, queue: [], }
}

///|
pub fn NStepBuffer::push(self : NStepBuffer, tr : Transition) -> Transition? {
  self.queue.push(tr)
  if !tr.done && self.queue.length() < self.n {
    return None
  }
  let mut r_sum = 0.0
  let mut disc = 1.0
  for item in self.queue {
    r_sum = r_sum + disc * item.reward
    disc = disc * self.gamma
    if item.done {
      break
    }
  }
  let first = self.queue[0]
  let last = self.queue[self.queue.length() - 1]
  let out : Transition = {
    obs: first.obs,
    action: first.action,
    reward: r_sum,
    next_obs: last.next_obs,
    done: last.done,
  }
  if tr.done {
    self.queue.clear()
  } else {
    let _ = self.queue.remove(0)
  }
  Some(out)
}

///|
/// Goal-conditioned transition for Hindsight Experience Replay (`HER`).
pub(all) struct GoalTransition {
  obs : Array[Double]
  action : Int32
  achieved_goal : Array[Double]
  desired_goal : Array[Double]
  reward : Double
  done : Bool
}

///|
/// Virtual goal relabeling strategy for `HER`.
pub(all) enum HerStrategy {
  Future
  Final
  Episode
}

///|
/// Hindsight Experience Replay buffer supporting `Future`, `Final`, and `Episode` relabeling strategies.
pub struct HerBuffer {
  inner : ReplayBuffer
  k_relabel : Int32
  strategy : HerStrategy
}

///|
pub fn HerBuffer::new(
  capacity~ : Int32 = 1024,
  k_relabel~ : Int32 = 2,
  strategy~ : HerStrategy = Future,
) -> HerBuffer {
  { inner: ReplayBuffer::new(capacity~), k_relabel, strategy, }
}

///|
fn goal_dist2(a : Array[Double], b : Array[Double]) -> Double {
  let mut dist2 = 0.0
  for i = 0; i < a.length() && i < b.length(); i = i + 1 {
    let d = a[i] - b[i]
    dist2 = dist2 + d * d
  }
  dist2
}

///|
pub fn HerBuffer::push_episode(
  self : HerBuffer,
  episode : Array[GoalTransition],
) -> Unit {
  let n = episode.length()
  if n == 0 {
    return
  }
  for t = 0; t < n; t = t + 1 {
    let gt = episode[t]
    self.inner.push({
      obs: gt.obs,
      action: gt.action,
      reward: gt.reward,
      next_obs: gt.achieved_goal,
      done: gt.done,
    })
    match self.strategy {
      Future =>
        for k = 1; k <= self.k_relabel && t + k < n; k = k + 1 {
          let fut = episode[t + k].achieved_goal
          let relabeled_r = if goal_dist2(gt.achieved_goal, fut) < 1.0e-6 {
            0.0
          } else {
            -1.0
          }
          self.inner.push({
            obs: gt.obs,
            action: gt.action,
            reward: relabeled_r,
            next_obs: fut,
            done: relabeled_r == 0.0,
          })
        }
      Final => {
        let fin = episode[n - 1].achieved_goal
        let relabeled_r = if goal_dist2(gt.achieved_goal, fin) < 1.0e-6 {
          0.0
        } else {
          -1.0
        }
        self.inner.push({
          obs: gt.obs,
          action: gt.action,
          reward: relabeled_r,
          next_obs: fin,
          done: relabeled_r == 0.0,
        })
      }
      Episode => {
        let mut added = 0
        for j = 0; j < n && added < self.k_relabel; j = j + 1 {
          if j != t {
            let g = episode[j].achieved_goal
            let relabeled_r = if goal_dist2(gt.achieved_goal, g) < 1.0e-6 {
              0.0
            } else {
              -1.0
            }
            self.inner.push({
              obs: gt.obs,
              action: gt.action,
              reward: relabeled_r,
              next_obs: g,
              done: relabeled_r == 0.0,
            })
            added = added + 1
          }
        }
      }
    }
  }
}

///|
pub fn HerBuffer::size(self : HerBuffer) -> Int32 {
  self.inner.items.length()
}
