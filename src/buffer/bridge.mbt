///|
fn seed_bytes(seed : UInt64) -> Bytes {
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
/// Convert episode lists of `Transition` directly into `@moondata/dataset.TrajectoryDataset`.
pub fn to_trajectory_dataset(
  episodes : Array[Array[Transition]],
) -> @dataset.TrajectoryDataset {
  let converted : Array[Array[@dataset.Transition]] = []
  for ep in episodes {
    let out_ep : Array[@dataset.Transition] = []
    for tr in ep {
      out_ep.push(
        @dataset.Transition::new(
          tr.obs,
          [tr.action.to_double()],
          tr.reward,
          terminated=tr.done,
        ),
      )
    }
    converted.push(out_ep)
  }
  @dataset.TrajectoryDataset::new(converted)
}

///|
/// Convert a `@moondata/dataset.TrajectoryDataset` back into episode transition lists.
pub fn from_trajectory_dataset(
  ds : @dataset.TrajectoryDataset,
) -> Array[Array[Transition]] raise @col.Refused {
  let out : Array[Array[Transition]] = []
  for e = 0; e < ds.episode_count(); e = e + 1 {
    let raw_ep = ds.episode(e)
    let ep : Array[Transition] = []
    for i = 0; i < raw_ep.length(); i = i + 1 {
      let tr = raw_ep[i]
      let next_obs = if i + 1 < raw_ep.length() {
        raw_ep[i + 1].obs
      } else {
        tr.obs
      }
      let act = if tr.action.length() > 0 { tr.action[0].to_int() } else { 0 }
      ep.push({
        obs: tr.obs,
        action: act,
        reward: tr.reward,
        next_obs,
        done: tr.terminated || tr.truncated,
      })
    }
    out.push(ep)
  }
  out
}

///|
/// Extract fixed-length sliding trajectory windows from `@moondata/dataset.TrajectoryDataset`.
pub fn trajectory_windows(
  ds : @dataset.TrajectoryDataset,
  size~ : Int32,
  stride~ : Int32 = 1,
) -> Array[Array[@dataset.Transition]] raise @col.Refused {
  ds.window_slices(size~, stride~)
}

///|
/// Interquartile mean (IQM) with stratified bootstrap CI delegating to `@moonstat/metrics`.
pub fn eval_iqm_ci(
  runs : Array[Array[Double]],
  level~ : Double = 0.95,
  n_boot~ : Int32 = 200,
  seed~ : UInt64 = 42UL,
) -> (Double, Double, Double) {
  let res = @stat_metrics.iqm_bootstrap_ci(runs, level~, n_boot~, seed~) catch {
    _ => return (0.0, 0.0, 0.0)
  }
  (res.iqm, res.ci.lower, res.ci.upper)
}
