///|
/// Player rating entry tracking both Elo and Bayesian `(mu, sigma)` skill.
pub(all) struct PlayerRating {
  id : String
  mut elo : Double
  mut mu : Double
  mut sigma : Double
  mut games : Int32
}

///|
/// Prioritized Fictitious Self-Play (`PFSP`) matchmaking league with Elo + Bayesian ratings.
pub struct PfspLeague {
  players : Array[PlayerRating]
  k_factor : Double
}

///|
pub fn PfspLeague::new(k_factor~ : Double = 32.0) -> PfspLeague {
  { players: [], k_factor, }
}

///|
pub fn PfspLeague::register(
  self : PfspLeague,
  id : String,
  elo~ : Double = 1000.0,
) -> Int32 {
  let idx = self.players.length()
  self.players.push({ id, elo, mu: 25.0, sigma: 8.333, games: 0, })
  idx
}

///|
/// Record a match between `i` and `j` (`score_i = 1.0` win, `0.5` draw, `0.0` loss).
pub fn PfspLeague::record_match(
  self : PfspLeague,
  i : Int32,
  j : Int32,
  score_i : Double,
) -> Unit {
  let pi = self.players[i]
  let pj = self.players[j]
  let exp_i = 1.0 / (1.0 + @math.pow(10.0, (pj.elo - pi.elo) / 400.0))
  let delta = self.k_factor * (score_i - exp_i)
  pi.elo = pi.elo + delta
  pj.elo = pj.elo - delta
  let mu_delta = (score_i - 0.5) * 1.5
  pi.mu = pi.mu + mu_delta
  pj.mu = pj.mu - mu_delta
  pi.sigma = if pi.sigma > 1.0 { pi.sigma * 0.96 } else { 1.0 }
  pj.sigma = if pj.sigma > 1.0 { pj.sigma * 0.96 } else { 1.0 }
  pi.games = pi.games + 1
  pj.games = pj.games + 1
}

///|
/// Return opponent selection probabilities weighted toward stronger/harder peers.
pub fn PfspLeague::match_probs(
  self : PfspLeague,
  hero_idx : Int32,
) -> Array[Double] {
  let hero_elo = self.players[hero_idx].elo
  let raw : Array[Double] = []
  let mut sum = 0.0
  for i = 0; i < self.players.length(); i = i + 1 {
    if i == hero_idx {
      raw.push(0.0)
    } else {
      let win_p = 1.0 /
        (1.0 + @math.pow(10.0, (self.players[i].elo - hero_elo) / 400.0))
      let w = (1.0 - win_p) * (1.0 - win_p) + 0.05
      raw.push(w)
      sum = sum + w
    }
  }
  let out : Array[Double] = []
  let inv = if sum > 1.0e-12 { 1.0 / sum } else { 1.0 }
  for w in raw {
    out.push(w * inv)
  }
  out
}

///|
/// Lightweight Bayesian skill update (`TrueSkill` style `(mu, sigma)`) for winner vs loser.
pub fn trueskill_update(
  win_mu : Double,
  win_sigma : Double,
  lose_mu : Double,
  lose_sigma : Double,
  beta~ : Double = 4.1667,
) -> ((Double, Double), (Double, Double)) {
  let c2 = 2.0 * beta * beta + win_sigma * win_sigma + lose_sigma * lose_sigma
  let c = c2.sqrt()
  let t = (win_mu - lose_mu) / c
  let p_win = 1.0 / (1.0 + @math.exp(-1.7 * t))
  let v = 1.0 - p_win
  let w_sig = win_sigma * win_sigma
  let l_sig = lose_sigma * lose_sigma
  let new_w_mu = win_mu + w_sig / c * v
  let new_l_mu = lose_mu - l_sig / c * v
  let shrink = 1.0 - 0.1 * v
  (
    (new_w_mu, win_sigma * shrink.sqrt()),
    (new_l_mu, lose_sigma * shrink.sqrt()),
  )
}
