// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
priv struct ExactMatchVerifier {
  answer : String
}

///|
impl @algo.VerifierReward for ExactMatchVerifier with fn score(
  self,
  _prompt,
  response,
) {
  if response == self.answer {
    1.0
  } else {
    0.0
  }
}

///|
test "Wave A1 env: SyncVectorEnv final_obs, from_game, Acrobot, Lander, MaskGuard, freeze" {
  let sv = @moonrl.SyncVectorEnv::new(
    [
      @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=1),
      @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=1),
    ],
    2,
  )
  let obs0 = sv.reset_tensor()
  assert_eq(obs0.shape(), [2, 2])
  let (obs1, _rews, _term, trunc) = sv.step_tensor([3, 1][:])
  assert_eq(obs1.shape(), [2, 2])
  assert_true(trunc[0] && trunc[1])
  match sv.final_obs_at(0) {
    Some(fo) => assert_true((fo[0] - 1.0).abs() < 1.0e-9)
    None => abort("expected final_obs on auto-reset")
  }

  let game = @moonrl.from_game(
    @moonrl.Space::Discrete(2),
    @moonrl.Space::Discrete(2),
    () => (0, [0.0]),
    (s, a) => {
      let ns = s + a
      (
        ns,
        {
          obs: [ns.to_double()],
          reward: a.to_double(),
          terminated: ns >= 2,
          truncated: false,
        },
      )
    },
  )
  let _ = @moonrl.Env::reset(game)
  let gr = @moonrl.Env::step(game, 1)
  assert_true((gr.reward - 1.0).abs() < 1.0e-9)

  let acro = @moonrl.AcrobotEnv::new(max_steps=5)
  assert_eq(@moonrl.Env::reset(acro).length(), 6)
  assert_eq(@moonrl.Env::step(acro, 2).obs.length(), 6)
  let lander = @moonrl.LanderEnv::new(max_steps=5)
  assert_eq(@moonrl.Env::reset(lander).length(), 4)
  assert_eq(@moonrl.Env::step(lander, 2).obs.length(), 4)

  let mg = @moonrl.MaskGuard::new(@moonrl.GridWorldEnv::new(), () => {
    [false, true, false, false]
  })
  let _ = mg.step_checked(1)
  let denied : Result[@moonrl.StepResult, @jax_spec.Refused] = Ok(
    mg.step_checked(0),
  ) catch {
    e => Err(e)
  }
  assert_true(denied is Err(_))

  let norm = @moonrl.NormalizeObsEnv::new(@moonrl.CartPoleEnv::new())
  let _ = @moonrl.Env::reset(norm)
  norm.set_training(false)
  let frozen_count = norm.count
  let _ = @moonrl.Env::step(norm, 1)
  assert_eq(norm.count, frozen_count)
}

///|
test "Wave A1 buffer: LazyReplayStorage, HerStrategy, compute_gae_split" {
  let ls = @moonrl.LazyReplayStorage::new(capacity=16, cache_limit=2)
  for i = 0; i < 5; i = i + 1 {
    let idx = ls.push([i.to_double()])
    let _ = ls.get_cached(idx)
  }
  assert_true(ls.resident_count() <= 2)

  let her = @moonrl.HerBuffer::new(capacity=32, k_relabel=1, strategy=Final)
  her.push_episode([
    {
      obs: [0.0],
      action: 0,
      achieved_goal: [1.0],
      desired_goal: [9.0],
      reward: -1.0,
      done: false,
    },
    {
      obs: [1.0],
      action: 1,
      achieved_goal: [2.0],
      desired_goal: [9.0],
      reward: -1.0,
      done: true,
    },
  ])
  assert_eq(her.size(), 4)

  // Truncated keeps bootstrapping (next_value = 10.0), terminated zeroes it
  let (adv_trunc, _) = @moonrl.compute_gae_split(
    [0.0][:],
    [0.0][:],
    [false][:],
    [true][:],
    next_value=10.0,
    gamma=0.9,
    lam=0.95,
  )
  let (adv_term, _) = @moonrl.compute_gae_split(
    [0.0][:],
    [0.0][:],
    [true][:],
    [false][:],
    next_value=10.0,
    gamma=0.9,
    lam=0.95,
  )
  assert_true((adv_trunc[0] - 9.0).abs() < 1.0e-9)
  assert_true(adv_term[0].abs() < 1.0e-9)
}

///|
test "Wave A1 algo: Runner, RlConfig, policy_iter, Sarsa, QR-DQN, PPG, REDQ, RLVR, RND" {
  let agent = @moonrl.PpoAgent::new(4, 2)
  let col = @moonrl.Collector::new(
    @moonrl.CartPoleEnv::new(max_steps=10),
    agent,
  )
  let batch = col.collect(6)
  assert_eq(batch.length(), 6)
  let rep = @moonrl.eval_policy(
    agent,
    @moonrl.CartPoleEnv::new(max_steps=5),
    episodes=2,
  )
  assert_eq(rep.episodes, 2)

  let preset = @moonrl.RlConfig::preset()
  let (cfg, prov) = @moonrl.RlConfig::settle_chain(preset, override_cfg={
    ..preset,
    clip_eps: 0.15,
  })
  assert_true((cfg.clip_eps - 0.15).abs() < 1.0e-9)
  assert_true(prov.length() >= 1)
  assert_true(@moonrl.RlConfig::schema().length() >= 5)

  let bad : Result[Unit, @jax_spec.Refused] = Ok(
    { ..preset, gamma: 1.5, }.validate(),
  ) catch {
    e => Err(e)
  }
  assert_true(bad is Err(_))

  let mdp = fn(s : Int32, a : Int32) -> (Int32, Double, Bool) {
    let ns = if a == 1 {
      if s + 1 < 3 {
        s + 1
      } else {
        3
      }
    } else if s > 0 {
      s - 1
    } else {
      0
    }
    if ns == 3 {
      (3, 10.0, true)
    } else {
      (ns, 0.0, false)
    }
  }
  let (v_pi, p_pi) = @moonrl.policy_iter(4, 2, mdp, gamma=0.9)
  let (v_vi, p_vi) = @moonrl.value_iteration(4, 2, mdp, gamma=0.9)
  assert_eq(p_pi[0], p_vi[0])
  assert_true((v_pi[2] - v_vi[2]).abs() < 1.0e-6)

  let sarsa = @moonrl.Sarsa::new(2, 2, lr=0.5, gamma=0.9)
  sarsa.update(0, 1, 2.0, 1, 0, true)
  assert_true((sarsa.q[0][1] - 1.0).abs() < 1.0e-9)

  assert_true(@moonrl.qr_huber_loss([0.0, 1.0][:], [0.5, 1.5][:]) > 0.0)
  let t = @jax_spec.Tensor::from_array([0.2, 0.8], shape=[2])
  assert_true(@moonrl.ppg_aux_loss(t, t, t, t).item().abs() < 1.0e-9)

  let obs = @jax_spec.Tensor::ones([2, 3])
  let act = @jax_spec.Tensor::ones([2, 1])
  assert_eq(@moonrl.RedqCritic::new(3, 1).subset_min_q(obs, act).shape(), [2, 1])

  let rlvr = @moonrl.RlvrEngine::new()
  let (rews, advs) = rlvr.score_group(
    ExactMatchVerifier::{ answer: "42", },
    "6*7?",
    ["41", "42", "0", "42"][:],
  )
  assert_true((rews[1] - 1.0).abs() < 1.0e-9)
  let mut asum = 0.0
  for a in advs {
    asum = asum + a
  }
  assert_true(asum.abs() < 1.0e-12)
  let rloss = rlvr.loss(
    [-0.2, -0.2][:],
    [-0.2, -0.2][:],
    [-0.2, -0.2][:],
    [0.5, -0.5][:],
  )
  assert_true(rloss.abs() < 1.0e-9)

  let rnd = @moonrl.RndExplorer::new(3, 2)
  assert_true(rnd.bonus(@jax_spec.Tensor::ones([1, 3])) >= 0.0)
}

///|
test "Wave A1 offline/mb/marl: FlowQl, ReBRAC, AIRL, MBPO, two_hot, KuhnPoker, QPLEX" {
  let obs = @jax_spec.Tensor::ones([2, 3])
  let a0 = @jax_spec.Tensor::zeros([2, 1])
  let a1 = @jax_spec.Tensor::ones([2, 1])
  let flow = @moonrl.FlowQl::new(3, 1)
  assert_true(flow.matching_loss(obs, a0, a1, 0.5).item() >= 0.0)
  assert_eq(flow.sample_euler(obs, a0, steps=2).shape(), [2, 1])

  let rebrac = @moonrl.RebracAgent::new(3, 1)
  assert_eq(
    rebrac.actor_loss(obs, @jax_spec.Tensor::ones([2, 1]), a1).shape(),
    [],
  )
  assert_true(
    (@moonrl.airl_shaped_reward(1.0, 2.0, 0.5, gamma=0.9) - 2.3).abs() < 1.0e-9,
  )

  let wm = @moonrl.EnsembleWorldModel::new(3, 1)
  let (st_seq, rw_seq) = wm.mbpo_rollout(
    @jax_spec.Tensor::ones([1, 3]),
    [@jax_spec.Tensor::ones([1, 1]), @jax_spec.Tensor::ones([1, 1])][:],
  )
  assert_eq(st_seq.length(), 2)
  assert_eq(rw_seq.length(), 2)

  let th = @moonrl.two_hot_encode(0.0, n_bins=5, lo=-2.0, hi=2.0)
  assert_true((th[2] - 1.0).abs() < 1.0e-9)

  let (_, probs) = @moonrl.Mcts::new(2, n_simulations=8).search_policy(a => {
    (a.to_double(), [0.5, 0.5])
  })
  assert_true((probs[0] + probs[1] - 1.0).abs() < 1.0e-9)

  let kp = @moonrl.KuhnPoker::new(seed=7UL)
  let _ = @moonrl.AecEnv::reset_game(kp)
  assert_eq(@moonrl.AecEnv::n_players(kp), 2)
  let (_, rs, done) = @moonrl.AecEnv::step_player(kp, 0)
  assert_true(!done)
  assert_true((rs[0] + rs[1]).abs() < 1.0e-9)

  assert_true(
    (@moonrl.qplex_mix([1.0, 2.0][:], [0.5, -1.0][:], [2.0, -5.0][:]) - 4.0).abs() <
    1.0e-9,
  )
  let node = @moonrl.InfoSetNode::new(2)
  let s = node.strategy(reach_weight=1.0)
  assert_true((s[0] + s[1] - 1.0).abs() < 1.0e-9)
}
