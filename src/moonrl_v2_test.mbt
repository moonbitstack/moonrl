///|
fn assert_close_rl(got : Double, want : Double, tol : Double) -> Unit {
  let diff = (got - want).abs()
  if diff > tol {
    abort("expected \{want}, got \{got} (diff=\{diff} > \{tol})")
  }
}

///|
test "env v2: autoreset, wrappers, bandits, gridworld, mountaincar, pendulum, matrix" {
  let vec = @moonrl.VecEnv::new([
    @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=2),
    @moonrl.TimeLimitEnv::new(@moonrl.GridWorldEnv::new(), max_steps=2),
  ])
  let _ = vec.reset_all()
  let r1 = vec.step_autoreset([3, 1])
  assert_true(!r1[0].truncated)
  let r2 = vec.step_autoreset([3, 1])
  assert_true(r2[0].truncated)
  assert_close_rl(r2[0].obs[0], 0.0, 1.0e-12)

  let nw = @moonrl.NormalizeObsEnv::new(
    @moonrl.NormalizeRewardEnv::new(
      @moonrl.FrameStackEnv::new(
        @moonrl.RecordEpisodeStatsEnv::new(
          @moonrl.MountainCarEnv::new(max_steps=5),
        ),
        k=2,
      ),
    ),
  )
  let o0 = @moonrl.Env::reset(nw)
  assert_eq(o0.length(), 4)
  let _ = @moonrl.Env::step(nw, 2)

  let bandit = @moonrl.BanditEnv::new([0.0, 5.0])
  let _ = @moonrl.Env::reset(bandit)
  let br = @moonrl.Env::step(bandit, 1)
  assert_true(br.terminated && br.reward > 2.0)

  let pend = @moonrl.PendulumEnv::new(max_steps=10)
  let _ = @moonrl.Env::reset(pend)
  assert_eq(pend.step_continuous(0.5).obs.length(), 3)
  let mg = @moonrl.MatrixGameEnv::new([[1.0, -1.0], [-1.0, 1.0]])
  let (p0, p1) = mg.step_joint(0, 0)
  assert_close_rl(p0 + p1, 0.0, 1.0e-12)
  assert_eq(@moonrl.clip_action([-5.0, 5.0], [-1.0, -1.0], [1.0, 1.0]), [
    -1.0, 1.0,
  ])
}

///|
test "buffer v2: PER sample/update, NStep, HER, GAE rollout, TrajectoryDataset, IQM" {
  let per = @moonrl.PrioritizedReplayBuffer::new(capacity=8)
  for i = 0; i < 4; i = i + 1 {
    per.push(
      {
        obs: [i.to_double()],
        action: i % 2,
        reward: 1.0,
        next_obs: [0.0],
        done: false,
      },
      (i + 1).to_double(),
    )
  }
  let (idxs, trs, ws) = per.sample(4, beta=0.5, seed=7UL)
  assert_eq(trs.length(), 4)
  assert_eq(ws.length(), 4)
  per.update_priority(idxs[0], 10.0)
  assert_true(per.total_priority() > 10.0)

  let ns = @moonrl.NStepBuffer::new(n=2, gamma=0.9)
  assert_true(
    ns.push({
      obs: [0.0],
      action: 0,
      reward: 1.0,
      next_obs: [1.0],
      done: false,
    })
    is None,
  )
  match
    ns.push({ obs: [1.0], action: 1, reward: 2.0, next_obs: [2.0], done: true, }) {
    Some(tr) => assert_close_rl(tr.reward, 2.8, 1.0e-12)
    None => abort("expected n-step flush")
  }

  let her = @moonrl.HerBuffer::new(capacity=32, k_relabel=2)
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
      done: false,
    },
    {
      obs: [2.0],
      action: 1,
      achieved_goal: [3.0],
      desired_goal: [9.0],
      reward: -1.0,
      done: true,
    },
  ])
  assert_true(her.size() > 3)

  let rb = @moonrl.GaeRolloutBuffer::new()
  rb.push([0.0], 0, 1.0, 0.5, -0.2, false)
  rb.push([1.0], 1, 1.0, 0.5, -0.3, true)
  let (adv, _) = rb.compute_advantages()
  assert_eq(adv.length(), 2)

  // TrajectoryDataset roundtrip & windows
  let ep : Array[@moonrl.Transition] = [
    {
      obs: [0.0, 1.0],
      action: 0,
      reward: 1.0,
      next_obs: [1.0, 2.0],
      done: false,
    },
    {
      obs: [1.0, 2.0],
      action: 1,
      reward: 2.0,
      next_obs: [2.0, 3.0],
      done: false,
    },
    {
      obs: [2.0, 3.0],
      action: 0,
      reward: 3.0,
      next_obs: [3.0, 4.0],
      done: true,
    },
  ]
  let ds = @moonrl.to_trajectory_dataset([ep])
  let back = @moonrl.from_trajectory_dataset(ds) catch {
    _ => abort("roundtrip failed")
  }
  assert_eq(back[0].length(), 3)
  let wins = @moonrl.trajectory_windows(ds, size=2) catch {
    _ => abort("windows failed")
  }
  assert_eq(wins.length(), 2)

  let (iqm, lo, hi) = @moonrl.eval_iqm_ci([
    [1.0, 2.0, 3.0, 4.0],
    [1.5, 2.5, 3.5, 4.5],
  ])
  assert_true(iqm > 0.0 && lo <= hi)
}

///|
test "algo v2: bandits, value_iteration Bellman, Rainbow, SAC/TD3, GRPO and safe CMDP" {
  let ucb = @moonrl.Ucb1::new(2)
  ucb.update(ucb.select_arm(), 0.0)
  ucb.update(ucb.select_arm(), 5.0)
  assert_eq(ucb.select_arm(), 1)

  let ts = @moonrl.ThompsonSampling::new(2)
  ts.update(1, true)
  ts.update(1, true)
  ts.update(0, false)
  let _ = ts.select_arm()

  let lin = @moonrl.LinUcb::new(2, 2)
  lin.update(1, [1.0, 0.0], 5.0)
  assert_eq(lin.select_arm([1.0, 0.0]), 1)

  // 4-state chain: action 1 moves right to terminal goal at state 3 (reward +10)
  let (vals, pol) = @moonrl.value_iteration(
    4,
    2,
    (s, a) => {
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
    },
    gamma=0.9,
  )
  assert_close_rl(vals[2], 10.0, 1.0e-6)
  assert_close_rl(vals[1], 9.0, 1.0e-6)
  assert_eq(pol[0], 1)

  let ql = @moonrl.QLearning::new(2, 2)
  ql.update(0, 1, 5.0, 1, true)
  assert_eq(ql.greedy(0), 1)
  let es = @moonrl.ExpectedSarsa::new(2, 2)
  es.update(0, 1, 5.0, 1, false)

  let obs = @jax_spec.Tensor::ones([1, 3])
  let act = @jax_spec.Tensor::ones([1, 1])
  let dd = @moonrl.DoubleDqn::new(3, 2)
  let _ = dd.td_target(obs, 1.0, false)
  let _ = dd.soft_update(tau=0.1)
  let rb = @moonrl.RainbowAgent::new(3, 2, n_atoms=5)
  assert_eq(rb.q_values(obs).shape(), [1, 2])
  let proj = @moonrl.C51CategoricalDqn::new(n_atoms=5, v_min=-2.0, v_max=2.0).project_distribution(
    [0.2, 0.2, 0.2, 0.2, 0.2],
    0.5,
    false,
  )
  let mut psum = 0.0
  for p in proj {
    psum = psum + p
  }
  assert_close_rl(psum, 1.0, 1.0e-9)

  assert_eq(
    @moonrl.A2cAgent::new(3, 2)
    .loss(obs, @jax_spec.Tensor::ones([1, 1]), @jax_spec.Tensor::ones([1, 1]))
    .shape(),
    [],
  )
  assert_eq(@moonrl.DdpgAgent::new(3, 1).act(obs).shape(), [1, 1])
  assert_eq(@moonrl.Td3Agent::new(3, 1).min_q(obs, act).shape(), [1, 1])
  let sac = @moonrl.SacAgent::new(3, 1, init_alpha=0.2, target_entropy=-1.0)
  assert_true(sac.update_alpha(-0.1, lr=0.1) > 0.2)

  // GroupRelativePolicy (GRPO)
  let grpo = @moonrl.GroupRelativePolicy::new(clip_eps=0.2, kl_beta=0.04)
  let adv = grpo.group_advantages([1.0, 2.0, 3.0, 4.0])
  let mut mu = 0.0
  for a in adv {
    mu = mu + a
  }
  assert_close_rl(mu, 0.0, 1.0e-9)
  let gl = grpo.loss([-0.2, -0.3], [-0.2, -0.3], [-0.2, -0.3], [1.0, 3.0])
  assert_close_rl(gl, 0.0, 1.0e-6)

  // PpoLagrangian dual multiplier increases when mean_cost > cost_limit
  let lag = @moonrl.PpoLagrangian::new(
    cost_limit=0.1,
    lr_lambda=0.5,
    init_lambda=0.2,
  )
  let lam_after = lag.update_multiplier(0.5)
  assert_true(lam_after > 0.2)
  assert_eq(lag.combined_advantage([1.0], [2.0]).length(), 1)
  assert_eq(@moonrl.cpo_project_step([1.0, 0.0], [1.0, 0.0], 0.5).length(), 2)
}

///|
test "offline, mb (RSSM/MCTS), marl (QMIX monotonicity/PFSP), auto (PBT/RL2/MAML)" {
  let obs = @jax_spec.Tensor::ones([1, 2])
  let act = @jax_spec.Tensor::ones([1, 1])
  assert_eq(@moonrl.BehaviorCloning::new(2, 1).mse_loss(obs, act).shape(), [])
  assert_eq(
    @moonrl.td3_bc_policy_loss(@jax_spec.Tensor::ones([1, 1]), act, act).shape(),
    [],
  )
  assert_eq(
    @moonrl.CqlAgent::new(2, 2)
    .loss(obs, @jax_spec.Tensor::ones([1, 1]), @jax_spec.Tensor::ones([1, 1]))
    .shape(),
    [],
  )
  assert_true(@moonrl.IqlAgent::new().awr_weights([0.1, 1.0])[1] > 1.0)

  let ep : Array[@moonrl.Transition] = [
    {
      obs: [0.0, 1.0],
      action: 0,
      reward: 1.0,
      next_obs: [1.0, 2.0],
      done: false,
    },
    {
      obs: [1.0, 2.0],
      action: 1,
      reward: 2.0,
      next_obs: [2.0, 3.0],
      done: true,
    },
  ]
  let ds = @moonrl.to_trajectory_dataset([ep])
  let dt = @moonrl.DecisionTransformer::new(2, 1, context_len=2)
  assert_eq(dt.predict_from_dataset(ds, 10.0).length(), 1)
  assert_eq(
    @moonrl.GailDiscriminator::new(2, 1).imitation_rewards(obs, act).length(),
    1,
  )
  assert_eq(@moonrl.iq_learn_loss(act, act, act, act).shape(), [])

  // Model-based: EnsembleWorldModel, RssmDreamer over @moondl/nn.GruCell, CEM/MPPI/MCTS
  let (_, _, _) = @moonrl.EnsembleWorldModel::new(2, 1).predict(obs, act)
  let gru = @dl_nn.GruCell::new(2, 2)
  let rssm = @moonrl.RssmDreamer::new(gru, 2)
  let (rs, _) = rssm.imagine([obs, obs], batch_size=1)
  assert_eq(rs.length(), 2)
  let _ = rssm.sync_target(tau=0.1)

  let best_cem = @moonrl.CemPlanner::new(
    horizon=2,
    n_samples=16,
    n_elites=4,
    n_iters=3,
  ).plan(seq => {
    -((seq[0] - 0.5) * (seq[0] - 0.5) + (seq[1] + 0.5) * (seq[1] + 0.5))
  })
  assert_eq(best_cem.length(), 2)
  assert_eq(
    @moonrl.MppiPlanner::new(horizon=2, n_samples=16)
    .plan(seq => -seq[0] * seq[0])
    .length(),
    2,
  )
  let mcts_a = @moonrl.Mcts::new(2, n_simulations=16).search(a => {
    (if a == 1 { 5.0 } else { 0.0 }, [0.5, 0.5])
  })
  assert_eq(mcts_a, 1)

  // MARL: VDN, QMIX strict IGM monotonicity, MAPPO critic, PFSP league
  assert_close_rl(@moonrl.vdn_mix([1.0, 2.5]), 3.5, 1.0e-12)
  let qmix = @moonrl.QmixMixer::new(2, 3, hidden_dim=4, seed=11UL)
  let st = @jax_spec.Tensor::from_array([0.4, -0.7, 1.2], shape=[1, 3])
  let q_base = qmix.mix([1.0, 2.0], st)
  let q_inc0 = qmix.mix([2.5, 2.0], st)
  let q_inc1 = qmix.mix([1.0, 3.5], st)
  assert_true(q_inc0 >= q_base - 1.0e-12)
  assert_true(q_inc1 >= q_base - 1.0e-12)
  assert_eq(@moonrl.MappoCritic::new(3).value(st).shape(), [1, 1])

  let league = @moonrl.PfspLeague::new()
  let p0 = league.register("a")
  let p1 = league.register("b")
  league.record_match(p0, p1, 1.0)
  assert_true(league.players[p0].elo > league.players[p1].elo)
  assert_eq(league.match_probs(p0).length(), 2)

  // Auto: PBT, IQM TPE/ASHA, MAML-RL, RL2Policy over GruCell
  let pbt = @moonrl.PbtPopulation::new([0.01, 0.1, 1.0])
  let new_lrs = pbt.exploit_and_explore([1.0, 5.0, 0.1])
  assert_true((new_lrs[2] - 1.0).abs() > 1.0e-6)
  let (_, _, best_iqm) = @moonrl.tune_rl_iqm_tpe_asha(
    (c, g) => [10.0 - c - (1.0 - g), 9.5 - c],
    n_trials=6,
  )
  assert_true(best_iqm > 0.0)
  let th = @jax_spec.Tensor::from_array([2.0, -2.0], shape=[2])
  assert_true(
    @moonrl.maml_rl_adapt(t => (t * t).sum(), th, inner_lr=0.1, steps=2).to_doubles()[0].abs() <
    2.0,
  )
  let rl2 = @moonrl.Rl2Policy::new(@dl_nn.GruCell::new(2, 2), 2, 2)
  let h0 = rl2.init_state(batch_size=1)
  let (logits, _) = rl2.step(obs, h0)
  assert_eq(logits.shape(), [1, 2])
}
