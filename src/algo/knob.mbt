///|
/// Unified RL hyperparameter configuration governed by `@moonknob` `Preset < Record < Flat`.
#derive(Eq, @debug.Debug)
pub(all) struct RlConfig {
  gamma : Double
  gae_lambda : Double
  clip_eps : Double
  lr : Double
  kl_beta : Double
  group_size : Int32
  capacity : Int32
  seed : UInt64
}

///|
/// Return the default RL configuration preset.
pub fn RlConfig::preset() -> RlConfig {
  {
    gamma: 0.99,
    gae_lambda: 0.95,
    clip_eps: 0.2,
    lr: 3.0e-4,
    kl_beta: 0.04,
    group_size: 4,
    capacity: 1024,
    seed: 42UL,
  }
}

///|
/// Build a `@moonknob.KnobSchema` documenting RL configuration fields.
pub fn RlConfig::schema() -> @moonknob.KnobSchema {
  @moonknob.KnobSchema::new([
    @moonknob.KnobMeta::new(
      "gamma",
      type_name="Double",
      default_repr="0.99",
      doc="Discount factor in [0, 1]",
    ),
    @moonknob.KnobMeta::new(
      "gae_lambda",
      type_name="Double",
      default_repr="0.95",
      doc="GAE trace decay lambda in [0, 1]",
    ),
    @moonknob.KnobMeta::new(
      "clip_eps",
      type_name="Double",
      default_repr="0.2",
      doc="PPO/GRPO surrogate clipping epsilon > 0",
    ),
    @moonknob.KnobMeta::new(
      "lr",
      type_name="Double",
      default_repr="0.0003",
      doc="Optimizer learning rate > 0",
    ),
    @moonknob.KnobMeta::new(
      "group_size",
      type_name="Int32",
      default_repr="4",
      doc="GRPO/DAPO group rollout size >= 1",
    ),
  ])
}

///|
/// Merge `base` and `overlay` RL configurations via `@moonknob.Merge`, raising `Refused` on invalid bounds.
pub fn RlConfig::merge(
  base : RlConfig,
  overlay : RlConfig,
  wins~ : @moonknob.Wins = @moonknob.Wins::Extra,
) -> RlConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let gamma = m.pick("gamma", base.gamma, Some(overlay.gamma))
  let gae_lambda = m.pick(
    "gae_lambda",
    base.gae_lambda,
    Some(overlay.gae_lambda),
  )
  let clip_eps = m.pick("clip_eps", base.clip_eps, Some(overlay.clip_eps))
  let lr = m.pick("lr", base.lr, Some(overlay.lr))
  let kl_beta = m.pick("kl_beta", base.kl_beta, Some(overlay.kl_beta))
  let group_size = m.pick(
    "group_size",
    base.group_size,
    Some(overlay.group_size),
  )
  let capacity = m.pick("capacity", base.capacity, Some(overlay.capacity))
  let seed = m.pick("seed", base.seed, Some(overlay.seed))
  let merged : RlConfig = {
    gamma,
    gae_lambda,
    clip_eps,
    lr,
    kl_beta,
    group_size,
    capacity,
    seed,
  }
  merged.validate()
  merged
}

///|
/// Validate RL configuration invariants, raising `@jax_spec.InvalidArgument` on violations.
pub fn RlConfig::validate(self : RlConfig) -> Unit raise @jax_spec.Refused {
  if self.gamma < 0.0 || self.gamma > 1.0 {
    raise @jax_spec.InvalidArgument("RlConfig.gamma must lie in [0, 1]")
  }
  if self.gae_lambda < 0.0 || self.gae_lambda > 1.0 {
    raise @jax_spec.InvalidArgument("RlConfig.gae_lambda must lie in [0, 1]")
  }
  if self.clip_eps <= 0.0 || self.clip_eps >= 1.0 {
    raise @jax_spec.InvalidArgument("RlConfig.clip_eps must lie in (0, 1)")
  }
  if self.lr <= 0.0 {
    raise @jax_spec.InvalidArgument("RlConfig.lr must be positive")
  }
  if self.group_size < 1 {
    raise @jax_spec.InvalidArgument("RlConfig.group_size must be >= 1")
  }
  if self.capacity < 1 {
    raise @jax_spec.InvalidArgument("RlConfig.capacity must be >= 1")
  }
}

///|
/// Settle a preset + optional override config with `@moonknob.Chain` provenance tracking.
pub fn RlConfig::settle_chain(
  preset : RlConfig,
  override_cfg? : RlConfig,
) -> (RlConfig, @moonknob.Provenance) raise @jax_spec.Refused {
  let chain = match override_cfg {
    Some(ov) =>
      @moonknob.Chain::of(preset, origin=@moonknob.Origin::Preset).layer(
        @moonknob.Origin::Record("override"),
        fn(b, m, prov) {
          let gamma = m.pick_traced(
            prov,
            "gamma",
            b.gamma,
            @moonknob.Origin::Preset,
            Some(ov.gamma),
            @moonknob.Origin::Record("override"),
          )
          let clip_eps = m.pick_traced(
            prov,
            "clip_eps",
            b.clip_eps,
            @moonknob.Origin::Preset,
            Some(ov.clip_eps),
            @moonknob.Origin::Record("override"),
          )
          let lr = m.pick_traced(
            prov,
            "lr",
            b.lr,
            @moonknob.Origin::Preset,
            Some(ov.lr),
            @moonknob.Origin::Record("override"),
          )
          { ..ov, gamma, clip_eps, lr, }
        },
      )
    None => @moonknob.Chain::of(preset, origin=@moonknob.Origin::Preset)
  }
  let (cfg, prov) = chain.settle()
  cfg.validate()
  (cfg, prov)
}

///|
/// PPO hyperparameter configuration governed by `@moonknob`.
#derive(Eq, @debug.Debug)
pub(all) struct PpoConfig {
  gamma : Double
  gae_lambda : Double
  clip_eps : Double
  vf_clip_eps : Double
  ent_coef : Double
  vf_coef : Double
  target_kl : Double
  lr : Double
}

///|
pub fn PpoConfig::preset() -> PpoConfig {
  {
    gamma: 0.99,
    gae_lambda: 0.95,
    clip_eps: 0.2,
    vf_clip_eps: 0.2,
    ent_coef: 0.01,
    vf_coef: 0.5,
    target_kl: 0.02,
    lr: 3.0e-4,
  }
}

///|
pub fn PpoConfig::validate(self : PpoConfig) -> Unit raise @jax_spec.Refused {
  if self.gamma < 0.0 ||
    self.gamma > 1.0 ||
    self.gae_lambda < 0.0 ||
    self.gae_lambda > 1.0 {
    raise @jax_spec.InvalidArgument(
      "PpoConfig.gamma/gae_lambda must lie in [0, 1]",
    )
  }
  if self.clip_eps <= 0.0 ||
    self.clip_eps >= 1.0 ||
    self.vf_clip_eps <= 0.0 ||
    self.ent_coef < 0.0 ||
    self.vf_coef < 0.0 ||
    self.target_kl <= 0.0 ||
    self.lr <= 0.0 {
    raise @jax_spec.InvalidArgument("PpoConfig parameters out of range")
  }
}

///|
pub fn PpoConfig::merge(
  base : PpoConfig,
  overlay : PpoConfig,
  wins~ : @moonknob.Wins = @moonknob.Wins::Extra,
) -> PpoConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let out : PpoConfig = {
    gamma: m.pick("gamma", base.gamma, Some(overlay.gamma)),
    gae_lambda: m.pick("gae_lambda", base.gae_lambda, Some(overlay.gae_lambda)),
    clip_eps: m.pick("clip_eps", base.clip_eps, Some(overlay.clip_eps)),
    vf_clip_eps: m.pick(
      "vf_clip_eps",
      base.vf_clip_eps,
      Some(overlay.vf_clip_eps),
    ),
    ent_coef: m.pick("ent_coef", base.ent_coef, Some(overlay.ent_coef)),
    vf_coef: m.pick("vf_coef", base.vf_coef, Some(overlay.vf_coef)),
    target_kl: m.pick("target_kl", base.target_kl, Some(overlay.target_kl)),
    lr: m.pick("lr", base.lr, Some(overlay.lr)),
  }
  out.validate()
  out
}

///|
/// SAC hyperparameter configuration governed by `@moonknob`.
#derive(Eq, @debug.Debug)
pub(all) struct SacConfig {
  gamma : Double
  tau : Double
  alpha : Double
  target_entropy : Double
  lr : Double
  capacity : Int32
}

///|
pub fn SacConfig::preset() -> SacConfig {
  {
    gamma: 0.99,
    tau: 0.005,
    alpha: 0.2,
    target_entropy: -1.0,
    lr: 3.0e-4,
    capacity: 10000,
  }
}

///|
pub fn SacConfig::validate(self : SacConfig) -> Unit raise @jax_spec.Refused {
  if self.gamma < 0.0 ||
    self.gamma > 1.0 ||
    self.tau <= 0.0 ||
    self.tau > 1.0 ||
    self.alpha < 0.0 ||
    self.lr <= 0.0 ||
    self.capacity < 1 {
    raise @jax_spec.InvalidArgument("SacConfig parameters out of range")
  }
}

///|
pub fn SacConfig::merge(
  base : SacConfig,
  overlay : SacConfig,
  wins~ : @moonknob.Wins = @moonknob.Wins::Extra,
) -> SacConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let out : SacConfig = {
    gamma: m.pick("gamma", base.gamma, Some(overlay.gamma)),
    tau: m.pick("tau", base.tau, Some(overlay.tau)),
    alpha: m.pick("alpha", base.alpha, Some(overlay.alpha)),
    target_entropy: m.pick(
      "target_entropy",
      base.target_entropy,
      Some(overlay.target_entropy),
    ),
    lr: m.pick("lr", base.lr, Some(overlay.lr)),
    capacity: m.pick("capacity", base.capacity, Some(overlay.capacity)),
  }
  out.validate()
  out
}

///|
/// GRPO/Dr.GRPO/DAPO group policy optimization configuration governed by `@moonknob`.
#derive(Eq, @debug.Debug)
pub(all) struct GrpoConfig {
  group_size : Int32
  clip_low : Double
  clip_high : Double
  kl_beta : Double
  lr : Double
  drop_zero_var : Bool
}

///|
pub fn GrpoConfig::preset() -> GrpoConfig {
  {
    group_size: 8,
    clip_low: 0.2,
    clip_high: 0.28,
    kl_beta: 0.04,
    lr: 1.0e-5,
    drop_zero_var: true,
  }
}

///|
pub fn GrpoConfig::validate(self : GrpoConfig) -> Unit raise @jax_spec.Refused {
  if self.group_size < 2 ||
    self.clip_low <= 0.0 ||
    self.clip_low >= 1.0 ||
    self.clip_high <= 0.0 ||
    self.kl_beta < 0.0 ||
    self.lr <= 0.0 {
    raise @jax_spec.InvalidArgument("GrpoConfig parameters out of range")
  }
}

///|
pub fn GrpoConfig::merge(
  base : GrpoConfig,
  overlay : GrpoConfig,
  wins~ : @moonknob.Wins = @moonknob.Wins::Extra,
) -> GrpoConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let out : GrpoConfig = {
    group_size: m.pick("group_size", base.group_size, Some(overlay.group_size)),
    clip_low: m.pick("clip_low", base.clip_low, Some(overlay.clip_low)),
    clip_high: m.pick("clip_high", base.clip_high, Some(overlay.clip_high)),
    kl_beta: m.pick("kl_beta", base.kl_beta, Some(overlay.kl_beta)),
    lr: m.pick("lr", base.lr, Some(overlay.lr)),
    drop_zero_var: m.pick(
      "drop_zero_var",
      base.drop_zero_var,
      Some(overlay.drop_zero_var),
    ),
  }
  out.validate()
  out
}

///|
/// DreamerV3 world-model hyperparameter configuration governed by `@moonknob`.
#derive(Eq, @debug.Debug)
pub(all) struct DreamerConfig {
  gamma : Double
  gae_lambda : Double
  horizon : Int32
  unimix : Double
  free_nats : Double
  n_bins : Int32
  lr : Double
}

///|
pub fn DreamerConfig::preset() -> DreamerConfig {
  {
    gamma: 0.997,
    gae_lambda: 0.95,
    horizon: 15,
    unimix: 0.01,
    free_nats: 1.0,
    n_bins: 255,
    lr: 1.0e-4,
  }
}

///|
pub fn DreamerConfig::validate(
  self : DreamerConfig,
) -> Unit raise @jax_spec.Refused {
  if self.gamma < 0.0 ||
    self.gamma > 1.0 ||
    self.gae_lambda < 0.0 ||
    self.gae_lambda > 1.0 ||
    self.horizon < 1 ||
    self.n_bins < 3 ||
    self.unimix < 0.0 ||
    self.unimix >= 1.0 ||
    self.free_nats < 0.0 ||
    self.lr <= 0.0 {
    raise @jax_spec.InvalidArgument("DreamerConfig parameters out of range")
  }
}

///|
pub fn DreamerConfig::merge(
  base : DreamerConfig,
  overlay : DreamerConfig,
  wins~ : @moonknob.Wins = @moonknob.Wins::Extra,
) -> DreamerConfig raise @jax_spec.Refused {
  let m = @moonknob.Merge::new(wins)
  let out : DreamerConfig = {
    gamma: m.pick("gamma", base.gamma, Some(overlay.gamma)),
    gae_lambda: m.pick("gae_lambda", base.gae_lambda, Some(overlay.gae_lambda)),
    horizon: m.pick("horizon", base.horizon, Some(overlay.horizon)),
    unimix: m.pick("unimix", base.unimix, Some(overlay.unimix)),
    free_nats: m.pick("free_nats", base.free_nats, Some(overlay.free_nats)),
    n_bins: m.pick("n_bins", base.n_bins, Some(overlay.n_bins)),
    lr: m.pick("lr", base.lr, Some(overlay.lr)),
  }
  out.validate()
  out
}
