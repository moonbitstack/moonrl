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
