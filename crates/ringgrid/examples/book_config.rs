//! Configure a detector: scale modes, centre refinement, stage tuning.
//!
//! The book's Configuration & Tuning page includes this file. Run it to print
//! the default configuration of the default hex target as JSON:
//!
//! ```bash
//! cargo run --example book_config
//! ```

use std::error::Error;

use ringgrid::{
    CircleRefinementMethod, DetectConfig, Detector, MarkerScalePrior, ScaleMode, ScaleTiers,
    TargetLayout,
};

fn main() -> Result<(), Box<dyn Error>> {
    let target = TargetLayout::default_hex();

    // ANCHOR: scale_modes
    // Fixed (the default): one pass for markers 14-66 px across.
    let fixed = DetectConfig::from_target(target.clone());
    // Fixed at a known size or range.
    let known =
        DetectConfig::from_target(target.clone()).with_scale(ScaleMode::fixed_diameter_px(32.0));
    let range = DetectConfig::from_target(target.clone())
        .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(20.0, 56.0)));
    // Adaptive: search for the size, optionally around a hint.
    let adaptive = DetectConfig::from_target(target.clone()).with_scale(ScaleMode::Adaptive {
        hint_diameter_px: None,
    });
    // Tiers: an explicit set of scale bands.
    let tiers = DetectConfig::from_target(target.clone()).with_scale(ScaleMode::Tiers {
        tiers: ScaleTiers::four_tier_wide(),
    });
    // ANCHOR_END: scale_modes

    // ANCHOR: knobs
    let mut config = DetectConfig::from_target(target.clone());
    config.circle_refinement = CircleRefinementMethod::Photometric;
    config.min_confidence = 0.05;
    config.advanced.completion.enable = false;
    let detector = Detector::with_config(config);
    // ANCHOR_END: knobs

    // ANCHOR: update_config
    let mut detector = detector;
    detector.update_config(|cfg| {
        cfg.set_scale(ScaleMode::Adaptive {
            hint_diameter_px: Some(40.0),
        });
        cfg.advanced.decode.min_decode_contrast = 0.01;
    });
    // ANCHOR_END: update_config

    // ANCHOR: overlay
    // The JSON form the CLI's `--config` and the bindings take: a partial
    // config merged onto the target's defaults.
    let overlay = serde_json::json!({
        "scale": { "mode": "adaptive", "hint_diameter_px": 32.0 },
        "advanced": { "completion": { "enable": false } }
    });
    let from_json = DetectConfig::from_target(target.clone()).with_json_overlay(overlay)?;
    // ANCHOR_END: overlay

    for (name, cfg) in [
        ("fixed", &fixed),
        ("known", &known),
        ("range", &range),
        ("adaptive", &adaptive),
        ("tiers", &tiers),
        ("from_json", &from_json),
    ] {
        eprintln!("{name}: {}", serde_json::to_string(cfg.scale())?);
    }
    eprintln!(
        "updated: {}",
        serde_json::to_string(detector.config().scale())?
    );
    println!("{}", serde_json::to_string_pretty(&fixed)?);
    Ok(())
}
