//! Detection helpers for the CLI: load a target (spec or recipe), detect one
//! image, and drive a directory batch. Detection logic and serialization live
//! here so the published binary and dev CLI share one implementation.

use std::path::{Path, PathBuf};

use crate::DetectionResult;
use crate::api::{DetectError, Detector};
use crate::detector::{CircleRefinementMethod, DetectConfig, ScaleMode};
use crate::target::TargetLayout;

use super::recipe::TargetRecipe;

/// Failure during a CLI detection run.
#[derive(Debug)]
pub enum DetectRunError {
    /// Filesystem error.
    Io {
        /// Path being read/written.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Failed to decode an image.
    Image {
        /// Image path.
        path: PathBuf,
        /// Underlying decode error.
        message: String,
    },
    /// Failed to load a target (neither a valid v6 spec nor a recipe).
    TargetLoad {
        /// Target path.
        path: PathBuf,
        /// Explanation.
        message: String,
    },
    /// The detection config does not parse or holds an unusable value.
    Config(String),
    /// Detection itself failed (an unsupported mode combination).
    Detect(DetectError),
}

impl std::fmt::Display for DetectRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Image { path, message } => {
                write!(f, "failed to read image {}: {message}", path.display())
            }
            Self::TargetLoad { path, message } => {
                write!(f, "failed to load target {}: {message}", path.display())
            }
            Self::Config(message) => write!(f, "invalid detect config: {message}"),
            Self::Detect(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DetectRunError {}

/// Load a target from a v6 JSON spec **or** a TOML/JSON recipe.
///
/// `.toml` files are always recipes; `.json` files are tried as a canonical
/// spec first (`ringgrid.target.v6`), then as a recipe.
pub fn load_target(path: &Path) -> Result<TargetLayout, DetectRunError> {
    let text = std::fs::read_to_string(path).map_err(|source| DetectRunError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let is_toml = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"));

    if is_toml {
        let recipe = TargetRecipe::parse_toml(&text).map_err(|e| DetectRunError::TargetLoad {
            path: path.to_path_buf(),
            message: e.to_string(),
        })?;
        return recipe.to_target().map_err(|e| DetectRunError::TargetLoad {
            path: path.to_path_buf(),
            message: e.to_string(),
        });
    }

    // JSON: canonical spec first, then recipe.
    match TargetLayout::from_json_str(&text) {
        Ok(target) => Ok(target),
        Err(spec_err) => TargetRecipe::parse_json(&text)
            .map_err(|e| e.to_string())
            .and_then(|recipe| recipe.to_target().map_err(|e| e.to_string()))
            .map_err(|recipe_err| DetectRunError::TargetLoad {
                path: path.to_path_buf(),
                message: format!("as a target spec: {spec_err}; as a recipe: {recipe_err}"),
            }),
    }
}

/// Build a detector from a target and CLI options.
///
/// The scale strategy is [`ScaleMode::fixed_diameter_px`] when a diameter
/// hint is given and [`ScaleMode::Adaptive`] (robust to an unknown marker
/// size) otherwise; a `scale` in the config overlay overrides either.
/// `refine` (`--refine`), when given, overrides the overlay's
/// `circle_refinement`; otherwise the overlay or the default applies.
pub fn build_detector(
    target: TargetLayout,
    marker_diameter_px: Option<f32>,
    refine: Option<CircleRefinementMethod>,
    overlay: Option<serde_json::Value>,
) -> Result<Detector, DetectRunError> {
    let scale = match marker_diameter_px {
        Some(d) => ScaleMode::fixed_diameter_px(d),
        None => ScaleMode::Adaptive {
            hint_diameter_px: None,
        },
    };
    let mut config = DetectConfig::from_target(target).with_scale(scale);
    if let Some(overlay) = overlay {
        config = config
            .with_json_overlay(overlay)
            .map_err(|e| DetectRunError::Config(e.to_string()))?;
    }
    if let Some(refine) = refine {
        config.circle_refinement = refine;
    }
    config
        .validate()
        .map_err(|e| DetectRunError::Config(e.to_string()))?;
    Ok(Detector::with_config(config))
}

/// Load and detect a single image file with the detector's configured mode.
pub fn detect_file(
    detector: &Detector,
    image_path: &Path,
) -> Result<DetectionResult, DetectRunError> {
    let image = image::open(image_path).map_err(|e| DetectRunError::Image {
        path: image_path.to_path_buf(),
        message: e.to_string(),
    })?;
    detector
        .detect(&crate::gray::from_image(image))
        .map_err(DetectRunError::Detect)
}

/// Outcome for one image in a batch run.
#[derive(Debug)]
pub struct BatchOutcome {
    /// Source image path.
    pub image: PathBuf,
    /// Detection result, or `None` if the image failed.
    pub result: Option<DetectionResult>,
    /// Failure message when `result` is `None`.
    pub error: Option<String>,
}

/// List image files in a directory (png/jpg/jpeg/bmp/tif/tiff), sorted.
pub fn image_files_in_dir(dir: &Path) -> Result<Vec<PathBuf>, DetectRunError> {
    let mut files = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|source| DetectRunError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| DetectRunError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let is_image = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .is_some_and(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "tif" | "tiff"));
        if is_image {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// Detect every image with a shared detector, collecting per-image outcomes.
pub fn run_batch(detector: &Detector, images: &[PathBuf]) -> Vec<BatchOutcome> {
    images
        .iter()
        .map(|path| match detect_file(detector, path) {
            Ok(result) => BatchOutcome {
                image: path.clone(),
                result: Some(result),
                error: None,
            },
            Err(e) => BatchOutcome {
                image: path.clone(),
                result: None,
                error: Some(e.to_string()),
            },
        })
        .collect()
}

/// Number of markers with a decoded ID in a result (a compact quality signal).
pub fn decoded_count(result: &DetectionResult) -> usize {
    result
        .detected_markers
        .iter()
        .filter(|m| m.id.is_some())
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A JSON target that is neither a spec nor a recipe reports why it is
    /// not either.
    #[test]
    fn json_target_errors_name_the_recipe_problem() {
        let path = std::env::temp_dir().join(format!("ringgrid-bad-{}.json", std::process::id()));
        std::fs::write(&path, r#"{ "name": "x", "lattyce": {} }"#).expect("write");
        let error = load_target(&path).expect_err("neither spec nor recipe");
        std::fs::remove_file(&path).expect("remove");
        let text = error.to_string();
        assert!(text.contains("as a target spec: "), "{text}");
        assert!(text.contains("unknown field `lattyce`"), "{text}");
    }

    /// `--refine` wins over the config overlay; without it the overlay, and
    /// without both the default, applies.
    #[test]
    fn refine_overrides_the_overlay_and_defaults_otherwise() {
        let overlay = || Some(serde_json::json!({ "circle_refinement": "none" }));
        let method = |refine, overlay| {
            build_detector(TargetLayout::default_hex(), None, refine, overlay)
                .expect("detector")
                .config()
                .circle_refinement
        };
        assert_eq!(
            method(Some(CircleRefinementMethod::Photometric), overlay()),
            CircleRefinementMethod::Photometric
        );
        assert_eq!(method(None, overlay()), CircleRefinementMethod::None);
        assert_eq!(method(None, None), CircleRefinementMethod::default());
    }
}
