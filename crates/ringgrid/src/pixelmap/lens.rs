use super::{CameraModel, DivisionModel, PixelMapper};
use serde::{Deserialize, Serialize};

/// A built-in lens model chosen at run time, for example read from JSON.
///
/// The JSON form is the model's own fields and a `kind`; unknown keys are
/// errors:
///
/// ```
/// use ringgrid::LensModel;
///
/// let camera: LensModel = serde_json::from_str(
///     r#"{
///         "kind": "camera",
///         "intrinsics": { "fx": 900.0, "fy": 900.0, "cx": 640.0, "cy": 480.0 },
///         "distortion": { "k1": -0.15, "k2": 0.05 }
///     }"#,
/// )?;
/// let division: LensModel = serde_json::from_str(
///     r#"{ "kind": "division", "lambda": -1e-7, "cx": 640.0, "cy": 480.0 }"#,
/// )?;
/// # assert!(matches!(camera, LensModel::Camera(_)));
/// # assert!(matches!(division, LensModel::Division(_)));
/// # Ok::<(), serde_json::Error>(())
/// ```
///
/// Implements [`PixelMapper`], so it goes straight into
/// [`Detector::detect_with_mapper`](crate::Detector::detect_with_mapper).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum LensModel {
    /// Pinhole camera with radial-tangential distortion.
    Camera(CameraModel),
    /// Single-parameter division model.
    Division(DivisionModel),
}

impl From<CameraModel> for LensModel {
    fn from(model: CameraModel) -> Self {
        Self::Camera(model)
    }
}

impl From<DivisionModel> for LensModel {
    fn from(model: DivisionModel) -> Self {
        Self::Division(model)
    }
}

impl PixelMapper for LensModel {
    fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
        match self {
            Self::Camera(model) => model.image_to_working_pixel(image_xy),
            Self::Division(model) => model.image_to_working_pixel(image_xy),
        }
    }

    fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
        match self {
            Self::Camera(model) => model.working_to_image_pixel(working_xy),
            Self::Division(model) => model.working_to_image_pixel(working_xy),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn camera() -> Value {
        json!({
            "kind": "camera",
            "intrinsics": { "fx": 900.0, "fy": 910.0, "cx": 640.0, "cy": 480.0 },
            "distortion": { "k1": -0.1, "k2": 0.01, "p1": 0.0, "p2": 0.0, "k3": 0.0 },
        })
    }

    fn parse(value: Value) -> Result<LensModel, String> {
        serde_json::from_value(value).map_err(|e| e.to_string())
    }

    #[test]
    fn json_round_trips_and_maps_like_the_model_it_holds() {
        let division = json!({ "kind": "division", "lambda": -1e-7, "cx": 640.0, "cy": 480.0 });
        for value in [camera(), division] {
            let lens = parse(value.clone()).expect("valid");
            assert_eq!(serde_json::to_value(lens).unwrap(), value);
            let model: &dyn PixelMapper = match &lens {
                LensModel::Camera(model) => model,
                LensModel::Division(model) => model,
            };
            let p = [100.0, 200.0];
            assert_eq!(
                lens.image_to_working_pixel(p),
                model.image_to_working_pixel(p)
            );
            assert_eq!(
                lens.working_to_image_pixel(p),
                model.working_to_image_pixel(p)
            );
        }
    }

    #[test]
    fn omitted_distortion_is_zero() {
        let mut value = camera();
        value["distortion"] = json!({ "k1": -0.1 });
        let LensModel::Camera(model) = parse(value.clone()).expect("valid") else {
            panic!("a camera");
        };
        assert_eq!((model.distortion.k1, model.distortion.k2), (-0.1, 0.0));
        value.as_object_mut().unwrap().remove("distortion");
        assert!(parse(value).is_ok());
    }

    #[test]
    fn unknown_keys_and_unusable_focal_lengths_are_errors() {
        for (pointer, key, message) in [
            ("", "k1", "unknown field `k1`"),
            ("/intrinsics", "skew", "unknown field `skew`"),
            ("/distortion", "k4", "unknown field `k4`"),
            ("/intrinsics", "fx", "focal length"),
            ("/intrinsics", "fy", "focal length"),
        ] {
            let mut value = camera();
            value.pointer_mut(pointer).unwrap()[key] = json!(0.0);
            let error = parse(value).expect_err(key);
            assert!(error.contains(message), "{pointer}/{key}: {error}");
        }
        assert!(parse(json!({ "kind": "fisheye" })).is_err());
        let extra = json!({ "kind": "division", "lambda": 0.0, "cx": 0.0, "cy": 0.0, "k": 1 });
        assert!(parse(extra).unwrap_err().contains("unknown field `k`"));
    }
}
