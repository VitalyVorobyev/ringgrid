use super::{PixelMapper, RadialTangentialDistortion, UndistortConfig};
use serde::{Deserialize, Serialize};

/// Pinhole camera intrinsics.
///
/// Reading them from JSON rejects unknown keys and a focal length of zero.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CameraIntrinsics {
    /// Focal length in x (pixels).
    #[serde(deserialize_with = "focal_length")]
    pub fx: f64,
    /// Focal length in y (pixels).
    #[serde(deserialize_with = "focal_length")]
    pub fy: f64,
    /// Principal point x (pixels).
    pub cx: f64,
    /// Principal point y (pixels).
    pub cy: f64,
}

fn is_focal_length(value: f64) -> bool {
    value.is_finite() && value.abs() > 1e-12
}

fn focal_length<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let value = f64::deserialize(deserializer)?;
    if is_focal_length(value) {
        Ok(value)
    } else {
        Err(serde::de::Error::custom(format!(
            "a focal length must be finite and not zero, got {value}"
        )))
    }
}

impl CameraIntrinsics {
    /// Whether the focal lengths are finite and non-zero and the principal
    /// point is finite. A camera that is not valid maps no point.
    pub fn is_valid(self) -> bool {
        is_focal_length(self.fx)
            && is_focal_length(self.fy)
            && self.cx.is_finite()
            && self.cy.is_finite()
    }

    /// Convert pixel coordinates to normalized pinhole coordinates.
    pub fn pixel_to_normalized(self, pixel_xy: [f64; 2]) -> Option<[f64; 2]> {
        if !self.is_valid() {
            return None;
        }
        let x = (pixel_xy[0] - self.cx) / self.fx;
        let y = (pixel_xy[1] - self.cy) / self.fy;
        if x.is_finite() && y.is_finite() {
            Some([x, y])
        } else {
            None
        }
    }

    /// Convert normalized pinhole coordinates to pixel coordinates.
    pub fn normalized_to_pixel(self, normalized_xy: [f64; 2]) -> [f64; 2] {
        [
            self.fx * normalized_xy[0] + self.cx,
            self.fy * normalized_xy[1] + self.cy,
        ]
    }
}

/// Complete camera model (intrinsics + radial-tangential distortion).
///
/// Implements [`PixelMapper`], making it usable directly with
/// [`Detector::detect_with_mapper`](crate::Detector::detect_with_mapper)
/// for distortion-aware detection.
///
/// # Example
///
/// ```no_run
/// use ringgrid::{CameraIntrinsics, CameraModel, Detector,
///                RadialTangentialDistortion, TargetLayout};
/// use std::path::Path;
///
/// let camera = CameraModel {
///     intrinsics: CameraIntrinsics {
///         fx: 900.0, fy: 900.0, cx: 640.0, cy: 480.0,
///     },
///     distortion: RadialTangentialDistortion {
///         k1: -0.15, k2: 0.05, p1: 0.0, p2: 0.0, k3: 0.0,
///     },
/// };
///
/// # #[cfg(feature = "fs")] // `from_json_file` needs the `fs` feature
/// # {
/// let target = TargetLayout::from_json_file(Path::new("target.json")).unwrap();
/// let detector = Detector::new(target);
/// let image = image::open("photo.png").unwrap().to_luma8();
/// let result = detector.detect_with_mapper(&image, &camera);
/// # }
/// ```
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CameraModel {
    /// Camera intrinsics.
    pub intrinsics: CameraIntrinsics,
    /// Distortion coefficients; none in JSON means no distortion.
    #[serde(default)]
    pub distortion: RadialTangentialDistortion,
}

impl CameraModel {
    /// Distort an undistorted pixel point into image pixel coordinates.
    ///
    /// `None` for a point beyond the radius where the lens model folds back
    /// (a strong barrel polynomial past its maximum): the formula would give
    /// it the image position of a nearer point.
    pub fn distort_pixel(self, undistorted_pixel_xy: [f64; 2]) -> Option<[f64; 2]> {
        let xn = self.intrinsics.pixel_to_normalized(undistorted_pixel_xy)?;
        if !self.distortion.is_before_fold(xn) {
            return None;
        }
        let xd = self.distortion.distort_normalized(xn);
        let pix = self.intrinsics.normalized_to_pixel(xd);
        if pix[0].is_finite() && pix[1].is_finite() {
            Some(pix)
        } else {
            None
        }
    }

    /// Undistort a pixel point: the inverse of
    /// [`distort_pixel`](Self::distort_pixel), accurate to 1e-9 px in the
    /// image.
    ///
    /// `None` when no undistorted point maps to the pixel, which happens
    /// beyond the largest image radius a strong barrel polynomial reaches.
    pub fn undistort_pixel(self, distorted_pixel_xy: [f64; 2]) -> Option<[f64; 2]> {
        self.undistort_pixel_with(distorted_pixel_xy, UndistortConfig::default())
    }

    /// [`undistort_pixel`](Self::undistort_pixel) with custom iteration
    /// settings. They affect the running time, not which points have a result.
    pub fn undistort_pixel_with(
        self,
        distorted_pixel_xy: [f64; 2],
        cfg: UndistortConfig,
    ) -> Option<[f64; 2]> {
        let xd = self.intrinsics.pixel_to_normalized(distorted_pixel_xy)?;
        // The tolerance in normalized units, on the coarser image axis.
        let tolerance =
            INVERSE_TOLERANCE_PX / self.intrinsics.fx.abs().max(self.intrinsics.fy.abs());
        let xn = self.distortion.undistort_normalized(xd, cfg, tolerance)?;
        let out = self.intrinsics.normalized_to_pixel(xn);
        (out[0].is_finite() && out[1].is_finite()).then_some(out)
    }
}

/// How closely an undistorted point must re-distort onto the image pixel it
/// came from. Far below any effect on detection (centres are good to about
/// 0.001 px) and far above the rounding of pixel coordinates (1e-12 px), so it
/// holds exactly where the inverse exists.
const INVERSE_TOLERANCE_PX: f64 = 1e-9;

impl PixelMapper for CameraModel {
    fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
        self.undistort_pixel(image_xy)
    }

    fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
        self.distort_pixel(working_xy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_camera() -> CameraModel {
        CameraModel {
            intrinsics: CameraIntrinsics {
                fx: 900.0,
                fy: 920.0,
                cx: 640.0,
                cy: 480.0,
            },
            distortion: RadialTangentialDistortion {
                k1: -0.12,
                k2: 0.03,
                p1: 0.001,
                p2: -0.0008,
                k3: 0.0,
            },
        }
    }

    #[test]
    fn intrinsics_validation_rejects_zero_focal() {
        let k = CameraIntrinsics {
            fx: 0.0,
            fy: 500.0,
            cx: 0.0,
            cy: 0.0,
        };
        assert!(!k.is_valid());
        assert!(k.pixel_to_normalized([100.0, 100.0]).is_none());
    }

    #[test]
    fn zero_distortion_roundtrip_is_exact() {
        let cam = CameraModel {
            intrinsics: CameraIntrinsics {
                fx: 800.0,
                fy: 820.0,
                cx: 640.0,
                cy: 480.0,
            },
            distortion: RadialTangentialDistortion::default(),
        };
        let p = [300.25, 210.75];
        let d = cam.distort_pixel(p).unwrap();
        let u = cam.undistort_pixel(d).unwrap();
        assert!((u[0] - p[0]).abs() < 1e-12);
        assert!((u[1] - p[1]).abs() < 1e-12);
    }

    #[test]
    fn roundtrip_with_distortion_is_stable() {
        let cam = sample_camera();
        let p = [250.0, 180.0];
        let d = cam.distort_pixel(p).unwrap();
        let u = cam.undistort_pixel(d).unwrap();
        assert!((u[0] - p[0]).abs() < 1e-5, "x={}, p={}", u[0], p[0]);
        assert!((u[1] - p[1]).abs() < 1e-5, "y={}, p={}", u[1], p[1]);
    }

    fn radial_camera(k1: f64, k2: f64, k3: f64) -> CameraModel {
        CameraModel {
            intrinsics: CameraIntrinsics {
                fx: 1000.0,
                fy: 1000.0,
                cx: 0.0,
                cy: 0.0,
            },
            distortion: RadialTangentialDistortion {
                k1,
                k2,
                p1: 0.0,
                p2: 0.0,
                k3,
            },
        }
    }

    const DIRECTIONS: [f64; 5] = [0.0, 0.7, 2.0, 3.9, 5.5];

    /// `k1 = -0.3` folds at `r = 1/sqrt(0.9)`: up to the image radius reached
    /// there every point undistorts exactly, beyond it no undistorted point
    /// exists.
    #[test]
    fn undistortion_is_exact_up_to_the_fold_and_none_beyond() {
        let cam = radial_camera(-0.3, 0.0, 0.0);
        let r_fold = (1.0f64 / 0.9).sqrt();
        let max_image_radius = 1000.0 * r_fold * (1.0 - 0.3 * r_fold * r_fold);
        for angle in DIRECTIONS {
            let at = |f: f64| {
                let r = f * max_image_radius;
                [r * angle.cos(), r * angle.sin()]
            };
            for fraction in [0.0, 0.3, 0.7, 0.9, 0.99, 0.995, 0.999, 0.99999] {
                let image = at(fraction);
                let working = cam
                    .image_to_working_pixel(image)
                    .unwrap_or_else(|| panic!("{fraction} of the maximum radius is mappable"));
                assert!(
                    working[0].hypot(working[1]) <= 1000.0 * r_fold,
                    "{fraction}: on the near side of the fold"
                );
                let back = cam.working_to_image_pixel(working).expect("maps back");
                let err = (back[0] - image[0]).hypot(back[1] - image[1]);
                assert!(err < 1e-8, "{fraction}: {err} px");
            }
            for fraction in [1.0001, 1.02, 1.5, 10.0] {
                assert_eq!(
                    cam.image_to_working_pixel(at(fraction)),
                    None,
                    "{fraction} of the maximum radius"
                );
            }
        }
    }

    /// A working point past the fold would land on the image of another point.
    #[test]
    fn working_points_beyond_the_fold_have_no_image() {
        // The second lens folds back at r = 1 and unfolds again at sqrt(2).
        for (cam, r_fold) in [
            (radial_camera(-0.3, 0.0, 0.0), (1.0f64 / 0.9).sqrt()),
            (radial_camera(-0.5, 0.1, 0.0), 1.0),
        ] {
            for angle in DIRECTIONS {
                let at = |r: f64| [1000.0 * r * angle.cos(), 1000.0 * r * angle.sin()];
                assert!(cam.working_to_image_pixel(at(0.999 * r_fold)).is_some());
                for f in [1.001, 1.2, 1.5, 3.0] {
                    assert_eq!(cam.working_to_image_pixel(at(f * r_fold)), None, "{f}");
                }
            }
        }
    }

    /// Working → image → working returns to the start wherever the lens is
    /// invertible, for ordinary, strongly pincushion and tangential lenses.
    #[test]
    fn working_points_round_trip_over_the_whole_domain() {
        let mut tangential = sample_camera();
        tangential.distortion.p1 = 0.01;
        tangential.distortion.p2 = -0.02;
        for cam in [
            sample_camera(),
            tangential,
            radial_camera(-0.15, 0.05, 0.0),
            radial_camera(-0.28, 0.07, -0.007),
            radial_camera(0.2, 0.0, 0.0),
            radial_camera(1.5, 0.3, 0.0),
            radial_camera(0.4, -0.2, 0.0),
            radial_camera(0.1, 0.0, -0.1),
            radial_camera(-0.5, 0.1, 0.0),
        ] {
            let mut mapped = 0;
            for angle in DIRECTIONS {
                for step in 0..40 {
                    let r = 1000.0 * 0.03 * f64::from(step);
                    let working = [
                        cam.intrinsics.cx + r * angle.cos(),
                        cam.intrinsics.cy + r * angle.sin(),
                    ];
                    let Some(image) = cam.working_to_image_pixel(working) else {
                        continue;
                    };
                    mapped += 1;
                    let back = cam
                        .image_to_working_pixel(image)
                        .unwrap_or_else(|| panic!("{cam:?}: {working:?} has an image"));
                    let err = (back[0] - working[0]).hypot(back[1] - working[1]);
                    assert!(err < 1e-7, "{cam:?} at r = {r}: {err} px");
                }
            }
            assert!(mapped >= 150, "{cam:?}: only {mapped} points mapped");
        }
    }

    /// Non-finite coefficients map nothing but must not hang or panic.
    #[test]
    fn non_finite_coefficients_map_nothing() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cam = radial_camera(bad, 0.0, 0.0);
            assert_eq!(cam.image_to_working_pixel([100.0, 50.0]), None);
            assert_eq!(cam.working_to_image_pixel([100.0, 50.0]), None);
        }
        let cam = sample_camera();
        assert_eq!(cam.image_to_working_pixel([f64::NAN, 50.0]), None);
        assert_eq!(cam.working_to_image_pixel([f64::INFINITY, 50.0]), None);
    }
}
