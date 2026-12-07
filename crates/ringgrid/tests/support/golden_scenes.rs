//! The golden-snapshot scenes (`tests/golden_entry_points.rs`): the
//! checked-in real image, a synthetic coded hex target under lens distortion,
//! and a synthetic plain rect target with origin dots. Shared with the
//! in-crate symmetry-order test (`src/pipeline/symmetry_order_e2e.rs`), which
//! includes this file and `blur_scene.rs` as sibling modules.

#![allow(dead_code)] // each integration-test binary uses a different subset

use super::blur_scene::{BoardRaster, Scene, SceneSpec, render};
use image::{GrayImage, Luma};
use ringgrid::{
    CameraIntrinsics, CameraModel, OriginFiducials, RadialTangentialDistortion, RectGeometry,
    TargetLayout,
};
use std::path::{Path, PathBuf};

/// An image with the target it shows and the camera that distorted it, if any.
pub struct SceneData {
    pub target: TargetLayout,
    pub image: GrayImage,
    pub camera: Option<CameraModel>,
    /// Board mm → pinhole image pixels (before `camera`'s lens distortion):
    /// the ground truth of a synthetic scene.
    pub h: Option<[[f64; 3]; 3]>,
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The checked-in real image (`testdata/target_3_split_00.png`) and its target.
pub fn real_scene() -> SceneData {
    let root = repo_root();
    let image = image::open(root.join("testdata/target_3_split_00.png"))
        .expect("open real fixture image")
        .to_luma8();
    let target = TargetLayout::from_json_file(&root.join("testdata/board_ringgrid.json"))
        .expect("load real fixture target");
    SceneData {
        target,
        image,
        camera: None,
        h: None,
    }
}

/// Remap `ideal` (a pinhole image) through the lens: output pixel `d` shows
/// the ideal pixel that `camera` distorts onto `d`.
fn distort_image(ideal: &GrayImage, camera: &CameraModel) -> GrayImage {
    let (w, h) = ideal.dimensions();
    let at = |x: i64, y: i64| -> f64 {
        let x = x.clamp(0, i64::from(w) - 1) as u32;
        let y = y.clamp(0, i64::from(h) - 1) as u32;
        f64::from(ideal.get_pixel(x, y).0[0])
    };
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let Some([u, v]) = camera.undistort_pixel([f64::from(x), f64::from(y)]) else {
                continue;
            };
            let (x0, y0) = (u.floor(), v.floor());
            let (fx, fy) = (u - x0, v - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            let value = at(x0, y0) * (1.0 - fx) * (1.0 - fy)
                + at(x0 + 1, y0) * fx * (1.0 - fy)
                + at(x0, y0 + 1) * (1.0 - fx) * fy
                + at(x0 + 1, y0 + 1) * fx * fy;
            out.put_pixel(x, y, Luma([value.round().clamp(0.0, 255.0) as u8]));
        }
    }
    out
}

fn synthetic_camera(image_size: [u32; 2], focal_px: f64) -> CameraModel {
    CameraModel {
        intrinsics: CameraIntrinsics {
            fx: focal_px,
            fy: focal_px,
            cx: 0.5 * f64::from(image_size[0]),
            cy: 0.5 * f64::from(image_size[1]),
        },
        distortion: RadialTangentialDistortion {
            k1: -0.25,
            k2: 0.05,
            p1: 0.001,
            p2: -0.0008,
            k3: 0.0,
        },
    }
}

/// A coded hex target seen under 35 degrees of perspective, blurred, noisy and
/// then distorted by a radial-tangential lens. Markers are 32 px across.
pub fn synthetic_coded_scene() -> SceneData {
    let target = TargetLayout::coded_hex(8.0, 13, 14, 4.8, 3.2, 0.8).expect("valid coded hex");
    let spec = SceneSpec::for_target(&target, 16.0, 0.9, 35.0, 70.0, 7);
    let Scene { image, h, .. } = render(&BoardRaster::new(target.clone()), &spec);
    let camera = synthetic_camera(spec.image_size, spec.focal_px);
    SceneData {
        target,
        image: distort_image(&image, &camera),
        camera: Some(camera),
        h: Some(h),
    }
}

/// A plain rect target with the L-shaped origin-dot triple, tilted and blurred
/// (no lens distortion). Markers are 28 px across.
pub fn synthetic_plain_scene() -> SceneData {
    let target = TargetLayout::new(
        "golden_plain_rect_dots",
        ringgrid::LatticeGeometry::Rect(RectGeometry {
            rows: 8,
            cols: 8,
            pitch_mm: 14.0,
        }),
        ringgrid::RingGeometry {
            outer_radius_mm: 5.6,
            inner_radius_mm: 2.8,
        },
        ringgrid::MarkerCoding::Plain,
        Some(OriginFiducials { dot_radius_mm: 1.4 }),
    )
    .expect("valid plain rect target");
    let spec = SceneSpec::for_target(&target, 14.0, 0.8, 25.0, 70.0, 11);
    let Scene { image, h, .. } = render(&BoardRaster::new(target.clone()), &spec);
    SceneData {
        target,
        image,
        camera: None,
        h: Some(h),
    }
}
