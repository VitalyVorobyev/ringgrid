//! Lens handling, photometric centres, diagnostics and proposals.
//!
//! The book's Detection Modes, Photometric Centre Refinement and Output
//! Reference pages include this file.
//!
//! ```bash
//! cargo run --release --example book_modes -- testdata/board_ringgrid.json testdata/target_3_split_00.png
//! ```

use std::error::Error;
use std::path::Path;

use ringgrid::config::SelfUndistortConfig;
use ringgrid::proposal::{ProposalConfig, find_ellipse_centers};
use ringgrid::{
    CameraIntrinsics, CameraModel, CircleRefinementMethod, DetectConfig, Detector, PixelMapper,
    RadialTangentialDistortion, TargetLayout,
};

// ANCHOR: custom_mapper
/// A one-coefficient radial model about the image centre.
struct RadialMapper {
    cx: f64,
    cy: f64,
    k1: f64,
}

impl PixelMapper for RadialMapper {
    fn image_to_working_pixel(&self, p: [f64; 2]) -> Option<[f64; 2]> {
        let (dx, dy) = (p[0] - self.cx, p[1] - self.cy);
        let s = 1.0 + self.k1 * (dx * dx + dy * dy);
        (s.abs() > 1e-12).then_some([self.cx + dx / s, self.cy + dy / s])
    }

    fn working_to_image_pixel(&self, p: [f64; 2]) -> Option<[f64; 2]> {
        // Fixed-point inverse of `image_to_working_pixel`.
        let (ux, uy) = (p[0] - self.cx, p[1] - self.cy);
        let (mut dx, mut dy) = (ux, uy);
        for _ in 0..20 {
            let s = 1.0 + self.k1 * (dx * dx + dy * dy);
            (dx, dy) = (ux * s, uy * s);
        }
        Some([self.cx + dx, self.cy + dy])
    }
}
// ANCHOR_END: custom_mapper

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(target_path), Some(image_path)) = (args.get(1), args.get(2)) else {
        eprintln!("usage: book_modes <target_spec.json> <image>");
        std::process::exit(2);
    };
    let target = TargetLayout::from_json_file(Path::new(target_path))?;
    let image = image::open(image_path)?.to_luma8();
    let (w, h) = image.dimensions();

    // ANCHOR: camera
    let camera = CameraModel {
        intrinsics: CameraIntrinsics {
            fx: 900.0,
            fy: 900.0,
            cx: f64::from(w) / 2.0,
            cy: f64::from(h) / 2.0,
        },
        distortion: RadialTangentialDistortion {
            k1: -0.15,
            k2: 0.05,
            p1: 0.001,
            p2: -0.001,
            k3: 0.0,
        },
    };
    let result = Detector::new(target.clone()).detect_with_mapper(&image, &camera)?;
    for m in result.detected_markers.iter().take(3) {
        // `center` is in image pixels, `center_mapped` in the undistorted frame.
        println!("{:?} -> {:?}", m.center, m.center_mapped);
    }
    // ANCHOR_END: camera

    // ANCHOR: self_undistort
    let mut config = DetectConfig::from_target(target.clone());
    config.self_undistort = Some(SelfUndistortConfig::default());
    let result = Detector::with_config(config).detect(&image)?;
    if let Some(su) = &result.self_undistort {
        println!(
            "lambda {:.3e}, applied {}, objective {:.4} -> {:.4}",
            su.model.lambda, su.applied, su.objective_at_zero, su.objective_at_lambda
        );
    }
    // ANCHOR_END: self_undistort

    let mapper = RadialMapper {
        cx: f64::from(w) / 2.0,
        cy: f64::from(h) / 2.0,
        k1: -1e-8,
    };
    let result = Detector::new(target.clone()).detect_with_mapper(&image, &mapper)?;
    println!("custom mapper: {} markers", result.detected_markers.len());

    // ANCHOR: photometric
    let mut config = DetectConfig::from_target(target.clone());
    config.circle_refinement = CircleRefinementMethod::Photometric;
    let result = Detector::with_config(config).detect(&image)?;
    for m in &result.detected_markers {
        let Some(p) = m.photometric() else { continue };
        // Total centre error: statistical covariance plus the blur-gradient term.
        let total = m.center_error_cov().expect("photometric centres have one");
        let sigma = ((total[0][0] + total[1][1]) / 2.0).sqrt();
        println!(
            "id {:?}: sigma {sigma:.4} px, blur {:.2} px, systematic {:?}",
            m.id, p.blur.sigma_px, p.systematic_px
        );
    }
    // ANCHOR_END: photometric

    // ANCHOR: diagnostics
    let detector = Detector::new(target.clone());
    let (result, diagnostics) = detector.detect_with_diagnostics(&image, None)?;
    // `diagnostics.markers[i]` describes `result.detected_markers[i]`.
    for (m, d) in result.detected_markers.iter().zip(&diagnostics.markers) {
        println!(
            "{:?}: {:?}, {} outer edge points, own decode {:?}",
            m.id,
            d.source,
            d.fit.n_points_outer,
            d.decode.as_ref().map(|dm| dm.best_id)
        );
    }
    if let Some(stats) = &diagnostics.ransac {
        println!(
            "homography: {}/{} inliers, mean {:.2} px",
            stats.n_inliers, stats.n_candidates, stats.mean_err_px
        );
    }
    // ANCHOR_END: diagnostics

    // ANCHOR: proposals
    // Proposals at the detector's own scale ...
    let scored = detector.propose_with_heatmap(&image)?;
    println!(
        "{} proposals, heatmap {}x{}",
        scored.proposals.len(),
        scored.image_size[0],
        scored.image_size[1]
    );
    // ... or on any image, for circles of radius 5-30 px at least 15 px apart.
    let centers = find_ellipse_centers(&image, &ProposalConfig::new(5.0, 30.0, 15.0))?;
    // ANCHOR_END: proposals
    println!("{} standalone proposals", centers.len());
    Ok(())
}
