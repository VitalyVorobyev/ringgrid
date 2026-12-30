//! Tests for the proposal module.

use super::*;
use image::{ImageReader, Luma};
use std::path::Path;

/// Create a small synthetic image with a dark ring on a bright background.
fn make_ring_image(w: u32, h: u32, cx: f32, cy: f32, radius: f32, ring_width: f32) -> GrayImage {
    let mut img = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let val = if (dist - radius).abs() < ring_width {
                30u8 // dark ring
            } else {
                200u8 // bright background
            };
            img.put_pixel(x, y, Luma([val]));
        }
    }
    img
}

fn load_fixture_image() -> GrayImage {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/target_3_split_00.png");
    ImageReader::open(path)
        .expect("open fixture image")
        .decode()
        .expect("decode fixture image")
        .to_luma8()
}

#[test]
fn test_ring_proposal_finds_center() {
    let cx = 40.0f32;
    let cy = 40.0f32;
    let img = make_ring_image(80, 80, cx, cy, 10.0, 3.0);

    let config = ProposalConfig {
        r_min: 5.0,
        r_max: 15.0,
        grad_threshold: 0.03,
        min_distance: 5.0,
        min_vote_frac: 0.05,
        max_candidates: None,
        radius_step: 1,
    };

    let proposals = find_ellipse_centers(&img, &config).expect("valid config");
    assert!(!proposals.is_empty(), "should find at least one proposal");

    let best = &proposals[0];
    let err = ((best.x - cx).powi(2) + (best.y - cy).powi(2)).sqrt();
    assert!(
        err < 5.0,
        "best proposal ({}, {}) should be within 5 px of true center ({}, {}), error = {}",
        best.x,
        best.y,
        cx,
        cy,
        err
    );
}

#[test]
fn proposal_result_matches_proposals_and_heatmap_shape() {
    let cx = 40.0f32;
    let cy = 40.0f32;
    let img = make_ring_image(80, 80, cx, cy, 10.0, 3.0);
    let config = ProposalConfig {
        r_min: 5.0,
        r_max: 15.0,
        grad_threshold: 0.03,
        min_distance: 5.0,
        min_vote_frac: 0.05,
        max_candidates: None,
        radius_step: 1,
    };

    let plain = find_ellipse_centers(&img, &config).expect("valid config");
    let result = find_ellipse_centers_with_heatmap(&img, &config).expect("valid config");
    assert_eq!(result.image_size, [80, 80]);
    assert_eq!(result.heatmap.len(), 80 * 80);
    assert_eq!(result.proposals, plain);

    let best = result.proposals[0];
    let err = ((best.x - cx).powi(2) + (best.y - cy).powi(2)).sqrt();
    assert!(err < 5.0);
}

#[test]
fn proposal_result_serde_roundtrip() {
    let img = make_ring_image(64, 64, 31.0, 29.0, 8.0, 2.0);
    let result =
        find_ellipse_centers_with_heatmap(&img, &ProposalConfig::default()).expect("valid config");
    let json = serde_json::to_string(&result).expect("serialize");
    let roundtrip: ProposalResult = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(roundtrip, result);
}

#[test]
fn blank_image_yields_empty_proposals_and_zero_heatmap() {
    let img = GrayImage::new(32, 24);
    let proposals = find_ellipse_centers(&img, &ProposalConfig::default()).expect("valid config");
    let result =
        find_ellipse_centers_with_heatmap(&img, &ProposalConfig::default()).expect("valid config");

    assert!(proposals.is_empty());
    assert!(result.proposals.is_empty());
    assert_eq!(result.image_size, [32, 24]);
    assert!(result.heatmap.iter().all(|&v| v == 0.0));
}

#[test]
fn min_distance_enforced_on_fixture() {
    let img = load_fixture_image();
    let config = ProposalConfig {
        r_min: 8.0,
        r_max: 28.0,
        grad_threshold: 0.05,
        min_distance: 18.0,
        min_vote_frac: 0.1,
        max_candidates: Some(64),
        radius_step: 1,
    };

    let proposals = find_ellipse_centers(&img, &config).expect("valid config");
    let result = find_ellipse_centers_with_heatmap(&img, &config).expect("valid config");

    assert_eq!(proposals, result.proposals);
    for i in 0..proposals.len() {
        for j in (i + 1)..proposals.len() {
            let dx = proposals[i].x - proposals[j].x;
            let dy = proposals[i].y - proposals[j].y;
            let distance = (dx * dx + dy * dy).sqrt();
            assert!(
                distance + 1.0e-5 >= config.min_distance,
                "proposals too close: {distance} < {}",
                config.min_distance
            );
        }
    }
}

#[test]
fn fixture_produces_proposals() {
    let img = load_fixture_image();
    let config = ProposalConfig {
        radius_step: 1,
        ..ProposalConfig::default()
    };

    let proposals = find_ellipse_centers(&img, &config).expect("valid config");
    let result = find_ellipse_centers_with_heatmap(&img, &config).expect("valid config");

    assert!(!proposals.is_empty(), "fixture should produce proposals");
    assert_eq!(proposals, result.proposals);
    assert_eq!(
        result.heatmap.len(),
        img.width() as usize * img.height() as usize
    );
}

/// Passes voted together find what each pass finds alone: on the fixture the
/// shared vote's `f32` summation order moves no proposal, and the scores agree
/// to rounding. A pass alone in its gradient-threshold group, or alone in its
/// chunk of the response budget, is exactly its own pass; a pass that cannot
/// vote yields nothing.
#[test]
fn passes_voted_together_match_each_pass_alone() {
    let img = load_fixture_image();
    let gradient = ImageGradient::new(&img);
    let pass = |r_min: f32, r_max: f32, grad_threshold: f32, radius_step: u32| ProposalConfig {
        r_min,
        r_max,
        min_distance: 0.7 * r_min,
        grad_threshold,
        min_vote_frac: 0.1,
        max_candidates: None,
        radius_step,
    };
    let configs = [
        pass(4.0, 27.0, 0.05, 1),
        pass(8.0, 64.0, 0.05, 1),
        pass(5.0, 38.0, 0.08, 1), // alone at its threshold
        pass(2.0, 15.0, 0.05, 1),
        pass(3.0, 40.0, 0.05, 2),
        pass(20.0, 10.0, 0.05, 1), // r_max < r_min: no vote
    ];
    let alone_in_group = [false, false, true, false, false, true];
    let refs: Vec<&ProposalConfig> = configs.iter().collect();
    let map_bytes = img.width() as usize * img.height() as usize * size_of::<f32>();

    for budget in [usize::MAX, 2 * map_bytes, 0] {
        let together = gradient.proposals_together_within(&refs, budget);
        for (i, (config, shared)) in configs.iter().zip(&together).enumerate() {
            let alone = gradient.proposals(config);
            if alone_in_group[i] || budget == 0 {
                assert_eq!(*shared, alone, "pass {i}, budget {budget}");
                continue;
            }
            assert!(!alone.is_empty(), "pass {i}");
            assert_eq!(shared.len(), alone.len(), "pass {i}, budget {budget}");
            for (s, a) in shared.iter().zip(&alone) {
                assert_eq!((s.x, s.y), (a.x, a.y), "pass {i}, budget {budget}");
                assert!((s.score - a.score).abs() <= 1e-5 * a.score, "pass {i}");
            }
        }
        assert!(together[5].is_empty());
    }
}

/// `max_candidates: None` returns every peak, `Some(n)` the best `n`.
#[test]
fn no_candidate_cap_returns_every_peak() {
    // Discs of radius 4 at 14 px pitch. Peaks are not extracted at the image
    // border, so the outermost ones do not count.
    let (n, pitch) = (72u32, 14u32);
    let side = n * pitch;
    let mut img = GrayImage::from_pixel(side, side, Luma([220]));
    for (x, y, pixel) in img.enumerate_pixels_mut() {
        let offset = |v: u32| (v % pitch) as f32 - pitch as f32 / 2.0;
        if offset(x).hypot(offset(y)) <= 4.0 {
            *pixel = Luma([30]);
        }
    }
    let mut config = ProposalConfig::new(3.0, 5.0, 8.0);
    config.min_vote_frac = 0.5;
    let count = |config: &ProposalConfig| ImageGradient::new(&img).proposals(config).len();
    let n_discs = ((n - 2) * (n - 2)) as usize;
    assert!(n_discs > 4096);
    assert!(count(&config) >= n_discs, "{} of {n_discs}", count(&config));
    config.max_candidates = Some(1000);
    assert_eq!(count(&config), 1000);
}
