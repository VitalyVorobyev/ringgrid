#![cfg(target_arch = "wasm32")]

use wasm_bindgen::{JsCast, JsError, JsValue};
use wasm_bindgen_test::*;

// Embed the test image at compile time so the WASM test doesn't need file I/O
const FIXTURE_PNG: &[u8] = include_bytes!("../../../testdata/target_3_split_00.png");

fn decode_fixture_gray() -> (Vec<u8>, u32, u32) {
    let img = image::load_from_memory(FIXTURE_PNG)
        .expect("decode embedded fixture PNG")
        .to_luma8();
    let w = img.width();
    let h = img.height();
    let pixels = img.into_raw();
    (pixels, w, h)
}

fn decode_fixture_rgba() -> (Vec<u8>, u32, u32) {
    let img = image::load_from_memory(FIXTURE_PNG)
        .expect("decode embedded fixture PNG")
        .to_rgba8();
    let w = img.width();
    let h = img.height();
    let pixels = img.into_raw();
    (pixels, w, h)
}

#[wasm_bindgen_test]
fn wasm_version() {
    let v = ringgrid_wasm::version();
    assert!(!v.is_empty());
}

#[wasm_bindgen_test]
fn wasm_default_target_json() {
    let json = ringgrid_wasm::default_target_json();
    assert!(json.contains("ringgrid"));
}

#[wasm_bindgen_test]
fn wasm_detect_grayscale() {
    ringgrid_wasm::init_panic_hook();
    let (pixels, w, h) = decode_fixture_gray();
    let target_json = ringgrid_wasm::default_target_json();
    let detector = ringgrid_wasm::RinggridDetector::new(&target_json).unwrap();
    let result_json = detector.detect(pixels, w, h).unwrap();
    let result: serde_json::Value = serde_json::from_str(&result_json).unwrap();
    let markers = result["detected_markers"].as_array().unwrap();
    assert!(
        !markers.is_empty(),
        "WASM detect should find markers on fixture image"
    );
}

#[wasm_bindgen_test]
fn wasm_detect_rgba() {
    ringgrid_wasm::init_panic_hook();
    let (pixels, w, h) = decode_fixture_rgba();
    let target_json = ringgrid_wasm::default_target_json();
    let detector = ringgrid_wasm::RinggridDetector::new(&target_json).unwrap();
    let result_json = detector.detect_rgba(&pixels, w, h).unwrap();
    let result: serde_json::Value = serde_json::from_str(&result_json).unwrap();
    let markers = result["detected_markers"].as_array().unwrap();
    assert!(
        !markers.is_empty(),
        "WASM detect_rgba should find markers on fixture image"
    );
}

#[wasm_bindgen_test]
fn wasm_detect_adaptive_scale() {
    ringgrid_wasm::init_panic_hook();
    let (pixels, w, h) = decode_fixture_gray();
    let target_json = ringgrid_wasm::default_target_json();
    let detector = ringgrid_wasm::RinggridDetector::with_config(
        &target_json,
        r#"{"scale": {"mode": "adaptive"}}"#,
    )
    .unwrap();
    let result_json = detector.detect(pixels, w, h).unwrap();
    let result: serde_json::Value = serde_json::from_str(&result_json).unwrap();
    let markers = result["detected_markers"].as_array().unwrap();
    assert!(
        !markers.is_empty(),
        "WASM adaptive-scale detect should find markers on fixture image"
    );
}

#[wasm_bindgen_test]
fn wasm_sparse_coded_target() {
    let json = ringgrid_wasm::coded_rect_target_json(14.0, 40, 40, 4.8, 3.2, 1.152, Some(2))
        .expect("sparse target");
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["coding"]["code_period"], 2);
    assert!(ringgrid_wasm::coded_rect_target_json(14.0, 40, 40, 4.8, 3.2, 1.152, None).is_err());
}

#[wasm_bindgen_test]
fn wasm_propose_with_heatmap() {
    ringgrid_wasm::init_panic_hook();
    let (pixels, w, h) = decode_fixture_gray();
    let target_json = ringgrid_wasm::default_target_json();
    let mut detector = ringgrid_wasm::RinggridDetector::new(&target_json).unwrap();
    let result_json = detector.propose_with_heatmap(pixels, w, h).unwrap();
    let result: serde_json::Value = serde_json::from_str(&result_json).unwrap();
    let proposals = result["proposals"].as_array().unwrap();
    assert!(
        !proposals.is_empty(),
        "WASM propose_with_heatmap should find proposals on fixture image"
    );

    let heatmap = detector.heatmap_f32().unwrap();
    assert!(heatmap.length() > 0);
    assert_eq!(detector.heatmap_width(), w);
    assert_eq!(detector.heatmap_height(), h);
}

/// The message of a thrown `Error`; fails when anything else was thrown.
fn message<T>(result: Result<T, JsError>) -> String {
    let error = JsValue::from(result.err().expect("throws"));
    let error: js_sys::Error = error.dyn_into().expect("an Error object");
    error.message().into()
}

#[wasm_bindgen_test]
fn wasm_errors_are_error_objects_that_name_the_cause() {
    use ringgrid_wasm::RinggridDetector;
    let target_json = ringgrid_wasm::default_target_json();
    let check = |message: String, expected: &str| {
        assert!(message.contains(expected), "{expected}: {message}");
    };

    check(message(RinggridDetector::new("not json")), "target JSON");
    let with_config = |json| message(RinggridDetector::with_config(&target_json, json));
    check(with_config(r#"{"scael": 1}"#), "unknown field `scael`");
    check(
        with_config(r#"{"scale": {"mode": "fixed", "diameter_min_px": 0, "diameter_max_px": 9}}"#),
        "diameter_min_px",
    );

    let mut detector = RinggridDetector::new(&target_json).unwrap();
    let config = detector.config_json().unwrap();
    check(
        message(detector.update_config("42")),
        "expected a JSON object",
    );
    check(
        message(detector.update_config(r#"{"advanced": {"decode": {"n_radial_rings": 0}}}"#)),
        "n_radial_rings",
    );
    assert_eq!(detector.config_json().unwrap(), config);

    check(message(detector.detect(vec![0; 3], 2, 2)), "3 bytes");
    check(message(detector.detect_rgba(&[0; 8], 2, 2)), "8 bytes");
    check(message(detector.detect(vec![], 0, 2)), "image is empty");
    check(message(detector.heatmap_f32()), "no heatmap");
    let lens = r#"{"kind": "division", "lambda": 0.0, "cx": 0.0, "cy": 0.0, "k": 1}"#;
    check(
        message(detector.detect_with_mapper(vec![0; 4], 2, 2, lens)),
        "unknown field `k`",
    );
}
