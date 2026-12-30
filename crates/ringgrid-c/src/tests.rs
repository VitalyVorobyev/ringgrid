//! Ownership / marshalling unit tests and parity tests against the Rust
//! reference. Because the crate is only `cdylib`/`staticlib` (no `rlib`), tests
//! live inline rather than in `tests/`.

use super::*;
use crate::detect::{
    ringgrid_detect, ringgrid_detect_with_diagnostics, ringgrid_detect_with_mapper,
};
use crate::detector::{
    ringgrid_detector_config_json, ringgrid_detector_free, ringgrid_detector_new,
    ringgrid_detector_update_config, ringgrid_detector_with_config,
};
use crate::image::{
    RINGGRID_PIXEL_FORMAT_GRAY, RINGGRID_PIXEL_FORMAT_RGB, RINGGRID_PIXEL_FORMAT_RGBA,
};
use crate::introspect::{
    ringgrid_abi_version, ringgrid_default_target_json, ringgrid_rect_24x24_target_json,
    ringgrid_scale_tiers_two_tier_standard_json, ringgrid_version,
};
use crate::propose::{ringgrid_heatmap_data, ringgrid_propose_with_heatmap};
use crate::status::{ringgrid_last_error_message, ringgrid_status_str};
use crate::util::guard;

use std::ffi::{CStr, CString, c_char};
use std::path::{Path, PathBuf};

use ::image::{GrayImage, ImageReader};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_fixture_image() -> GrayImage {
    let decoded = ImageReader::open(repo_root().join("testdata/target_3_split_00.png"))
        .expect("open fixture image")
        .decode()
        .expect("decode fixture image");
    ringgrid::gray::from_image(decoded)
}

fn load_fixture_target_json() -> String {
    std::fs::read_to_string(repo_root().join("testdata/board_ringgrid.json"))
        .unwrap_or_else(|_| ringgrid::TargetLayout::default_hex().to_json_string())
}

/// `pixels` as a packed gray image.
fn gray_view(pixels: &[u8], width: u32, height: u32) -> RinggridImage {
    RinggridImage {
        data: pixels.as_ptr(),
        width,
        height,
        row_stride: 0,
        format: RINGGRID_PIXEL_FORMAT_GRAY,
    }
}

fn view(img: &GrayImage) -> RinggridImage {
    gray_view(img.as_raw(), img.width(), img.height())
}

fn last_error() -> String {
    let message = unsafe { CStr::from_ptr(ringgrid_last_error_message()) };
    message.to_str().expect("UTF-8").to_owned()
}

/// Assert OK, copy the owned string, and free it.
fn take_string(status: RinggridStatus, ptr: *mut c_char) -> String {
    assert_eq!(status, RinggridStatus::Ok);
    assert!(!ptr.is_null());
    let s = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    unsafe { ringgrid_string_free(ptr) };
    s
}

fn new_handle(target_json: &str) -> *mut RinggridDetector {
    let c = CString::new(target_json).unwrap();
    let mut handle: *mut RinggridDetector = std::ptr::null_mut();
    let st = unsafe { ringgrid_detector_new(c.as_ptr(), &mut handle) };
    assert_eq!(st, RinggridStatus::Ok);
    assert!(!handle.is_null());
    handle
}

fn detect_json(handle: *const RinggridDetector, img: &GrayImage) -> String {
    let mut out: *mut c_char = std::ptr::null_mut();
    let st = unsafe { ringgrid_detect(handle, &view(img), &mut out) };
    take_string(st, out)
}

// ── Introspection ──────────────────────────────────────────────────

#[test]
fn version_matches_crate() {
    let mut out: *mut c_char = std::ptr::null_mut();
    let st = unsafe { ringgrid_version(&mut out) };
    assert_eq!(take_string(st, out), env!("CARGO_PKG_VERSION"));
}

#[test]
fn abi_version_is_three() {
    assert_eq!(ringgrid_abi_version(), RINGGRID_ABI_VERSION);
    assert_eq!(RINGGRID_ABI_VERSION, 3);
}

#[test]
fn status_str_takes_any_integer() {
    let text = |status| {
        let ptr = ringgrid_status_str(status);
        assert!(!ptr.is_null());
        unsafe { CStr::from_ptr(ptr) }.to_str().unwrap()
    };
    assert_eq!(text(RinggridStatus::Ok as i32), "ok");
    assert_eq!(
        text(RinggridStatus::ErrBadConfig as i32),
        "invalid detector configuration"
    );
    for status in 0..=8 {
        assert_ne!(text(status), "unknown status", "{status}");
    }
    for status in [-1, 9, i32::MAX, i32::MIN] {
        assert_eq!(text(status), "unknown status", "{status}");
    }
}

#[test]
fn presets_are_valid_v6_json() {
    let mut a: *mut c_char = std::ptr::null_mut();
    let mut b: *mut c_char = std::ptr::null_mut();
    let hex = take_string(unsafe { ringgrid_default_target_json(&mut a) }, a);
    let rect = take_string(unsafe { ringgrid_rect_24x24_target_json(&mut b) }, b);
    assert!(ringgrid::TargetLayout::from_json_str(&hex).is_ok());
    assert!(ringgrid::TargetLayout::from_json_str(&rect).is_ok());
}

#[test]
fn scale_tier_preset_parses() {
    let mut out: *mut c_char = std::ptr::null_mut();
    let json = take_string(
        unsafe { ringgrid_scale_tiers_two_tier_standard_json(&mut out) },
        out,
    );
    // The canonical `ScaleTiers` form: the `tiers` value of a tiers-mode config.
    let tiers: ringgrid::ScaleTiers = serde_json::from_str(&json).unwrap();
    assert_eq!(tiers, ringgrid::ScaleTiers::two_tier_standard());
}

// ── Error / ownership behavior ─────────────────────────────────────

/// Every failure leaves its out-parameter alone and says which argument is
/// wrong and why.
#[test]
fn failed_constructors_report_the_reason() {
    let target = load_fixture_target_json();
    for (target, config, status, expected) in [
        (
            None,
            None,
            RinggridStatus::ErrNullArg,
            &["`target_json` is NULL"][..],
        ),
        (
            Some("not json"),
            None,
            RinggridStatus::ErrBadJson,
            &["`target_json`", "line 1"],
        ),
        (
            Some(&*target),
            Some(r#"{"scael": {"mode": "adaptive"}}"#),
            RinggridStatus::ErrBadJson,
            &["`config_json`", "unknown field `scael`"],
        ),
        (
            Some(&*target),
            Some(r#"{"scale": {"mode": "fixed", "diameter_min_px": 0, "diameter_max_px": 40}}"#),
            RinggridStatus::ErrBadConfig,
            &["diameter_min_px", "is 0"],
        ),
    ] {
        let target = target.map(|json| CString::new(json).unwrap());
        let target = target.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        let mut handle: *mut RinggridDetector = std::ptr::null_mut();
        let st = match config {
            None => unsafe { ringgrid_detector_new(target, &mut handle) },
            Some(config) => {
                let config = CString::new(config).unwrap();
                unsafe { ringgrid_detector_with_config(target, config.as_ptr(), &mut handle) }
            }
        };
        assert_eq!(st, status);
        assert!(handle.is_null());
        for part in expected {
            assert!(last_error().contains(part), "{part}: {}", last_error());
        }
    }
}

#[test]
fn null_out_is_reported() {
    let handle = new_handle(&load_fixture_target_json());
    let pixels = [0u8; 4];
    let image = gray_view(&pixels, 2, 2);
    let st = unsafe { ringgrid_detect(handle, &image, std::ptr::null_mut()) };
    assert_eq!(st, RinggridStatus::ErrNullArg);
    assert_eq!(last_error(), "`out` is NULL");
    unsafe { ringgrid_detector_free(handle) };
}

#[test]
fn last_error_is_per_thread_and_survives_a_success() {
    std::thread::spawn(|| {
        assert_eq!(last_error(), "");
        let st = unsafe { ringgrid_version(std::ptr::null_mut()) };
        assert_eq!(st, RinggridStatus::ErrNullArg);
        std::thread::spawn(|| assert_eq!(last_error(), ""))
            .join()
            .unwrap();
        version_matches_crate();
        assert_eq!(last_error(), "`out` is NULL");
    })
    .join()
    .unwrap();
}

#[test]
fn panics_and_nul_characters_reach_the_message() {
    assert_eq!(
        guard(|| panic!("boom {}", 7)),
        RinggridStatus::ErrPanic,
        "caught"
    );
    assert_eq!(last_error(), "internal panic: boom 7");

    let target = CString::new(load_fixture_target_json()).unwrap();
    let config = CString::new(r#"{"a\u0000b": 1}"#).unwrap();
    let mut handle: *mut RinggridDetector = std::ptr::null_mut();
    let st =
        unsafe { ringgrid_detector_with_config(target.as_ptr(), config.as_ptr(), &mut handle) };
    assert_eq!(st, RinggridStatus::ErrBadJson);
    assert!(last_error().contains("`a\\0b`"), "{}", last_error());
}

// ── Images ─────────────────────────────────────────────────────────

#[test]
fn unusable_images_are_reported() {
    let handle = new_handle(&load_fixture_target_json());
    let pixels = [0u8; 16];
    let image = gray_view(&pixels, 4, 4);
    let mut out: *mut c_char = std::ptr::null_mut();

    let st = unsafe { ringgrid_detect(handle, std::ptr::null(), &mut out) };
    assert_eq!(st, RinggridStatus::ErrNullArg);
    assert_eq!(last_error(), "`image` is NULL");

    let null_data = RinggridImage {
        data: std::ptr::null(),
        ..image
    };
    let st = unsafe { ringgrid_detect(handle, &null_data, &mut out) };
    assert_eq!(st, RinggridStatus::ErrNullArg);
    assert_eq!(last_error(), "`image->data` is NULL");

    for (image, message) in [
        (RinggridImage { width: 0, ..image }, "empty"),
        (RinggridImage { height: 0, ..image }, "empty"),
        (
            RinggridImage {
                row_stride: 3,
                ..image
            },
            "row stride of 3 bytes",
        ),
        (
            RinggridImage { format: 3, ..image },
            "unknown pixel format 3",
        ),
        (
            RinggridImage {
                row_stride: usize::MAX,
                ..image
            },
            "address space",
        ),
    ] {
        let st = unsafe { ringgrid_detect(handle, &image, &mut out) };
        assert_eq!(st, RinggridStatus::ErrBadImage, "{image:?}");
        assert!(last_error().contains(message), "{}", last_error());
    }
    assert!(out.is_null());
    unsafe { ringgrid_detector_free(handle) };
}

/// The same picture gives the same result in every pixel format, with and
/// without row padding, and without reading past the last row's pixels.
#[test]
fn formats_and_strides_agree() {
    let img = load_fixture_image();
    let (width, height) = img.dimensions();
    let handle = new_handle(&load_fixture_target_json());
    let expected = detect_json(handle, &img);
    for (format, channels) in [
        (RINGGRID_PIXEL_FORMAT_GRAY, 1),
        (RINGGRID_PIXEL_FORMAT_RGB, 3),
        (RINGGRID_PIXEL_FORMAT_RGBA, 4),
    ] {
        for padding in [0, 13] {
            let mut pixels = Vec::new();
            for row in img.as_raw().chunks(width as usize) {
                pixels.extend(row.iter().flat_map(|&v| std::iter::repeat_n(v, channels)));
                pixels.extend(std::iter::repeat_n(200, padding));
            }
            pixels.truncate(pixels.len() - padding);
            let image = RinggridImage {
                data: pixels.as_ptr(),
                width,
                height,
                row_stride: if padding == 0 {
                    0
                } else {
                    width as usize * channels + padding
                },
                format,
            };
            let mut out: *mut c_char = std::ptr::null_mut();
            let st = unsafe { ringgrid_detect(handle, &image, &mut out) };
            assert_eq!(take_string(st, out), expected, "{format} {padding}");
        }
    }
    unsafe { ringgrid_detector_free(handle) };
}

// ── Ownership ──────────────────────────────────────────────────────

#[test]
fn free_null_handle_is_noop() {
    unsafe { ringgrid_detector_free(std::ptr::null_mut()) };
    unsafe { ringgrid_string_free(std::ptr::null_mut()) };
}

#[test]
fn heatmap_before_propose_errors() {
    let handle = new_handle(&load_fixture_target_json());
    let mut ptr: *const f32 = std::ptr::null();
    let mut len: usize = 0;
    let st = unsafe { ringgrid_heatmap_data(handle, &mut ptr, &mut len) };
    assert_eq!(st, RinggridStatus::ErrNoHeatmap);
    unsafe { ringgrid_detector_free(handle) };
}

#[test]
fn detect_blank_image_returns_json() {
    let handle = new_handle(&ringgrid::TargetLayout::default_hex().to_json_string());
    let pixels = vec![0u8; 64 * 48];
    let mut out: *mut c_char = std::ptr::null_mut();
    let st = unsafe { ringgrid_detect(handle, &gray_view(&pixels, 64, 48), &mut out) };
    let json = take_string(st, out);
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(value.get("detected_markers").is_some());
    unsafe { ringgrid_detector_free(handle) };
}

// ── Config ─────────────────────────────────────────────────────────

#[test]
fn config_json_and_update_overlay() {
    let handle = new_handle(&load_fixture_target_json());

    let mut out: *mut c_char = std::ptr::null_mut();
    let cfg = take_string(
        unsafe { ringgrid_detector_config_json(handle, &mut out) },
        out,
    );
    let value: serde_json::Value = serde_json::from_str(&cfg).unwrap();
    assert_eq!(value["advanced"]["completion"]["enable"], true);

    let overlay = CString::new(r#"{"advanced": {"completion": {"enable": false}}}"#).unwrap();
    let st = unsafe { ringgrid_detector_update_config(handle, overlay.as_ptr()) };
    assert_eq!(st, RinggridStatus::Ok);

    let mut out2: *mut c_char = std::ptr::null_mut();
    let cfg2 = take_string(
        unsafe { ringgrid_detector_config_json(handle, &mut out2) },
        out2,
    );
    let value2: serde_json::Value = serde_json::from_str(&cfg2).unwrap();
    assert_eq!(value2["advanced"]["completion"]["enable"], false);

    unsafe { ringgrid_detector_free(handle) };
}

#[test]
fn update_config_rejects_non_object() {
    let handle = new_handle(&load_fixture_target_json());
    let overlay = CString::new("42").unwrap();
    let st = unsafe { ringgrid_detector_update_config(handle, overlay.as_ptr()) };
    assert_eq!(st, RinggridStatus::ErrBadJson);
    assert_eq!(last_error(), "`overlay_json`: expected a JSON object");
    unsafe { ringgrid_detector_free(handle) };
}

#[test]
fn a_rejected_overlay_leaves_the_config_alone() {
    let handle = new_handle(&load_fixture_target_json());
    let config = || {
        let mut out: *mut c_char = std::ptr::null_mut();
        let st = unsafe { ringgrid_detector_config_json(handle, &mut out) };
        take_string(st, out)
    };
    let before = config();
    let overlay = CString::new(r#"{"advanced": {"decode": {"n_radial_rings": 0}}}"#).unwrap();
    let st = unsafe { ringgrid_detector_update_config(handle, overlay.as_ptr()) };
    assert_eq!(st, RinggridStatus::ErrBadConfig);
    assert!(
        last_error().contains("advanced.decode.n_radial_rings"),
        "{}",
        last_error()
    );
    assert_eq!(config(), before);
    unsafe { ringgrid_detector_free(handle) };
}

// ── Parity against the Rust reference ──────────────────────────────

fn assert_marker_parity(c: &ringgrid::DetectionResult, native: &ringgrid::DetectionResult) {
    assert_eq!(
        c.detected_markers.len(),
        native.detected_markers.len(),
        "marker count mismatch"
    );
    assert_eq!(c.image_size, native.image_size);
    for (cm, nm) in c
        .detected_markers
        .iter()
        .zip(native.detected_markers.iter())
    {
        assert_eq!(cm.id, nm.id, "marker ID mismatch");
        assert!(
            (cm.center[0] - nm.center[0]).abs() < 1e-10
                && (cm.center[1] - nm.center[1]).abs() < 1e-10,
            "center mismatch for id {:?}: {:?} vs {:?}",
            nm.id,
            cm.center,
            nm.center
        );
        assert!(
            (cm.confidence - nm.confidence).abs() < 1e-6,
            "confidence mismatch for id {:?}",
            nm.id
        );
    }
}

#[test]
fn detect_parity() {
    let img = load_fixture_image();
    let target_json = load_fixture_target_json();
    let target = ringgrid::TargetLayout::from_json_str(&target_json).unwrap();
    let native = ringgrid::Detector::new(target).detect(&img).unwrap();

    let handle = new_handle(&target_json);
    let json = detect_json(handle, &img);
    let c_result: ringgrid::DetectionResult = serde_json::from_str(&json).unwrap();
    unsafe { ringgrid_detector_free(handle) };

    assert!(
        !native.detected_markers.is_empty(),
        "fixture should detect markers"
    );
    assert_marker_parity(&c_result, &native);
}

fn handle_with_config(target_json: &str, config_json: &str) -> *mut RinggridDetector {
    let target = CString::new(target_json).unwrap();
    let config = CString::new(config_json).unwrap();
    let mut handle: *mut RinggridDetector = std::ptr::null_mut();
    let st =
        unsafe { ringgrid_detector_with_config(target.as_ptr(), config.as_ptr(), &mut handle) };
    assert_eq!(st, RinggridStatus::Ok);
    handle
}

/// Every scale mode runs through `ringgrid_detect`, selected by a partial
/// config, and matches the Rust detector with the same mode.
#[test]
fn scale_modes_through_config_parity() {
    let img = load_fixture_image();
    let target_json = load_fixture_target_json();
    let target = ringgrid::TargetLayout::from_json_str(&target_json).unwrap();

    let mut tiers_out: *mut c_char = std::ptr::null_mut();
    let tiers_json = take_string(
        unsafe { ringgrid_scale_tiers_two_tier_standard_json(&mut tiers_out) },
        tiers_out,
    );
    let cases = [
        (
            r#"{"scale": {"mode": "adaptive"}}"#.to_string(),
            ringgrid::ScaleMode::Adaptive {
                hint_diameter_px: None,
            },
        ),
        (
            r#"{"scale": {"mode": "adaptive", "hint_diameter_px": 30.0}}"#.to_string(),
            ringgrid::ScaleMode::Adaptive {
                hint_diameter_px: Some(30.0),
            },
        ),
        (
            format!(r#"{{"scale": {{"mode": "tiers", "tiers": {tiers_json}}}}}"#),
            ringgrid::ScaleMode::Tiers {
                tiers: ringgrid::ScaleTiers::two_tier_standard(),
            },
        ),
        (
            r#"{"scale": {"mode": "fixed", "diameter_min_px": 30.0, "diameter_max_px": 30.0}}"#
                .to_string(),
            ringgrid::ScaleMode::fixed_diameter_px(30.0),
        ),
    ];
    for (config_json, scale) in cases {
        let native = ringgrid::Detector::with_config(
            ringgrid::DetectConfig::from_target(target.clone()).with_scale(scale),
        )
        .detect(&img)
        .unwrap();
        let handle = handle_with_config(&target_json, &config_json);
        let c_result: ringgrid::DetectionResult =
            serde_json::from_str(&detect_json(handle, &img)).unwrap();
        unsafe { ringgrid_detector_free(handle) };
        assert!(!native.detected_markers.is_empty(), "{config_json}");
        assert_marker_parity(&c_result, &native);
    }
}

#[test]
fn propose_with_heatmap_parity_and_borrow() {
    let img = load_fixture_image();
    let target_json = load_fixture_target_json();
    let target = ringgrid::TargetLayout::from_json_str(&target_json).unwrap();
    let native = ringgrid::Detector::new(target)
        .propose_with_heatmap(&img)
        .unwrap();

    let handle = new_handle(&target_json);
    let mut out: *mut c_char = std::ptr::null_mut();
    let st = unsafe { ringgrid_propose_with_heatmap(handle, &view(&img), &mut out) };
    let json = take_string(st, out);
    let payload: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        payload["proposals"].as_array().unwrap().len(),
        native.proposals.len(),
        "proposal count mismatch"
    );

    // Borrowed heatmap matches the native buffer.
    let mut ptr: *const f32 = std::ptr::null();
    let mut len: usize = 0;
    let st = unsafe { ringgrid_heatmap_data(handle, &mut ptr, &mut len) };
    assert_eq!(st, RinggridStatus::Ok);
    assert_eq!(len, native.heatmap.len());
    let borrowed = unsafe { std::slice::from_raw_parts(ptr, len) };
    for (b, n) in borrowed.iter().zip(native.heatmap.iter()) {
        assert!((b - n).abs() < 1e-6);
    }
    unsafe { ringgrid_detector_free(handle) };
}

#[test]
fn detect_with_diagnostics_is_aligned() {
    let img = load_fixture_image();
    let target_json = load_fixture_target_json();

    let handle = new_handle(&target_json);
    let (w, h) = (img.width() as f64, img.height() as f64);
    let mapper_json = format!(
        r#"{{"kind": "division", "lambda": 0.0, "cx": {}, "cy": {}}}"#,
        w / 2.0,
        h / 2.0
    );
    let mapper = CString::new(mapper_json).unwrap();
    // NULL mapper: `ringgrid_detect` semantics; a mapper: `_with_mapper`.
    for (mapper_ptr, plain) in [
        (std::ptr::null(), detect_json(handle, &img)),
        (mapper.as_ptr(), {
            let mut out: *mut c_char = std::ptr::null_mut();
            let st = unsafe {
                ringgrid_detect_with_mapper(handle, &view(&img), mapper.as_ptr(), &mut out)
            };
            take_string(st, out)
        }),
    ] {
        let mut out: *mut c_char = std::ptr::null_mut();
        let st =
            unsafe { ringgrid_detect_with_diagnostics(handle, &view(&img), mapper_ptr, &mut out) };
        let json = take_string(st, out);
        let combined: serde_json::Value = serde_json::from_str(&json).unwrap();
        let result: ringgrid::DetectionResult =
            serde_json::from_value(combined["result"].clone()).unwrap();
        let diagnostics: ringgrid::diagnostics::DetectionDiagnostics =
            serde_json::from_value(combined["diagnostics"].clone()).unwrap();
        assert_eq!(diagnostics.markers.len(), result.detected_markers.len());
        let plain: ringgrid::DetectionResult = serde_json::from_str(&plain).unwrap();
        assert_marker_parity(&result, &plain);
    }

    let bad = CString::new("not json").unwrap();
    let mut out: *mut c_char = std::ptr::null_mut();
    let st =
        unsafe { ringgrid_detect_with_diagnostics(handle, &view(&img), bad.as_ptr(), &mut out) };
    assert_eq!(st, RinggridStatus::ErrBadJson);
    assert!(out.is_null());
    unsafe { ringgrid_detector_free(handle) };
}

/// A config whose scale mode cannot take a mapper is a detection error, not a
/// silently ignored setting.
#[test]
fn unsupported_mode_is_err_detect() {
    let img = load_fixture_image();
    let handle = new_handle(&load_fixture_target_json());
    let overlay = CString::new(r#"{"scale": {"mode": "adaptive"}}"#).unwrap();
    assert_eq!(
        unsafe { ringgrid_detector_update_config(handle, overlay.as_ptr()) },
        RinggridStatus::Ok
    );
    let mapper =
        CString::new(r#"{"kind": "division", "lambda": 0.0, "cx": 0.0, "cy": 0.0}"#).unwrap();
    let mut out: *mut c_char = std::ptr::null_mut();
    let st = unsafe { ringgrid_detect_with_mapper(handle, &view(&img), mapper.as_ptr(), &mut out) };
    assert_eq!(st, RinggridStatus::ErrDetect);
    assert!(last_error().contains("a pixel mapper"), "{}", last_error());
    assert!(out.is_null());
    unsafe { ringgrid_detector_free(handle) };
}
