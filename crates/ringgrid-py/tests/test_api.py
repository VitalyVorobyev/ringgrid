from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

import ringgrid
from ringgrid import viz


REPO_ROOT = Path(__file__).resolve().parents[3]
BOARD_JSON = REPO_ROOT / "tools" / "board" / "board_spec.json"
SAMPLE_IMAGE = REPO_ROOT / "testdata" / "target_3_split_00.png"
README_PATH = REPO_ROOT / "crates" / "ringgrid-py" / "README.md"

README_SECTION_TYPES: dict[str, type[object]] = {
    "proposal": ringgrid.ProposalConfig,
    "edge_sample": ringgrid.EdgeSampleConfig,
    "outer_estimation": ringgrid.OuterEstimationConfig,
    "marker_spec": ringgrid.MarkerSpecConfig,
    "outer_fit": ringgrid.OuterFitConfig,
    "inner_fit": ringgrid.InnerFitConfig,
    "decode": ringgrid.DecodeConfig,
    "seed_proposals": ringgrid.SeedProposalConfig,
    "projective_center": ringgrid.ProjectiveCenterConfig,
    "photometric": ringgrid.PhotometricConfig,
    "completion": ringgrid.CompletionConfig,
    "ransac_homography": ringgrid.RansacConfig,
    "self_undistort": ringgrid.SelfUndistortConfig,
    "id_correction": ringgrid.IdCorrectionConfig,
    "inner_as_outer_recovery": ringgrid.InnerAsOuterRecoveryConfig,
}

#: Scalar (non-section) config keys exposed as curated `cfg.<name>` properties.
README_SCALAR_NAMES = (
    "circle_refinement",
    "dedup_radius",
    "max_aspect_ratio",
    "use_global_filter",
)

#: Removed flat shortcuts: each duplicated a section field (one way per thing).
REMOVED_ALIAS_NAMES = (
    "completion_enable",
    "self_undistort_enable",
    "inner_fit_required",
    "homography_inlier_threshold_px",
)


def _markdown_section(text: str, heading: str) -> str:
    marker = f"### {heading}\n"
    start = text.find(marker)
    if start < 0:
        raise AssertionError(f"missing README heading: {heading}")
    start += len(marker)

    next_h3 = text.find("\n### ", start)
    next_h2 = text.find("\n## ", start)
    stops = [idx for idx in (next_h3, next_h2) if idx >= 0]
    end = min(stops) if stops else len(text)
    return text[start:end]


def test_target_layout_default_hex_roundtrips_and_matches_native_v6() -> None:
    from ringgrid._ringgrid import target_preset_json

    target = ringgrid.TargetLayout.default_hex()
    assert isinstance(target.lattice, ringgrid.HexGeometry)
    assert isinstance(target.coding, ringgrid.Coded16)
    assert target.coding.id_assignment is None
    assert target.fiducials is None

    # v6 verbatim round-trip through the typed dataclasses.
    assert ringgrid.TargetLayout.from_dict(target.to_dict()) == target

    # Parity with the native preset JSON (compare parsed dicts, not strings).
    native = json.loads(target_preset_json("default_hex"))
    assert target.to_dict() == native
    assert native["schema"] == "ringgrid.target.v6"
    assert native["lattice"]["kind"] == "hex"
    assert native["coding"]["kind"] == "coded16"
    assert "fiducials" not in native


def test_target_layout_rect_preset_roundtrips_and_has_expected_shape() -> None:
    target = ringgrid.TargetLayout.rect_24x24()

    assert isinstance(target.lattice, ringgrid.RectGeometry)
    assert target.lattice.rows == 24
    assert target.lattice.cols == 24
    assert isinstance(target.coding, ringgrid.Plain)
    # Fiducials carry size only; positions are derived by the native library.
    assert target.fiducials is not None
    assert target.fiducials.dot_radius_mm == 1.4

    data = target.to_dict()
    assert data["lattice"]["kind"] == "rect"
    assert data["coding"] == {"kind": "plain"}
    assert data["fiducials"] == {"dot_radius_mm": 1.4}

    assert ringgrid.TargetLayout.from_dict(data) == target


def test_target_layout_coded_hex_matches_board_geometry_and_name() -> None:
    target = ringgrid.TargetLayout.coded_hex(8.0, 3, 4, 4.8, 3.2, 1.152)

    assert target.name == "ringgrid_hex_r3_c4_p8.000_o4.800_i3.200_w1.152"
    assert isinstance(target.lattice, ringgrid.HexGeometry)
    assert target.lattice.rows == 3
    assert target.lattice.long_row_cols == 4
    assert isinstance(target.coding, ringgrid.Coded16)
    assert target.coding.id_assignment is None
    assert ringgrid.TargetLayout.from_dict(target.to_dict()) == target


def test_target_layout_plain_constructors_place_origin_dots() -> None:
    """The gap this closes: before 0.11, Python could only reach a plain target
    with dots through the frozen ``rect_24x24`` preset or by hand-authoring dot
    coordinates, because auto placement lived only in Rust."""
    with_dots = ringgrid.TargetLayout.plain_rect(14.0, 24, 24, 5.6, 2.8, dots=True)

    assert isinstance(with_dots.lattice, ringgrid.RectGeometry)
    assert with_dots.lattice.rows == 24
    assert isinstance(with_dots.coding, ringgrid.Plain)
    # Positions are no longer stored at all — only the size is a choice, so a
    # triad can never be copied onto a board it does not fit.
    assert with_dots.fiducials is not None
    assert with_dots.fiducials.dot_radius_mm == 1.4
    assert with_dots.to_dict()["fiducials"] == {"dot_radius_mm": 1.4}
    # Round-trips through the native validator.
    assert ringgrid.TargetLayout.from_dict(with_dots.to_dict()) == with_dots
    assert with_dots.to_spec_json()

    without = ringgrid.TargetLayout.plain_rect(14.0, 24, 24, 5.6, 2.8, dots=False)
    assert without.fiducials is None

    hex_dots = ringgrid.TargetLayout.plain_hex(8.0, 15, 14, 4.8, 3.2)
    assert isinstance(hex_dots.lattice, ringgrid.HexGeometry)
    assert hex_dots.fiducials is not None and hex_dots.fiducials.dot_radius_mm > 0.0


def test_target_layout_coded_rect_has_no_fiducials() -> None:
    target = ringgrid.TargetLayout.coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152)

    assert isinstance(target.lattice, ringgrid.RectGeometry)
    assert isinstance(target.coding, ringgrid.Coded16)
    # Decoded IDs anchor the board, so coded targets never carry dots.
    assert target.fiducials is None
    assert ringgrid.TargetLayout.from_dict(target.to_dict()) == target


def test_plain_constructor_reports_when_dots_do_not_fit() -> None:
    # Markers near the packing limit leave no gap for a dot; the native error
    # must surface rather than silently producing a dot-free target.
    with pytest.raises(ValueError, match="cannot fit a dot"):
        ringgrid.TargetLayout.plain_rect(10.0, 4, 4, 6.9, 2.0, dots=True)


def test_target_layout_from_json_loads_v6_board_spec() -> None:
    target = ringgrid.TargetLayout.from_json(BOARD_JSON)

    assert isinstance(target.lattice, ringgrid.HexGeometry)
    assert target.lattice.rows == 15
    assert target.lattice.long_row_cols == 14
    assert isinstance(target.coding, ringgrid.Coded16)
    assert target.to_dict()["schema"] == "ringgrid.target.v6"
    assert ringgrid.TargetLayout.from_dict(target.to_dict()) == target


def test_target_layout_from_json_rejects_v4_board_spec() -> None:
    v4 = {
        "schema": "ringgrid.target.v4",
        "name": "legacy",
        "pitch_mm": 8.0,
        "rows": 15,
        "long_row_cols": 14,
        "marker_outer_radius_mm": 4.8,
        "marker_inner_radius_mm": 3.2,
        "marker_ring_width_mm": 1.152,
    }
    with pytest.raises(ValueError, match="unsupported target schema 'ringgrid.target.v4'"):
        ringgrid.TargetLayout.from_json(json.dumps(v4))


def test_target_layout_coded16_id_assignment_roundtrips() -> None:
    assignment = [10, 3, 7, 1, 9, 2, 5, 0, 8, 4, 6]
    target = ringgrid.TargetLayout(
        name="assigned",
        lattice=ringgrid.HexGeometry(3, 4, 8.0),
        marker=ringgrid.RingGeometry(4.8, 3.2),
        coding=ringgrid.Coded16(1.152, id_assignment=assignment),
    )

    data = target.to_dict()
    assert data["coding"]["id_assignment"] == assignment
    assert ringgrid.TargetLayout.from_dict(data) == target
    # The native validator accepts the explicit assignment.
    assert json.loads(target.to_spec_json())["coding"]["id_assignment"] == assignment


def test_detect_config_and_detector_accept_typed_target_layout() -> None:
    target = ringgrid.TargetLayout.default_hex()

    cfg = ringgrid.DetectConfig(target)
    assert cfg.target is target

    detector = ringgrid.Detector(cfg)
    assert detector.target is target

    from_target = ringgrid.Detector.from_target(target)
    assert isinstance(from_target, ringgrid.Detector)
    assert from_target.target is target

    result = detector.detect(np.zeros((64, 96), dtype=np.uint8))
    assert isinstance(result, ringgrid.DetectionResult)


def test_detector_accepts_plain_rect_target_layout() -> None:
    target = ringgrid.TargetLayout.rect_24x24()
    detector = ringgrid.Detector.from_target(target)

    result = detector.detect(np.zeros((80, 120), dtype=np.uint8))
    assert isinstance(result, ringgrid.DetectionResult)


def test_target_layout_validation_errors_surface_as_valueerror() -> None:
    bad_ring = ringgrid.TargetLayout(
        name="bad",
        lattice=ringgrid.HexGeometry(3, 4, 8.0),
        marker=ringgrid.RingGeometry(4.8, 4.8),
        coding=ringgrid.Coded16(1.152),
    )
    with pytest.raises(
        ValueError, match="ring_inner_radius_mm must be < ring_outer_radius_mm"
    ):
        bad_ring.to_spec_json()
    with pytest.raises(ValueError):
        ringgrid.DetectConfig(bad_ring)

    with pytest.raises(ValueError, match="rows must be >= 1"):
        ringgrid.TargetLayout.coded_hex(8.0, 0, 4, 4.8, 3.2, 1.152)

    with pytest.raises(TypeError):
        ringgrid.DetectConfig("not a target")


def test_target_layout_write_dxf_for_both_target_kinds(tmp_path: Path) -> None:
    for name, target in (
        ("hex", ringgrid.TargetLayout.coded_hex(8.0, 3, 4, 4.8, 3.2, 1.152)),
        ("rect", ringgrid.TargetLayout.rect_24x24()),
    ):
        dxf_path = tmp_path / f"{name}.dxf"
        target.write_dxf(dxf_path)
        text = dxf_path.read_text()
        assert text.startswith("0\nSECTION\n")
        assert text.rstrip().endswith("EOF")
        assert "\nCIRCLE\n" in text


def test_target_layout_from_dict_dispatches_and_rejects_unknown_kinds() -> None:
    rect = ringgrid.TargetLayout.rect_24x24().to_dict()
    assert isinstance(
        ringgrid.TargetLayout.from_dict(rect).lattice, ringgrid.RectGeometry
    )

    bad_lattice = json.loads(json.dumps(rect))
    bad_lattice["lattice"]["kind"] = "triangular"
    with pytest.raises(ValueError, match="unknown lattice kind"):
        ringgrid.TargetLayout.from_dict(bad_lattice)

    bad_coding = json.loads(json.dumps(ringgrid.TargetLayout.default_hex().to_dict()))
    bad_coding["coding"]["kind"] = "coded32"
    with pytest.raises(ValueError, match="unknown coding kind"):
        ringgrid.TargetLayout.from_dict(bad_coding)


def test_detect_config_curated_properties_and_dict_roundtrip() -> None:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)

    baseline = cfg.to_dict()
    # Stage tuning nests under "advanced" in the v0.6 config schema.
    assert "decode" in baseline["advanced"]
    assert "completion" in baseline["advanced"]

    completion = cfg.completion
    completion.enable = False
    cfg.completion = completion
    cfg.use_global_filter = False
    cfg.circle_refinement = ringgrid.CircleRefinementMethod.PROJECTIVE_CENTER
    inner_fit = cfg.inner_fit
    inner_fit.require_inner_fit = True
    cfg.inner_fit = inner_fit
    ransac = cfg.ransac_homography
    ransac.inlier_threshold = 4.0
    cfg.ransac_homography = ransac

    d = cfg.to_dict()
    adv = d["advanced"]
    assert adv["completion"]["enable"] is False
    assert adv["use_global_filter"] is False
    assert adv["inner_fit"]["require_inner_fit"] is True
    assert adv["ransac_homography"]["inlier_threshold"] == pytest.approx(4.0)


def test_detect_config_typed_sections_are_settable_without_mapping_overlays() -> None:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)

    cfg.scale = ringgrid.FixedScale(
        ringgrid.MarkerScalePrior(diameter_min_px=12.0, diameter_max_px=96.0)
    )

    inner_fit = cfg.inner_fit
    inner_fit.require_inner_fit = True
    cfg.inner_fit = inner_fit

    outer_fit = cfg.outer_fit
    outer_fit.size_score_weight = 0.22
    cfg.outer_fit = outer_fit

    completion = cfg.completion
    completion.enable = False
    cfg.completion = completion

    projective_center = cfg.projective_center
    projective_center.ratio_penalty_weight = 0.45
    cfg.projective_center = projective_center

    seed_proposals = cfg.seed_proposals
    seed_proposals.max_seeds = 128
    cfg.seed_proposals = seed_proposals

    proposal = cfg.proposal
    proposal.max_candidates = 64
    cfg.proposal = proposal

    edge_sample = cfg.edge_sample
    edge_sample.n_rays = 56
    cfg.edge_sample = edge_sample

    decode = cfg.decode
    decode.n_radial_rings = 5
    cfg.decode = decode

    marker_spec = cfg.marker_spec
    marker_spec.theta_samples = 120
    cfg.marker_spec = marker_spec

    outer_estimation = cfg.outer_estimation
    outer_estimation.allow_two_hypotheses = not outer_estimation.allow_two_hypotheses
    cfg.outer_estimation = outer_estimation

    ransac_homography = cfg.ransac_homography
    ransac_homography.inlier_threshold = 5.5
    cfg.ransac_homography = ransac_homography

    assert cfg.self_undistort is None
    self_undistort = ringgrid.SelfUndistortConfig()
    self_undistort.min_markers = 9
    cfg.self_undistort = self_undistort

    id_correction = cfg.id_correction
    id_correction.enable = False
    cfg.id_correction = id_correction

    inner_as_outer_recovery = cfg.inner_as_outer_recovery
    inner_as_outer_recovery.enable = False
    cfg.inner_as_outer_recovery = inner_as_outer_recovery

    cfg.dedup_radius = 0.65
    cfg.max_aspect_ratio = 2.4
    cfg.use_global_filter = False

    d = cfg.to_dict()
    adv = d["advanced"]
    # scale and self_undistort stay at the top level; stage tuning nests.
    assert d["scale"]["mode"] == "fixed"
    assert d["scale"]["diameter_min_px"] == pytest.approx(12.0)
    assert d["scale"]["diameter_max_px"] == pytest.approx(96.0)
    assert adv["inner_fit"]["require_inner_fit"] is True
    assert adv["outer_fit"]["size_score_weight"] == pytest.approx(0.22)
    assert adv["completion"]["enable"] is False
    assert adv["projective_center"]["ratio_penalty_weight"] == pytest.approx(0.45)
    assert adv["seed_proposals"]["max_seeds"] == 128
    assert adv["proposal"]["max_candidates"] == 64
    assert adv["edge_sample"]["n_rays"] == 56
    assert adv["decode"]["n_radial_rings"] == 5
    assert adv["marker_spec"]["theta_samples"] == 120
    assert adv["ransac_homography"]["inlier_threshold"] == pytest.approx(5.5)
    assert d["self_undistort"]["min_markers"] == 9
    assert adv["id_correction"]["enable"] is False
    assert adv["inner_as_outer_recovery"]["enable"] is False
    assert adv["dedup_radius"] == pytest.approx(0.65)
    assert adv["max_aspect_ratio"] == pytest.approx(2.4)
    assert adv["use_global_filter"] is False


def test_detect_config_uses_cached_snapshot_and_returns_copies() -> None:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)

    assert cfg._resolved_cache is None

    decode_first = cfg.decode
    cache = cfg._resolved_cache
    assert cache is not None

    decode_second = cfg.decode
    assert cfg._resolved_cache is cache
    assert decode_second.to_dict() == decode_first.to_dict()

    decode_first.n_radial_rings = 99
    assert cfg.decode.n_radial_rings != 99

    snapshot = cfg.to_dict()
    snapshot["advanced"]["decode"]["n_radial_rings"] = 123
    assert cfg.to_dict()["advanced"]["decode"]["n_radial_rings"] != 123
    assert cfg._resolved_cache is cache


def test_decode_config_matches_resolved_dump_surface() -> None:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)

    # The `decode` section nests under `advanced` in the v0.6 config schema.
    assert cfg.decode.to_dict() == cfg.to_dict()["advanced"]["decode"]

    decode = cfg.decode
    decode.n_radial_rings = 4
    cfg.decode = decode

    assert cfg.decode.n_radial_rings == 4
    assert cfg.decode.to_dict() == cfg.to_dict()["advanced"]["decode"]

    roundtrip = ringgrid.DecodeConfig.from_dict(cfg.to_dict()["advanced"]["decode"])
    assert roundtrip.to_dict() == cfg.to_dict()["advanced"]["decode"]


def test_detect_config_to_dict_matches_native_dump_after_mixed_overlays() -> None:
    from ringgrid._ringgrid import DetectConfigCore as NativeDetectConfigCore

    target = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(target)
    native = NativeDetectConfigCore(target._spec_json_str())

    # Stage tuning nests under "advanced" in both the dump and the overlay.
    decode = cfg.decode
    decode.min_decode_contrast = 0.04
    cfg.decode = decode
    native_decode = ringgrid.DecodeConfig.from_dict(
        json.loads(native.dump_json())["advanced"]["decode"]
    )
    native_decode.min_decode_contrast = 0.04
    native.apply_overlay_json(
        json.dumps({"advanced": {"decode": native_decode.to_dict()}})
    )

    completion = cfg.completion
    completion.enable = False
    cfg.completion = completion
    native_completion = ringgrid.CompletionConfig.from_dict(
        json.loads(native.dump_json())["advanced"]["completion"]
    )
    native_completion.enable = False
    native.apply_overlay_json(
        json.dumps({"advanced": {"completion": native_completion.to_dict()}})
    )

    cfg.use_global_filter = False
    native.apply_overlay_json(json.dumps({"advanced": {"use_global_filter": False}}))

    cfg.circle_refinement = ringgrid.CircleRefinementMethod.NONE
    native.apply_overlay_json(json.dumps({"circle_refinement": "None"}))

    assert cfg.to_dict() == json.loads(native.dump_json())


def test_detect_config_scale_refreshes_cache_from_native() -> None:
    from ringgrid._ringgrid import DetectConfigCore as NativeDetectConfigCore

    target = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(target)
    native = NativeDetectConfigCore(target._spec_json_str())

    baseline = cfg.to_dict()
    prior = ringgrid.MarkerScalePrior(diameter_min_px=24.0, diameter_max_px=80.0)
    cfg.scale = ringgrid.FixedScale(prior)
    native.apply_overlay_json(json.dumps({"scale": {"mode": "fixed", **prior.to_dict()}}))

    expected = json.loads(native.dump_json())
    assert cfg._resolved_cache == expected
    assert cfg.to_dict() == expected
    # `proposal` is scale-derived and nests under `advanced`.
    assert cfg.to_dict()["advanced"]["proposal"] != baseline["advanced"]["proposal"]


def test_native_detect_config_overlay_merges_nested_completion_fields() -> None:
    from ringgrid._ringgrid import DetectConfigCore as NativeDetectConfigCore

    target = ringgrid.TargetLayout.default_hex()
    native = NativeDetectConfigCore(target._spec_json_str())

    # The recursive overlay merge reaches arbitrarily nested leaves; stage
    # tuning lives under "advanced" in the v0.6 config schema.
    native.apply_overlay_json(
        json.dumps(
            {
                "advanced": {
                    "completion": {
                        "require_perfect_decode": True,
                        "max_attempts": 17,
                    }
                }
            }
        )
    )
    native.apply_overlay_json(
        json.dumps({"advanced": {"completion": {"enable": False}}})
    )

    resolved = json.loads(native.dump_json())["advanced"]
    assert resolved["completion"]["enable"] is False
    assert resolved["completion"]["require_perfect_decode"] is True
    assert resolved["completion"]["max_attempts"] == 17


def test_readme_detect_config_field_guide_covers_python_surface() -> None:
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    readme = README_PATH.read_text(encoding="utf-8")

    assert "## DetectConfig Field Guide" in readme

    # The v0.6 config schema nests stage tuning under "advanced". Flatten it so
    # each curated section is still verified field-by-field. The full Rust
    # `to_dict()` also exposes leaves with no curated Python property (e.g.
    # `topology_filter_threshold_px`); only the curated surface is checked here.
    resolved = dict(cfg.to_dict())
    advanced = resolved.pop("advanced", {})
    flattened = {**resolved, **advanced}
    for key, section_type in README_SECTION_TYPES.items():
        # `self_undistort` is null until set; every other section is an object.
        assert key in flattened, f"missing config section: {key}"
        section = _markdown_section(readme, f"`{key}`")
        for field in dataclasses.fields(section_type):
            assert f"`{field.name}`" in section

    for scalar in README_SCALAR_NAMES:
        assert scalar in flattened, f"missing config scalar: {scalar}"
        assert f"`cfg.{scalar}`" in readme

    for alias in REMOVED_ALIAS_NAMES:
        assert f"cfg.{alias}" not in readme
        assert not hasattr(cfg, alias)
    assert not hasattr(ringgrid, "ProposalDiagnostics")


def test_detector_constructor_and_classmethods() -> None:
    target = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(target)

    detector = ringgrid.Detector(cfg)
    assert detector.config is cfg
    assert detector.target is cfg.target

    detector_from_target = ringgrid.Detector.from_target(target)
    assert isinstance(detector_from_target, ringgrid.Detector)
    assert detector_from_target.target is target
    assert detector_from_target.config.target is target

    detector_with_config = ringgrid.Detector.with_config(cfg)
    assert detector_with_config.config is cfg

    with pytest.raises(TypeError):
        ringgrid.Detector(target)
    with pytest.raises(TypeError):
        ringgrid.Detector(target, cfg)


def test_detector_refreshes_native_core_after_config_update() -> None:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)
    detector = ringgrid.Detector(cfg)

    before_version = detector._core_config_version
    completion = cfg.completion
    completion.enable = not completion.enable
    cfg.completion = completion
    assert cfg._version > before_version
    assert detector._core_config_version == before_version

    gray = np.zeros((64, 96), dtype=np.uint8)
    result = detector.detect(gray)
    assert isinstance(result, ringgrid.DetectionResult)
    assert detector._core_config_version == cfg._version


def _make_detector() -> ringgrid.Detector:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)
    completion = cfg.completion
    completion.enable = False
    cfg.completion = completion
    cfg.use_global_filter = False
    return ringgrid.Detector(cfg)


def _make_proposal_detector(
    proposal_config: ringgrid.ProposalConfig | None = None,
) -> ringgrid.Detector:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)
    cfg.proposal = ringgrid.ProposalConfig() if proposal_config is None else proposal_config
    return ringgrid.Detector(cfg)


def _sample_image_array() -> np.ndarray:
    import matplotlib.image as mpimg

    image = np.asarray(mpimg.imread(SAMPLE_IMAGE))
    if image.dtype.kind == "f":
        image = np.rint(image * 255.0).astype(np.uint8)
    else:
        image = image.astype(np.uint8, copy=False)
    return image


def _proposal_signature(proposals: list[ringgrid.Proposal]) -> list[tuple[float, float, float]]:
    return [(float(p.x), float(p.y), float(p.score)) for p in proposals]


def test_detect_accepts_grayscale_rgb_rgba_uint8_arrays() -> None:
    detector = _make_detector()

    gray = np.zeros((96, 128), dtype=np.uint8)
    res_gray = detector.detect(gray)
    assert isinstance(res_gray, ringgrid.DetectionResult)

    rgb = np.zeros((96, 128, 3), dtype=np.uint8)
    res_rgb = detector.detect(rgb)
    assert isinstance(res_rgb, ringgrid.DetectionResult)

    rgba = np.zeros((96, 128, 4), dtype=np.uint8)
    res_rgba = detector.detect(rgba)
    assert isinstance(res_rgba, ringgrid.DetectionResult)


def test_detect_rejects_invalid_array_dtype_and_shape() -> None:
    detector = _make_detector()

    bad_dtype = np.zeros((64, 64), dtype=np.float32)
    with pytest.raises(TypeError):
        detector.detect(bad_dtype)

    bad_shape = np.zeros((64, 64, 2), dtype=np.uint8)
    with pytest.raises(TypeError):
        detector.detect(bad_shape)


def test_detect_path_smoke() -> None:
    detector = _make_detector()
    result = detector.detect(SAMPLE_IMAGE)
    assert isinstance(result, ringgrid.DetectionResult)
    assert result.image_size[0] > 0
    assert result.image_size[1] > 0


def test_detect_with_diagnostics_matches_detect_and_is_aligned() -> None:
    detector = _make_detector()

    plain = detector.detect(SAMPLE_IMAGE)
    result, diagnostics = detector.detect_with_diagnostics(SAMPLE_IMAGE)

    assert isinstance(result, ringgrid.DetectionResult)
    assert isinstance(diagnostics, ringgrid.DetectionDiagnostics)

    # detect() and detect_with_diagnostics() agree on the slim result.
    assert len(plain.detected_markers) == len(result.detected_markers)
    assert plain.image_size == result.image_size
    for a, b in zip(plain.detected_markers, result.detected_markers):
        assert a.id == b.id
        assert a.center == b.center
        assert a.confidence == b.confidence

    # Diagnostics markers align 1:1 with detected markers.
    assert len(diagnostics.markers) == len(result.detected_markers)
    for diag in diagnostics.markers:
        assert isinstance(diag, ringgrid.MarkerDiagnostics)
        assert isinstance(diag.fit, ringgrid.FitMetrics)

    # The slim DetectedMarker no longer carries algorithm internals: the
    # relocated fields must not be present on the slim type.
    for marker in result.detected_markers:
        assert not hasattr(marker, "fit")
        assert not hasattr(marker, "decode")
        assert not hasattr(marker, "edge_points_outer")


def test_detect_with_diagnostics_takes_an_optional_mapper() -> None:
    detector = _make_detector()
    image = _sample_image_array()
    h, w = image.shape
    division = ringgrid.DivisionModel(lambda_=0.0, cx=w / 2.0, cy=h / 2.0)

    mapped = detector.detect_with_mapper(image, division)
    result, diagnostics = detector.detect_with_diagnostics(image, division)
    assert result.to_dict() == mapped.to_dict()
    assert len(diagnostics.markers) == len(result.detected_markers)
    with pytest.raises(TypeError):
        detector.detect_with_diagnostics(image, "not a mapper")  # type: ignore[arg-type]


def test_detection_releases_the_gil_and_runs_on_threads() -> None:
    import threading
    import time

    detector = _make_detector()
    image = _sample_image_array()
    expected = detector.detect(image).to_dict()

    # Two threads detect concurrently and agree with the sequential result.
    results: list[dict] = []
    errors: list[BaseException] = []

    def work() -> None:
        try:
            results.append(detector.detect(image).to_dict())
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert results == [expected, expected]

    # Overlap: while one thread is inside the native call, the main thread
    # keeps running Python code. With the GIL held for the call, the main
    # thread stalls for (nearly) all of it: the longest tick-free gap inside
    # the [start, end] window is the call minus at most one GIL switch
    # interval (5 ms). Released, the gaps stay well under a millisecond.
    window: dict[str, float] = {}
    done = threading.Event()

    def native_call() -> None:
        window["start"] = time.perf_counter()
        detector._core.detect_array(image, None)
        window["end"] = time.perf_counter()
        done.set()

    ticks: list[float] = []
    worker = threading.Thread(target=native_call)
    worker.start()
    while not done.is_set():
        ticks.append(time.perf_counter())
    worker.join()
    edges = [window["start"], *(t for t in ticks if window["start"] < t < window["end"])]
    edges.append(window["end"])
    longest_gap = max(b - a for a, b in zip(edges, edges[1:]))
    duration = window["end"] - window["start"]
    assert longest_gap < 0.5 * duration, (longest_gap, duration)


def test_detection_diagnostics_roundtrips() -> None:
    detector = _make_detector()
    _, diagnostics = detector.detect_with_diagnostics(SAMPLE_IMAGE)

    data = diagnostics.to_dict()
    assert "markers" in data

    restored = ringgrid.DetectionDiagnostics.from_dict(data)
    assert restored.to_dict() == data
    assert len(restored.markers) == len(diagnostics.markers)


def test_propose_path_array_and_module_level_parity() -> None:
    proposal_config = ringgrid.ProposalConfig()
    detector = _make_proposal_detector(proposal_config)
    image_array = _sample_image_array()

    path_proposals = detector.propose(SAMPLE_IMAGE)
    array_proposals = detector.propose(image_array)
    module_path_proposals = ringgrid.propose(SAMPLE_IMAGE, config=proposal_config)
    module_array_proposals = ringgrid.propose(image_array, config=proposal_config)

    assert path_proposals
    assert _proposal_signature(array_proposals) == _proposal_signature(path_proposals)
    assert _proposal_signature(module_array_proposals) == _proposal_signature(
        module_path_proposals
    )


def test_propose_with_heatmap_shape_dtype_and_parity() -> None:
    proposal_config = ringgrid.ProposalConfig(max_candidates=64)
    detector = _make_proposal_detector(proposal_config)
    diagnostics = detector.propose_with_heatmap(SAMPLE_IMAGE)
    module_diagnostics = ringgrid.propose_with_heatmap(SAMPLE_IMAGE, config=proposal_config)
    plain = detector.propose(SAMPLE_IMAGE)
    raw_plain = ringgrid.propose(SAMPLE_IMAGE, config=proposal_config)

    assert diagnostics.image_size[0] > 0
    assert diagnostics.image_size[1] > 0
    assert diagnostics.heatmap.shape == (
        diagnostics.image_size[1],
        diagnostics.image_size[0],
    )
    assert diagnostics.heatmap.dtype == np.float32
    assert np.ascontiguousarray(diagnostics.heatmap).flags["C_CONTIGUOUS"]
    assert _proposal_signature(diagnostics.proposals) == _proposal_signature(plain)
    assert _proposal_signature(module_diagnostics.proposals) == _proposal_signature(raw_plain)
    assert np.array_equal(module_diagnostics.heatmap, diagnostics.heatmap)


def test_raw_module_default_matches_explicit_proposal_config() -> None:
    implicit = ringgrid.propose_with_heatmap(SAMPLE_IMAGE)
    explicit = ringgrid.propose_with_heatmap(
        SAMPLE_IMAGE,
        config=ringgrid.ProposalConfig(),
    )

    assert _proposal_signature(implicit.proposals) == _proposal_signature(explicit.proposals)
    assert np.array_equal(implicit.heatmap, explicit.heatmap)


def test_size_aware_module_proposals_match_detector_with_marker_hint() -> None:
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)
    cfg.scale = ringgrid.FixedScale(ringgrid.MarkerScalePrior.from_nominal_diameter_px(32.0))
    detector = ringgrid.Detector(cfg)

    module_proposals = ringgrid.propose(
        SAMPLE_IMAGE,
        target=board,
        marker_diameter=32.0,
    )
    module_diagnostics = ringgrid.propose_with_heatmap(
        SAMPLE_IMAGE,
        target=board,
        marker_diameter=32.0,
    )
    detector_proposals = detector.propose(SAMPLE_IMAGE)
    detector_diagnostics = detector.propose_with_heatmap(SAMPLE_IMAGE)

    assert _proposal_signature(module_proposals) == _proposal_signature(detector_proposals)
    assert _proposal_signature(module_diagnostics.proposals) == _proposal_signature(
        detector_diagnostics.proposals
    )
    assert np.array_equal(module_diagnostics.heatmap, detector_diagnostics.heatmap)


def test_size_aware_module_target_only_matches_detector_defaults() -> None:
    board = ringgrid.TargetLayout.default_hex()
    detector = ringgrid.Detector(ringgrid.DetectConfig(board))

    module_proposals = ringgrid.propose(SAMPLE_IMAGE, target=board)
    module_diagnostics = ringgrid.propose_with_heatmap(SAMPLE_IMAGE, target=board)
    detector_proposals = detector.propose(SAMPLE_IMAGE)
    detector_diagnostics = detector.propose_with_heatmap(SAMPLE_IMAGE)

    assert _proposal_signature(module_proposals) == _proposal_signature(detector_proposals)
    assert _proposal_signature(module_diagnostics.proposals) == _proposal_signature(
        detector_diagnostics.proposals
    )
    assert np.array_equal(module_diagnostics.heatmap, detector_diagnostics.heatmap)


def test_module_proposal_rejects_mixed_raw_and_size_aware_args() -> None:
    with pytest.raises(ValueError, match="config cannot be combined"):
        ringgrid.propose(
            SAMPLE_IMAGE,
            config=ringgrid.ProposalConfig(),
            target=ringgrid.TargetLayout.default_hex(),
            marker_diameter=32.0,
        )


def test_proposal_models_roundtrip_and_plot(tmp_path: Path) -> None:
    detector = _make_proposal_detector(ringgrid.ProposalConfig(max_candidates=32))
    diagnostics = detector.propose_with_heatmap(SAMPLE_IMAGE)
    proposal = diagnostics.proposals[0]
    proposal_roundtrip = ringgrid.Proposal.from_dict(proposal.to_dict())
    assert proposal_roundtrip.to_dict() == proposal.to_dict()

    diagnostics_roundtrip = ringgrid.ProposalResult.from_dict(diagnostics.to_dict())
    assert diagnostics_roundtrip.image_size == diagnostics.image_size
    assert _proposal_signature(diagnostics_roundtrip.proposals) == _proposal_signature(
        diagnostics.proposals
    )
    assert np.array_equal(diagnostics_roundtrip.heatmap, diagnostics.heatmap)

    gt_points = np.asarray([[proposal.x, proposal.y]], dtype=np.float32)
    gt_hits = np.asarray([True], dtype=bool)

    out_plot_1 = tmp_path / "proposal_plot_method.png"
    diagnostics.plot(image=SAMPLE_IMAGE, out=out_plot_1, gt_points=gt_points, gt_hits=gt_hits)
    assert out_plot_1.exists()
    assert out_plot_1.stat().st_size > 0

    out_plot_2 = tmp_path / "proposal_plot_func.png"
    viz.plot_proposal_diagnostics(
        image=SAMPLE_IMAGE,
        diagnostics=diagnostics,
        out=out_plot_2,
        gt_points=gt_points,
        gt_hits=gt_hits,
    )
    assert out_plot_2.exists()
    assert out_plot_2.stat().st_size > 0

    out_plot_3 = tmp_path / "proposal_plot_split.png"
    out_plot_4 = tmp_path / "proposal_plot_split_heatmap.png"
    viz.plot_proposal_diagnostics(
        image=SAMPLE_IMAGE,
        diagnostics=diagnostics,
        out=out_plot_3,
        heatmap_out=out_plot_4,
        gt_points=gt_points,
        gt_hits=gt_hits,
        separate_figures=True,
        show_proposals_on_heatmap=False,
    )
    assert out_plot_3.exists()
    assert out_plot_3.stat().st_size > 0
    assert out_plot_4.exists()
    assert out_plot_4.stat().st_size > 0


def test_detect_with_mapper_camera_and_division() -> None:
    detector = _make_detector()
    gray = np.zeros((96, 128), dtype=np.uint8)

    cam = ringgrid.CameraModel(
        intrinsics=ringgrid.CameraIntrinsics(fx=900.0, fy=900.0, cx=64.0, cy=48.0),
        distortion=ringgrid.RadialTangentialDistortion(k1=-0.1, k2=0.02, p1=0.0, p2=0.0, k3=0.0),
    )
    res_cam = detector.detect_with_mapper(gray, cam)
    assert isinstance(res_cam, ringgrid.DetectionResult)

    division = ringgrid.DivisionModel(lambda_=-1e-7, cx=64.0, cy=48.0)
    res_div = detector.detect_with_mapper(gray, division)
    assert isinstance(res_div, ringgrid.DetectionResult)


def test_scale_tier_and_scale_tiers_roundtrip() -> None:
    tier = ringgrid.ScaleTier(diameter_min_px=12.0, diameter_max_px=48.0)
    assert tier.to_dict() == {"prior": {"diameter_min_px": 12.0, "diameter_max_px": 48.0}}
    assert ringgrid.ScaleTier.from_dict(tier.to_dict()) == tier

    tiers = ringgrid.ScaleTiers(
        tiers=[
            ringgrid.ScaleTier(diameter_min_px=10.0, diameter_max_px=30.0),
            ringgrid.ScaleTier(diameter_min_px=26.0, diameter_max_px=72.0),
        ]
    )
    assert ringgrid.ScaleTiers.from_list(tiers.to_list()) == tiers
    assert not hasattr(ringgrid.ScaleTiers, "to_dict")
    with pytest.raises(TypeError):
        ringgrid.ScaleTiers.from_list({"tiers": []})  # type: ignore[arg-type]

    # The canonical form is the native one: what the presets and a tiers-mode
    # config carry, and what the WebAssembly and C bindings exchange.
    from ringgrid._ringgrid import scale_tiers_two_tier_standard_json

    native = json.loads(scale_tiers_two_tier_standard_json())
    assert ringgrid.ScaleTiers.two_tier_standard().to_list() == native
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    cfg.scale = ringgrid.TiersScale(tiers)
    assert cfg.to_dict()["scale"]["tiers"] == tiers.to_list()


def test_fixed_scale_default_comes_from_the_native_prior() -> None:
    from ringgrid._ringgrid import default_marker_scale_prior_json

    native = json.loads(default_marker_scale_prior_json())
    assert ringgrid.FixedScale().prior.to_dict() == native
    # A fresh config's default scale is the same prior.
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    assert cfg.scale == ringgrid.FixedScale()


def test_scale_modes_round_trip_through_the_native_config() -> None:
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    assert cfg.scale == ringgrid.FixedScale()

    tiers = ringgrid.ScaleTiers.two_tier_standard()
    for mode in (
        ringgrid.FixedScale(ringgrid.MarkerScalePrior(diameter_min_px=20.0, diameter_max_px=48.0)),
        ringgrid.AdaptiveScale(),
        ringgrid.AdaptiveScale(hint_diameter_px=32.0),
        ringgrid.TiersScale(tiers=tiers),
    ):
        cfg.scale = mode
        assert cfg.scale == mode
        assert cfg.to_dict()["scale"] == mode.to_dict()

    assert not hasattr(cfg, "marker_scale")
    with pytest.raises(TypeError):
        cfg.scale = ringgrid.MarkerScalePrior(diameter_min_px=20.0, diameter_max_px=48.0)  # type: ignore[assignment]
    with pytest.raises(TypeError):
        ringgrid.TiersScale(tiers="bad_tiers")  # type: ignore[arg-type]
    for bad_hint in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError):
            ringgrid.AdaptiveScale(hint_diameter_px=bad_hint)


def test_self_undistort_is_off_until_set() -> None:
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    assert cfg.self_undistort is None
    assert cfg.to_dict()["self_undistort"] is None

    cfg.self_undistort = ringgrid.SelfUndistortConfig()
    assert cfg.self_undistort == ringgrid.SelfUndistortConfig()
    assert cfg.to_dict()["self_undistort"] is not None
    cfg.self_undistort = None
    assert cfg.self_undistort is None


def _detect_with_scale(scale: ringgrid.ScaleMode) -> ringgrid.DetectionResult:
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    cfg.scale = scale
    return ringgrid.Detector(cfg).detect(SAMPLE_IMAGE)


def test_detect_runs_every_scale_mode() -> None:
    adaptive = _detect_with_scale(ringgrid.AdaptiveScale())
    assert adaptive.detected_markers
    hinted = _detect_with_scale(ringgrid.AdaptiveScale(hint_diameter_px=32.0))
    assert hinted.detected_markers
    tiers = _detect_with_scale(ringgrid.TiersScale(ringgrid.ScaleTiers.two_tier_standard()))
    assert tiers.detected_markers
    fixed = _detect_with_scale(
        ringgrid.FixedScale(ringgrid.MarkerScalePrior.from_nominal_diameter_px(32.0))
    )
    assert fixed.detected_markers


def test_removed_mode_methods_are_gone() -> None:
    detector = _make_detector()
    for name in (
        "detect_adaptive",
        "detect_adaptive_with_hint",
        "detect_adaptive_with_diagnostics",
        "detect_multiscale",
        "detect_with_mapper_diagnostics",
    ):
        assert not hasattr(detector, name), name


def test_unsupported_mode_combinations_raise() -> None:
    gray = np.zeros((96, 128), dtype=np.uint8)
    division = ringgrid.DivisionModel(lambda_=-1e-7, cx=64.0, cy=48.0)

    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    cfg.scale = ringgrid.AdaptiveScale()
    with pytest.raises(ValueError, match="unsupported detection mode"):
        ringgrid.Detector(cfg).detect_with_mapper(gray, division)
    with pytest.raises(ValueError, match="unsupported detection mode"):
        ringgrid.Detector(cfg).detect_with_diagnostics(gray, division)

    for scale in (
        ringgrid.AdaptiveScale(),
        ringgrid.TiersScale(ringgrid.ScaleTiers.two_tier_standard()),
    ):
        cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
        cfg.self_undistort = ringgrid.SelfUndistortConfig()
        cfg.scale = scale
        with pytest.raises(ValueError, match="unsupported detection mode"):
            ringgrid.Detector(cfg).detect(gray)

    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    cfg.self_undistort = ringgrid.SelfUndistortConfig()
    with pytest.raises(ValueError):
        ringgrid.Detector(cfg).detect_with_mapper(gray, division)


def test_scale_modes_smoke_array_and_path() -> None:
    gray = np.zeros((96, 128), dtype=np.uint8)
    for scale in (
        ringgrid.AdaptiveScale(),
        ringgrid.AdaptiveScale(hint_diameter_px=32.0),
        ringgrid.TiersScale(ringgrid.ScaleTiers.four_tier_wide()),
        ringgrid.TiersScale(
            ringgrid.ScaleTiers(
                tiers=[
                    ringgrid.ScaleTier(diameter_min_px=12.0, diameter_max_px=40.0),
                    ringgrid.ScaleTier(diameter_min_px=36.0, diameter_max_px=90.0),
                ]
            )
        ),
    ):
        cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
        cfg.scale = scale
        detector = ringgrid.Detector(cfg)
        assert isinstance(detector.detect(gray), ringgrid.DetectionResult)
        assert isinstance(detector.detect(SAMPLE_IMAGE), ringgrid.DetectionResult)


def test_scale_tier_validation() -> None:
    with pytest.raises(ValueError):
        ringgrid.ScaleTier(diameter_min_px=0.0, diameter_max_px=40.0)

    with pytest.raises(ValueError):
        ringgrid.ScaleTiers(tiers=[])

    with pytest.raises(TypeError):
        ringgrid.ScaleTiers(tiers=[{"diameter_min_px": 12.0, "diameter_max_px": 40.0}])


def test_adaptive_tiers_helper_smoke_and_validation() -> None:
    detector = _make_detector()
    gray = np.zeros((96, 128), dtype=np.uint8)

    tiers_auto = detector.adaptive_tiers(gray)
    assert isinstance(tiers_auto, ringgrid.ScaleTiers)
    assert len(tiers_auto.tiers) > 0

    tiers_hint = detector.adaptive_tiers(gray, 32.0)
    assert isinstance(tiers_hint, ringgrid.ScaleTiers)
    assert len(tiers_hint.tiers) == 2
    # The tiers plug straight into the config's tiers mode.
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    cfg.scale = ringgrid.TiersScale(tiers_hint)
    assert cfg.scale == ringgrid.TiersScale(tiers_hint)

    for bad_value in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError):
            detector.adaptive_tiers(gray, bad_value)


def test_detection_result_roundtrips() -> None:
    detector = _make_detector()
    gray = np.zeros((80, 120), dtype=np.uint8)
    result = detector.detect(gray)

    data = result.to_dict()
    assert "detected_markers" in data
    assert "center_frame" not in data
    assert "homography_frame" in data

    result2 = ringgrid.DetectionResult.from_dict(data)
    assert result2.to_dict() == data

    json_text = result.to_json()
    assert isinstance(json_text, str)
    parsed = json.loads(json_text)
    assert parsed["image_size"] == data["image_size"]

    result3 = ringgrid.DetectionResult.from_json(json_text)
    assert result3.to_dict() == data


def test_detection_result_to_json_path_and_plot(tmp_path: Path) -> None:
    detector = _make_detector()
    gray = np.zeros((100, 140), dtype=np.uint8)
    result = detector.detect(gray)

    out_json = tmp_path / "det.json"
    saved = result.to_json(out_json)
    assert saved is None
    assert out_json.exists()

    loaded = ringgrid.DetectionResult.from_json(out_json)
    assert loaded.to_dict() == result.to_dict()

    out_plot_1 = tmp_path / "plot_method.png"
    result.plot(image=gray, out=out_plot_1)
    assert out_plot_1.exists()
    assert out_plot_1.stat().st_size > 0

    out_plot_2 = tmp_path / "plot_func.png"
    viz.plot_detection(image=gray, detection=result, out=out_plot_2)
    assert out_plot_2.exists()
    assert out_plot_2.stat().st_size > 0


def test_config_none_values_reset_previous_explicit_settings() -> None:
    # Overlays merge rather than replace, so config Options whose None is
    # meaningful (auto / unlimited) must serialize as explicit JSON null —
    # omitting the key would keep the stale explicit value forever
    # (codex review on #55).
    board = ringgrid.TargetLayout.default_hex()
    cfg = ringgrid.DetectConfig(board)

    pc = cfg.projective_center
    pc.max_correction_shift_px = 7.5
    cfg.projective_center = pc
    assert cfg.to_dict()["advanced"]["projective_center"]["max_correction_shift_px"] == 7.5

    cfg.projective_center = ringgrid.ProjectiveCenterConfig()
    assert (
        cfg.to_dict()["advanced"]["projective_center"]["max_correction_shift_px"] is None
    ), "assigning a fresh section must reset the shift gate to auto"

    completion = cfg.completion
    completion.max_attempts = 5
    cfg.completion = completion
    assert cfg.to_dict()["advanced"]["completion"]["max_attempts"] == 5
    completion.max_attempts = None
    cfg.completion = completion
    assert cfg.to_dict()["advanced"]["completion"]["max_attempts"] is None

    seeds = cfg.seed_proposals
    seeds.max_seeds = None
    cfg.seed_proposals = seeds
    assert cfg.to_dict()["advanced"]["seed_proposals"]["max_seeds"] is None


def test_render_artifacts_returns_every_format() -> None:
    target = ringgrid.TargetLayout.coded_hex(8.0, 5, 5, 4.8, 3.2, 1.152)
    art = target.render_artifacts()

    assert isinstance(art, ringgrid.TargetArtifacts)
    assert art.json_text.endswith("\n")
    assert "ringgrid.target.v6" in art.json_text
    assert art.svg_text.startswith("<?xml")
    assert art.png_bytes[:4] == b"\x89PNG"
    assert art.dxf_text.endswith("\nEOF\n")


def test_render_artifacts_honours_page_options() -> None:
    target = ringgrid.TargetLayout.coded_hex(8.0, 5, 5, 4.8, 3.2, 1.152)
    options = {"page": {"size": {"kind": "a4"}, "orientation": "landscape"}}

    width_mm, height_mm = target.page_size_mm(options)
    assert width_mm == pytest.approx(297.0)
    assert height_mm == pytest.approx(210.0)

    svg = target.render_artifacts(options).svg_text
    assert 'width="297mm"' in svg
    assert 'height="210mm"' in svg


def test_page_size_defaults_to_a_square_fitted_page() -> None:
    width_mm, height_mm = ringgrid.TargetLayout.rect_24x24().page_size_mm(
        {"page": {"margin_mm": 5.0}}
    )
    assert width_mm == pytest.approx(351.2, abs=1e-3)
    assert height_mm == pytest.approx(width_mm)


def test_a_target_too_large_for_the_page_raises_value_error() -> None:
    with pytest.raises(ValueError, match="printable area"):
        ringgrid.TargetLayout.rect_24x24().render_artifacts(
            {"page": {"size": {"kind": "a4"}}}
        )


def test_invalid_render_options_raise_value_error() -> None:
    with pytest.raises(ValueError, match="invalid render options"):
        ringgrid.TargetLayout.rect_24x24().render_artifacts({"nonsense": True})


def test_coded_constructors_take_a_code_period() -> None:
    full = ringgrid.TargetLayout.coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152)
    sparse = ringgrid.TargetLayout.coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152, code_period=2)
    assert isinstance(sparse.coding, ringgrid.Coded16)
    assert sparse.coding.code_period == 2
    assert sparse.lattice == full.lattice
    assert full.with_code_period(2) == sparse
    assert full.coding.code_period == 1  # with_code_period returns a new layout

    hex_sparse = ringgrid.TargetLayout.coded_hex(8.0, 5, 5, 4.8, 3.2, 1.152, code_period=2)
    assert hex_sparse.coding.code_period == 2
    assert ringgrid.TargetLayout.from_json(hex_sparse.to_spec_json()) == hex_sparse
    assert hex_sparse.with_code_period(1).coding.code_period == 1

    # The period applies before validation: a board too large to code fully
    # builds sparse.
    with pytest.raises(ValueError, match="1600 coded cells"):
        ringgrid.TargetLayout.coded_rect(14.0, 40, 40, 4.8, 3.2, 1.152)
    big = ringgrid.TargetLayout.coded_rect(14.0, 40, 40, 4.8, 3.2, 1.152, code_period=2)
    assert big.coding.code_period == 2
    assert big.name == full.name.replace("_r20_c20_", "_r40_c40_")

    with pytest.raises(ValueError):
        ringgrid.TargetLayout.coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152, code_period=0)
    with pytest.raises(ValueError):
        full.with_code_period(0)
    with pytest.raises(ValueError, match="plain"):
        ringgrid.TargetLayout.plain_rect(14.0, 20, 20, 4.8, 3.2).with_code_period(2)

    # A sparse target detects like any other: build a detector from it.
    assert isinstance(ringgrid.Detector(ringgrid.DetectConfig(sparse)), ringgrid.Detector)


def test_extended_codebook_profile_round_trips_through_the_target_spec() -> None:
    spec = ringgrid.TargetLayout.coded_hex(8.0, 5, 5, 4.8, 3.2, 1.152).to_dict()
    spec["coding"]["codebook_profile"] = "extended"
    target = ringgrid.TargetLayout.from_dict(spec)

    assert target.coding.codebook_profile == "extended"
    assert '"codebook_profile": "extended"' in target.to_spec_json()
    # Baseline targets keep their exact JSON: the field is omitted.
    plain_spec = ringgrid.TargetLayout.coded_hex(8.0, 5, 5, 4.8, 3.2, 1.152).to_spec_json()
    assert "codebook_profile" not in plain_spec


def test_code_period_round_trips_and_is_checked_against_coded_cells() -> None:
    base = ringgrid.TargetLayout.coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152).to_dict()
    base["lattice"]["rows"] = base["lattice"]["cols"] = 60

    # 60 x 60 at k = 3 codes 20 x 20 = 400 cells: within the 893-word table.
    base["coding"]["code_period"] = 3
    target = ringgrid.TargetLayout.from_json(json.dumps(base))
    assert isinstance(target.coding, ringgrid.Coded16)
    assert target.coding.code_period == 3
    assert '"code_period": 3' in target.to_spec_json()
    assert ringgrid.TargetLayout.from_json(target.to_spec_json()).coding.code_period == 3

    # k = 2 codes 30 x 30 = 900 cells: over capacity.
    base["coding"]["code_period"] = 2
    with pytest.raises(ValueError, match="900 coded cells"):
        ringgrid.TargetLayout.from_json(json.dumps(base))

    # The default period is omitted, so existing targets keep their exact JSON.
    full = ringgrid.TargetLayout.coded_hex(8.0, 5, 5, 4.8, 3.2, 1.152)
    assert full.coding.code_period == 1
    assert "code_period" not in full.to_spec_json()


def test_photometric_config_roundtrips_through_detect_config() -> None:
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    defaults = cfg.photometric
    assert defaults.saturation_level == 250
    assert defaults.max_iterations == 30
    assert defaults.estimate_print_radii is True
    assert defaults.max_correction_shift_px is None

    cfg.photometric = ringgrid.PhotometricConfig(
        saturation_level=240,
        max_iterations=12,
        estimate_print_radii=False,
        max_correction_shift_px=3.5,
    )
    section = cfg.to_dict()["advanced"]["photometric"]
    assert section["saturation_level"] == 240
    assert section["max_iterations"] == 12
    assert section["estimate_print_radii"] is False
    assert section["max_correction_shift_px"] == pytest.approx(3.5)
    assert cfg.photometric.max_correction_shift_px == pytest.approx(3.5)

    cfg.photometric = ringgrid.PhotometricConfig()
    assert cfg.to_dict()["advanced"]["photometric"]["max_correction_shift_px"] is None

    cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC
    assert cfg.circle_refinement == ringgrid.CircleRefinementMethod.PHOTOMETRIC
    assert cfg.to_dict()["circle_refinement"] == "Photometric"

    with pytest.raises(TypeError):
        cfg.photometric = ringgrid.ProjectiveCenterConfig()  # type: ignore[assignment]


def test_detect_with_photometric_refinement_reports_center_source() -> None:
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC
    detector = ringgrid.Detector(cfg)
    adaptive_cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    adaptive_cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC
    adaptive_cfg.scale = ringgrid.AdaptiveScale()

    allowed = {"outer_ellipse", "projective_center", "photometric"}
    for result, diagnostics in (
        detector.detect_with_diagnostics(SAMPLE_IMAGE),
        ringgrid.Detector(adaptive_cfg).detect_with_diagnostics(SAMPLE_IMAGE),
    ):
        assert len(diagnostics.markers) == len(result.detected_markers)
        for marker, diag in zip(result.detected_markers, diagnostics.markers):
            assert marker.center_source.kind in allowed
            # A requested refinement reports a status on every marker.
            assert diag.photometric is not None
            if marker.center_source.kind == "photometric":
                p = marker.photometric
                assert p is not None
                cov = p.cov
                assert len(cov) == 2 and all(len(r) == 2 for r in cov)
                assert cov[0][0] > 0.0 and cov[1][1] > 0.0
                assert marker.center_error_cov() == p.error_cov()
                assert diag.photometric is not None
                assert diag.photometric.status == "accepted"
                assert p.blur.sigma_px > 0.0
                assert len(p.blur.anisotropy) == 2
                assert len(p.blur.cov) == 3 and all(len(r) == 3 for r in p.blur.cov)
                assert p.blur.cov[0][0] > 0.0
            else:
                assert marker.photometric is None
                assert marker.center_error_cov() is None
        restored = ringgrid.DetectionResult.from_dict(result.to_dict())
        assert [m.center_source for m in restored.detected_markers] == [
            m.center_source for m in result.detected_markers
        ]
        assert [m.photometric for m in restored.detected_markers] == [
            m.photometric for m in result.detected_markers
        ]


def test_board_frame_carries_its_completeness() -> None:
    result = _make_detector().detect(SAMPLE_IMAGE)
    frame = result.board_frame
    assert isinstance(frame, ringgrid.BoardFrame)
    assert frame.kind == "absolute" and frame.origin_resolved
    n_labeled = sum(m.grid_coord is not None for m in result.detected_markers)
    assert frame.complete == (n_labeled >= 203)  # default_hex has 203 cells
    assert all(
        isinstance(m.grid_coord, ringgrid.GridCoord)
        for m in result.detected_markers
        if m.grid_coord is not None
    )
    data = result.to_dict()
    assert data["board_frame"] == {"kind": "absolute", "complete": frame.complete}
    assert "board_complete" not in data
    assert ringgrid.DetectionResult.from_dict(data).board_frame == frame


def test_photometric_diagnostics_parse_and_tolerate_absent_fields() -> None:
    _, real = _make_detector().detect_with_diagnostics(SAMPLE_IMAGE)
    fit = real.markers[0].fit.to_dict()
    base = ringgrid.DetectedMarker.from_dict({"confidence": 0.9, "center": [1.0, 2.0]})
    assert base.center_source == ringgrid.CenterSource("outer_ellipse")
    assert base.photometric is None
    assert base.center_error_cov() is None
    assert base.to_dict()["center_source"] == {"kind": "outer_ellipse"}
    projective = ringgrid.DetectedMarker.from_dict(
        {"confidence": 0.9, "center": [1.0, 2.0], "center_source": {"kind": "projective_center"}}
    )
    assert projective.center_source.kind == "projective_center"
    assert projective.photometric is None
    with pytest.raises(ValueError):
        ringgrid.CenterSource("photometric")

    marker = ringgrid.DetectedMarker.from_dict(
        {
            "confidence": 0.9,
            "center": [1.0, 2.0],
            "grid_coord": [-3, 7],
            "center_source": {
                "kind": "photometric",
                "cov": [[0.01, 0.0], [0.0, 0.02]],
                "systematic_px": [0.1, 0.0],
                "blur": {
                    "sigma_px": 1.4,
                    "anisotropy": [0.1, -0.05],
                    "cov": [[1e-4, 0.0, 0.0], [0.0, 1e-3, 0.0], [0.0, 0.0, 1e-3]],
                },
            },
        }
    )
    assert marker.grid_coord == ringgrid.GridCoord(u=-3, v=7)
    assert marker.to_dict()["grid_coord"] == [-3, 7]
    p = marker.photometric
    assert p is not None and p.cov == [[0.01, 0.0], [0.0, 0.02]]
    assert p.blur.sigma_px == pytest.approx(1.4)
    assert p.blur.anisotropy == [0.1, -0.05]
    total = marker.center_error_cov()
    assert total is not None
    assert [v for row in total for v in row] == pytest.approx([0.02, 0.0, 0.0, 0.02])
    assert ringgrid.DetectedMarker.from_dict(marker.to_dict()) == marker
    source = marker.to_dict()["center_source"]
    assert source["kind"] == "photometric" and source["systematic_px"] == [0.1, 0.0]
    assert "photometric" not in marker.to_dict()

    metrics = ringgrid.PhotometricMetrics.from_dict(
        {
            "status": "accepted",
            "contrast": 120.0,
            "residual_sigma": 2.5,
            "n_pixels": 900,
            "masked_fraction": 0.02,
            "center_shift_px": 0.3,
        }
    )
    assert metrics.status == "accepted"
    assert metrics.contrast == pytest.approx(120.0)
    assert ringgrid.PhotometricMetrics.from_dict(metrics.to_dict()) == metrics
    rejected = ringgrid.PhotometricMetrics.from_dict({"status": "no_board_position"})
    assert rejected.contrast is None
    assert rejected.center_shift_px is None
    assert "contrast" not in rejected.to_dict()

    assert ringgrid.MarkerDiagnostics.from_dict({"fit": fit}).photometric is None
    diag = ringgrid.MarkerDiagnostics.from_dict(
        {"fit": fit, "photometric": metrics.to_dict()}
    )
    assert diag.photometric == metrics
    assert diag.to_dict()["photometric"]["status"] == "accepted"

    dd = ringgrid.DetectionDiagnostics.from_dict(
        {"markers": [], "photometric_print_radii_mm": [1.0, 2.0, 3.0, 4.0]}
    )
    assert dd.photometric_print_radii_mm == [1.0, 2.0, 3.0, 4.0]
    assert ringgrid.DetectionDiagnostics.from_dict({"markers": []}).photometric_print_radii_mm is None


def test_derived_config_fields_cannot_be_set() -> None:
    cfg = ringgrid.DetectConfig(ringgrid.TargetLayout.default_hex())
    derived_ratio = cfg.decode.code_band_ratio
    derived_r_min = cfg.proposal.r_min
    # Derived fields are output-only: a value set on them is ignored and the
    # field derived again from the target and scale.
    decode = cfg.decode
    decode.code_band_ratio = 0.5
    cfg.decode = decode
    assert cfg.decode.code_band_ratio == pytest.approx(derived_ratio)
    proposal = cfg.proposal
    proposal.r_min = derived_r_min + 1.0
    proposal.max_candidates = 32
    cfg.proposal = proposal
    assert cfg.proposal.r_min == pytest.approx(derived_r_min)
    assert cfg.proposal.max_candidates == 32
