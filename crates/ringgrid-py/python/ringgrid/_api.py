"""Public Python API for the ringgrid detector.

This module exposes a native detector backed by Rust (`PyO3` extension) and a
typed Python surface that feels idiomatic in notebooks and applications.

Typical flow:
1. Build/load a :class:`TargetLayout`.
2. Construct :class:`DetectConfig` and :class:`Detector`.
3. Call :meth:`Detector.detect` / :meth:`Detector.detect_adaptive` /
   :meth:`Detector.detect_multiscale`.
4. Consume :class:`DetectionResult` in memory, JSON, or via plotting.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, ClassVar, Mapping, NamedTuple
import warnings

import numpy as np

from ._ringgrid import (
    DetectConfigCore as _DetectConfigCore,
    DetectorCore as _DetectorCore,
    canonical_target_spec_json as _canonical_target_spec_json,
    coded_hex_target_json as _coded_hex_target_json,
    coded_rect_target_json as _coded_rect_target_json,
    plain_hex_target_json as _plain_hex_target_json,
    plain_rect_target_json as _plain_rect_target_json,
    target_fiducial_dots_mm as _target_fiducial_dots_mm,
    target_preset_json as _target_preset_json,
    package_version as _package_version,
    proposal_result_payload_array as _proposal_result_payload_array,
    proposal_result_payload_path as _proposal_result_payload_path,
    proposal_result_with_scale_payload_array as _proposal_result_with_scale_payload_array,
    proposal_result_with_scale_payload_path as _proposal_result_with_scale_payload_path,
    proposal_json_array as _proposal_json_array,
    proposal_json_path as _proposal_json_path,
    proposal_with_scale_json_array as _proposal_with_scale_json_array,
    proposal_with_scale_json_path as _proposal_with_scale_json_path,
    render_fitted_screen_target as _render_fitted_screen_target,
    render_target_bundle as _render_target_bundle,
    scale_tiers_four_tier_wide_json as _scale_tiers_four_tier_wide_json,
    scale_tiers_two_tier_standard_json as _scale_tiers_two_tier_standard_json,
    target_page_size_mm as _target_page_size_mm,
    write_target_dxf as _write_target_dxf,
    write_target_png as _write_target_png,
    write_target_svg as _write_target_svg,
)


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _coerce_path(path: str | Path) -> str:
    return str(Path(path))


def _require_finite_positive_float(value: Any, *, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be finite and > 0")
    return parsed


def _json_loads_path_or_text(path_or_json: str | Path) -> dict[str, Any]:
    if isinstance(path_or_json, Path):
        return json.loads(path_or_json.read_text(encoding="utf-8"))

    text = str(path_or_json)
    if text.lstrip().startswith("{"):
        return json.loads(text)

    path = Path(text)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    return json.loads(text)


def _coerce_target_layout(value: "TargetLayout | str | Path") -> "TargetLayout":
    if isinstance(value, TargetLayout):
        return value
    if isinstance(value, (str, Path)):
        return TargetLayout.from_json(value)
    raise TypeError("target must be TargetLayout, str, or Path")


def _proposal_result_from_payload(
    result_json: str,
    accumulator: np.ndarray,
) -> "ProposalResult":
    payload = _require_mapping(json.loads(result_json), name="result")
    payload = dict(payload)
    payload["heatmap"] = np.ascontiguousarray(np.asarray(accumulator, dtype=np.float32))
    return ProposalResult.from_dict(payload)


class DetectionFrame(str, Enum):
    """Coordinate frame used in detection outputs."""

    IMAGE = "image"
    WORKING = "working"


class CircleRefinementMethod(str, Enum):
    """Center refinement method used after local fits."""

    NONE = "none"
    PROJECTIVE_CENTER = "projective_center"
    PHOTOMETRIC = "photometric"


@dataclass(slots=True)
class HexGeometry:
    """Hex-lattice geometry (`ringgrid.target.v6` ``lattice.kind == "hex"``).

    Axial rows alternate between ``long_row_cols`` and ``long_row_cols - 1``
    markers at ``pitch_mm`` axial spacing.
    """

    rows: int
    long_row_cols: int
    pitch_mm: float
    kind: ClassVar[str] = "hex"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HexGeometry":
        data = _require_mapping(data, name="lattice")
        return cls(
            rows=int(data["rows"]),
            long_row_cols=int(data["long_row_cols"]),
            pitch_mm=float(data["pitch_mm"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "rows": int(self.rows),
            "long_row_cols": int(self.long_row_cols),
            "pitch_mm": float(self.pitch_mm),
        }


@dataclass(slots=True)
class RectGeometry:
    """Rectangular-lattice geometry (`ringgrid.target.v6` ``lattice.kind == "rect"``).

    A ``rows × cols`` grid of markers at uniform ``pitch_mm`` center spacing.
    """

    rows: int
    cols: int
    pitch_mm: float
    kind: ClassVar[str] = "rect"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RectGeometry":
        data = _require_mapping(data, name="lattice")
        return cls(
            rows=int(data["rows"]),
            cols=int(data["cols"]),
            pitch_mm=float(data["pitch_mm"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "rows": int(self.rows),
            "cols": int(self.cols),
            "pitch_mm": float(self.pitch_mm),
        }


#: Lattice arrangement of marker cells (tagged by ``kind`` in v6 JSON).
LatticeGeometry = HexGeometry | RectGeometry


def _lattice_from_dict(data: Mapping[str, Any]) -> LatticeGeometry:
    data = _require_mapping(data, name="lattice")
    kind = str(data.get("kind"))
    if kind == HexGeometry.kind:
        return HexGeometry.from_dict(data)
    if kind == RectGeometry.kind:
        return RectGeometry.from_dict(data)
    raise ValueError(f"unknown lattice kind: {kind!r}")


@dataclass(slots=True)
class RingGeometry:
    """Ring radii shared by every marker on the target, in millimeters."""

    outer_radius_mm: float
    inner_radius_mm: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RingGeometry":
        data = _require_mapping(data, name="marker")
        return cls(
            outer_radius_mm=float(data["outer_radius_mm"]),
            inner_radius_mm=float(data["inner_radius_mm"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "outer_radius_mm": float(self.outer_radius_mm),
            "inner_radius_mm": float(self.inner_radius_mm),
        }


@dataclass(slots=True)
class Coded16:
    """16-sector coded ring style (`ringgrid.target.v6` ``coding.kind == "coded16"``).

    ``code_period`` (``k``, at least 1) selects which cells carry a code: a
    cell is coded when both lattice coordinates differ from the first
    generated cell's by multiples of ``k``. ``1`` (the default) codes every
    cell; above 1 the remaining cells are plain rings with the coded marker's
    footprint (the gap between the rings inked in), and the codebook bounds
    only the coded cells.

    ``id_assignment[i]`` is the codebook ID for the i-th coded cell in
    generation order; ``None`` assigns IDs sequentially (0, 1, 2, ...).

    ``codebook_profile`` names the embedded codeword table the markers are drawn
    from — ``"base"`` (893 words) or ``"extended"`` (2180, at a weaker minimum
    cyclic Hamming distance). It is a property of the printed target: rendering
    draws from it and detection decodes against it, so the two cannot drift.
    """

    ring_width_mm: float
    id_assignment: list[int] | None = None
    codebook_profile: str = "base"
    code_period: int = 1
    kind: ClassVar[str] = "coded16"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Coded16":
        data = _require_mapping(data, name="coding")
        assignment = data.get("id_assignment")
        return cls(
            ring_width_mm=float(data["ring_width_mm"]),
            id_assignment=None if assignment is None else [int(v) for v in assignment],
            codebook_profile=str(data.get("codebook_profile", "base")),
            code_period=int(data.get("code_period", 1)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "ring_width_mm": float(self.ring_width_mm),
        }
        if self.id_assignment is not None:
            out["id_assignment"] = [int(v) for v in self.id_assignment]
        # Omitted when baseline, matching the Rust spec writer, so targets
        # predating this field keep their exact JSON.
        if self.codebook_profile != "base":
            out["codebook_profile"] = self.codebook_profile
        if self.code_period != 1:
            out["code_period"] = int(self.code_period)
        return out


@dataclass(slots=True)
class Plain:
    """Plain uncoded annulus style (`ringgrid.target.v6` ``coding.kind == "plain"``).

    Markers carry no identity and are labeled by lattice position instead.
    """

    kind: ClassVar[str] = "plain"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Plain":
        _require_mapping(data, name="coding")
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}


#: Marker coding style (tagged by ``kind`` in v6 JSON).
MarkerCoding = Coded16 | Plain


def _coding_from_dict(data: Mapping[str, Any]) -> MarkerCoding:
    data = _require_mapping(data, name="coding")
    kind = str(data.get("kind"))
    if kind == Coded16.kind:
        return Coded16.from_dict(data)
    if kind == Plain.kind:
        return Plain.from_dict(data)
    raise ValueError(f"unknown coding kind: {kind!r}")


@dataclass(slots=True)
class OriginFiducials:
    """Filled circular dots that anchor the target origin and orientation.

    Only the dot **size** is stored: positions are derived from the lattice as
    an L of three gaps around cell ``(0, 0)``, so they track the geometry
    instead of going stale when the board's dimensions change. Prefer
    :meth:`TargetLayout.plain_rect` / :meth:`TargetLayout.plain_hex` with
    ``dots=True``, which derives the size too.
    """

    dot_radius_mm: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OriginFiducials":
        data = _require_mapping(data, name="fiducials")
        return cls(dot_radius_mm=float(data["dot_radius_mm"]))

    def to_dict(self) -> dict[str, Any]:
        return {"dot_radius_mm": float(self.dot_radius_mm)}


@dataclass(slots=True)
class TargetLayout:
    """Compositional calibration target: lattice × ring × coding × fiducials.

    The typed Python mirror of the Rust `ringgrid.target.v6` model. It composes
    four orthogonal aspects:

    - :data:`LatticeGeometry` (:class:`HexGeometry` | :class:`RectGeometry`) —
      how marker cells are arranged;
    - :class:`RingGeometry` — the ring radii shared by every marker;
    - :data:`MarkerCoding` (:class:`Coded16` | :class:`Plain`) — whether markers
      encode a 16-sector identity or are plain annuli;
    - :class:`OriginFiducials` — optional origin dots (size only; positions are
      derived from the lattice).

    Every row of the target matrix has a one-call constructor —
    :meth:`coded_hex`, :meth:`coded_rect`, :meth:`plain_hex`, :meth:`plain_rect`
    (the last two take ``dots=`` to place origin fiducials). Presets
    (:meth:`default_hex`, :meth:`rect_24x24`), :meth:`from_json`, and
    :meth:`from_dict` are the other entry points; :meth:`to_dict` /
    :meth:`from_dict` round-trip the v6 schema verbatim. Pass a `TargetLayout`
    straight to :class:`DetectConfig` or :class:`Detector`.
    """

    name: str
    lattice: LatticeGeometry
    marker: RingGeometry
    coding: MarkerCoding
    fiducials: OriginFiducials | None = None
    schema: ClassVar[str] = "ringgrid.target.v6"

    @classmethod
    def default_hex(cls) -> "TargetLayout":
        """The classic 15-row hex lattice of coded rings (203 markers, 200 mm)."""
        return cls.from_dict(json.loads(_target_preset_json("default_hex")))

    @classmethod
    def rect_24x24(cls) -> "TargetLayout":
        """The 24×24 plain rect target: plain rings with origin dots."""
        return cls.from_dict(json.loads(_target_preset_json("rect_24x24")))

    @classmethod
    def coded_hex(
        cls,
        pitch_mm: float,
        rows: int,
        long_row_cols: int,
        outer_radius_mm: float,
        inner_radius_mm: float,
        ring_width_mm: float,
    ) -> "TargetLayout":
        """Build a 16-sector coded hex target from direct geometry arguments.

        Uses the deterministic geometry-derived name the Rust preset assigns.
        Raises :class:`ValueError` if the geometry is invalid.
        """
        spec_json = _coded_hex_target_json(
            float(pitch_mm),
            int(rows),
            int(long_row_cols),
            float(outer_radius_mm),
            float(inner_radius_mm),
            float(ring_width_mm),
        )
        return cls.from_dict(json.loads(spec_json))

    @classmethod
    def coded_rect(
        cls,
        pitch_mm: float,
        rows: int,
        cols: int,
        outer_radius_mm: float,
        inner_radius_mm: float,
        ring_width_mm: float,
    ) -> "TargetLayout":
        """Build a 16-sector coded rect target from direct geometry arguments.

        The rect counterpart of :meth:`coded_hex`. Coded targets never carry
        origin dots — decoded IDs anchor the board directly.
        Raises :class:`ValueError` if the geometry is invalid.
        """
        spec_json = _coded_rect_target_json(
            float(pitch_mm),
            int(rows),
            int(cols),
            float(outer_radius_mm),
            float(inner_radius_mm),
            float(ring_width_mm),
        )
        return cls.from_dict(json.loads(spec_json))

    @classmethod
    def plain_hex(
        cls,
        pitch_mm: float,
        rows: int,
        long_row_cols: int,
        outer_radius_mm: float,
        inner_radius_mm: float,
        *,
        dots: bool = True,
    ) -> "TargetLayout":
        """Build a plain (uncoded) hex target from direct geometry arguments.

        With ``dots=True`` the native library places a rotation-asymmetric
        origin-dot triad in the lattice gaps near the board center, so detection
        resolves an absolute board frame. With ``dots=False`` the board is
        labeled only up to its lattice symmetry and success is gated on the
        complete board being detected.

        Raises :class:`ValueError` if the geometry is invalid or the markers are
        packed too tightly to leave room for a dot.
        """
        spec_json = _plain_hex_target_json(
            float(pitch_mm),
            int(rows),
            int(long_row_cols),
            float(outer_radius_mm),
            float(inner_radius_mm),
            bool(dots),
        )
        return cls.from_dict(json.loads(spec_json))

    @classmethod
    def plain_rect(
        cls,
        pitch_mm: float,
        rows: int,
        cols: int,
        outer_radius_mm: float,
        inner_radius_mm: float,
        *,
        dots: bool = True,
    ) -> "TargetLayout":
        """Build a plain (uncoded) rect target from direct geometry arguments.

        The rect counterpart of :meth:`plain_hex`; see there for how ``dots``
        anchors the board.

        >>> target = TargetLayout.plain_rect(14.0, 24, 24, 5.6, 2.8, dots=True)
        >>> target.fiducials.dot_radius_mm
        1.4
        """
        spec_json = _plain_rect_target_json(
            float(pitch_mm),
            int(rows),
            int(cols),
            float(outer_radius_mm),
            float(inner_radius_mm),
            bool(dots),
        )
        return cls.from_dict(json.loads(spec_json))

    @classmethod
    def from_json(cls, path_or_json: str | Path) -> "TargetLayout":
        """Load from ``ringgrid.target.v6`` JSON text or a file path.

        Validates through the native loader, so malformed geometry raises
        :class:`ValueError` with the Rust error message.
        """
        raw = _json_loads_path_or_text(path_or_json)
        canonical = _canonical_target_spec_json(json.dumps(raw))
        return cls.from_dict(json.loads(canonical))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetLayout":
        """Construct from a `ringgrid.target.v6` mapping (as :meth:`to_dict` emits)."""
        data = _require_mapping(data, name="data")
        fiducials = data.get("fiducials")
        return cls(
            name=str(data["name"]),
            lattice=_lattice_from_dict(data["lattice"]),
            marker=RingGeometry.from_dict(data["marker"]),
            coding=_coding_from_dict(data["coding"]),
            fiducials=None if fiducials is None else OriginFiducials.from_dict(fiducials),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a canonical `ringgrid.target.v6` mapping."""
        out: dict[str, Any] = {
            "schema": self.schema,
            "name": str(self.name),
            "lattice": self.lattice.to_dict(),
            "marker": self.marker.to_dict(),
            "coding": self.coding.to_dict(),
        }
        if self.fiducials is not None:
            out["fiducials"] = self.fiducials.to_dict()
        return out

    def to_spec_json(self) -> str:
        """Return canonical, validated `ringgrid.target.v6` JSON text.

        Round-trips through the native validator, so invalid geometry surfaces
        as :class:`ValueError` carrying the Rust error message.
        """
        return _canonical_target_spec_json(self._spec_json_str())

    def _spec_json_str(self) -> str:
        """v6 JSON handed to the native detector loaders at the boundary."""
        return json.dumps(self.to_dict())

    def write_svg(
        self,
        path: str | Path,
        *,
        margin_mm: float = 0.0,
        include_scale_bar: bool = True,
    ) -> None:
        """Write a printable SVG target using the Rust target-generation path."""
        _write_target_svg(
            self.to_spec_json(),
            _coerce_path(path),
            float(margin_mm),
            bool(include_scale_bar),
        )

    def write_png(
        self,
        path: str | Path,
        *,
        dpi: float = 300.0,
        margin_mm: float = 0.0,
        include_scale_bar: bool = True,
    ) -> None:
        """Write a printable PNG target using the Rust target-generation path."""
        _write_target_png(
            self.to_spec_json(),
            _coerce_path(path),
            float(dpi),
            float(margin_mm),
            bool(include_scale_bar),
        )

    def fiducial_dots_mm(self) -> list[list[float]]:
        """Origin-dot centers in board millimeters; empty without fiducials.

        Derived from the lattice (an L of three gaps around cell ``(0, 0)``),
        not stored in the spec — so drawing an overlay means asking here rather
        than reading ``fiducials`` for coordinates that no longer exist.

        >>> TargetLayout.rect_24x24().fiducial_dots_mm()
        [[161.0, 161.0], [147.0, 161.0], [161.0, 175.0]]
        """
        return [list(dot) for dot in _target_fiducial_dots_mm(self._spec_json_str())]

    def write_dxf(self, path: str | Path) -> None:
        """Write a 2D DXF target (millimeters) for laser/CNC fabrication."""
        _write_target_dxf(self.to_spec_json(), _coerce_path(path))

    def render_artifacts(self, options: Mapping[str, Any] | None = None) -> TargetArtifacts:
        """Render the spec JSON, SVG, PNG and DXF in one pass, in memory.

        ``options`` is a ``TargetRenderOptions`` mapping; omit it for the
        defaults (a square page fitted to the target, a scale bar, 300 dpi).
        To place the target on real paper::

            target.render_artifacts({
                "page": {"size": {"kind": "a4"}, "orientation": "landscape",
                         "margin_mm": 10.0},
            })

        Raises :class:`ValueError` when the target does not fit the page.

        >>> art = TargetLayout.coded_hex().render_artifacts()
        >>> art.png_bytes[:4]
        b'\x89PNG'
        """
        raw = _render_target_bundle(self.to_spec_json(), json.dumps(options or {}))
        return TargetArtifacts(
            json_text=raw["json_text"],
            svg_text=raw["svg_text"],
            png_bytes=raw["png_bytes"],
            dxf_text=raw["dxf_text"],
        )

    def render_fitted_screen_target(self, options: Mapping[str, Any]) -> ScreenTargetArtifacts:
        """Fit the largest grid at the requested drawn diameter and render a 1:1 PNG.

        Options are `width_px`, `height_px`, `pixel_pitch_mm`, `marker_diameter_mm`,
        and optional `margin_px` (default 8).
        """
        bundle = _render_fitted_screen_target(self.to_spec_json(), json.dumps(dict(options)))
        return ScreenTargetArtifacts(
            png_bytes=bundle["png_bytes"],
            json_text=bundle["json_text"],
            metadata=json.loads(bundle["metadata_json"]),
        )

    def page_size_mm(self, options: Mapping[str, Any] | None = None) -> tuple[float, float]:
        """Printed page size as ``(width_mm, height_mm)``.

        The "will this fit?" check to run before committing to a print run.

        >>> w, h = TargetLayout.rect_24x24().page_size_mm({"page": {"margin_mm": 5.0}})
        >>> round(w, 1), round(h, 1)
        (351.2, 351.2)
        """
        return _target_page_size_mm(self.to_spec_json(), json.dumps(options or {}))


@dataclass(frozen=True, slots=True)
class ScreenTargetArtifacts:
    """Native PNG, canonical target JSON, and the fitted placement on the screen."""

    png_bytes: bytes
    json_text: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TargetArtifacts:
    """Every rendered form of one target, held in memory.

    Returned by :meth:`TargetLayout.render_artifacts`.
    """

    json_text: str
    """The canonical ``ringgrid.target.v6`` spec, newline-terminated."""
    svg_text: str
    """Printable SVG document."""
    png_bytes: bytes
    """Printable PNG raster, carrying the requested DPI as ``pHYs``."""
    dxf_text: str
    """Fabrication DXF, in board-frame millimeters."""


@dataclass(slots=True)
class MarkerScalePrior:
    """Marker diameter range prior in pixels."""

    diameter_min_px: float
    diameter_max_px: float

    @classmethod
    def from_nominal_diameter_px(cls, diameter_px: float) -> "MarkerScalePrior":
        """Build a fixed-size prior from one diameter hint."""
        d = float(diameter_px)
        return cls(diameter_min_px=d, diameter_max_px=d)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MarkerScalePrior":
        data = _require_mapping(data, name="data")
        return cls(
            diameter_min_px=float(data["diameter_min_px"]),
            diameter_max_px=float(data["diameter_max_px"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "diameter_min_px": float(self.diameter_min_px),
            "diameter_max_px": float(self.diameter_max_px),
        }


@dataclass(slots=True)
class ScaleTier:
    """One adaptive detection tier, parameterized by marker diameter range."""

    diameter_min_px: float
    diameter_max_px: float

    def __post_init__(self) -> None:
        self.diameter_min_px = _require_finite_positive_float(
            self.diameter_min_px, name="diameter_min_px"
        )
        self.diameter_max_px = _require_finite_positive_float(
            self.diameter_max_px, name="diameter_max_px"
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScaleTier":
        data = _require_mapping(data, name="data")
        return cls(
            diameter_min_px=float(data["diameter_min_px"]),
            diameter_max_px=float(data["diameter_max_px"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "diameter_min_px": float(self.diameter_min_px),
            "diameter_max_px": float(self.diameter_max_px),
        }

    @classmethod
    def _from_wire(cls, data: Mapping[str, Any]) -> "ScaleTier":
        return cls.from_dict(data)

    def _to_wire(self) -> dict[str, Any]:
        return self.to_dict()


@dataclass(slots=True)
class ScaleTiers:
    """Ordered scale tiers for explicit multi-scale adaptive detection."""

    tiers: list[ScaleTier]

    def __post_init__(self) -> None:
        normalized: list[ScaleTier] = []
        for idx, tier in enumerate(self.tiers):
            if not isinstance(tier, ScaleTier):
                raise TypeError(f"tiers[{idx}] must be ScaleTier")
            normalized.append(tier)
        if not normalized:
            raise ValueError("tiers must contain at least one ScaleTier")
        self.tiers = normalized

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScaleTiers":
        data = _require_mapping(data, name="data")
        raw_tiers = data.get("tiers")
        if not isinstance(raw_tiers, list):
            raise TypeError("data['tiers'] must be a list")
        return cls(
            tiers=[ScaleTier.from_dict(_require_mapping(tier, name="tier")) for tier in raw_tiers]
        )

    def to_dict(self) -> dict[str, Any]:
        return {"tiers": [tier.to_dict() for tier in self.tiers]}

    @classmethod
    def four_tier_wide(cls) -> "ScaleTiers":
        return cls._from_wire(json.loads(_scale_tiers_four_tier_wide_json()))

    @classmethod
    def two_tier_standard(cls) -> "ScaleTiers":
        return cls._from_wire(json.loads(_scale_tiers_two_tier_standard_json()))

    @classmethod
    def single(cls, prior: MarkerScalePrior) -> "ScaleTiers":
        if not isinstance(prior, MarkerScalePrior):
            raise TypeError("prior must be MarkerScalePrior")
        return cls(
            tiers=[
                ScaleTier(
                    diameter_min_px=float(prior.diameter_min_px),
                    diameter_max_px=float(prior.diameter_max_px),
                )
            ]
        )

    @classmethod
    def _from_wire(cls, data: Mapping[str, Any]) -> "ScaleTiers":
        return cls.from_dict(data)

    def _to_wire(self) -> dict[str, Any]:
        return self.to_dict()


@dataclass(slots=True)
class FixedScale:
    """``ScaleMode`` ``fixed``: one detection pass for a marker-diameter range.

    The default scale strategy (``MarkerScalePrior()`` defaults, 14-66 px);
    every scale-dependent stage parameter is derived from ``prior``.
    """

    prior: MarkerScalePrior = field(
        default_factory=lambda: MarkerScalePrior(diameter_min_px=14.0, diameter_max_px=66.0)
    )

    def to_dict(self) -> dict[str, Any]:
        return {"mode": "fixed", **self.prior.to_dict()}


@dataclass(slots=True)
class AdaptiveScale:
    """``ScaleMode`` ``adaptive``: robust scale search for an unknown marker size.

    ``hint_diameter_px``, when set, centres the primary candidate on an
    approximate marker diameter; the fallback candidates still run.
    """

    hint_diameter_px: float | None = None

    def to_dict(self) -> dict[str, Any]:
        hint = None if self.hint_diameter_px is None else float(self.hint_diameter_px)
        return {"mode": "adaptive", "hint_diameter_px": hint}


@dataclass(slots=True)
class TiersScale:
    """``ScaleMode`` ``tiers``: an explicit multi-scale tier set."""

    tiers: ScaleTiers

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "tiers",
            "tiers": [{"prior": tier.to_dict()} for tier in self.tiers.tiers],
        }


#: Scale strategy of :attr:`DetectConfig.scale` (the native ``ScaleMode``).
ScaleMode = FixedScale | AdaptiveScale | TiersScale


def _scale_mode_from_dict(data: Mapping[str, Any]) -> ScaleMode:
    data = _require_mapping(data, name="scale")
    mode = data.get("mode")
    if mode == "fixed":
        return FixedScale(prior=MarkerScalePrior.from_dict(data))
    if mode == "adaptive":
        hint = data.get("hint_diameter_px")
        return AdaptiveScale(hint_diameter_px=None if hint is None else float(hint))
    if mode == "tiers":
        return TiersScale(
            tiers=ScaleTiers(
                tiers=[
                    ScaleTier.from_dict(_require_mapping(tier, name="tier")["prior"])
                    for tier in data["tiers"]
                ]
            )
        )
    raise ValueError(f"unknown scale mode: {mode!r}")


@dataclass(slots=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraIntrinsics":
        data = _require_mapping(data, name="data")
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
        }


@dataclass(slots=True)
class RadialTangentialDistortion:
    """Brown-Conrady radial-tangential distortion coefficients."""

    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RadialTangentialDistortion":
        data = _require_mapping(data, name="data")
        return cls(
            k1=float(data.get("k1", 0.0)),
            k2=float(data.get("k2", 0.0)),
            p1=float(data.get("p1", 0.0)),
            p2=float(data.get("p2", 0.0)),
            k3=float(data.get("k3", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": float(self.k1),
            "k2": float(self.k2),
            "p1": float(self.p1),
            "p2": float(self.p2),
            "k3": float(self.k3),
        }


@dataclass(slots=True)
class CameraModel:
    """Calibrated camera model for distortion-aware detection."""

    intrinsics: CameraIntrinsics
    distortion: RadialTangentialDistortion = field(default_factory=RadialTangentialDistortion)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraModel":
        data = _require_mapping(data, name="data")
        return cls(
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            distortion=RadialTangentialDistortion.from_dict(data["distortion"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "intrinsics": self.intrinsics.to_dict(),
            "distortion": self.distortion.to_dict(),
        }

    def _to_mapper_payload(self) -> dict[str, Any]:
        return {
            "kind": "camera",
            "intrinsics": self.intrinsics.to_dict(),
            "distortion": self.distortion.to_dict(),
        }


@dataclass(slots=True)
class DivisionModel:
    """Single-parameter division distortion model."""

    lambda_: float
    cx: float
    cy: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DivisionModel":
        data = _require_mapping(data, name="data")
        lambda_val = data.get("lambda")
        if lambda_val is None:
            lambda_val = data.get("lambda_")
        if lambda_val is None:
            raise ValueError("DivisionModel requires 'lambda'")
        return cls(
            lambda_=float(lambda_val),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lambda": float(self.lambda_),
            "cx": float(self.cx),
            "cy": float(self.cy),
        }

    def _to_mapper_payload(self) -> dict[str, Any]:
        return {
            "kind": "division",
            "lambda": float(self.lambda_),
            "cx": float(self.cx),
            "cy": float(self.cy),
        }


@dataclass(slots=True)
class Ellipse:
    """Geometric ellipse parameters in pixel coordinates."""

    cx: float
    cy: float
    a: float
    b: float
    angle: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Ellipse":
        return cls(
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            a=float(data["a"]),
            b=float(data["b"]),
            angle=float(data["angle"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cx": float(self.cx),
            "cy": float(self.cy),
            "a": float(self.a),
            "b": float(self.b),
            "angle": float(self.angle),
        }


@dataclass(slots=True)
class DecodeMetrics:
    """The decoded codeword: an exact match against one of the target's codewords.

    ``rotation`` is the printed code's rotation in sectors (``[0, 16)``,
    continuous): printed sector ``j`` starts at parametric angle
    ``(j + rotation) * 2π/16`` on the fitted outer ellipse.
    """

    observed_word: int
    best_id: int
    rotation: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecodeMetrics":
        return cls(
            observed_word=int(data["observed_word"]),
            best_id=int(data["best_id"]),
            rotation=float(data["rotation"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_word": int(self.observed_word),
            "best_id": int(self.best_id),
            "rotation": float(self.rotation),
        }


@dataclass(slots=True)
class FitMetrics:
    """Per-marker fit quality metrics."""

    n_angles_total: int
    n_angles_with_both_edges: int
    n_points_outer: int
    n_points_inner: int
    ransac_inlier_ratio_outer: float | None = None
    ransac_inlier_ratio_inner: float | None = None
    rms_residual_outer: float | None = None
    rms_residual_inner: float | None = None
    max_angular_gap_outer: float | None = None
    max_angular_gap_inner: float | None = None
    inner_fit_status: str | None = None
    inner_fit_reason: str | None = None
    neighbor_radius_ratio: float | None = None
    inner_theta_consistency: float | None = None
    #: Outer edge width (px): paper-to-ink step / peak radial gradient,
    #: about 2.5 sigma of the blur. A factor of the marker confidence.
    outer_edge_width_px: float | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FitMetrics":
        return cls(
            n_angles_total=int(data["n_angles_total"]),
            n_angles_with_both_edges=int(data["n_angles_with_both_edges"]),
            n_points_outer=int(data["n_points_outer"]),
            n_points_inner=int(data["n_points_inner"]),
            ransac_inlier_ratio_outer=_optional_float(data.get("ransac_inlier_ratio_outer")),
            ransac_inlier_ratio_inner=_optional_float(data.get("ransac_inlier_ratio_inner")),
            rms_residual_outer=_optional_float(data.get("rms_residual_outer")),
            rms_residual_inner=_optional_float(data.get("rms_residual_inner")),
            max_angular_gap_outer=_optional_float(data.get("max_angular_gap_outer")),
            max_angular_gap_inner=_optional_float(data.get("max_angular_gap_inner")),
            inner_fit_status=_optional_str(data.get("inner_fit_status")),
            inner_fit_reason=_optional_str(data.get("inner_fit_reason")),
            neighbor_radius_ratio=_optional_float(data.get("neighbor_radius_ratio")),
            inner_theta_consistency=_optional_float(data.get("inner_theta_consistency")),
            outer_edge_width_px=_optional_float(data.get("outer_edge_width_px")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_angles_total": int(self.n_angles_total),
            "n_angles_with_both_edges": int(self.n_angles_with_both_edges),
            "n_points_outer": int(self.n_points_outer),
            "n_points_inner": int(self.n_points_inner),
        }
        _set_optional(out, "ransac_inlier_ratio_outer", self.ransac_inlier_ratio_outer)
        _set_optional(out, "ransac_inlier_ratio_inner", self.ransac_inlier_ratio_inner)
        _set_optional(out, "rms_residual_outer", self.rms_residual_outer)
        _set_optional(out, "rms_residual_inner", self.rms_residual_inner)
        _set_optional(out, "max_angular_gap_outer", self.max_angular_gap_outer)
        _set_optional(out, "max_angular_gap_inner", self.max_angular_gap_inner)
        _set_optional(out, "inner_fit_status", self.inner_fit_status)
        _set_optional(out, "inner_fit_reason", self.inner_fit_reason)
        _set_optional(out, "neighbor_radius_ratio", self.neighbor_radius_ratio)
        _set_optional(out, "inner_theta_consistency", self.inner_theta_consistency)
        _set_optional(out, "outer_edge_width_px", self.outer_edge_width_px)
        return out


@dataclass(slots=True)
class BlurEstimate:
    """Blur of one marker as the photometric fit measured it.

    A Gaussian point spread function of covariance
    ``sigma_px**2 * [[1 + a, b], [b, 1 - a]]`` in image pixels, with
    ``[a, b] = anisotropy`` (``|[a, b]| <= 0.9``).

    ``sigma_px`` is the Gaussian edge width including the pixel's area
    integration: for a Gaussian PSF of ``sigma_psf`` it estimates
    ``sqrt(sigma_psf**2 + 1/12)``. Under a non-Gaussian PSF it is the width of
    the best-matching Gaussian edge, not the PSF's second moment (the core of
    a PSF with a wide halo; about 0.6 R for a defocus disc of radius R).
    Measured bias against ``sqrt(sigma_psf**2 + 1/12)``: within +-0.5 % for a
    Gaussian PSF of 0.7-3 px, outer radius >= 17 px and correct print radii;
    -13 / -4.5 / -1.5 % at sigma_psf 0.5 / 0.6 / 0.7 px; -2 to -6 % on thin or
    small plain rings with print radii estimated from the image; +1 to +3.5 %
    on a pixel-snapped binary display (up to +7 % grey-level). Ordering and
    differences across markers are reliable; the absolute scale carries a
    target-dependent factor of a few percent.

    ``cov`` is the 3x3 covariance of ``(sigma_px, a, b)`` given the image's
    print radii. It is honest for differences between markers of one image.
    With print radii estimated per image (the default), all markers of an
    image additionally share one sigma offset that ``cov`` does not contain:
    about 0.001 px on coded targets, 0.008-0.05 px on plain rings (largest on
    thin strokes and at low contrast). When fitting blur across images, carry
    one offset per image, or compare within an image.
    """

    sigma_px: float
    anisotropy: list[float]
    cov: list[list[float]]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BlurEstimate":
        data = _require_mapping(data, name="data")
        return cls(
            sigma_px=float(data["sigma_px"]),
            anisotropy=[float(data["anisotropy"][0]), float(data["anisotropy"][1])],
            cov=[[float(v) for v in row] for row in data["cov"]],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sigma_px": float(self.sigma_px),
            "anisotropy": [float(v) for v in self.anisotropy],
            "cov": [[float(v) for v in row] for row in self.cov],
        }


class GridCoord(NamedTuple):
    """Lattice coordinate of a target cell: the key that links a detected
    marker (:attr:`DetectedMarker.grid_coord`) to its cell on the target.

    On a rect lattice ``u`` is the column and ``v`` the row, both counted from
    the board's centre cell (a 24-wide board runs ``-11..12``). On a hex
    lattice they are the axial coordinates ``q`` and ``r``, with ``r = 0`` the
    middle row. Serialized as the pair ``[u, v]``; being a tuple, ``gc[0]`` and
    ``gc[1]`` still read the two indices.
    """

    u: int
    v: int


@dataclass(slots=True)
class PhotometricCenter:
    """What the photometric fit reports with a centre it produced: the
    centre's error model and the blur it measured.

    Carried by a ``"photometric"`` :class:`CenterSource`; read it as
    :attr:`DetectedMarker.photometric`.
    """

    #: 2x2 covariance of the centre (px^2): the statistical part of the
    #: centre error; :meth:`error_cov` adds ``systematic_px``.
    cov: list[list[float]]
    #: Blur measured by the fit (see :class:`BlurEstimate`).
    blur: BlurEstimate
    #: Predicted systematic displacement of the centre (px, image frame) that
    #: ``cov`` does not contain: the blur-gradient bias, along the local blur
    #: gradient. An uncertainty to add, not a correction to apply. ``None``
    #: when the neighbouring markers do not determine a blur gradient.
    systematic_px: list[float] | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PhotometricCenter":
        data = _require_mapping(data, name="data")
        cov = _optional_cov2(data.get("cov"))
        if cov is None:
            raise ValueError("photometric centre without a covariance")
        return cls(
            cov=cov,
            blur=BlurEstimate.from_dict(data["blur"]),
            systematic_px=_optional_vec2(data.get("systematic_px")),
        )

    def error_cov(self) -> list[list[float]]:
        """Total error covariance of the centre (px^2): ``cov`` plus ``b b^T``
        for ``b = systematic_px``. Weight centres by this."""
        bx, by = self.systematic_px or (0.0, 0.0)
        c = self.cov
        return [
            [float(c[0][0] + bx * bx), float(c[0][1] + bx * by)],
            [float(c[1][0] + by * bx), float(c[1][1] + by * by)],
        ]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"cov": self.cov, "blur": self.blur.to_dict()}
        _set_optional(out, "systematic_px", self.systematic_px)
        return out


@dataclass(slots=True)
class CenterSource:
    """Which estimator produced a marker's ``center``, with what it reports.

    ``kind`` is ``"outer_ellipse"``, ``"projective_center"`` or
    ``"photometric"``; ``photometric`` is set exactly for the last. JSON is
    an object tagged by ``kind`` with the photometric fields beside the tag:
    ``{"kind": "photometric", "cov": ..., "systematic_px": ..., "blur": ...}``.
    """

    kind: str = "outer_ellipse"
    #: The photometric fit's report, for ``kind == "photometric"``.
    photometric: PhotometricCenter | None = None

    def __post_init__(self) -> None:
        if (self.kind == "photometric") != (self.photometric is not None):
            raise ValueError(
                "CenterSource: a photometric report goes with kind 'photometric' and only with it"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CenterSource":
        data = _require_mapping(data, name="data")
        kind = str(data["kind"])
        photometric = PhotometricCenter.from_dict(data) if kind == "photometric" else None
        return cls(kind=kind, photometric=photometric)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": str(self.kind)}
        if self.photometric is not None:
            out.update(self.photometric.to_dict())
        return out


@dataclass(slots=True)
class DetectedMarker:
    """Single detected marker: refined geometry plus the board cell it
    identifies.

    Slim, stable primary output. Algorithm internals (fit metrics, decode
    metrics, raw edge sample points, stage provenance) live in the separate
    opt-in :class:`MarkerDiagnostics` channel — request them via
    :meth:`Detector.detect_with_diagnostics`.
    """

    confidence: float
    center: list[float]
    id: int | None = None
    #: Lattice cell of the marker (see :class:`GridCoord`), in the frame
    #: :attr:`DetectionResult.board_frame` names.
    grid_coord: GridCoord | None = None
    center_mapped: list[float] | None = None
    board_xy_mm: list[float] | None = None
    ellipse_outer: Ellipse | None = None
    ellipse_inner: Ellipse | None = None
    #: Which estimator produced ``center`` (see :class:`CenterSource`); a
    #: photometric one carries the centre's error model and measured blur.
    center_source: CenterSource = field(default_factory=CenterSource)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DetectedMarker":
        grid_coord = data.get("grid_coord")
        return cls(
            id=None if data.get("id") is None else int(data["id"]),
            grid_coord=None
            if grid_coord is None
            else GridCoord(int(grid_coord[0]), int(grid_coord[1])),
            confidence=float(data["confidence"]),
            center=[float(data["center"][0]), float(data["center"][1])],
            center_mapped=_optional_vec2(data.get("center_mapped")),
            board_xy_mm=_optional_vec2(data.get("board_xy_mm")),
            ellipse_outer=None
            if data.get("ellipse_outer") is None
            else Ellipse.from_dict(data["ellipse_outer"]),
            ellipse_inner=None
            if data.get("ellipse_inner") is None
            else Ellipse.from_dict(data["ellipse_inner"]),
            center_source=CenterSource()
            if data.get("center_source") is None
            else CenterSource.from_dict(data["center_source"]),
        )

    @property
    def photometric(self) -> PhotometricCenter | None:
        """The photometric fit's report on ``center`` when it is photometric
        (``center_source.photometric``); ``None`` otherwise."""
        return self.center_source.photometric

    def center_error_cov(self) -> list[list[float]] | None:
        """Total error covariance of ``center`` (px^2), when the estimator
        provides one — currently the photometric fit:
        :meth:`PhotometricCenter.error_cov`. Weight centres by this."""
        return None if self.photometric is None else self.photometric.error_cov()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "confidence": float(self.confidence),
            "center": [float(self.center[0]), float(self.center[1])],
            "center_source": self.center_source.to_dict(),
        }
        _set_optional(out, "id", self.id)
        _set_optional(
            out,
            "grid_coord",
            None if self.grid_coord is None else [int(self.grid_coord[0]), int(self.grid_coord[1])],
        )
        _set_optional(out, "center_mapped", self.center_mapped)
        _set_optional(out, "board_xy_mm", self.board_xy_mm)
        _set_optional(out, "ellipse_outer", None if self.ellipse_outer is None else self.ellipse_outer.to_dict())
        _set_optional(out, "ellipse_inner", None if self.ellipse_inner is None else self.ellipse_inner.to_dict())
        return out


@dataclass(slots=True)
class PhotometricMetrics:
    """Outcome of the photometric centre fit for one marker.

    ``status`` is one of ``"accepted"``, ``"insufficient_pixels"``,
    ``"degenerate"``, ``"not_converged"``, ``"shift_too_large"``,
    ``"implausible"``, ``"too_blurred"`` (blur beyond a quarter of the outer
    radius), ``"poor_fit"`` or ``"no_board_position"`` (the marker
    has no decoded id or lattice label, or the result has no board
    homography).
    """

    status: str
    n_pixels: int = 0
    masked_fraction: float = 0.0
    contrast: float | None = None
    residual_sigma: float | None = None
    center_shift_px: float | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PhotometricMetrics":
        data = _require_mapping(data, name="data")
        return cls(
            status=str(data["status"]),
            n_pixels=int(data.get("n_pixels", 0)),
            masked_fraction=float(data.get("masked_fraction", 0.0)),
            contrast=_optional_float(data.get("contrast")),
            residual_sigma=_optional_float(data.get("residual_sigma")),
            center_shift_px=_optional_float(data.get("center_shift_px")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": str(self.status),
            "n_pixels": int(self.n_pixels),
            "masked_fraction": float(self.masked_fraction),
        }
        _set_optional(out, "contrast", self.contrast)
        _set_optional(out, "residual_sigma", self.residual_sigma)
        _set_optional(out, "center_shift_px", self.center_shift_px)
        return out


@dataclass(slots=True)
class MarkerDiagnostics:
    """Detailed per-marker algorithm internals.

    Opt-in diagnostics counterpart to :class:`DetectedMarker`. Each
    ``MarkerDiagnostics`` is positionally aligned 1:1 with the corresponding
    :class:`DetectedMarker` in :attr:`DetectionResult.detected_markers`.
    """

    fit: FitMetrics
    source: str = "fit_decoded"
    decode: DecodeMetrics | None = None
    edge_points_outer: list[list[float]] | None = None
    edge_points_inner: list[list[float]] | None = None
    photometric: PhotometricMetrics | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MarkerDiagnostics":
        return cls(
            fit=FitMetrics.from_dict(data["fit"]),
            source=str(data.get("source", "fit_decoded")),
            decode=None
            if data.get("decode") is None
            else DecodeMetrics.from_dict(data["decode"]),
            edge_points_outer=_optional_points(data.get("edge_points_outer")),
            edge_points_inner=_optional_points(data.get("edge_points_inner")),
            photometric=None
            if data.get("photometric") is None
            else PhotometricMetrics.from_dict(data["photometric"]),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "fit": self.fit.to_dict(),
            "source": str(self.source),
        }
        _set_optional(out, "decode", None if self.decode is None else self.decode.to_dict())
        _set_optional(out, "edge_points_outer", self.edge_points_outer)
        _set_optional(out, "edge_points_inner", self.edge_points_inner)
        _set_optional(
            out,
            "photometric",
            None if self.photometric is None else self.photometric.to_dict(),
        )
        return out


@dataclass(slots=True)
class Proposal:
    """Single proposal-stage candidate center."""

    x: float
    y: float
    score: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Proposal":
        data = _require_mapping(data, name="data")
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            score=float(data["score"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "score": float(self.score),
        }


@dataclass(slots=True)
class ProposalResult:
    """Proposal-stage result including the vote heatmap."""

    image_size: list[int]
    proposals: list[Proposal]
    heatmap: np.ndarray

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProposalResult":
        data = _require_mapping(data, name="data")
        image_size = [int(data["image_size"][0]), int(data["image_size"][1])]
        heatmap = np.asarray(data["heatmap"], dtype=np.float32)
        if heatmap.ndim == 1:
            heatmap = heatmap.reshape((image_size[1], image_size[0]))
        elif heatmap.ndim == 2:
            if heatmap.shape != (image_size[1], image_size[0]):
                raise ValueError(
                    "heatmap shape does not match image_size: "
                    f"{heatmap.shape} vs {(image_size[1], image_size[0])}"
                )
        else:
            raise ValueError("heatmap must be a 1D row-major buffer or a 2D array")

        return cls(
            image_size=image_size,
            proposals=[Proposal.from_dict(p) for p in data.get("proposals", [])],
            heatmap=np.ascontiguousarray(heatmap, dtype=np.float32),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "proposals": [p.to_dict() for p in self.proposals],
            "heatmap": self.heatmap.tolist(),
        }

    def plot(
        self,
        *,
        image: np.ndarray | str | Path,
        out: str | Path | None = None,
        gt_points: np.ndarray | list[list[float]] | None = None,
        gt_hits: np.ndarray | list[bool] | None = None,
        title: str | None = None,
        alpha: float = 0.8,
    ) -> None:
        """Plot proposal candidates and the vote heatmap using :mod:`ringgrid.viz`."""
        from .viz import plot_proposal_diagnostics

        plot_proposal_diagnostics(
            image=image,
            diagnostics=self,
            out=out,
            gt_points=gt_points,
            gt_hits=gt_hits,
            title=title,
            alpha=alpha,
        )


# Backward-compatible alias for code using the old name.
ProposalDiagnostics = ProposalResult


@dataclass(slots=True)
class RansacStats:
    """Homography RANSAC diagnostics."""

    n_candidates: int
    n_inliers: int
    threshold_px: float
    mean_err_px: float
    p95_err_px: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RansacStats":
        return cls(
            n_candidates=int(data["n_candidates"]),
            n_inliers=int(data["n_inliers"]),
            threshold_px=float(data["threshold_px"]),
            mean_err_px=float(data["mean_err_px"]),
            p95_err_px=float(data["p95_err_px"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_candidates": int(self.n_candidates),
            "n_inliers": int(self.n_inliers),
            "threshold_px": float(self.threshold_px),
            "mean_err_px": float(self.mean_err_px),
            "p95_err_px": float(self.p95_err_px),
        }


@dataclass(slots=True)
class SelfUndistortResult:
    """Self-undistort estimation output."""

    model: DivisionModel
    objective_at_lambda: float
    objective_at_zero: float
    n_markers_used: int
    applied: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SelfUndistortResult":
        return cls(
            model=DivisionModel.from_dict(data["model"]),
            objective_at_lambda=float(data["objective_at_lambda"]),
            objective_at_zero=float(data["objective_at_zero"]),
            n_markers_used=int(data["n_markers_used"]),
            applied=bool(data["applied"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "objective_at_lambda": float(self.objective_at_lambda),
            "objective_at_zero": float(self.objective_at_zero),
            "n_markers_used": int(self.n_markers_used),
            "applied": bool(self.applied),
        }


@dataclass(slots=True)
class BoardFrame:
    """The board frame of a result whose markers were labeled with lattice
    cells.

    ``kind`` is ``"absolute"`` (``grid_coord`` / ``board_xy_mm`` /
    ``homography`` are board-frame values) or ``"relative_canonical"`` (a plain
    target whose origin was not resolved: ``grid_coord`` is in a canonical
    relative frame and ``board_xy_mm`` is absent). ``complete`` is whether
    every target cell was found — the success criterion for plain targets
    without origin dots.
    """

    kind: str
    complete: bool

    @property
    def origin_resolved(self) -> bool:
        """``True`` when outputs are anchored to the physical board origin."""
        return self.kind == "absolute"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoardFrame":
        data = _require_mapping(data, name="data")
        return cls(kind=str(data["kind"]), complete=bool(data["complete"]))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": str(self.kind), "complete": bool(self.complete)}


@dataclass(slots=True)
class DetectionResult:
    """Detector output for one image.

    Slim, stable primary result: detected markers (their ``center`` is always
    in image pixels), frame metadata, and an optional board-to-image
    homography. Matches the Rust `DetectionResult` schema. Algorithm internals
    and RANSAC statistics are not part of this type; obtain them via
    :meth:`Detector.detect_with_diagnostics`.

    Use :meth:`to_dict`, :meth:`to_json`, and :meth:`plot` for downstream tasks.
    """

    detected_markers: list[DetectedMarker]
    homography_frame: DetectionFrame
    image_size: list[int]
    homography: list[list[float]] | None = None
    #: Frame of the grid labels and whether the board was found complete;
    #: ``None`` when no marker was labeled.
    board_frame: BoardFrame | None = None
    self_undistort: SelfUndistortResult | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DetectionResult":
        markers = [DetectedMarker.from_dict(m) for m in data.get("detected_markers", [])]
        return cls(
            detected_markers=markers,
            homography_frame=DetectionFrame(str(data["homography_frame"])),
            image_size=[int(data["image_size"][0]), int(data["image_size"][1])],
            homography=_optional_h(data.get("homography")),
            board_frame=None
            if data.get("board_frame") is None
            else BoardFrame.from_dict(data["board_frame"]),
            self_undistort=None
            if data.get("self_undistort") is None
            else SelfUndistortResult.from_dict(data["self_undistort"]),
        )

    @classmethod
    def from_json(cls, path_or_json: str | Path) -> "DetectionResult":
        """Load from JSON text or a JSON file path."""
        return cls.from_dict(_json_loads_path_or_text(path_or_json))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "detected_markers": [m.to_dict() for m in self.detected_markers],
            "homography_frame": self.homography_frame.value,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
        }
        _set_optional(out, "homography", self.homography)
        _set_optional(out, "board_frame", None if self.board_frame is None else self.board_frame.to_dict())
        _set_optional(
            out,
            "self_undistort",
            None if self.self_undistort is None else self.self_undistort.to_dict(),
        )
        return out

    def to_json(self, path: str | Path | None = None) -> str | None:
        """Serialize to pretty JSON text or write JSON to `path`."""
        text = json.dumps(self.to_dict(), indent=2)
        if path is None:
            return text
        Path(path).write_text(text, encoding="utf-8")
        return None

    def plot(
        self,
        *,
        image: np.ndarray | str | Path,
        out: str | Path | None = None,
        marker_id: int | None = None,
        zoom: float | None = None,
        show_ellipses: bool = True,
        show_confidence: bool = True,
        alpha: float = 0.8,
    ) -> None:
        """Plot this result over `image` using :mod:`ringgrid.viz`."""
        from .viz import plot_detection

        plot_detection(
            image=image,
            detection=self,
            out=out,
            marker_id=marker_id,
            zoom=zoom,
            show_ellipses=show_ellipses,
            show_confidence=show_confidence,
            alpha=alpha,
        )


@dataclass(slots=True)
class DetectionDiagnostics:
    """Opt-in detection diagnostics for debugging and tuning.

    Returned alongside a :class:`DetectionResult` by
    :meth:`Detector.detect_with_diagnostics`. Carries per-marker algorithm
    internals and homography RANSAC statistics.

    :attr:`markers` is positionally aligned 1:1 with
    :attr:`DetectionResult.detected_markers`: ``markers[i]`` describes the
    ``DetectedMarker`` at the same index ``i``.
    """

    markers: list[MarkerDiagnostics]
    ransac: RansacStats | None = None
    #: Print radii (mm) the photometric fit estimated: outer, inner, ... (4 values).
    photometric_print_radii_mm: list[float] | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DetectionDiagnostics":
        markers = [MarkerDiagnostics.from_dict(m) for m in data.get("markers", [])]
        return cls(
            markers=markers,
            ransac=None if data.get("ransac") is None else RansacStats.from_dict(data["ransac"]),
            photometric_print_radii_mm=None
            if data.get("photometric_print_radii_mm") is None
            else [float(v) for v in data["photometric_print_radii_mm"]],
        )

    @classmethod
    def from_json(cls, path_or_json: str | Path) -> "DetectionDiagnostics":
        """Load from JSON text or a JSON file path."""
        return cls.from_dict(_json_loads_path_or_text(path_or_json))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "markers": [m.to_dict() for m in self.markers],
        }
        _set_optional(out, "ransac", None if self.ransac is None else self.ransac.to_dict())
        _set_optional(out, "photometric_print_radii_mm", self.photometric_print_radii_mm)
        return out


@dataclass(slots=True)
class RansacFitConfig:
    """Shared RANSAC fit parameters used by inner/outer ellipse fitting."""

    max_iters: int = 200
    inlier_threshold: float = 1.5
    min_inliers: int = 6
    seed: int = 42

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RansacFitConfig":
        data = _require_mapping(data, name="data")
        return cls(
            max_iters=int(data["max_iters"]),
            inlier_threshold=float(data["inlier_threshold"]),
            min_inliers=int(data["min_inliers"]),
            seed=int(data["seed"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_iters": int(self.max_iters),
            "inlier_threshold": float(self.inlier_threshold),
            "min_inliers": int(self.min_inliers),
            "seed": int(self.seed),
        }


@dataclass(slots=True)
class InnerFitConfig:
    min_points: int = 20
    min_inlier_ratio: float = 0.5
    max_rms_residual: float = 1.0
    max_center_shift_px: float = 12.0
    max_ratio_abs_error: float = 0.15
    local_peak_halfwidth_idx: int = 3
    ransac: RansacFitConfig = field(
        default_factory=lambda: RansacFitConfig(min_inliers=8, seed=43)
    )
    miss_confidence_factor: float = 0.7
    max_angular_gap_rad: float = float(np.pi / 2.0)
    require_inner_fit: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InnerFitConfig":
        data = _require_mapping(data, name="data")
        return cls(
            min_points=int(data["min_points"]),
            min_inlier_ratio=float(data["min_inlier_ratio"]),
            max_rms_residual=float(data["max_rms_residual"]),
            max_center_shift_px=float(data["max_center_shift_px"]),
            max_ratio_abs_error=float(data["max_ratio_abs_error"]),
            local_peak_halfwidth_idx=int(data["local_peak_halfwidth_idx"]),
            ransac=RansacFitConfig.from_dict(_require_mapping(data["ransac"], name="ransac")),
            miss_confidence_factor=float(data["miss_confidence_factor"]),
            max_angular_gap_rad=float(data["max_angular_gap_rad"]),
            require_inner_fit=bool(data["require_inner_fit"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_points": int(self.min_points),
            "min_inlier_ratio": float(self.min_inlier_ratio),
            "max_rms_residual": float(self.max_rms_residual),
            "max_center_shift_px": float(self.max_center_shift_px),
            "max_ratio_abs_error": float(self.max_ratio_abs_error),
            "local_peak_halfwidth_idx": int(self.local_peak_halfwidth_idx),
            "ransac": self.ransac.to_dict(),
            "miss_confidence_factor": float(self.miss_confidence_factor),
            "max_angular_gap_rad": float(self.max_angular_gap_rad),
            "require_inner_fit": bool(self.require_inner_fit),
        }


@dataclass(slots=True)
class OuterFitConfig:
    min_direct_fit_points: int = 6
    min_ransac_points: int = 8
    ransac: RansacFitConfig = field(default_factory=RansacFitConfig)
    size_score_weight: float = 0.15
    max_angular_gap_rad: float = float(np.pi / 2.0)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OuterFitConfig":
        data = _require_mapping(data, name="data")
        return cls(
            min_direct_fit_points=int(data["min_direct_fit_points"]),
            min_ransac_points=int(data["min_ransac_points"]),
            ransac=RansacFitConfig.from_dict(_require_mapping(data["ransac"], name="ransac")),
            size_score_weight=float(data["size_score_weight"]),
            max_angular_gap_rad=float(data["max_angular_gap_rad"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_direct_fit_points": int(self.min_direct_fit_points),
            "min_ransac_points": int(self.min_ransac_points),
            "ransac": self.ransac.to_dict(),
            "size_score_weight": float(self.size_score_weight),
            "max_angular_gap_rad": float(self.max_angular_gap_rad),
        }


@dataclass(slots=True)
class CompletionConfig:
    enable: bool = True
    reproj_gate_px: float = 3.0
    min_fit_confidence: float = 0.45
    min_arc_coverage: float = 0.35
    max_attempts: int | None = None
    image_margin_px: float = 10.0
    require_perfect_decode: bool = False
    max_radii_std_ratio: float = 0.35

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompletionConfig":
        data = _require_mapping(data, name="data")
        return cls(
            enable=bool(data["enable"]),
            reproj_gate_px=float(data["reproj_gate_px"]),
            min_fit_confidence=float(data["min_fit_confidence"]),
            min_arc_coverage=float(data["min_arc_coverage"]),
            max_attempts=_optional_int(data.get("max_attempts")),
            image_margin_px=float(data["image_margin_px"]),
            require_perfect_decode=bool(data["require_perfect_decode"]),
            max_radii_std_ratio=float(data["max_radii_std_ratio"]),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "enable": bool(self.enable),
            "reproj_gate_px": float(self.reproj_gate_px),
            "min_fit_confidence": float(self.min_fit_confidence),
            "min_arc_coverage": float(self.min_arc_coverage),
            "image_margin_px": float(self.image_margin_px),
            "require_perfect_decode": bool(self.require_perfect_decode),
            "max_radii_std_ratio": float(self.max_radii_std_ratio),
        }
        # Explicit null: overlays merge, so omitting the key would keep a
        # previously-set value and "reset to unlimited" could never apply.
        out["max_attempts"] = None if self.max_attempts is None else int(self.max_attempts)
        return out


@dataclass(slots=True)
class ProjectiveCenterConfig:
    use_expected_ratio: bool = True
    ratio_penalty_weight: float = 1.0
    # None means "auto": the gate falls back to the nominal marker diameter.
    max_correction_shift_px: float | None = None
    max_selected_residual: float = 0.25
    min_eig_separation: float = 1e-6

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProjectiveCenterConfig":
        data = _require_mapping(data, name="data")
        return cls(
            use_expected_ratio=bool(data["use_expected_ratio"]),
            ratio_penalty_weight=float(data["ratio_penalty_weight"]),
            max_correction_shift_px=_optional_float(data.get("max_correction_shift_px")),
            max_selected_residual=float(data["max_selected_residual"]),
            min_eig_separation=float(data["min_eig_separation"]),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "use_expected_ratio": bool(self.use_expected_ratio),
            "ratio_penalty_weight": float(self.ratio_penalty_weight),
            "max_selected_residual": float(self.max_selected_residual),
            "min_eig_separation": float(self.min_eig_separation),
        }
        # Explicit null: None means "auto" (nominal marker diameter); overlays
        # merge, so omitting the key would keep a previously-set explicit value
        # and a reset to auto could never apply.
        out["max_correction_shift_px"] = (
            None if self.max_correction_shift_px is None else float(self.max_correction_shift_px)
        )
        return out


@dataclass(slots=True)
class PhotometricConfig:
    """Blur-robust photometric centre refinement (``CircleRefinementMethod.PHOTOMETRIC``)."""

    saturation_level: int = 250
    max_iterations: int = 30
    estimate_print_radii: bool = True
    # None means "auto" (derived from the marker size).
    max_correction_shift_px: float | None = None
    #: Per-axis centre error the fit cannot see, as a fraction of the outer
    #: radius, added to every photometric ``center_cov``.
    center_floor_rel: float = 0.0015

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PhotometricConfig":
        data = _require_mapping(data, name="data")
        return cls(
            saturation_level=int(data["saturation_level"]),
            max_iterations=int(data["max_iterations"]),
            estimate_print_radii=bool(data["estimate_print_radii"]),
            max_correction_shift_px=_optional_float(data.get("max_correction_shift_px")),
            center_floor_rel=float(data["center_floor_rel"]),
        )

    def to_dict(self) -> dict[str, Any]:
        # Explicit null for None: overlays merge, so omitting the key would
        # keep a previously-set explicit value.
        return {
            "saturation_level": int(self.saturation_level),
            "max_iterations": int(self.max_iterations),
            "estimate_print_radii": bool(self.estimate_print_radii),
            "max_correction_shift_px": None
            if self.max_correction_shift_px is None
            else float(self.max_correction_shift_px),
            "center_floor_rel": float(self.center_floor_rel),
        }


@dataclass(slots=True)
class SeedProposalConfig:
    max_seeds: int | None = 512

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SeedProposalConfig":
        data = _require_mapping(data, name="data")
        return cls(max_seeds=_optional_int(data.get("max_seeds")))

    def to_dict(self) -> dict[str, Any]:
        # Explicit null: overlays merge, so omitting the key would keep a
        # previously-set cap and "reset to unlimited" could never apply.
        return {"max_seeds": None if self.max_seeds is None else int(self.max_seeds)}


@dataclass(slots=True)
class ProposalConfig:
    r_min: float = 3.0310888
    r_max: float = 42.86825
    grad_threshold: float = 0.05
    min_distance: float = 10.0
    min_vote_frac: float = 0.1
    max_candidates: int | None = None
    radius_step: int = 1

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProposalConfig":
        data = _require_mapping(data, name="data")
        return cls(
            r_min=float(data["r_min"]),
            r_max=float(data["r_max"]),
            grad_threshold=float(data["grad_threshold"]),
            min_distance=float(data["min_distance"]),
            min_vote_frac=float(data["min_vote_frac"]),
            max_candidates=_optional_int(data.get("max_candidates")),
            radius_step=int(data.get("radius_step", 1)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "r_min": float(self.r_min),
            "r_max": float(self.r_max),
            "grad_threshold": float(self.grad_threshold),
            "min_distance": float(self.min_distance),
            "min_vote_frac": float(self.min_vote_frac),
            "radius_step": int(self.radius_step),
        }
        _set_optional(
            out, "max_candidates", None if self.max_candidates is None else int(self.max_candidates)
        )
        return out


@dataclass(slots=True)
class EdgeSampleConfig:
    n_rays: int = 48
    r_max: float = 66.0
    r_min: float = 1.5
    r_step: float = 0.5
    min_ring_depth: float = 0.03
    min_rays_with_ring: int = 16

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EdgeSampleConfig":
        data = _require_mapping(data, name="data")
        return cls(
            n_rays=int(data["n_rays"]),
            r_max=float(data["r_max"]),
            r_min=float(data["r_min"]),
            r_step=float(data["r_step"]),
            min_ring_depth=float(data["min_ring_depth"]),
            min_rays_with_ring=int(data["min_rays_with_ring"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rays": int(self.n_rays),
            "r_max": float(self.r_max),
            "r_min": float(self.r_min),
            "r_step": float(self.r_step),
            "min_ring_depth": float(self.min_ring_depth),
            "min_rays_with_ring": int(self.min_rays_with_ring),
        }


@dataclass(slots=True)
class DecodeConfig:
    code_band_ratio: float = 0.74404764
    samples_per_sector: int = 8
    n_radial_rings: int = 3
    min_decode_contrast: float = 0.03
    threshold_max_iters: int = 10
    threshold_convergence_eps: float = 0.0001

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecodeConfig":
        data = _require_mapping(data, name="data")
        return cls(
            code_band_ratio=float(data["code_band_ratio"]),
            samples_per_sector=int(data["samples_per_sector"]),
            n_radial_rings=int(data["n_radial_rings"]),
            min_decode_contrast=float(data["min_decode_contrast"]),
            threshold_max_iters=int(data["threshold_max_iters"]),
            threshold_convergence_eps=float(data["threshold_convergence_eps"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code_band_ratio": float(self.code_band_ratio),
            "samples_per_sector": int(self.samples_per_sector),
            "n_radial_rings": int(self.n_radial_rings),
            "min_decode_contrast": float(self.min_decode_contrast),
            "threshold_max_iters": int(self.threshold_max_iters),
            "threshold_convergence_eps": float(self.threshold_convergence_eps),
        }


@dataclass(slots=True)
class MarkerSpecConfig:
    r_inner_expected: float = 0.48809522
    inner_search_halfwidth: float = 0.08
    inner_grad_polarity: str = "light_to_dark"
    radial_samples: int = 64
    theta_samples: int = 96
    aggregator: str = "median"
    min_theta_coverage: float = 0.6
    min_theta_consistency: float = 0.25

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MarkerSpecConfig":
        data = _require_mapping(data, name="data")
        return cls(
            r_inner_expected=float(data["r_inner_expected"]),
            inner_search_halfwidth=float(data["inner_search_halfwidth"]),
            inner_grad_polarity=str(data["inner_grad_polarity"]),
            radial_samples=int(data["radial_samples"]),
            theta_samples=int(data["theta_samples"]),
            aggregator=str(data["aggregator"]),
            min_theta_coverage=float(data["min_theta_coverage"]),
            min_theta_consistency=float(data["min_theta_consistency"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "r_inner_expected": float(self.r_inner_expected),
            "inner_search_halfwidth": float(self.inner_search_halfwidth),
            "inner_grad_polarity": str(self.inner_grad_polarity),
            "radial_samples": int(self.radial_samples),
            "theta_samples": int(self.theta_samples),
            "aggregator": str(self.aggregator),
            "min_theta_coverage": float(self.min_theta_coverage),
            "min_theta_consistency": float(self.min_theta_consistency),
        }


@dataclass(slots=True)
class OuterEstimationConfig:
    search_halfwidth_px: float = 13.0
    radial_samples: int = 64
    aggregator: str = "median"
    grad_polarity: str = "dark_to_light"
    min_theta_coverage: float = 0.6
    min_theta_consistency: float = 0.35
    allow_two_hypotheses: bool = True
    second_peak_min_rel: float = 0.85
    refine_halfwidth_px: float = 1.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "OuterEstimationConfig":
        data = _require_mapping(data, name="data")
        return cls(
            search_halfwidth_px=float(data["search_halfwidth_px"]),
            radial_samples=int(data["radial_samples"]),
            aggregator=str(data["aggregator"]),
            grad_polarity=str(data["grad_polarity"]),
            min_theta_coverage=float(data["min_theta_coverage"]),
            min_theta_consistency=float(data["min_theta_consistency"]),
            allow_two_hypotheses=bool(data["allow_two_hypotheses"]),
            second_peak_min_rel=float(data["second_peak_min_rel"]),
            refine_halfwidth_px=float(data["refine_halfwidth_px"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "search_halfwidth_px": float(self.search_halfwidth_px),
            "radial_samples": int(self.radial_samples),
            "aggregator": str(self.aggregator),
            "grad_polarity": str(self.grad_polarity),
            "min_theta_coverage": float(self.min_theta_coverage),
            "min_theta_consistency": float(self.min_theta_consistency),
            "allow_two_hypotheses": bool(self.allow_two_hypotheses),
            "second_peak_min_rel": float(self.second_peak_min_rel),
            "refine_halfwidth_px": float(self.refine_halfwidth_px),
        }


@dataclass(slots=True)
class RansacConfig:
    max_iters: int = 2000
    inlier_threshold: float = 5.0
    min_inliers: int = 6
    seed: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RansacConfig":
        data = _require_mapping(data, name="data")
        return cls(
            max_iters=int(data["max_iters"]),
            inlier_threshold=float(data["inlier_threshold"]),
            min_inliers=int(data["min_inliers"]),
            seed=int(data["seed"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_iters": int(self.max_iters),
            "inlier_threshold": float(self.inlier_threshold),
            "min_inliers": int(self.min_inliers),
            "seed": int(self.seed),
        }


@dataclass(slots=True)
class SelfUndistortConfig:
    """Self-undistort estimation settings.

    Self-undistort is on when :attr:`DetectConfig.self_undistort` is set to an
    instance of this class and off when it is ``None``.
    """

    lambda_range: list[float] = field(default_factory=lambda: [-8e-7, 8e-7])
    max_evals: int = 40
    min_markers: int = 6
    improvement_threshold: float = 0.01
    min_abs_improvement: float = 1e-4
    trim_fraction: float = 0.1
    min_lambda_abs: float = 5e-9
    reject_range_edge: bool = True
    range_edge_margin_frac: float = 0.02
    validation_min_markers: int = 24
    validation_abs_improvement_px: float = 0.05
    validation_rel_improvement: float = 0.03

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SelfUndistortConfig":
        data = _require_mapping(data, name="data")
        return cls(
            lambda_range=[float(data["lambda_range"][0]), float(data["lambda_range"][1])],
            max_evals=int(data["max_evals"]),
            min_markers=int(data["min_markers"]),
            improvement_threshold=float(data["improvement_threshold"]),
            min_abs_improvement=float(data["min_abs_improvement"]),
            trim_fraction=float(data["trim_fraction"]),
            min_lambda_abs=float(data["min_lambda_abs"]),
            reject_range_edge=bool(data["reject_range_edge"]),
            range_edge_margin_frac=float(data["range_edge_margin_frac"]),
            validation_min_markers=int(data["validation_min_markers"]),
            validation_abs_improvement_px=float(data["validation_abs_improvement_px"]),
            validation_rel_improvement=float(data["validation_rel_improvement"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lambda_range": [float(self.lambda_range[0]), float(self.lambda_range[1])],
            "max_evals": int(self.max_evals),
            "min_markers": int(self.min_markers),
            "improvement_threshold": float(self.improvement_threshold),
            "min_abs_improvement": float(self.min_abs_improvement),
            "trim_fraction": float(self.trim_fraction),
            "min_lambda_abs": float(self.min_lambda_abs),
            "reject_range_edge": bool(self.reject_range_edge),
            "range_edge_margin_frac": float(self.range_edge_margin_frac),
            "validation_min_markers": int(self.validation_min_markers),
            "validation_abs_improvement_px": float(self.validation_abs_improvement_px),
            "validation_rel_improvement": float(self.validation_rel_improvement),
        }


@dataclass(slots=True)
class IdCorrectionConfig:
    enable: bool = True
    auto_search_radius_outer_muls: list[float] = field(
        default_factory=lambda: [2.4, 2.9, 3.5, 4.2, 5.0]
    )
    consistency_outer_mul: float = 3.2
    consistency_min_neighbors: int = 1
    consistency_min_support_edges: int = 1
    consistency_max_contradiction_frac: float = 0.5
    soft_lock_exact_decode: bool = True
    min_votes: int = 2
    min_votes_recover: int = 1
    min_vote_weight_frac: float = 0.55
    h_reproj_gate_px: float = 30.0
    homography_fallback_enable: bool = True
    homography_min_trusted: int = 24
    homography_min_inliers: int = 12
    max_iters: int = 5
    remove_unverified: bool = False
    seed_min_confidence: float = 0.7

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IdCorrectionConfig":
        data = _require_mapping(data, name="data")
        return cls(
            enable=bool(data["enable"]),
            auto_search_radius_outer_muls=[float(v) for v in data["auto_search_radius_outer_muls"]],
            consistency_outer_mul=float(data["consistency_outer_mul"]),
            consistency_min_neighbors=int(data["consistency_min_neighbors"]),
            consistency_min_support_edges=int(data["consistency_min_support_edges"]),
            consistency_max_contradiction_frac=float(data["consistency_max_contradiction_frac"]),
            soft_lock_exact_decode=bool(data["soft_lock_exact_decode"]),
            min_votes=int(data["min_votes"]),
            min_votes_recover=int(data["min_votes_recover"]),
            min_vote_weight_frac=float(data["min_vote_weight_frac"]),
            h_reproj_gate_px=float(data["h_reproj_gate_px"]),
            homography_fallback_enable=bool(data["homography_fallback_enable"]),
            homography_min_trusted=int(data["homography_min_trusted"]),
            homography_min_inliers=int(data["homography_min_inliers"]),
            max_iters=int(data["max_iters"]),
            remove_unverified=bool(data["remove_unverified"]),
            seed_min_confidence=float(data["seed_min_confidence"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enable": bool(self.enable),
            "auto_search_radius_outer_muls": [float(v) for v in self.auto_search_radius_outer_muls],
            "consistency_outer_mul": float(self.consistency_outer_mul),
            "consistency_min_neighbors": int(self.consistency_min_neighbors),
            "consistency_min_support_edges": int(self.consistency_min_support_edges),
            "consistency_max_contradiction_frac": float(self.consistency_max_contradiction_frac),
            "soft_lock_exact_decode": bool(self.soft_lock_exact_decode),
            "min_votes": int(self.min_votes),
            "min_votes_recover": int(self.min_votes_recover),
            "min_vote_weight_frac": float(self.min_vote_weight_frac),
            "h_reproj_gate_px": float(self.h_reproj_gate_px),
            "homography_fallback_enable": bool(self.homography_fallback_enable),
            "homography_min_trusted": int(self.homography_min_trusted),
            "homography_min_inliers": int(self.homography_min_inliers),
            "max_iters": int(self.max_iters),
            "remove_unverified": bool(self.remove_unverified),
            "seed_min_confidence": float(self.seed_min_confidence),
        }


@dataclass(slots=True)
class InnerAsOuterRecoveryConfig:
    enable: bool = True
    ratio_threshold: float = 0.75
    k_neighbors: int = 6
    min_theta_consistency: float = 0.18
    min_theta_coverage: float = 0.4
    refine_halfwidth_px: float = 2.5
    size_gate_tolerance: float = 0.25

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InnerAsOuterRecoveryConfig":
        data = _require_mapping(data, name="data")
        return cls(
            enable=bool(data["enable"]),
            ratio_threshold=float(data["ratio_threshold"]),
            k_neighbors=int(data["k_neighbors"]),
            min_theta_consistency=float(data["min_theta_consistency"]),
            min_theta_coverage=float(data["min_theta_coverage"]),
            refine_halfwidth_px=float(data["refine_halfwidth_px"]),
            size_gate_tolerance=float(data["size_gate_tolerance"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enable": bool(self.enable),
            "ratio_threshold": float(self.ratio_threshold),
            "k_neighbors": int(self.k_neighbors),
            "min_theta_consistency": float(self.min_theta_consistency),
            "min_theta_coverage": float(self.min_theta_coverage),
            "refine_halfwidth_px": float(self.refine_halfwidth_px),
            "size_gate_tolerance": float(self.size_gate_tolerance),
        }


#: Config keys that nest under the ``"advanced"`` object in the Rust
#: ``DetectConfig`` JSON. Stable user-facing keys (``scale``,
#: ``circle_refinement``, ``self_undistort``) stay at the top level.
_ADVANCED_KEYS: frozenset[str] = frozenset(
    {
        "outer_estimation",
        "proposal",
        "seed_proposals",
        "edge_sample",
        "decode",
        "marker_spec",
        "inner_fit",
        "outer_fit",
        "projective_center",
        "photometric",
        "completion",
        "max_aspect_ratio",
        "dedup_radius",
        "use_global_filter",
        "geometric_verify",
        "ransac_homography",
        "id_correction",
        "inner_as_outer_recovery",
    }
)


class DetectConfig:
    """High-level detector configuration with typed section properties.

    Parameters
    ----------
    target:
        :class:`TargetLayout` used to derive default scale-coupled settings.
        Invalid target geometry raises :class:`ValueError` with the native
        error message.
    """

    def __init__(self, target: "TargetLayout") -> None:
        spec_json = _target_spec_json(target)
        self._target = target
        self._spec_json = spec_json
        self._core = _DetectConfigCore(spec_json)
        self._resolved_cache: dict[str, Any] | None = None
        self._version = 0

    def _refresh_snapshot(self) -> dict[str, Any]:
        self._resolved_cache = json.loads(self._core.dump_json())
        return self._resolved_cache

    def _resolved(self) -> dict[str, Any]:
        if self._resolved_cache is None:
            return self._refresh_snapshot()
        return self._resolved_cache

    def _snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._resolved())

    def _config_json(self) -> str:
        return json.dumps(self._resolved(), separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        """Return a snapshot of the fully resolved config dictionary."""
        return self._snapshot()

    @staticmethod
    def _nest_overlay(overlay: Mapping[str, Any]) -> dict[str, Any]:
        """Route an overlay's keys to the Rust JSON layout.

        Keys in :data:`_ADVANCED_KEYS` are wrapped under an ``"advanced"``
        object; stable keys stay at the top level.
        """
        top: dict[str, Any] = {}
        advanced: dict[str, Any] = {}
        for key, value in overlay.items():
            if str(key) in _ADVANCED_KEYS:
                advanced[str(key)] = value
            else:
                top[str(key)] = value
        if advanced:
            top["advanced"] = advanced
        return top

    def _resolved_value(self, key: str) -> Any:
        """Read a config section/field, transparently looking under ``advanced``."""
        resolved = self._resolved()
        if key in _ADVANCED_KEYS:
            return resolved["advanced"][key]
        return resolved[key]

    def _patch_cached_overlay(self, overlay: Mapping[str, Any]) -> None:
        if self._resolved_cache is None:
            return
        for key, value in overlay.items():
            key = str(key)
            if key in _ADVANCED_KEYS:
                advanced = self._resolved_cache.get("advanced")
                if not isinstance(advanced, dict):
                    self._refresh_snapshot()
                    return
                advanced[key] = copy.deepcopy(value)
            else:
                self._resolved_cache[key] = copy.deepcopy(value)

    def _patch_cached_section_field(self, section_name: str, field_name: str, value: Any) -> None:
        if self._resolved_cache is None:
            return
        container = self._resolved_cache
        if section_name in _ADVANCED_KEYS:
            advanced = self._resolved_cache.get("advanced")
            if not isinstance(advanced, dict):
                self._refresh_snapshot()
                return
            container = advanced
        section = container.get(section_name)
        if not isinstance(section, dict):
            self._refresh_snapshot()
            return
        section[field_name] = copy.deepcopy(value)

    def _apply_overlay(self, overlay: dict[str, Any], *, refresh: bool = False) -> None:
        payload = dict(overlay)
        self._core.apply_overlay_json(json.dumps(self._nest_overlay(payload)))
        if refresh:
            self._refresh_snapshot()
        else:
            self._patch_cached_overlay(payload)
        self._version += 1

    def _apply_section_field_overlay(
        self,
        section_name: str,
        section: Any,
        field_name: str,
        value: Any,
    ) -> None:
        self._core.apply_overlay_json(
            json.dumps(self._nest_overlay({section_name: section.to_dict()}))
        )
        self._patch_cached_section_field(section_name, field_name, value)
        self._version += 1

    @property
    def target(self) -> "TargetLayout":
        """The target layout this config was built from (read-only)."""
        return self._target

    @property
    def scale(self) -> ScaleMode:
        """Scale strategy: :class:`FixedScale` (default), :class:`AdaptiveScale`
        or :class:`TiersScale`. Every ``Detector`` method honours it; the
        adaptive and tiers modes cannot be combined with a mapper or
        :attr:`self_undistort` (detection raises ``ValueError``)."""
        return _scale_mode_from_dict(self._resolved()["scale"])

    @scale.setter
    def scale(self, value: ScaleMode) -> None:
        if not isinstance(value, (FixedScale, AdaptiveScale, TiersScale)):
            raise TypeError("scale must be FixedScale, AdaptiveScale or TiersScale")
        self._apply_overlay({"scale": value.to_dict()}, refresh=True)

    @property
    def marker_scale(self) -> MarkerScalePrior:
        """The fixed scale prior (``scale`` must be :class:`FixedScale`).

        Setting it selects ``FixedScale(value)``.
        """
        scale = self.scale
        if not isinstance(scale, FixedScale):
            raise ValueError(f"marker_scale is defined for the fixed scale mode only, not {scale!r}")
        return scale.prior

    @marker_scale.setter
    def marker_scale(self, value: MarkerScalePrior) -> None:
        if not isinstance(value, MarkerScalePrior):
            raise TypeError("marker_scale must be MarkerScalePrior")
        self.scale = FixedScale(prior=value)

    @property
    def inner_fit(self) -> InnerFitConfig:
        return InnerFitConfig.from_dict(self._resolved_value("inner_fit"))

    @inner_fit.setter
    def inner_fit(self, value: InnerFitConfig) -> None:
        if not isinstance(value, InnerFitConfig):
            raise TypeError("inner_fit must be InnerFitConfig")
        self._apply_overlay({"inner_fit": value.to_dict()}, refresh=True)

    @property
    def outer_fit(self) -> OuterFitConfig:
        return OuterFitConfig.from_dict(self._resolved_value("outer_fit"))

    @outer_fit.setter
    def outer_fit(self, value: OuterFitConfig) -> None:
        if not isinstance(value, OuterFitConfig):
            raise TypeError("outer_fit must be OuterFitConfig")
        self._apply_overlay({"outer_fit": value.to_dict()}, refresh=True)

    @property
    def completion(self) -> CompletionConfig:
        return CompletionConfig.from_dict(self._resolved_value("completion"))

    @completion.setter
    def completion(self, value: CompletionConfig) -> None:
        if not isinstance(value, CompletionConfig):
            raise TypeError("completion must be CompletionConfig")
        self._apply_overlay({"completion": value.to_dict()}, refresh=True)

    @property
    def projective_center(self) -> ProjectiveCenterConfig:
        return ProjectiveCenterConfig.from_dict(self._resolved_value("projective_center"))

    @projective_center.setter
    def projective_center(self, value: ProjectiveCenterConfig) -> None:
        if not isinstance(value, ProjectiveCenterConfig):
            raise TypeError("projective_center must be ProjectiveCenterConfig")
        self._apply_overlay({"projective_center": value.to_dict()}, refresh=True)

    @property
    def photometric(self) -> PhotometricConfig:
        return PhotometricConfig.from_dict(self._resolved_value("photometric"))

    @photometric.setter
    def photometric(self, value: PhotometricConfig) -> None:
        if not isinstance(value, PhotometricConfig):
            raise TypeError("photometric must be PhotometricConfig")
        self._apply_overlay({"photometric": value.to_dict()}, refresh=True)

    @property
    def seed_proposals(self) -> SeedProposalConfig:
        return SeedProposalConfig.from_dict(self._resolved_value("seed_proposals"))

    @seed_proposals.setter
    def seed_proposals(self, value: SeedProposalConfig) -> None:
        if not isinstance(value, SeedProposalConfig):
            raise TypeError("seed_proposals must be SeedProposalConfig")
        self._apply_overlay({"seed_proposals": value.to_dict()}, refresh=True)

    @property
    def proposal(self) -> ProposalConfig:
        return ProposalConfig.from_dict(self._resolved_value("proposal"))

    @proposal.setter
    def proposal(self, value: ProposalConfig) -> None:
        if not isinstance(value, ProposalConfig):
            raise TypeError("proposal must be ProposalConfig")
        self._apply_overlay({"proposal": value.to_dict()}, refresh=True)

    @property
    def edge_sample(self) -> EdgeSampleConfig:
        return EdgeSampleConfig.from_dict(self._resolved_value("edge_sample"))

    @edge_sample.setter
    def edge_sample(self, value: EdgeSampleConfig) -> None:
        if not isinstance(value, EdgeSampleConfig):
            raise TypeError("edge_sample must be EdgeSampleConfig")
        self._apply_overlay({"edge_sample": value.to_dict()}, refresh=True)

    @property
    def decode(self) -> DecodeConfig:
        return DecodeConfig.from_dict(self._resolved_value("decode"))

    @decode.setter
    def decode(self, value: DecodeConfig) -> None:
        if not isinstance(value, DecodeConfig):
            raise TypeError("decode must be DecodeConfig")
        self._apply_overlay({"decode": value.to_dict()}, refresh=True)

    @property
    def marker_spec(self) -> MarkerSpecConfig:
        return MarkerSpecConfig.from_dict(self._resolved_value("marker_spec"))

    @marker_spec.setter
    def marker_spec(self, value: MarkerSpecConfig) -> None:
        if not isinstance(value, MarkerSpecConfig):
            raise TypeError("marker_spec must be MarkerSpecConfig")
        self._apply_overlay({"marker_spec": value.to_dict()}, refresh=True)

    @property
    def outer_estimation(self) -> OuterEstimationConfig:
        return OuterEstimationConfig.from_dict(self._resolved_value("outer_estimation"))

    @outer_estimation.setter
    def outer_estimation(self, value: OuterEstimationConfig) -> None:
        if not isinstance(value, OuterEstimationConfig):
            raise TypeError("outer_estimation must be OuterEstimationConfig")
        self._apply_overlay({"outer_estimation": value.to_dict()}, refresh=True)

    @property
    def ransac_homography(self) -> RansacConfig:
        return RansacConfig.from_dict(self._resolved_value("ransac_homography"))

    @ransac_homography.setter
    def ransac_homography(self, value: RansacConfig) -> None:
        if not isinstance(value, RansacConfig):
            raise TypeError("ransac_homography must be RansacConfig")
        self._apply_overlay({"ransac_homography": value.to_dict()}, refresh=True)

    @property
    def self_undistort(self) -> SelfUndistortConfig | None:
        """Self-undistort settings, or ``None`` (the default) when it is off."""
        resolved = self._resolved()["self_undistort"]
        return None if resolved is None else SelfUndistortConfig.from_dict(resolved)

    @self_undistort.setter
    def self_undistort(self, value: SelfUndistortConfig | None) -> None:
        if value is not None and not isinstance(value, SelfUndistortConfig):
            raise TypeError("self_undistort must be SelfUndistortConfig or None")
        payload = None if value is None else value.to_dict()
        self._apply_overlay({"self_undistort": payload}, refresh=True)

    @property
    def id_correction(self) -> IdCorrectionConfig:
        return IdCorrectionConfig.from_dict(self._resolved_value("id_correction"))

    @id_correction.setter
    def id_correction(self, value: IdCorrectionConfig) -> None:
        if not isinstance(value, IdCorrectionConfig):
            raise TypeError("id_correction must be IdCorrectionConfig")
        self._apply_overlay({"id_correction": value.to_dict()}, refresh=True)

    @property
    def inner_as_outer_recovery(self) -> InnerAsOuterRecoveryConfig:
        return InnerAsOuterRecoveryConfig.from_dict(self._resolved_value("inner_as_outer_recovery"))

    @inner_as_outer_recovery.setter
    def inner_as_outer_recovery(self, value: InnerAsOuterRecoveryConfig) -> None:
        if not isinstance(value, InnerAsOuterRecoveryConfig):
            raise TypeError("inner_as_outer_recovery must be InnerAsOuterRecoveryConfig")
        self._apply_overlay({"inner_as_outer_recovery": value.to_dict()}, refresh=True)

    @property
    def circle_refinement(self) -> CircleRefinementMethod:
        resolved = self._resolved()
        return _circle_refinement_from_wire(str(resolved["circle_refinement"]))

    @circle_refinement.setter
    def circle_refinement(self, value: CircleRefinementMethod) -> None:
        self._apply_overlay({"circle_refinement": _circle_refinement_to_wire(value)})

    @property
    def min_confidence(self) -> float:
        """Minimum marker confidence (0 to 1) reported: the recall/accuracy knob."""
        return float(self._resolved()["min_confidence"])

    @min_confidence.setter
    def min_confidence(self, value: float) -> None:
        self._apply_overlay({"min_confidence": float(value)})

    @property
    def dedup_radius(self) -> float:
        return float(self._resolved_value("dedup_radius"))

    @dedup_radius.setter
    def dedup_radius(self, value: float) -> None:
        self._apply_overlay({"dedup_radius": float(value)})

    @property
    def max_aspect_ratio(self) -> float:
        return float(self._resolved_value("max_aspect_ratio"))

    @max_aspect_ratio.setter
    def max_aspect_ratio(self, value: float) -> None:
        self._apply_overlay({"max_aspect_ratio": float(value)})

    @property
    def inner_fit_required(self) -> bool:
        return bool(self.inner_fit.require_inner_fit)

    @inner_fit_required.setter
    def inner_fit_required(self, value: bool) -> None:
        section = self.inner_fit
        parsed = bool(value)
        section.require_inner_fit = parsed
        self._apply_section_field_overlay("inner_fit", section, "require_inner_fit", parsed)

    @property
    def homography_inlier_threshold_px(self) -> float:
        return float(self.ransac_homography.inlier_threshold)

    @homography_inlier_threshold_px.setter
    def homography_inlier_threshold_px(self, value: float) -> None:
        section = self.ransac_homography
        parsed = float(value)
        section.inlier_threshold = parsed
        self._apply_section_field_overlay(
            "ransac_homography",
            section,
            "inlier_threshold",
            parsed,
        )

    @property
    def completion_enable(self) -> bool:
        return bool(self.completion.enable)

    @completion_enable.setter
    def completion_enable(self, value: bool) -> None:
        section = self.completion
        parsed = bool(value)
        section.enable = parsed
        self._apply_section_field_overlay("completion", section, "enable", parsed)

    @property
    def use_global_filter(self) -> bool:
        return bool(self._resolved_value("use_global_filter"))

    @use_global_filter.setter
    def use_global_filter(self, value: bool) -> None:
        self._apply_overlay({"use_global_filter": bool(value)})

    @property
    def geometric_verify(self) -> bool:
        return bool(self._resolved_value("geometric_verify"))

    @geometric_verify.setter
    def geometric_verify(self, value: bool) -> None:
        self._apply_overlay({"geometric_verify": bool(value)})

    @property
    def self_undistort_enable(self) -> bool:
        """Whether :attr:`self_undistort` is set."""
        return self.self_undistort is not None

    @self_undistort_enable.setter
    def self_undistort_enable(self, value: bool) -> None:
        if not bool(value):
            self.self_undistort = None
        elif self.self_undistort is None:
            self.self_undistort = SelfUndistortConfig()


class Detector:
    """High-level detector wrapper.

    Parameters
    ----------
    config:
        Detection configuration.
    """

    def __init__(self, config: DetectConfig) -> None:
        if not isinstance(config, DetectConfig):
            raise TypeError("config must be DetectConfig")
        self._config = config
        self._core = _DetectorCore(config._spec_json, config._config_json())
        self._core_config_version = config._version

    @classmethod
    def from_target(cls, target: "TargetLayout") -> "Detector":
        """Build a detector with default config from a target layout."""
        return cls(DetectConfig(target))

    @classmethod
    def with_config(cls, config: DetectConfig) -> "Detector":
        return cls(config)

    @property
    def target(self) -> "TargetLayout":
        """The target layout backing this detector (read-only)."""
        return self._config.target

    @property
    def config(self) -> DetectConfig:
        return self._config

    def propose(self, image: np.ndarray | str | Path) -> list[Proposal]:
        """Run the proposal stage only and return candidate centers."""
        proposals_json = self._propose_impl(image=image)
        return [Proposal.from_dict(p) for p in json.loads(proposals_json)]

    def propose_with_heatmap(self, image: np.ndarray | str | Path) -> ProposalResult:
        """Run the proposal stage and return the proposals plus vote heatmap."""
        diagnostics_json, accumulator = self._propose_with_heatmap_impl(image=image)
        return _proposal_result_from_payload(diagnostics_json, accumulator)

    def detect(self, image: np.ndarray | str | Path) -> DetectionResult:
        """Run detection on a NumPy image or image path.

        Accepted array inputs:
        - grayscale: `(H, W)`, `dtype=uint8`
        - RGB/RGBA: `(H, W, 3|4)`, `dtype=uint8`

        Runs the strategy :attr:`DetectConfig.scale` selects, with
        :attr:`DetectConfig.self_undistort` when it is set. Self-undistort
        composes with :class:`FixedScale` only; other combinations raise
        :class:`ValueError`.
        """
        result_json = self._detect_impl(image=image, mapper_payload=None)
        return DetectionResult.from_dict(json.loads(result_json))

    def detect_with_mapper(
        self,
        image: np.ndarray | str | Path,
        mapper: CameraModel | DivisionModel,
    ) -> DetectionResult:
        """Run two-pass detection with an explicit pixel mapper.

        Raises :class:`ValueError` unless :attr:`DetectConfig.scale` is
        :class:`FixedScale` and :attr:`DetectConfig.self_undistort` is ``None``.
        """
        payload = _coerce_mapper_payload(mapper)
        result_json = self._detect_impl(image=image, mapper_payload=payload)
        return DetectionResult.from_dict(json.loads(result_json))

    def detect_with_diagnostics(
        self,
        image: np.ndarray | str | Path,
    ) -> tuple[DetectionResult, DetectionDiagnostics]:
        """Run detection and also return opt-in detection diagnostics.

        Behaves exactly like :meth:`detect` — the returned
        :class:`DetectionResult` is identical — but additionally yields a
        :class:`DetectionDiagnostics` carrying per-marker fit/decode metrics,
        raw edge sample points, stage provenance, and homography RANSAC
        statistics. ``diagnostics.markers`` is aligned 1:1 with
        ``result.detected_markers``.
        """
        combined_json = self._detect_with_diagnostics_impl(
            image=image, mapper_payload=None
        )
        return _split_detection_with_diagnostics(combined_json)

    def detect_with_mapper_diagnostics(
        self,
        image: np.ndarray | str | Path,
        mapper: CameraModel | DivisionModel,
    ) -> tuple[DetectionResult, DetectionDiagnostics]:
        """Two-pass detection with a pixel mapper, returning diagnostics too.

        Mapper-variant counterpart of :meth:`detect_with_diagnostics`.
        """
        payload = _coerce_mapper_payload(mapper)
        combined_json = self._detect_with_diagnostics_impl(
            image=image, mapper_payload=payload
        )
        return _split_detection_with_diagnostics(combined_json)

    def detect_adaptive(
        self,
        image: np.ndarray | str | Path,
        nominal_diameter_px: float | None = None,
    ) -> DetectionResult:
        """Run robust adaptive detection.

        Parameters
        ----------
        image:
            NumPy image array or image path.
        nominal_diameter_px:
            Optional expected marker diameter in pixels. When provided, adaptive
            mode includes a focused two-tier bracket around the hint as its
            primary candidate, while still keeping fallback candidates enabled.
            Must be finite and > 0.

        Runs the config with its scale replaced by
        ``AdaptiveScale(nominal_diameter_px)``; the same as :meth:`detect`
        with that scale set. Raises :class:`ValueError` when
        :attr:`DetectConfig.self_undistort` is set.
        """
        parsed_hint = _parse_nominal_diameter_hint(nominal_diameter_px)
        if parsed_hint is None:
            result_json = self._detect_adaptive_impl(image=image)
        else:
            result_json = self._detect_adaptive_with_hint_impl(
                image=image, nominal_diameter_px=parsed_hint
            )
        return DetectionResult.from_dict(json.loads(result_json))

    def detect_adaptive_with_diagnostics(
        self,
        image: np.ndarray | str | Path,
    ) -> tuple[DetectionResult, DetectionDiagnostics]:
        """Run robust adaptive detection and also return diagnostics.

        Adaptive counterpart of :meth:`detect_with_diagnostics`;
        ``diagnostics.markers`` is aligned 1:1 with ``result.detected_markers``.
        """
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            combined_json = self._core.detect_adaptive_with_diagnostics_array(image)
        else:
            combined_json = self._core.detect_adaptive_with_diagnostics_path(
                _coerce_path(image)
            )
        return _split_detection_with_diagnostics(combined_json)

    def detect_adaptive_with_hint(
        self,
        image: np.ndarray | str | Path,
        nominal_diameter_px: float | None = None,
    ) -> DetectionResult:
        """Compatibility alias for :meth:`detect_adaptive`.

        Deprecated: prefer :meth:`detect_adaptive(image, nominal_diameter_px=...)`.
        """
        warnings.warn(
            "Detector.detect_adaptive_with_hint is deprecated; "
            "use Detector.detect_adaptive(image, nominal_diameter_px=...)",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.detect_adaptive(image, nominal_diameter_px=nominal_diameter_px)

    def detect_multiscale(
        self,
        image: np.ndarray | str | Path,
        tiers: ScaleTiers,
    ) -> DetectionResult:
        """Run explicit multi-scale detection with caller-provided tiers."""
        if not isinstance(tiers, ScaleTiers):
            raise TypeError("tiers must be ScaleTiers")
        result_json = self._detect_multiscale_impl(image=image, tiers_payload=tiers._to_wire())
        return DetectionResult.from_dict(json.loads(result_json))

    def adaptive_tiers(
        self,
        image: np.ndarray | str | Path,
        nominal_diameter_px: float | None = None,
    ) -> ScaleTiers:
        """Return the tier set adaptive detection would use for `image`.

        Useful for debugging and reproducible experiments: inspect or persist
        selected tiers, then run :meth:`detect_multiscale` with that exact set.
        """
        parsed_hint = _parse_nominal_diameter_hint(nominal_diameter_px)
        tiers_json = self._adaptive_tiers_impl(image=image, nominal_diameter_px=parsed_hint)
        return ScaleTiers._from_wire(json.loads(tiers_json))

    def _propose_impl(
        self,
        *,
        image: np.ndarray | str | Path,
    ) -> str:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            return self._core.propose_array(image)

        image_path = _coerce_path(image)
        return self._core.propose_path(image_path)

    def _propose_with_heatmap_impl(
        self,
        *,
        image: np.ndarray | str | Path,
    ) -> tuple[str, np.ndarray]:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            proposals_json, accumulator = self._core.propose_with_heatmap_array(image)
            return proposals_json, np.asarray(accumulator, dtype=np.float32)

        image_path = _coerce_path(image)
        proposals_json, accumulator = self._core.propose_with_heatmap_path(image_path)
        return proposals_json, np.asarray(accumulator, dtype=np.float32)

    def _detect_impl(
        self,
        *,
        image: np.ndarray | str | Path,
        mapper_payload: Mapping[str, Any] | None,
    ) -> str:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            if mapper_payload is None:
                return self._core.detect_array(image)
            return self._core.detect_with_mapper_array(image, json.dumps(dict(mapper_payload)))

        image_path = _coerce_path(image)
        if mapper_payload is None:
            return self._core.detect_path(image_path)
        return self._core.detect_with_mapper_path(image_path, json.dumps(dict(mapper_payload)))

    def _detect_with_diagnostics_impl(
        self,
        *,
        image: np.ndarray | str | Path,
        mapper_payload: Mapping[str, Any] | None,
    ) -> str:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            if mapper_payload is None:
                return self._core.detect_with_diagnostics_array(image)
            return self._core.detect_with_mapper_diagnostics_array(
                image, json.dumps(dict(mapper_payload))
            )

        image_path = _coerce_path(image)
        if mapper_payload is None:
            return self._core.detect_with_diagnostics_path(image_path)
        return self._core.detect_with_mapper_diagnostics_path(
            image_path, json.dumps(dict(mapper_payload))
        )

    def _detect_adaptive_impl(
        self,
        *,
        image: np.ndarray | str | Path,
    ) -> str:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            return self._core.detect_adaptive_array(image)

        image_path = _coerce_path(image)
        return self._core.detect_adaptive_path(image_path)

    def _detect_adaptive_with_hint_impl(
        self,
        *,
        image: np.ndarray | str | Path,
        nominal_diameter_px: float | None,
    ) -> str:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            return self._core.detect_adaptive_with_hint_array(image, nominal_diameter_px)

        image_path = _coerce_path(image)
        return self._core.detect_adaptive_with_hint_path(image_path, nominal_diameter_px)

    def _detect_multiscale_impl(
        self,
        *,
        image: np.ndarray | str | Path,
        tiers_payload: Mapping[str, Any],
    ) -> str:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            return self._core.detect_multiscale_array(image, json.dumps(dict(tiers_payload)))

        image_path = _coerce_path(image)
        return self._core.detect_multiscale_path(image_path, json.dumps(dict(tiers_payload)))

    def _adaptive_tiers_impl(
        self,
        *,
        image: np.ndarray | str | Path,
        nominal_diameter_px: float | None,
    ) -> str:
        self._refresh_core_if_needed()
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            return self._core.adaptive_tiers_array(image, nominal_diameter_px)

        image_path = _coerce_path(image)
        return self._core.adaptive_tiers_path(image_path, nominal_diameter_px)

    def _refresh_core_if_needed(self) -> None:
        if self._core_config_version == self._config._version:
            return
        self._core = _DetectorCore(self._config._spec_json, self._config._config_json())
        self._core_config_version = self._config._version


__version__ = _package_version()


def _target_spec_json(target: "TargetLayout") -> str:
    """v6 spec JSON for a target layout handed to the native loaders."""
    if isinstance(target, TargetLayout):
        return target._spec_json_str()
    raise TypeError("target must be TargetLayout")


def _coerce_mapper_payload(
    mapper: "CameraModel | DivisionModel",
) -> Mapping[str, Any]:
    """Validate a pixel mapper and return its wire payload."""
    if isinstance(mapper, (CameraModel, DivisionModel)):
        return mapper._to_mapper_payload()
    raise TypeError("mapper must be CameraModel or DivisionModel")


def _split_detection_with_diagnostics(
    combined_json: str,
) -> tuple["DetectionResult", "DetectionDiagnostics"]:
    """Parse a `{"result": ..., "diagnostics": ...}` payload."""
    combined = json.loads(combined_json)
    result = DetectionResult.from_dict(combined["result"])
    diagnostics = DetectionDiagnostics.from_dict(combined["diagnostics"])
    return result, diagnostics


def _optional_cov2(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    return [[float(v) for v in row] for row in value]


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_vec2(value: Any) -> list[float] | None:
    if value is None:
        return None
    return [float(value[0]), float(value[1])]


def _optional_points(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    return [[float(p[0]), float(p[1])] for p in value]


def _optional_h(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    return [
        [float(value[0][0]), float(value[0][1]), float(value[0][2])],
        [float(value[1][0]), float(value[1][1]), float(value[1][2])],
        [float(value[2][0]), float(value[2][1]), float(value[2][2])],
    ]


def _set_optional(out: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        out[key] = value


def _validate_image_array(image: np.ndarray) -> None:
    if image.dtype != np.uint8:
        raise TypeError("image ndarray must have dtype=uint8")

    if image.ndim == 2:
        return

    if image.ndim == 3 and image.shape[2] in (3, 4):
        return

    raise TypeError("image ndarray must have shape (H, W) or (H, W, 3|4)")


def _parse_nominal_diameter_hint(value: float | None) -> float | None:
    if value is None:
        return None
    return _require_finite_positive_float(value, name="nominal_diameter_px")


def _circle_refinement_from_wire(value: str) -> CircleRefinementMethod:
    lowered = value.strip().lower()
    if lowered in {"none"}:
        return CircleRefinementMethod.NONE
    if lowered in {"projectivecenter", "projective_center"}:
        return CircleRefinementMethod.PROJECTIVE_CENTER
    if lowered == "photometric":
        return CircleRefinementMethod.PHOTOMETRIC
    raise ValueError(f"unknown circle refinement value: {value!r}")


def _circle_refinement_to_wire(value: CircleRefinementMethod) -> str:
    if value == CircleRefinementMethod.NONE:
        return "None"
    if value == CircleRefinementMethod.PROJECTIVE_CENTER:
        return "ProjectiveCenter"
    if value == CircleRefinementMethod.PHOTOMETRIC:
        return "Photometric"
    raise ValueError(f"unsupported circle refinement value: {value!r}")


def _proposal_marker_scale_prior(
    marker_diameter: float | None,
    marker_diameter_min: float | None,
    marker_diameter_max: float | None,
) -> MarkerScalePrior | None:
    if marker_diameter is not None:
        if marker_diameter_min is not None or marker_diameter_max is not None:
            raise ValueError(
                "marker_diameter cannot be combined with marker_diameter_min/max"
            )
        return MarkerScalePrior.from_nominal_diameter_px(
            _require_finite_positive_float(marker_diameter, name="marker_diameter")
        )

    if marker_diameter_min is None and marker_diameter_max is None:
        return None

    if marker_diameter_min is None:
        marker_diameter_min = marker_diameter_max
    if marker_diameter_max is None:
        marker_diameter_max = marker_diameter_min

    return MarkerScalePrior(
        _require_finite_positive_float(marker_diameter_min, name="marker_diameter_min"),
        _require_finite_positive_float(marker_diameter_max, name="marker_diameter_max"),
    )


def _resolve_size_aware_proposal_inputs(
    *,
    target: TargetLayout | str | Path | None,
    marker_diameter: float | None,
    marker_diameter_min: float | None,
    marker_diameter_max: float | None,
) -> tuple[TargetLayout, MarkerScalePrior] | None:
    marker_scale = _proposal_marker_scale_prior(
        marker_diameter, marker_diameter_min, marker_diameter_max
    )
    if target is None and marker_scale is None:
        return None
    if target is None:
        raise ValueError("target is required when marker_diameter* is provided")
    target_layout = _coerce_target_layout(target)
    if marker_scale is None:
        marker_scale = DetectConfig(target_layout).marker_scale
    return target_layout, marker_scale


def _propose_free_impl(
    image: np.ndarray | str | Path,
    *,
    config: ProposalConfig | None,
    target: TargetLayout | str | Path | None,
    marker_diameter: float | None,
    marker_diameter_min: float | None,
    marker_diameter_max: float | None,
) -> list[Proposal]:
    size_aware = _resolve_size_aware_proposal_inputs(
        target=target,
        marker_diameter=marker_diameter,
        marker_diameter_min=marker_diameter_min,
        marker_diameter_max=marker_diameter_max,
    )
    if config is not None and size_aware is not None:
        raise ValueError("config cannot be combined with target or marker_diameter*")
    if config is not None and not isinstance(config, ProposalConfig):
        raise TypeError("config must be ProposalConfig or None")

    if size_aware is not None:
        target_layout, marker_scale = size_aware
        spec_json = _target_spec_json(target_layout)
        marker_scale_json = json.dumps(marker_scale.to_dict())
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            proposals_json = _proposal_with_scale_json_array(
                image, spec_json, marker_scale_json
            )
        else:
            proposals_json = _proposal_with_scale_json_path(
                _coerce_path(image), spec_json, marker_scale_json
            )
        return [Proposal.from_dict(p) for p in json.loads(proposals_json)]

    active_config = ProposalConfig() if config is None else config
    config_json = json.dumps(active_config.to_dict())
    if isinstance(image, np.ndarray):
        _validate_image_array(image)
        proposals_json = _proposal_json_array(image, config_json)
    else:
        proposals_json = _proposal_json_path(_coerce_path(image), config_json)
    return [Proposal.from_dict(p) for p in json.loads(proposals_json)]


def _propose_with_heatmap_free_impl(
    image: np.ndarray | str | Path,
    *,
    config: ProposalConfig | None,
    target: TargetLayout | str | Path | None,
    marker_diameter: float | None,
    marker_diameter_min: float | None,
    marker_diameter_max: float | None,
) -> ProposalResult:
    size_aware = _resolve_size_aware_proposal_inputs(
        target=target,
        marker_diameter=marker_diameter,
        marker_diameter_min=marker_diameter_min,
        marker_diameter_max=marker_diameter_max,
    )
    if config is not None and size_aware is not None:
        raise ValueError("config cannot be combined with target or marker_diameter*")
    if config is not None and not isinstance(config, ProposalConfig):
        raise TypeError("config must be ProposalConfig or None")

    if size_aware is not None:
        target_layout, marker_scale = size_aware
        spec_json = _target_spec_json(target_layout)
        marker_scale_json = json.dumps(marker_scale.to_dict())
        if isinstance(image, np.ndarray):
            _validate_image_array(image)
            diagnostics_json, accumulator = _proposal_result_with_scale_payload_array(
                image, spec_json, marker_scale_json
            )
        else:
            diagnostics_json, accumulator = _proposal_result_with_scale_payload_path(
                _coerce_path(image), spec_json, marker_scale_json
            )
        return _proposal_result_from_payload(diagnostics_json, accumulator)

    active_config = ProposalConfig() if config is None else config
    config_json = json.dumps(active_config.to_dict())
    if isinstance(image, np.ndarray):
        _validate_image_array(image)
        diagnostics_json, accumulator = _proposal_result_payload_array(image, config_json)
    else:
        diagnostics_json, accumulator = _proposal_result_payload_path(
            _coerce_path(image), config_json
        )
    return _proposal_result_from_payload(diagnostics_json, accumulator)


def propose(
    image: np.ndarray | str | Path,
    config: ProposalConfig | None = None,
    *,
    target: TargetLayout | str | Path | None = None,
    marker_diameter: float | None = None,
    marker_diameter_min: float | None = None,
    marker_diameter_max: float | None = None,
) -> list[Proposal]:
    """Run the proposal stage without explicitly constructing a detector."""
    return _propose_free_impl(
        image,
        config=config,
        target=target,
        marker_diameter=marker_diameter,
        marker_diameter_min=marker_diameter_min,
        marker_diameter_max=marker_diameter_max,
    )


def propose_with_heatmap(
    image: np.ndarray | str | Path,
    config: ProposalConfig | None = None,
    *,
    target: TargetLayout | str | Path | None = None,
    marker_diameter: float | None = None,
    marker_diameter_min: float | None = None,
    marker_diameter_max: float | None = None,
) -> ProposalResult:
    """Run proposal-stage diagnostics without explicitly constructing a detector."""
    return _propose_with_heatmap_free_impl(
        image,
        config=config,
        target=target,
        marker_diameter=marker_diameter,
        marker_diameter_min=marker_diameter_min,
        marker_diameter_max=marker_diameter_max,
    )


__all__ = [
    "TargetLayout",
    "HexGeometry",
    "RectGeometry",
    "LatticeGeometry",
    "RingGeometry",
    "Coded16",
    "Plain",
    "MarkerCoding",
    "OriginFiducials",
    "CircleRefinementMethod",
    "MarkerSpecConfig",
    "MarkerScalePrior",
    "FixedScale",
    "AdaptiveScale",
    "TiersScale",
    "ScaleMode",
    "RansacFitConfig",
    "InnerFitConfig",
    "OuterFitConfig",
    "CompletionConfig",
    "ProjectiveCenterConfig",
    "PhotometricConfig",
    "PhotometricMetrics",
    "SeedProposalConfig",
    "ProposalConfig",
    "EdgeSampleConfig",
    "DecodeConfig",
    "OuterEstimationConfig",
    "RansacConfig",
    "SelfUndistortConfig",
    "IdCorrectionConfig",
    "InnerAsOuterRecoveryConfig",
    "ScaleTier",
    "ScaleTiers",
    "DetectConfig",
    "Detector",
    "CameraIntrinsics",
    "RadialTangentialDistortion",
    "CameraModel",
    "DivisionModel",
    "Proposal",
    "ProposalResult",
    "ProposalDiagnostics",
    "propose",
    "propose_with_heatmap",
    "DetectionResult",
    "DetectedMarker",
    "FitMetrics",
    "DecodeMetrics",
    "RansacStats",
    "SelfUndistortResult",
    "Ellipse",
    "DetectionFrame",
    "__version__",
]
