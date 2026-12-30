"""Public Python API for the ringgrid detector.

This module exposes a native detector backed by Rust (`PyO3` extension) and a
typed Python surface that feels idiomatic in notebooks and applications.

Typical flow:
1. Build/load a :class:`TargetLayout`.
2. Construct :class:`DetectConfig` and :class:`Detector`.
   :attr:`DetectConfig.scale` picks the scale strategy (:class:`FixedScale`,
   :class:`AdaptiveScale` or :class:`TiersScale`).
3. Call :meth:`Detector.detect` (or :meth:`Detector.detect_with_mapper` /
   :meth:`Detector.detect_with_diagnostics`).
4. Consume :class:`DetectionResult` in memory, JSON, or via plotting.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import Field, dataclass, field, fields
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, ClassVar, Generic, Literal, Mapping, NamedTuple, TypeVar, overload

import numpy as np

from ._ringgrid import (
    DetectConfigCore as _DetectConfigCore,
    DetectorCore as _DetectorCore,
    canonical_target_spec_json as _canonical_target_spec_json,
    coded_hex_target_json as _coded_hex_target_json,
    coded_rect_target_json as _coded_rect_target_json,
    default_marker_scale_prior_json as _default_marker_scale_prior_json,
    lens_working_to_image as _lens_working_to_image,
    package_version as _package_version,
    plain_hex_target_json as _plain_hex_target_json,
    plain_rect_target_json as _plain_rect_target_json,
    propose as _propose,
    propose_with_heatmap as _propose_with_heatmap,
    render_fitted_screen_target as _render_fitted_screen_target,
    render_target_bundle as _render_target_bundle,
    scale_tiers_four_tier_wide_json as _scale_tiers_four_tier_wide_json,
    scale_tiers_two_tier_standard_json as _scale_tiers_two_tier_standard_json,
    target_fiducial_dots_mm as _target_fiducial_dots_mm,
    target_page_size_mm as _target_page_size_mm,
    target_preset_json as _target_preset_json,
    target_with_code_period_json as _target_with_code_period_json,
    write_target_dxf as _write_target_dxf,
    write_target_png as _write_target_png,
    write_target_svg as _write_target_svg,
)

_T = TypeVar("_T")
_S = TypeVar("_S", bound="_JsonObject")

#: Metadata of a section field the native config derives.
_DERIVED = {"derived": True}


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _require_type(value: Any, expected: type[_T], *, name: str) -> _T:
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be {expected.__name__}, not {type(value).__name__}")
    return value


def _dumps(value: Any) -> str:
    """JSON text for the native module; NumPy scalars and arrays are accepted."""

    def to_json(leaf: Any) -> Any:
        if isinstance(leaf, (np.generic, np.ndarray)):
            return leaf.tolist()
        raise TypeError(f"{leaf!r} is not a number, a string, a list or a mapping")

    try:
        return json.dumps(value, allow_nan=False, default=to_json)
    except ValueError as err:
        raise ValueError(f"numbers must be finite: {value}") from err


def _fields(value: Any) -> tuple[Field[Any], ...]:
    return fields(value)


class _JsonObject:
    """JSON form of the input values: an object with one key per field. An
    omitted key takes the field's default, an unknown one is an error."""

    __slots__ = ()

    def __post_init__(self) -> None:
        # A list would let a frozen section change behind the config's back.
        for f in _fields(self):
            value = getattr(self, f.name)
            if isinstance(value, list):
                object.__setattr__(self, f.name, tuple(value))

    @classmethod
    def from_dict(cls: type[_S], data: Mapping[str, Any]) -> _S:
        """Construct from the mapping :meth:`to_dict` gives."""
        values = dict(_require_mapping(data, name="data"))
        for f in _fields(cls):
            value = values.get(f.name)
            if isinstance(f.default, _JsonObject) and isinstance(value, Mapping):
                # A partial `ransac` keeps the section's other defaults.
                values[f.name] = type(f.default).from_dict({**f.default.to_dict(), **value})
        _reject_unknown(cls, values, {f.name for f in _fields(cls)})
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """The JSON form, as in the native config."""
        out: dict[str, Any] = {}
        for f in _fields(self):
            value = getattr(self, f.name)
            if value is None and "derived" in f.metadata:
                continue
            if isinstance(value, _JsonObject):
                value = value.to_dict()
            out[f.name] = list(value) if isinstance(value, tuple) else value
        return out


def _reject_unknown(cls: type, data: Mapping[str, Any], known: set[str]) -> None:
    unknown = sorted(str(key) for key in data if key not in known)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown field {unknown[0]!r}")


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


class DetectionFrame(str, Enum):
    """Coordinate frame used in detection outputs."""

    IMAGE = "image"
    WORKING = "working"


class CircleRefinementMethod(str, Enum):
    """How marker centres are corrected for perspective and blur.

    - ``NONE``: no correction; centres are ellipse centres.
    - ``PROJECTIVE_CENTER`` (default): estimated from both ellipses, then a
      joint fit of both rims once the board homography is known.
    - ``PHOTOMETRIC``: a fit of each marker's blurred print. The most precise
      under blur, reports a covariance per centre, costs milliseconds per
      marker.
    """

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
    def from_dict(cls, data: Mapping[str, Any]) -> HexGeometry:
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
    def from_dict(cls, data: Mapping[str, Any]) -> RectGeometry:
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
    def from_dict(cls, data: Mapping[str, Any]) -> RingGeometry:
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
    def from_dict(cls, data: Mapping[str, Any]) -> Coded16:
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
    def from_dict(cls, data: Mapping[str, Any]) -> Plain:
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
    def from_dict(cls, data: Mapping[str, Any]) -> OriginFiducials:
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
    def default_hex(cls) -> TargetLayout:
        """The classic 15-row hex lattice of coded rings (203 markers, 200 mm)."""
        return cls._from_spec(_target_preset_json("default_hex"))

    @classmethod
    def rect_24x24(cls) -> TargetLayout:
        """The 24×24 plain rect target: plain rings with origin dots."""
        return cls._from_spec(_target_preset_json("rect_24x24"))

    @classmethod
    def coded_hex(
        cls,
        pitch_mm: float,
        rows: int,
        long_row_cols: int,
        outer_radius_mm: float,
        inner_radius_mm: float,
        ring_width_mm: float,
        *,
        code_period: int = 1,
    ) -> TargetLayout:
        """Build a 16-sector coded hex target from direct geometry arguments.

        Uses the deterministic geometry-derived name the Rust preset assigns.
        ``code_period`` (``k``) codes only every ``k``-th cell along both
        lattice axes (see :class:`Coded16`); the default ``1`` codes every
        cell. Raises :class:`ValueError` if the geometry is invalid.
        """
        spec_json = _coded_hex_target_json(
            float(pitch_mm),
            int(rows),
            int(long_row_cols),
            float(outer_radius_mm),
            float(inner_radius_mm),
            float(ring_width_mm),
            int(code_period),
        )
        return cls._from_spec(spec_json)

    @classmethod
    def coded_rect(
        cls,
        pitch_mm: float,
        rows: int,
        cols: int,
        outer_radius_mm: float,
        inner_radius_mm: float,
        ring_width_mm: float,
        *,
        code_period: int = 1,
    ) -> TargetLayout:
        """Build a 16-sector coded rect target from direct geometry arguments.

        The rect counterpart of :meth:`coded_hex`, ``code_period`` included.
        Coded targets never carry origin dots — decoded IDs anchor the board
        directly. Raises :class:`ValueError` if the geometry is invalid.

        >>> sparse = TargetLayout.coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152, code_period=2)
        >>> sparse.coding.code_period
        2
        """
        spec_json = _coded_rect_target_json(
            float(pitch_mm),
            int(rows),
            int(cols),
            float(outer_radius_mm),
            float(inner_radius_mm),
            float(ring_width_mm),
            int(code_period),
        )
        return cls._from_spec(spec_json)

    def with_code_period(self, code_period: int) -> TargetLayout:
        """This target re-coded to code every ``code_period``-th cell.

        Returns a new, re-validated layout; ``self`` is unchanged. Raises
        :class:`ValueError` on a plain target, for ``code_period < 1``, or
        when the re-coded target no longer validates (an ``id_assignment``
        sized for the old coded-cell count, for example).
        """
        spec_json = _target_with_code_period_json(self._spec_json_str(), int(code_period))
        return self._from_spec(spec_json)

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
    ) -> TargetLayout:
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
        return cls._from_spec(spec_json)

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
    ) -> TargetLayout:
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
        return cls._from_spec(spec_json)

    @classmethod
    def from_json(cls, path_or_json: str | Path) -> TargetLayout:
        """Load from ``ringgrid.target.v6`` JSON text or a file path.

        As :meth:`from_dict`, invalid input raises :class:`ValueError`.
        """
        return cls.from_dict(_json_loads_path_or_text(path_or_json))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TargetLayout:
        """Construct from a `ringgrid.target.v6` mapping (as :meth:`to_dict` emits).

        The native loader reads it, so an unknown key, a missing one or an
        impossible geometry raises :class:`ValueError` saying what is wrong.
        """
        data = _require_mapping(data, name="data")
        return cls._from_spec(_canonical_target_spec_json(_dumps(dict(data))))

    @classmethod
    def _from_spec(cls, spec_json: str) -> TargetLayout:
        """Construct from the JSON text of a valid spec."""
        data = json.loads(spec_json)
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
        return _dumps(self.to_dict())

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
            str(path),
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
            str(path),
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
        _write_target_dxf(self.to_spec_json(), str(path))

    def render_artifacts(self, options: Mapping[str, Any] | None = None) -> TargetArtifacts:
        r"""Render the spec JSON, SVG, PNG and DXF in one pass, in memory.

        ``options`` is a ``TargetRenderOptions`` mapping; omit it for the
        defaults (a square page fitted to the target, a scale bar, 300 dpi).
        To place the target on real paper::

            target.render_artifacts({
                "page": {"size": {"kind": "a4"}, "orientation": "landscape",
                         "margin_mm": 10.0},
            })

        Raises :class:`ValueError` when the target does not fit the page.

        >>> art = TargetLayout.default_hex().render_artifacts()
        >>> art.png_bytes[:4]
        b'\x89PNG'
        """
        raw = _render_target_bundle(self.to_spec_json(), _dumps(dict(options or {})))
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
        bundle = _render_fitted_screen_target(self.to_spec_json(), _dumps(dict(options)))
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
        return _target_page_size_mm(self.to_spec_json(), _dumps(dict(options or {})))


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


@dataclass(frozen=True, slots=True)
class MarkerScalePrior(_JsonObject):
    """Range of the marker outer diameter in pixels."""

    diameter_min_px: float
    diameter_max_px: float

    @classmethod
    def from_nominal_diameter_px(cls, diameter_px: float) -> MarkerScalePrior:
        """One known diameter."""
        return cls(diameter_min_px=diameter_px, diameter_max_px=diameter_px)


@dataclass(frozen=True, slots=True)
class ScaleTier:
    """One detection tier, parameterized by marker diameter range.

    Serializes as the native ``ScaleTier``: ``{"prior": {"diameter_min_px": ...,
    "diameter_max_px": ...}}``.
    """

    diameter_min_px: float
    diameter_max_px: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScaleTier:
        """Parse the native form ``{"prior": {...}}``."""
        data = _require_mapping(data, name="data")
        _reject_unknown(cls, data, {"prior"})
        prior = MarkerScalePrior.from_dict(data["prior"])
        return cls(prior.diameter_min_px, prior.diameter_max_px)

    def to_dict(self) -> dict[str, Any]:
        """The native form ``{"prior": {...}}``."""
        return {"prior": MarkerScalePrior(self.diameter_min_px, self.diameter_max_px).to_dict()}


@dataclass(frozen=True, slots=True)
class ScaleTiers:
    """Ordered scale tiers for explicit multi-scale detection.

    Serializes as the native ``ScaleTiers``: a list of tiers,
    ``[{"prior": {...}}, ...]`` (:meth:`to_list` / :meth:`from_list`), the
    ``tiers`` value of a ``{"mode": "tiers"}`` scale and the form the
    WebAssembly and C presets return.
    """

    tiers: tuple[ScaleTier, ...]

    def __post_init__(self) -> None:
        tiers = tuple(self.tiers)
        for idx, tier in enumerate(tiers):
            _require_type(tier, ScaleTier, name=f"tiers[{idx}]")
        object.__setattr__(self, "tiers", tiers)

    @classmethod
    def from_list(cls, data: list[Mapping[str, Any]]) -> ScaleTiers:
        """Parse the native form ``[{"prior": {...}}, ...]``."""
        _require_type(data, list, name="data")
        return cls(tuple(ScaleTier.from_dict(tier) for tier in data))

    def to_list(self) -> list[dict[str, Any]]:
        """The native form ``[{"prior": {...}}, ...]``."""
        return [tier.to_dict() for tier in self.tiers]

    @classmethod
    def four_tier_wide(cls) -> ScaleTiers:
        """Four overlapping tiers covering 8-220 px."""
        return cls._from_native(_scale_tiers_four_tier_wide_json())

    @classmethod
    def two_tier_standard(cls) -> ScaleTiers:
        """Two overlapping tiers for rings of about 20-66 px diameter."""
        return cls._from_native(_scale_tiers_two_tier_standard_json())

    @classmethod
    def single(cls, prior: MarkerScalePrior) -> ScaleTiers:
        """One tier: a single detection pass."""
        return cls((ScaleTier(prior.diameter_min_px, prior.diameter_max_px),))

    @classmethod
    def _from_native(cls, tiers_json: str) -> ScaleTiers:
        return cls.from_list(json.loads(tiers_json))


@dataclass(frozen=True, slots=True)
class FixedScale:
    """``ScaleMode`` ``fixed``: one detection pass for a marker-diameter range.

    The default scale strategy; ``prior`` defaults to the native
    ``MarkerScalePrior::default()`` (14-66 px; it detects rings of about
    30-56 px reliably). Every scale-dependent stage
    parameter is derived from ``prior``.
    """

    prior: MarkerScalePrior = field(default_factory=lambda: _default_marker_scale_prior())

    def __post_init__(self) -> None:
        _require_type(self.prior, MarkerScalePrior, name="prior")

    def to_dict(self) -> dict[str, Any]:
        """The native form, tagged by ``mode``."""
        return {"mode": "fixed", **self.prior.to_dict()}


@dataclass(frozen=True, slots=True)
class AdaptiveScale:
    """``ScaleMode`` ``adaptive``: robust scale search for an unknown marker size.

    ``hint_diameter_px``, when set, centres the primary candidate on an
    approximate marker diameter; the fallback candidates still run.
    """

    hint_diameter_px: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """The native form, tagged by ``mode``."""
        return {"mode": "adaptive", "hint_diameter_px": self.hint_diameter_px}


@dataclass(frozen=True, slots=True)
class TiersScale:
    """``ScaleMode`` ``tiers``: an explicit multi-scale tier set."""

    tiers: ScaleTiers

    def __post_init__(self) -> None:
        _require_type(self.tiers, ScaleTiers, name="tiers")

    def to_dict(self) -> dict[str, Any]:
        """The native form, tagged by ``mode``."""
        return {"mode": "tiers", "tiers": self.tiers.to_list()}


def _default_marker_scale_prior() -> MarkerScalePrior:
    return MarkerScalePrior.from_dict(json.loads(_default_marker_scale_prior_json()))


#: Scale strategy of :attr:`DetectConfig.scale` (the native ``ScaleMode``).
ScaleMode = FixedScale | AdaptiveScale | TiersScale


def _scale_mode_from_dict(data: Mapping[str, Any]) -> ScaleMode:
    data = _require_mapping(data, name="scale")
    mode = data.get("mode")
    if mode == "fixed":
        return FixedScale(MarkerScalePrior(data["diameter_min_px"], data["diameter_max_px"]))
    if mode == "adaptive":
        return AdaptiveScale(data["hint_diameter_px"])
    if mode == "tiers":
        return TiersScale(ScaleTiers.from_list(data["tiers"]))
    raise ValueError(f"unknown scale mode: {mode!r}")


@dataclass(slots=True)
class CameraIntrinsics(_JsonObject):
    """Pinhole camera intrinsics in pixels."""

    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(slots=True)
class RadialTangentialDistortion(_JsonObject):
    """Brown-Conrady radial-tangential distortion coefficients."""

    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0


@dataclass(slots=True)
class CameraModel:
    """Calibrated camera model for distortion-aware detection."""

    intrinsics: CameraIntrinsics
    distortion: RadialTangentialDistortion = field(default_factory=RadialTangentialDistortion)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CameraModel:
        """Construct from the mapping :meth:`to_dict` gives; omitted
        distortion coefficients are zero, unknown keys are errors."""
        data = _require_mapping(data, name="data")
        _reject_unknown(cls, data, {"intrinsics", "distortion"})
        return cls(
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            distortion=RadialTangentialDistortion.from_dict(data.get("distortion", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """``{"intrinsics": {...}, "distortion": {...}}``."""
        return {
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
    def from_dict(cls, data: Mapping[str, Any]) -> DivisionModel:
        """Construct from ``{"lambda": ..., "cx": ..., "cy": ...}``."""
        data = _require_mapping(data, name="data")
        _reject_unknown(cls, data, {"lambda", "cx", "cy"})
        return cls(lambda_=data["lambda"], cx=data["cx"], cy=data["cy"])

    def to_dict(self) -> dict[str, Any]:
        """``{"lambda": ..., "cx": ..., "cy": ...}``."""
        return {"lambda": self.lambda_, "cx": self.cx, "cy": self.cy}


@dataclass(slots=True)
class Ellipse:
    """Geometric ellipse parameters in pixel coordinates."""

    cx: float
    cy: float
    a: float
    b: float
    angle: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Ellipse:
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
    def from_dict(cls, data: Mapping[str, Any]) -> DecodeMetrics:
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
    n_angles_with_outer_edge: int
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
    #: Standard deviation of the per-ray outer radii (px).
    radii_std_outer_px: float | None = None
    #: Distance (px) from the centre to the final homography's prediction.
    h_reproj_err_px: float | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FitMetrics:
        return cls(
            n_angles_total=int(data["n_angles_total"]),
            n_angles_with_outer_edge=int(data["n_angles_with_outer_edge"]),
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
            radii_std_outer_px=_optional_float(data.get("radii_std_outer_px")),
            h_reproj_err_px=_optional_float(data.get("h_reproj_err_px")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_angles_total": int(self.n_angles_total),
            "n_angles_with_outer_edge": int(self.n_angles_with_outer_edge),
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
        _set_optional(out, "radii_std_outer_px", self.radii_std_outer_px)
        _set_optional(out, "h_reproj_err_px", self.h_reproj_err_px)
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
    def from_dict(cls, data: Mapping[str, Any]) -> BlurEstimate:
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
    def from_dict(cls, data: Mapping[str, Any]) -> PhotometricCenter:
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
    def from_dict(cls, data: Mapping[str, Any]) -> CenterSource:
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
    def from_dict(cls, data: Mapping[str, Any]) -> DetectedMarker:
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
    def from_dict(cls, data: Mapping[str, Any]) -> PhotometricMetrics:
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
    def from_dict(cls, data: Mapping[str, Any]) -> MarkerDiagnostics:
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
    def from_dict(cls, data: Mapping[str, Any]) -> Proposal:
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
    def from_dict(cls, data: Mapping[str, Any]) -> ProposalResult:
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


@dataclass(slots=True)
class RansacStats:
    """Homography RANSAC diagnostics."""

    n_candidates: int
    n_inliers: int
    threshold_px: float
    mean_err_px: float
    p95_err_px: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RansacStats:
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
    def from_dict(cls, data: Mapping[str, Any]) -> SelfUndistortResult:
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
    def from_dict(cls, data: Mapping[str, Any]) -> BoardFrame:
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
    def from_dict(cls, data: Mapping[str, Any]) -> DetectionResult:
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
    def from_json(cls, path_or_json: str | Path) -> DetectionResult:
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
        mapper: CameraModel | DivisionModel | None = None,
    ) -> None:
        """Plot this result over `image`: see :func:`ringgrid.viz.plot_detection`.

        Pass the ``mapper`` a :meth:`Detector.detect_with_mapper` result was
        detected with; its ellipses cannot be drawn on the image without it.
        """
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
            mapper=mapper,
        )


@dataclass(slots=True)
class StageTimings:
    """Time spent in the detection stages, in milliseconds.

    The stage fields are summed over every pass of the call (the two passes
    with a lens model, scale tiers, adaptive candidates), some of which run in
    parallel, so their sum can exceed ``total_ms``, the wall-clock time of the
    whole call.
    """

    proposal_ms: float
    fit_decode_ms: float
    finalize_ms: float
    #: ``0.0`` when the photometric stage did not run.
    photometric_ms: float
    total_ms: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageTimings:
        return cls(
            proposal_ms=float(data["proposal_ms"]),
            fit_decode_ms=float(data["fit_decode_ms"]),
            finalize_ms=float(data["finalize_ms"]),
            photometric_ms=float(data["photometric_ms"]),
            total_ms=float(data["total_ms"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_ms": float(self.proposal_ms),
            "fit_decode_ms": float(self.fit_decode_ms),
            "finalize_ms": float(self.finalize_ms),
            "photometric_ms": float(self.photometric_ms),
            "total_ms": float(self.total_ms),
        }


@dataclass(slots=True)
class DetectionDiagnostics:
    """Opt-in detection diagnostics for debugging and tuning.

    Returned alongside a :class:`DetectionResult` by
    :meth:`Detector.detect_with_diagnostics`. Carries per-marker algorithm
    internals, homography RANSAC statistics and stage timings.

    :attr:`markers` is positionally aligned 1:1 with
    :attr:`DetectionResult.detected_markers`: ``markers[i]`` describes the
    ``DetectedMarker`` at the same index ``i``.
    """

    markers: list[MarkerDiagnostics]
    ransac: RansacStats | None = None
    #: Print radii (mm) the photometric fit estimated: outer, inner, ... (4 values).
    photometric_print_radii_mm: list[float] | None = None
    timings: StageTimings | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DetectionDiagnostics:
        markers = [MarkerDiagnostics.from_dict(m) for m in data.get("markers", [])]
        return cls(
            markers=markers,
            ransac=None if data.get("ransac") is None else RansacStats.from_dict(data["ransac"]),
            photometric_print_radii_mm=None
            if data.get("photometric_print_radii_mm") is None
            else [float(v) for v in data["photometric_print_radii_mm"]],
            timings=None
            if data.get("timings") is None
            else StageTimings.from_dict(data["timings"]),
        )

    @classmethod
    def from_json(cls, path_or_json: str | Path) -> DetectionDiagnostics:
        """Load from JSON text or a JSON file path."""
        return cls.from_dict(_json_loads_path_or_text(path_or_json))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "markers": [m.to_dict() for m in self.markers],
        }
        _set_optional(out, "ransac", None if self.ransac is None else self.ransac.to_dict())
        _set_optional(out, "photometric_print_radii_mm", self.photometric_print_radii_mm)
        _set_optional(out, "timings", None if self.timings is None else self.timings.to_dict())
        return out


@dataclass(frozen=True, slots=True)
class RansacConfig(_JsonObject):
    """RANSAC parameters. Every section that runs RANSAC has its own values, so
    there are no defaults here: start from the section's with
    ``dataclasses.replace(cfg.outer_fit.ransac, max_iters=500)``."""

    max_iters: int
    inlier_threshold: float
    min_inliers: int
    seed: int


@dataclass(frozen=True, slots=True)
class InnerFitConfig(_JsonObject):
    """Inner-ring ellipse fit."""

    min_points: int = 20
    min_inlier_ratio: float = 0.5
    max_rms_residual: float = 1.0
    max_center_shift_px: float = 12.0
    max_ratio_abs_error: float = 0.15
    local_peak_halfwidth_idx: int = 3
    ransac: RansacConfig = RansacConfig(
        max_iters=200, inlier_threshold=1.5, min_inliers=8, seed=43
    )
    miss_confidence_factor: float = 0.7
    max_angular_gap_rad: float = math.pi / 2
    require_inner_fit: bool = False


@dataclass(frozen=True, slots=True)
class OuterFitConfig(_JsonObject):
    """Outer-ring ellipse fit."""

    min_direct_fit_points: int = 6
    min_ransac_points: int = 8
    ransac: RansacConfig = RansacConfig(
        max_iters=200, inlier_threshold=1.5, min_inliers=6, seed=42
    )
    size_score_weight: float = 0.15
    max_angular_gap_rad: float = math.pi / 2


@dataclass(frozen=True, slots=True)
class CompletionConfig(_JsonObject):
    """Fits at board cells the detector missed."""

    enable: bool = True
    reproj_gate_px: float = 3.0
    min_fit_confidence: float = 0.45
    min_arc_coverage: float = 0.35
    #: Most cells to try; ``None``: no limit.
    max_attempts: int | None = None
    image_margin_px: float = 10.0
    require_perfect_decode: bool = False
    max_radii_std_ratio: float = 0.35


@dataclass(frozen=True, slots=True)
class ProjectiveCenterConfig(_JsonObject):
    """Projective centre recovery (``CircleRefinementMethod.PROJECTIVE_CENTER``)."""

    use_expected_ratio: bool = True
    ratio_penalty_weight: float = 1.0
    #: Largest correction accepted; ``None``: the nominal marker diameter.
    max_correction_shift_px: float | None = None
    max_selected_residual: float = 0.25
    min_eig_separation: float = 1e-6


@dataclass(frozen=True, slots=True)
class PhotometricConfig(_JsonObject):
    """Blur-robust photometric centre refinement (``CircleRefinementMethod.PHOTOMETRIC``)."""

    saturation_level: int = 250
    max_iterations: int = 30
    estimate_print_radii: bool = True
    #: Largest correction accepted; ``None``: derived from the marker size.
    max_correction_shift_px: float | None = None
    #: Per-axis centre error the fit cannot see, as a fraction of the outer
    #: radius, added to every photometric centre's ``cov``.
    center_floor_rel: float = 0.0015


@dataclass(frozen=True, slots=True)
class SeedProposalConfig(_JsonObject):
    """Seeds of the second pass of two-pass (lens model) detection."""

    #: Most seeds used; ``None``: no limit.
    max_seeds: int | None = None


@dataclass(frozen=True, slots=True)
class ProposalConfig(_JsonObject):
    """Proposal stage: gradient voting for candidate marker centres.

    ``r_min``, ``r_max`` and ``min_distance`` are for the free functions
    :func:`propose` and :func:`propose_with_heatmap`, where ``None`` takes the
    library default. In a :class:`DetectConfig` they are derived from the
    target and the scale and cannot be set.
    """

    #: Smallest voting radius (px).
    r_min: float | None = field(default=None, metadata=_DERIVED)
    #: Largest voting radius (px).
    r_max: float | None = field(default=None, metadata=_DERIVED)
    #: Smallest distance between two proposals (px).
    min_distance: float | None = field(default=None, metadata=_DERIVED)
    grad_threshold: float = 0.05
    min_vote_frac: float = 0.1
    #: Most proposals returned, best score first; ``None``: no limit.
    max_candidates: int | None = None
    radius_step: int = 1


@dataclass(frozen=True, slots=True)
class EdgeSampleConfig(_JsonObject):
    """Radial edge sampling around a proposal."""

    n_rays: int = 48
    #: Derived from the scale; read-only.
    r_max: float | None = field(default=None, metadata=_DERIVED)
    #: Derived from the scale; read-only.
    r_min: float | None = field(default=None, metadata=_DERIVED)
    r_step: float = 0.5
    min_ring_depth: float = 0.03
    min_rays_with_ring: int = 16


@dataclass(frozen=True, slots=True)
class DecodeConfig(_JsonObject):
    """Sampling of the 16-sector code band."""

    #: Derived from the target; read-only.
    code_band_ratio: float | None = field(default=None, metadata=_DERIVED)
    samples_per_sector: int = 8
    n_radial_rings: int = 3
    min_decode_contrast: float = 0.03
    threshold_max_iters: int = 10
    threshold_convergence_eps: float = 0.0001


@dataclass(frozen=True, slots=True)
class MarkerSpecConfig(_JsonObject):
    """Estimate of the inner ring's scale."""

    #: Derived from the target; read-only.
    r_inner_expected: float | None = field(default=None, metadata=_DERIVED)
    inner_search_halfwidth: float = 0.08
    inner_grad_polarity: str = "light_to_dark"
    radial_samples: int = 64
    theta_samples: int = 96
    aggregator: str = "median"
    min_theta_coverage: float = 0.6
    min_theta_consistency: float = 0.25


@dataclass(frozen=True, slots=True)
class OuterEstimationConfig(_JsonObject):
    """Outer-radius hypotheses from the radial profile."""

    #: Derived from the scale; read-only.
    search_halfwidth_px: float | None = field(default=None, metadata=_DERIVED)
    radial_samples: int = 64
    aggregator: str = "median"
    grad_polarity: str = "dark_to_light"
    min_theta_coverage: float = 0.6
    min_theta_consistency: float = 0.35
    allow_two_hypotheses: bool = True
    second_peak_min_rel: float = 0.85
    refine_halfwidth_px: float = 1.0


@dataclass(frozen=True, slots=True)
class SelfUndistortConfig(_JsonObject):
    """Self-undistort estimation settings.

    Self-undistort is on when :attr:`DetectConfig.self_undistort` is set to an
    instance of this class and off when it is ``None``.
    """

    lambda_range: tuple[float, float] = (-8e-7, 8e-7)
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


@dataclass(frozen=True, slots=True)
class IdCorrectionConfig(_JsonObject):
    """ID consensus among neighbours, used when no grid could be labelled."""

    enable: bool = True
    auto_search_radius_outer_muls: tuple[float, ...] = (2.4, 2.9, 3.5, 4.2, 5.0)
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


@dataclass(frozen=True, slots=True)
class InnerAsOuterRecoveryConfig(_JsonObject):
    """Refit of markers whose inner ring was fitted as the outer one."""

    enable: bool = True
    ratio_threshold: float = 0.75
    k_neighbors: int = 6
    min_theta_consistency: float = 0.18
    min_theta_coverage: float = 0.4
    refine_halfwidth_px: float = 2.5
    size_gate_tolerance: float = 0.25


class _Setting(Generic[_T]):
    """One key of the native config as an attribute of :class:`DetectConfig`.

    ``parse`` turns its JSON value into the Python one and ``dump`` back. Stage
    tuning nests under ``"advanced"``.
    """

    def __init__(
        self,
        doc: str,
        parse: Callable[[Any], _T] = lambda value: value,
        dump: Callable[[_T], Any] = lambda value: value,
        *,
        advanced: bool = False,
    ) -> None:
        self._parse = parse
        self._dump = dump
        self._advanced = advanced
        self.__doc__ = doc

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    @overload
    def __get__(self, obj: None, owner: type) -> _Setting[_T]: ...
    @overload
    def __get__(self, obj: DetectConfig, owner: type) -> _T: ...
    def __get__(self, obj: DetectConfig | None, owner: type) -> _Setting[_T] | _T:
        if obj is None:
            return self
        config = obj._config()
        return self._parse((config["advanced"] if self._advanced else config)[self._name])

    def __set__(self, obj: DetectConfig, value: _T) -> None:
        overlay = {self._name: self._dump(value)}
        obj._apply_overlay({"advanced": overlay} if self._advanced else overlay)


class _Section(_Setting[_S]):
    """A stage's section of the native config.

    Parameters the config derives from its target and scale can be read but
    not changed: a value that differs from the derived one is an error.
    """

    def __init__(self, section: type[_S]) -> None:
        self._section = section
        super().__init__(section.__doc__ or "", section.from_dict, section.to_dict, advanced=True)

    def __set__(self, obj: DetectConfig, value: _S) -> None:
        _require_type(value, self._section, name=self._name)
        current = self.__get__(obj, type(obj))
        for f in _fields(value):
            given, derived = getattr(value, f.name), getattr(current, f.name)
            if "derived" in f.metadata and given is not None and given != derived:
                raise ValueError(
                    f"{self._name}.{f.name} is derived from the target and the scale "
                    f"({derived} here) and cannot be set (to {given}). Change the current "
                    f"section: dataclasses.replace(cfg.{self._name}, ...)"
                )
        super().__set__(obj, value)


def _parse_downscale(value: Any) -> Literal["auto", "off"] | int:
    return value["factor"] if isinstance(value, Mapping) else value


def _dump_downscale(value: Literal["auto", "off"] | int) -> Any:
    return value if isinstance(value, str) else {"factor": value}


def _dump_self_undistort(value: SelfUndistortConfig | None) -> Any:
    if value is None:
        return None
    return _require_type(value, SelfUndistortConfig, name="self_undistort").to_dict()


def _dump_scale(value: ScaleMode) -> Any:
    if not isinstance(value, (FixedScale, AdaptiveScale, TiersScale)):
        raise TypeError("scale must be FixedScale, AdaptiveScale or TiersScale")
    return value.to_dict()


class DetectConfig:
    """Detector configuration for one target.

    Every parameter that depends on the target or the marker scale is derived
    from them. Sections are immutable values: to change a parameter, assign a
    changed section.

    >>> import dataclasses
    >>> cfg = DetectConfig(TargetLayout.default_hex())
    >>> cfg.scale = AdaptiveScale()
    >>> cfg.completion = dataclasses.replace(cfg.completion, enable=False)

    An assignment is checked at once: an unusable value, an unknown attribute
    or a derived parameter raises and leaves the config unchanged. A
    :class:`Detector` follows later changes of the config it was built from.

    Parameters
    ----------
    target:
        The :class:`TargetLayout` to detect. Invalid geometry raises
        :class:`ValueError`.
    """

    __slots__ = ("_target", "_core", "_cache", "_version")

    def __init__(self, target: TargetLayout) -> None:
        self._target = _require_type(target, TargetLayout, name="target")
        self._core = _DetectConfigCore(target._spec_json_str())
        self._cache: dict[str, Any] | None = None
        self._version = 0

    def _config(self) -> dict[str, Any]:
        """The native config's JSON form, parsed once per change."""
        if self._cache is None:
            self._cache = self.to_dict()
        return self._cache

    def _apply_overlay(self, overlay: dict[str, Any]) -> None:
        self._core.apply_overlay_json(_dumps(overlay))
        self._cache = None
        self._version += 1

    def to_dict(self) -> dict[str, Any]:
        """The resolved config the native detector runs, derived parameters
        included, as a new dictionary."""
        return json.loads(self._core.dump_json())

    @property
    def target(self) -> TargetLayout:
        """The target layout this config was built from (read-only)."""
        return self._target

    scale: _Setting[ScaleMode] = _Setting(
        """How detection searches for the marker size: :class:`FixedScale` (the
        default), :class:`AdaptiveScale` or :class:`TiersScale`.

        The adaptive and tiers modes cannot be combined with a lens model,
        :attr:`self_undistort` or :meth:`Detector.propose`; those calls raise
        :class:`ValueError`.
        """,
        _scale_mode_from_dict,
        _dump_scale,
    )
    circle_refinement: _Setting[CircleRefinementMethod] = _Setting(
        "How marker centres are corrected; see :class:`CircleRefinementMethod`.",
        CircleRefinementMethod,
        lambda value: CircleRefinementMethod(value).value,
    )
    min_confidence: _Setting[float] = _Setting(
        "Smallest marker confidence (0 to 1) reported: the recall/accuracy knob."
    )
    self_undistort: _Setting[SelfUndistortConfig | None] = _Setting(
        "Self-undistort settings; ``None`` (the default) switches it off.",
        lambda value: None if value is None else SelfUndistortConfig.from_dict(value),
        _dump_self_undistort,
    )

    outer_estimation: _Setting[OuterEstimationConfig] = _Section(OuterEstimationConfig)
    proposal: _Setting[ProposalConfig] = _Section(ProposalConfig)
    seed_proposals: _Setting[SeedProposalConfig] = _Section(SeedProposalConfig)
    edge_sample: _Setting[EdgeSampleConfig] = _Section(EdgeSampleConfig)
    decode: _Setting[DecodeConfig] = _Section(DecodeConfig)
    marker_spec: _Setting[MarkerSpecConfig] = _Section(MarkerSpecConfig)
    inner_fit: _Setting[InnerFitConfig] = _Section(InnerFitConfig)
    outer_fit: _Setting[OuterFitConfig] = _Section(OuterFitConfig)
    projective_center: _Setting[ProjectiveCenterConfig] = _Section(ProjectiveCenterConfig)
    photometric: _Setting[PhotometricConfig] = _Section(PhotometricConfig)
    completion: _Setting[CompletionConfig] = _Section(CompletionConfig)
    ransac_homography: _Setting[RansacConfig] = _Section(RansacConfig)
    id_correction: _Setting[IdCorrectionConfig] = _Section(IdCorrectionConfig)
    inner_as_outer_recovery: _Setting[InnerAsOuterRecoveryConfig] = _Section(
        InnerAsOuterRecoveryConfig
    )
    max_aspect_ratio: _Setting[float] = _Setting(
        "Largest axis ratio of an accepted outer ellipse.", advanced=True
    )
    dedup_radius: _Setting[float] = _Setting(
        "Markers closer than this (px) are duplicates.", advanced=True
    )
    use_global_filter: _Setting[bool] = _Setting(
        "Drop markers that disagree with the board homography.", advanced=True
    )
    geometric_verify: _Setting[bool] = _Setting(
        "Check the geometry of the labelled markers after the final homography.", advanced=True
    )
    proposal_downscale: _Setting[Literal["auto", "off"] | int] = _Setting(
        """Image reduction for the proposal stage: ``"off"`` (the default),
        ``"auto"`` (from the scale prior) or a factor from 1 to 4. The later
        stages always use the full image.""",
        _parse_downscale,
        _dump_downscale,
        advanced=True,
    )


class Detector:
    """Detects one target with a :class:`DetectConfig`.

    ``image`` is the path of a file or a ``uint8`` array of shape ``(H, W)``
    (grayscale) or ``(H, W, 3|4)`` (RGB / RGBA); colour is converted to
    grayscale the same way for both. An array of another type or shape raises
    :class:`TypeError`. The GIL is released while the native detector runs, so
    several threads can use one detector.
    """

    __slots__ = ("_config", "_core", "_core_version")

    def __init__(self, config: DetectConfig) -> None:
        self._config = _require_type(config, DetectConfig, name="config")
        self._core = _DetectorCore(config._core)
        self._core_version = config._version

    @classmethod
    def from_target(cls, target: TargetLayout) -> Detector:
        """Build a detector with default config from a target layout."""
        return cls(DetectConfig(target))

    @classmethod
    def with_config(cls, config: DetectConfig) -> Detector:
        """The same as ``Detector(config)``."""
        return cls(config)

    @property
    def target(self) -> TargetLayout:
        """The target layout backing this detector (read-only)."""
        return self._config.target

    @property
    def config(self) -> DetectConfig:
        """The config this detector follows."""
        return self._config

    def propose(self, image: np.ndarray | str | Path) -> list[Proposal]:
        """Run the proposal stage only and return candidate centres.

        Raises :class:`ValueError` unless :attr:`DetectConfig.scale` is
        :class:`FixedScale`: the other modes have no single proposal pass.
        """
        return _proposals_from_json(self._native().propose(_image_input(image)))

    def propose_with_heatmap(self, image: np.ndarray | str | Path) -> ProposalResult:
        """As :meth:`propose`, with the vote heatmap."""
        return _proposal_result(*self._native().propose_with_heatmap(_image_input(image)))

    def detect(self, image: np.ndarray | str | Path) -> DetectionResult:
        """Detect the target in an image.

        Runs the strategy :attr:`DetectConfig.scale` selects, with
        :attr:`DetectConfig.self_undistort` when it is set. Self-undistort
        needs :class:`FixedScale`; other combinations raise
        :class:`ValueError`.
        """
        return DetectionResult.from_dict(json.loads(self._native().detect(_image_input(image))))

    def detect_with_mapper(
        self,
        image: np.ndarray | str | Path,
        mapper: CameraModel | DivisionModel,
    ) -> DetectionResult:
        """Detect in two passes through a known lens model.

        Raises :class:`ValueError` unless :attr:`DetectConfig.scale` is
        :class:`FixedScale` and :attr:`DetectConfig.self_undistort` is ``None``.
        """
        result_json = self._native().detect(_image_input(image), _lens_json(mapper))
        return DetectionResult.from_dict(json.loads(result_json))

    def detect_with_diagnostics(
        self,
        image: np.ndarray | str | Path,
        mapper: CameraModel | DivisionModel | None = None,
    ) -> tuple[DetectionResult, DetectionDiagnostics]:
        """Run detection and also return opt-in detection diagnostics.

        The :class:`DetectionResult` is the one :meth:`detect` (or
        :meth:`detect_with_mapper` when ``mapper`` is given) returns.
        """
        lens_json = None if mapper is None else _lens_json(mapper)
        combined = json.loads(
            self._native().detect_with_diagnostics(_image_input(image), lens_json)
        )
        return (
            DetectionResult.from_dict(combined["result"]),
            DetectionDiagnostics.from_dict(combined["diagnostics"]),
        )

    def _native(self) -> _DetectorCore:
        """The native detector, rebuilt when the config has changed."""
        version = self._config._version
        if self._core_version != version:
            self._core = _DetectorCore(self._config._core)
            self._core_version = version
        return self._core


__version__ = _package_version()


def _image_input(image: np.ndarray | str | Path) -> np.ndarray | Path:
    """The image as the native module takes it."""
    if not isinstance(image, np.ndarray):
        return Path(image)
    if image.dtype != np.uint8:
        raise TypeError(f"image array must have dtype uint8, not {image.dtype}")
    return np.ascontiguousarray(image)


def _lens_json(mapper: CameraModel | DivisionModel) -> str:
    """The native ``LensModel`` JSON of a lens model."""
    if isinstance(mapper, CameraModel):
        kind = "camera"
    elif isinstance(mapper, DivisionModel):
        kind = "division"
    else:
        raise TypeError("mapper must be CameraModel or DivisionModel")
    return _dumps({"kind": kind, **mapper.to_dict()})


def _working_to_image(mapper: Any, points: np.ndarray) -> np.ndarray:
    """Map ``(N, 2)`` working-frame points to image pixels; a point the lens
    model cannot map is NaN."""
    return np.asarray(_lens_working_to_image(_lens_json(mapper), points.tolist()))


def _proposals_from_json(proposals_json: str) -> list[Proposal]:
    return [Proposal.from_dict(p) for p in json.loads(proposals_json)]


def _proposal_result(result_json: str, heatmap: np.ndarray) -> ProposalResult:
    return ProposalResult.from_dict({**json.loads(result_json), "heatmap": heatmap})


def _optional_cov2(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    return [[float(v) for v in row] for row in value]


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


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


def _marker_scale_prior(
    marker_diameter: float | None,
    marker_diameter_min: float | None,
    marker_diameter_max: float | None,
) -> MarkerScalePrior | None:
    if marker_diameter is not None:
        if marker_diameter_min is not None or marker_diameter_max is not None:
            raise ValueError("marker_diameter cannot be combined with marker_diameter_min/max")
        return MarkerScalePrior.from_nominal_diameter_px(marker_diameter)
    low = marker_diameter_max if marker_diameter_min is None else marker_diameter_min
    high = marker_diameter_min if marker_diameter_max is None else marker_diameter_max
    if low is None or high is None:
        return None
    return MarkerScalePrior(low, high)


def _proposal_request(
    config: ProposalConfig | None,
    target: TargetLayout | str | Path | None,
    marker_scale: MarkerScalePrior | None,
) -> tuple[str | None, str | None, str | None]:
    """The JSON arguments of the native free proposal functions."""
    if config is not None:
        _require_type(config, ProposalConfig, name="config")
    if target is not None and not isinstance(target, TargetLayout):
        target = TargetLayout.from_json(target)
    return (
        None if config is None else _dumps(config.to_dict()),
        None if target is None else target._spec_json_str(),
        None if marker_scale is None else _dumps(marker_scale.to_dict()),
    )


def propose(
    image: np.ndarray | str | Path,
    config: ProposalConfig | None = None,
    *,
    target: TargetLayout | str | Path | None = None,
    marker_diameter: float | None = None,
    marker_diameter_min: float | None = None,
    marker_diameter_max: float | None = None,
) -> list[Proposal]:
    """Find candidate ring centres without a detector.

    Pass either a ``config`` or a ``target``, the latter optionally with the
    marker diameter (px) or its range; the voting radii then follow from them.
    ``image`` is as for :class:`Detector`. Invalid arguments raise
    :class:`ValueError`.
    """
    scale = _marker_scale_prior(marker_diameter, marker_diameter_min, marker_diameter_max)
    request = _proposal_request(config, target, scale)
    return _proposals_from_json(_propose(_image_input(image), *request))


def propose_with_heatmap(
    image: np.ndarray | str | Path,
    config: ProposalConfig | None = None,
    *,
    target: TargetLayout | str | Path | None = None,
    marker_diameter: float | None = None,
    marker_diameter_min: float | None = None,
    marker_diameter_max: float | None = None,
) -> ProposalResult:
    """As :func:`propose`, with the vote heatmap."""
    scale = _marker_scale_prior(marker_diameter, marker_diameter_min, marker_diameter_max)
    request = _proposal_request(config, target, scale)
    return _proposal_result(*_propose_with_heatmap(_image_input(image), *request))


__all__ = [
    "ScreenTargetArtifacts",
    "TargetArtifacts",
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
    "InnerFitConfig",
    "OuterFitConfig",
    "CompletionConfig",
    "ProjectiveCenterConfig",
    "PhotometricConfig",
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
    "propose",
    "propose_with_heatmap",
    "DetectionResult",
    "DetectedMarker",
    "BlurEstimate",
    "PhotometricCenter",
    "CenterSource",
    "GridCoord",
    "BoardFrame",
    "DetectionDiagnostics",
    "MarkerDiagnostics",
    "FitMetrics",
    "DecodeMetrics",
    "PhotometricMetrics",
    "RansacStats",
    "StageTimings",
    "SelfUndistortResult",
    "Ellipse",
    "DetectionFrame",
    "__version__",
]
