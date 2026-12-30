"""Visualization helpers for ringgrid detections.

This module is imported lazily from :meth:`ringgrid.DetectionResult.plot`.
It requires `matplotlib` (install with `ringgrid[viz]`).

A plot written to a file is drawn without ``pyplot``, so it neither needs a
display nor changes the backend of the calling program; without an output file
the plot opens in a ``pyplot`` window.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping
import math
import warnings

import numpy as np

from ._api import (
    CameraModel,
    DetectionFrame,
    DetectionResult,
    DivisionModel,
    Ellipse,
    Proposal,
    ProposalResult,
)
from ._api import _working_to_image  # type: ignore[attr-defined]  # not in the stub

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _new_figure(*, interactive: bool, **options: Any) -> Figure:
    if interactive:
        import matplotlib.pyplot as plt

        return plt.figure(**options)

    from matplotlib.figure import Figure

    return Figure(**options)


def _show() -> None:
    import matplotlib.pyplot as plt

    plt.show()


def _save(fig: Figure, out: str | Path, **options: Any) -> None:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, **options)


def _ellipse_outline(ellipse: Ellipse, n: int = 128) -> np.ndarray:
    """A closed outline as an ``(n + 1, 2)`` array."""
    t = np.linspace(0.0, 2.0 * math.pi, n + 1)
    x = ellipse.a * np.cos(t)
    y = ellipse.b * np.sin(t)
    c, s = math.cos(ellipse.angle), math.sin(ellipse.angle)
    return np.stack([c * x - s * y + ellipse.cx, s * x + c * y + ellipse.cy], axis=1)


def _outline_in_image(
    ellipse: Ellipse, lens: CameraModel | DivisionModel | None
) -> np.ndarray:
    """The outline in image pixels: seen through the lens an ellipse of the
    working frame is a general curve. Points the lens cannot map are NaN."""
    outline = _ellipse_outline(ellipse)
    if lens is None:
        return outline
    return _working_to_image(lens, outline)


def _ellipse_lens(
    detection: DetectionResult,
    mapper: CameraModel | DivisionModel | None,
) -> tuple[bool, CameraModel | DivisionModel | None]:
    """Whether the ellipses can be drawn on the image, and through which lens."""
    if detection.homography_frame == DetectionFrame.IMAGE:
        return True, None
    estimated = detection.self_undistort
    lens = estimated.model if estimated is not None and estimated.applied else mapper
    return lens is not None, lens


def _confidence_color(conf: float | None) -> tuple[float, float, float]:
    if conf is None:
        return (0.0, 1.0, 0.0)
    conf = max(0.0, min(1.0, conf))
    return (1.0 - 0.9 * conf, 0.1 + 0.9 * conf, 0.1)


def _compute_zoom_window(
    center_xy: list[float], img_w: int, img_h: int, zoom: float
) -> tuple[float, float, float, float]:
    span = min(img_w, img_h) / max(zoom, 1e-6)
    half = span / 2.0
    cx, cy = center_xy
    x0 = max(0.0, cx - half)
    x1 = min(float(img_w), cx + half)
    y0 = max(0.0, cy - half)
    y1 = min(float(img_h), cy + half)
    return x0, x1, y0, y1


def _to_detection(detection: Any) -> DetectionResult:
    if isinstance(detection, DetectionResult):
        return detection
    if isinstance(detection, Mapping):
        return DetectionResult.from_dict(detection)
    if isinstance(detection, (str, Path)):
        return DetectionResult.from_json(detection)
    raise TypeError("detection must be DetectionResult, mapping, JSON text, or JSON path")


def _draw_image(ax: Any, image: np.ndarray | str | Path) -> None:
    if not isinstance(image, np.ndarray):
        import matplotlib.image as mpimg

        image = mpimg.imread(str(image))
    ax.imshow(image, cmap="gray" if image.ndim == 2 else None)


def plot_detection(
    *,
    image: np.ndarray | str | Path,
    detection: Any,
    out: str | Path | None = None,
    marker_id: int | None = None,
    zoom: float | None = None,
    show_ellipses: bool = True,
    show_confidence: bool = True,
    alpha: float = 0.8,
    mapper: CameraModel | DivisionModel | None = None,
) -> None:
    """Render a detection overlay over an image.

    With a lens model the ellipses are fitted in the undistorted working
    frame. They are drawn as the lens images them: self-undistort results
    carry their model, for :meth:`ringgrid.Detector.detect_with_mapper`
    results pass the ``mapper`` used. Without it the ellipses are left out,
    with a warning.

    Parameters
    ----------
    image:
        Path to image file or image array.
    detection:
        `DetectionResult`, dictionary, JSON text, or JSON file path.
    out:
        Optional output file path. If omitted, opens an interactive window.
    marker_id:
        Optional marker id filter.
    zoom:
        Optional zoom factor (used when `marker_id` is set).
    show_ellipses:
        Draw fitted outer/inner ellipses when available.
    show_confidence:
        Color marker centers by confidence and include confidence in labels.
    alpha:
        Overlay alpha for points/ellipses.
    mapper:
        The lens model a `detect_with_mapper` result was detected with.
    """
    result = _to_detection(detection)
    img_w, img_h = result.image_size
    markers = [m for m in result.detected_markers if marker_id is None or m.id == marker_id]

    lens = None
    if show_ellipses and any(m.ellipse_outer or m.ellipse_inner for m in markers):
        show_ellipses, lens = _ellipse_lens(result, mapper)
        if not show_ellipses:
            warnings.warn(
                "the ellipses are in the undistorted working frame and are not drawn: "
                "pass the mapper the image was detected with",
                stacklevel=2,
            )

    render_dpi = 100
    fig = _new_figure(
        interactive=out is None,
        figsize=(img_w / render_dpi, img_h / render_dpi),
        dpi=render_dpi,
        frameon=False,
    )
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    _draw_image(ax, image)
    ax.set_axis_off()

    import matplotlib.patheffects as pe

    for marker in markers:
        cx, cy = marker.center
        conf = marker.confidence if show_confidence else None
        ax.plot(cx, cy, "o", color=_confidence_color(conf), markersize=4, alpha=alpha)

        label = "" if marker.id is None else str(marker.id)
        if conf is not None:
            label = f"{label} ({conf:.2f})" if label else f"{conf:.2f}"
        if label:
            ax.text(
                cx + 4.0,
                cy - 4.0,
                label,
                fontsize=6,
                color="white",
                ha="left",
                va="bottom",
                path_effects=[pe.Stroke(linewidth=2.5, foreground="black"), pe.Normal()],
            )

        if not show_ellipses:
            continue
        for ellipse, color in ((marker.ellipse_outer, "lime"), (marker.ellipse_inner, "cyan")):
            if ellipse is not None:
                outline = _outline_in_image(ellipse, lens)
                ax.plot(*outline.T, "-", color=color, linewidth=1.0, alpha=alpha)

    ax.set_xlim(0, img_w)
    ax.set_ylim(img_h, 0)
    ax.set_aspect("equal")
    if marker_id is not None and markers:
        x0, x1, y0, y1 = _compute_zoom_window(
            markers[0].center, img_w, img_h, 4.0 if zoom is None else zoom
        )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)

    if out is None:
        _show()
    else:
        _save(fig, out, dpi=render_dpi, pad_inches=0)


def _plot_proposals(ax: Any, proposals: list[Proposal], *, alpha: float) -> None:
    if not proposals:
        return
    scores = np.clip([p.score for p in proposals], 0.0, None)
    sizes = 6.0 + 18.0 * scores / (scores.max() or 1.0)
    ax.scatter(
        [p.x for p in proposals],
        [p.y for p in proposals],
        s=sizes,
        c="magenta",
        linewidths=0,
        alpha=alpha,
        zorder=3,
    )


def _plot_gt_points(
    ax: Any,
    gt_points: np.ndarray | list[list[float]] | None,
    gt_hits: np.ndarray | list[bool] | None,
) -> None:
    if gt_points is None:
        return

    points = np.asarray(gt_points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("gt_points must have shape (N, 2)")

    if gt_hits is None:
        ax.scatter(points[:, 0], points[:, 1], s=26.0, c="cyan", marker="+", alpha=0.9, zorder=4)
        return

    hits = np.asarray(gt_hits, dtype=bool)
    if hits.shape != (points.shape[0],):
        raise ValueError("gt_hits must have shape (N,) and match gt_points length")

    if np.any(hits):
        matched = points[hits]
        ax.scatter(
            matched[:, 0],
            matched[:, 1],
            s=26.0,
            c="lime",
            marker="+",
            alpha=0.9,
            zorder=4,
        )
    if np.any(~hits):
        missed = points[~hits]
        ax.scatter(
            missed[:, 0],
            missed[:, 1],
            s=22.0,
            c="red",
            marker="x",
            alpha=0.9,
            zorder=4,
        )


def plot_proposal_diagnostics(
    *,
    image: np.ndarray | str | Path,
    diagnostics: ProposalResult | Mapping[str, Any],
    out: str | Path | None = None,
    heatmap_out: str | Path | None = None,
    gt_points: np.ndarray | list[list[float]] | None = None,
    gt_hits: np.ndarray | list[bool] | None = None,
    title: str | None = None,
    alpha: float = 0.8,
    heatmap_cmap: str = "magma",
    show_proposals_on_heatmap: bool = True,
) -> None:
    """Render the proposals over the image and the vote heatmap, one figure each.

    ``out`` and ``heatmap_out`` name the files to write; a figure without a
    file is skipped. Without either, both open in interactive windows.
    """
    result = (
        diagnostics
        if isinstance(diagnostics, ProposalResult)
        else ProposalResult.from_dict(diagnostics)
    )
    img_w, img_h = result.image_size
    interactive = out is None and heatmap_out is None

    def finish(fig: Figure, ax: Any, heading: str | None, path: str | Path | None) -> None:
        _plot_gt_points(ax, gt_points, gt_hits)
        if heading is not None:
            ax.set_title(heading)
        ax.set_xlim(0, img_w)
        ax.set_ylim(img_h, 0)
        ax.set_aspect("equal")
        fig.tight_layout()
        if path is not None:
            _save(fig, path, dpi=140, bbox_inches="tight")

    if interactive or out is not None:
        fig = _new_figure(interactive=interactive, figsize=(8, 6), dpi=140)
        ax = fig.add_subplot()
        _draw_image(ax, image)
        _plot_proposals(ax, result.proposals, alpha=alpha)
        finish(fig, ax, title, out)

    if interactive or heatmap_out is not None:
        fig = _new_figure(interactive=interactive, figsize=(8, 6), dpi=140)
        ax = fig.add_subplot()
        heat = ax.imshow(result.heatmap, cmap=heatmap_cmap)
        fig.colorbar(heat, ax=ax, fraction=0.046, pad=0.04)
        if show_proposals_on_heatmap:
            _plot_proposals(ax, result.proposals, alpha=alpha)
        finish(fig, ax, None if title is None else f"{title} heatmap", heatmap_out)

    if interactive:
        _show()
