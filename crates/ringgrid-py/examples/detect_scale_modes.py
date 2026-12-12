#!/usr/bin/env python3
"""Choose the detector's scale strategy through ``DetectConfig.scale``.

The scale strategy is configuration, not a separate method: set
``config.scale`` to ``FixedScale`` (one pass for a known diameter range),
``AdaptiveScale`` (search for an unknown size, optionally around a hint) or
``TiersScale`` (an explicit multi-scale tier set), then call ``detect``.

Run from repository root after:
  maturin develop -m crates/ringgrid-py/Cargo.toml --release

Examples:
  python crates/ringgrid-py/examples/detect_scale_modes.py \
    --image testdata/target_3_split_00.png --scale adaptive

  python crates/ringgrid-py/examples/detect_scale_modes.py \
    --image testdata/target_3_split_00.png --scale adaptive --hint 32

  python crates/ringgrid-py/examples/detect_scale_modes.py \
    --image testdata/target_3_split_00.png --scale fixed --diameter 32

  python crates/ringgrid-py/examples/detect_scale_modes.py \
    --image testdata/target_3_split_00.png --scale tiers --tiers four_tier_wide

  python crates/ringgrid-py/examples/detect_scale_modes.py \
    --image testdata/target_3_split_00.png --scale tiers --tier 12 40 --tier 36 90
"""

from __future__ import annotations

import argparse
from pathlib import Path

import ringgrid


def build_tiers(args: argparse.Namespace) -> ringgrid.ScaleTiers:
    if args.tier:
        return ringgrid.ScaleTiers(
            tiers=[
                ringgrid.ScaleTier(diameter_min_px=float(lo), diameter_max_px=float(hi))
                for lo, hi in args.tier
            ]
        )
    if args.tiers == "four_tier_wide":
        return ringgrid.ScaleTiers.four_tier_wide()
    return ringgrid.ScaleTiers.two_tier_standard()


def build_scale(args: argparse.Namespace) -> ringgrid.ScaleMode:
    if args.scale == "fixed":
        if args.diameter is None:
            return ringgrid.FixedScale()
        return ringgrid.FixedScale(ringgrid.MarkerScalePrior.from_nominal_diameter_px(args.diameter))
    if args.scale == "adaptive":
        return ringgrid.AdaptiveScale(hint_diameter_px=args.hint)
    return ringgrid.TiersScale(build_tiers(args))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ringgrid detection with a chosen scale strategy")
    parser.add_argument("--image", required=True, type=Path, help="Input image path")
    parser.add_argument(
        "--board",
        type=Path,
        default=None,
        help="Optional board spec JSON (defaults to built-in board)",
    )
    parser.add_argument(
        "--scale",
        choices=["fixed", "adaptive", "tiers"],
        default="adaptive",
        help="Scale strategy (default: adaptive)",
    )
    parser.add_argument(
        "--diameter",
        type=float,
        default=None,
        help="fixed: known marker outer diameter in pixels (default: the 14-66 px prior)",
    )
    parser.add_argument(
        "--hint",
        type=float,
        default=None,
        help="adaptive: optional approximate marker diameter in pixels (> 0)",
    )
    parser.add_argument(
        "--tiers",
        choices=["four_tier_wide", "two_tier_standard"],
        default="two_tier_standard",
        help="tiers: preset tier set (ignored when --tier is given)",
    )
    parser.add_argument(
        "--tier",
        action="append",
        nargs=2,
        metavar=("MIN_PX", "MAX_PX"),
        default=[],
        help="tiers: custom tier bounds (repeat for multiple tiers)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output detection JSON path",
    )
    args = parser.parse_args()

    target = (
        ringgrid.TargetLayout.default_hex()
        if args.board is None
        else ringgrid.TargetLayout.from_json(args.board)
    )
    config = ringgrid.DetectConfig(target)
    config.scale = build_scale(args)
    detector = ringgrid.Detector(config)
    print(f"Scale:            {config.scale}")

    if args.scale == "adaptive":
        # The tiers adaptive detection probes first; `TiersScale(tiers)`
        # replays exactly this set.
        tiers = detector.adaptive_tiers(args.image, nominal_diameter_px=args.hint)
        tier_text = ", ".join(
            f"[{tier.diameter_min_px:.1f}, {tier.diameter_max_px:.1f}]" for tier in tiers.tiers
        )
        print(f"Adaptive tiers:   {tier_text}")

    result = detector.detect(args.image)

    print(f"Detected markers: {len(result.detected_markers)}")
    with_id = sum(1 for marker in result.detected_markers if marker.id is not None)
    print(f"Decoded markers:  {with_id}")

    if args.out is not None:
        result.to_json(args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
