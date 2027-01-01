"""Aggregate by observation, keep frame anchoring and paired masks separate."""

import csv
from collections import defaultdict

import numpy as np

from boards import H1, OUT, N, assignments
from isolated import SHAPES, evaluate, write


def summary(name):
    data = defaultdict(list)
    with (OUT / f"{name}.csv").open() as f:
        for record in csv.DictReader(f):
            if record.get("crop", "full") != "full":
                continue
            key = tuple(
                record.get(k, "20") for k in ("d", "tilt", "sigma", "group", "stage")
            )
            data[key].append(record)
    for k, rs in data.items():
        total = len(rs) * (203 if name == "hex" else N)
        stats = {
            field: sum(int(r[field]) for r in rs) if rs[0][field] else ""
            for field in ("found", "extra", "wrong", "anchored", "unplaced", "photo")
        }
        rms = (
            (
                sum(float(r["rms"] or 0) ** 2 * int(r["found"]) for r in rs)
                / stats["found"]
            )
            ** 0.5
            if stats["found"]
            else ""
        )
        yield dict(
            dataset=name,
            d=k[0],
            tilt=k[1],
            sigma=k[2],
            group=k[3],
            stage=k[4],
            frames=len(rs),
            total=total,
            **stats,
            rms=rms,
        )


def compare():
    sets = assignments()
    for ss in (5, 9):
        with np.load(OUT / f"errors{ss}.npz") as arrays:
            for key in arrays:
                if "_low_" not in key:
                    continue
                l = arrays[key]
                h = arrays[key.replace("_low_", "_high_")]
                mask = np.isfinite(l[:, :, 0]) & np.isfinite(h[:, :, 0])
                if not mask.any():
                    continue
                row = {
                    "ss": ss,
                    "case": key.replace("_low_", "_"),
                    "common": int(mask.sum()),
                }
                for name, e in [("low", l), ("high", h)]:
                    row[name] = np.sqrt(np.mean(np.sum(e[mask] ** 2, axis=1)))
                # Fit H1 on the paired observations, expressed in unrolled camera axes.
                # This is intentionally a scalar-gain proxy, not a local projective inverse.
                roll = np.deg2rad([0, 7, -12, 16, 3, -6][: len(l)])
                dipole = np.stack(
                    [np.exp(1j * roll[:, None]) * H1[sets[g]] for g in ["low", "high"]]
                )
                vec = np.stack([e[:, :, 0] + 1j * e[:, :, 1] for e in [l, h]])
                y = vec[:, mask]
                x = dipole[:, mask]
                row["gain"] = (x.conj() * y).real.sum() / np.sum(abs(x) ** 2)
                row["explained"] = (
                    row["gain"] ** 2 * np.sum(abs(x) ** 2) / np.sum(abs(y) ** 2)
                )
                yield row


def radius():
    original = SHAPES["arc"]
    try:
        for r in [3.9, 3.95, 4.0, 4.025, 4.05, 4.075, 4.1, 4.125, 4.15, 4.2]:
            SHAPES["arc"] = (r, 0.448, -1)
            for d, blur in [(20, 0.8), (20, 1.6), (20, 2.4), (32, 1.6), (32, 2.4)]:
                for record in evaluate(d, blur, kinds=["arc"]):
                    yield dict(radius_mm=r, **record)
    finally:
        SHAPES["arc"] = original


def hex_summary():
    with np.load(OUT / "hex-errors.npz") as data:
        for key in data:
            if not key.endswith("_base"):
                continue
            base = key[:-4]
            names = ["base", "harmonic", "margin", "mix"]
            values = [data[base + n] for n in names]
            mask = np.isfinite(values).all(axis=(0, 3))
            if not mask.any():
                continue
            row = {"case": base[:-1], "common": mask.sum()}
            for name, v in zip(names, values):
                row[name] = np.sqrt((v[mask] ** 2).sum() / mask.sum())
            yield row


def cropped():
    batches = defaultdict(list)
    with (OUT / "hex.csv").open() as f:
        for r in csv.DictReader(f):
            if r["crop"] != "full":
                batches[r["tilt"], r["sigma"], r["group"], r["stage"]].append(r)
    for (tilt, sigma, group, stage), rs in batches.items():
        stats = {
            k: sum(int(r[k]) for r in rs)
            for k in ("visible", "found", "anchored", "wrong", "extra")
        }
        rms = (
            (
                sum(float(r["rms"] or 0) ** 2 * int(r["found"]) for r in rs)
                / stats["found"]
            )
            ** 0.5
            if stats["found"]
            else ""
        )
        yield dict(
            tilt=tilt,
            sigma=sigma,
            group=group,
            stage=stage,
            crops=len(rs),
            **stats,
            rms=rms,
        )


if __name__ == "__main__":
    write("crops.csv", cropped())
    write("common_hex.csv", hex_summary())
    write(
        "summary.csv",
        (
            row
            for name in ["boards5", "boards9", "validation", "hex"]
            for row in summary(name)
        ),
    )
    write("paired.csv", compare())
    write("radius.csv", radius())
