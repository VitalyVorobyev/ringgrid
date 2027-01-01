"""Vary only radial location within each family. Negative offsets move toward the hole."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from radial_check import R, designs, run
from tables import save


def geometry(hole, width, delta):
    mid = (hole + R) / 2 + delta
    return np.array([hole, mid - width / 2, mid + width / 2]) / R


def main():
    variants = designs()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for label in ["base", "free_precision", "free_min", "intermediate"]:
            if label == "intermediate":
                hole, width = 2.91, 0.56
            else:
                h, b, c = variants[label] * R
                hole, width = h, c - b
            print(label, flush=True)
            tasks = [
                (str(delta), geometry(hole, width, delta), scene, rep)
                for delta in np.arange(-4, 5) * 0.056
                for scene in [0, 1, 3, 5]
                for rep in [10, 11]
            ]
            for r, e in pool.map(run, tasks):
                rows.append(
                    {
                        "family": label,
                        "hole": hole,
                        "width": width,
                        "offset": r.pop("name"),
                        **r,
                        "sse": np.nansum(e**2),
                    }
                )
    save("radial_offsets.csv", rows)


if __name__ == "__main__":
    main()
