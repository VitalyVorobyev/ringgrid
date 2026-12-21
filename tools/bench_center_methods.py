"""Interleave two release ringgrid-dev binaries on the same input (Unix)."""

import argparse
import json
import os
import resource
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def cpu_ms():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return 1000 * (usage.ru_utime + usage.ru_stime)


def run(binary, image, method, threads, path):
    start = cpu_ms()
    subprocess.run(
        [
            binary.resolve(),
            "bench",
            "--image",
            image,
            "--warmup",
            "1",
            "--repeats",
            "1",
            "--out",
            path,
            "--refine",
            method,
        ],
        env={**os.environ, "RAYON_NUM_THREADS": str(threads), "RUST_LOG": "error"},
        stdout=subprocess.DEVNULL,
        check=True,
    )
    # Includes startup and decoding, amortized across both detector calls.
    cpu = (cpu_ms() - start) / 2
    data = json.loads(path.read_text())["images"][0]
    return {
        **{k: v for k, v in data.items() if k.endswith("_ms")},
        "cpu_ms": cpu,
        "markers": data["markers"],
        "us_per_marker": 1000 * data["total_ms"] / data["markers"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--image", type=Path, default=Path("testdata/target_3_split_00.png")
    )
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("projective-center", "photometric"),
        default=("projective-center", "photometric"),
    )
    args = parser.parse_args()
    binaries = {"baseline": args.baseline, "candidate": args.candidate}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.json"
        for threads in (1, 8):
            for method in args.methods:
                rows = {name: [] for name in binaries}
                for i in range(args.pairs):
                    for name in reversed(binaries) if i % 2 else binaries:
                        rows[name].append(
                            run(binaries[name], args.image, method, threads, path)
                        )
                for name, trials in rows.items():
                    stats = {
                        k: np.percentile([t[k] for t in trials], [50, 95])
                        .round(3)
                        .tolist()
                        for k in trials[0]
                    }
                    print(
                        json.dumps(
                            {
                                "method": method,
                                "threads": threads,
                                "version": name,
                                "median_p95": stats,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
