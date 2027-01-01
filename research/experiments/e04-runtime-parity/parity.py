"""The same pixels through the Rust CLI, the Python extension and WebAssembly in Node.

Prints one line per scene: diameter, tilt, blur, number of IDs, and the largest
distance (px) of the CLI and the WebAssembly centres from the Python ones.
`--smoke` runs the first scene only.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import ROOT, N, image, output, rg

HERE = Path(__file__).resolve().parent
OUT = output(__file__, smoke=True)  # exchange files only


def compare(d, tilt, blur, rep):
    im, t = image(d, tilt, rep, 7, np.arange(N), "arc", blur)
    target = rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152)
    cfg = rg.DetectConfig(target)
    cfg.scale = rg.FixedScale(rg.MarkerScalePrior(0.65 * d, 1.25 * d))
    Image.fromarray(im).save(OUT / "sample.png")
    im.tofile(OUT / "sample.gray")
    (OUT / "target.json").write_text(json.dumps(target.to_dict()))
    (OUT / "config.json").write_text(json.dumps({"scale": cfg.to_dict()["scale"]}))
    out = rg.Detector.with_config(cfg).detect(im)
    subprocess.run(
        [
            ROOT / "target/release/ringgrid",
            "detect",
            "--image",
            OUT / "sample.png",
            "--target",
            OUT / "target.json",
            "--config",
            OUT / "config.json",
            "--out",
            OUT / "rust.json",
        ],
        stdout=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(["node", HERE / "parity.mts", OUT], check=True)
    ref = {m.id: np.array(m.center) for m in out.detected_markers if m.id is not None}
    assert all(np.linalg.norm(t[i] - x) < d / 4 for i, x in ref.items())
    print(d, tilt, blur, len(ref), end=" ")
    for name in ["rust", "wasm"]:
        obj = json.loads((OUT / (name + ".json")).read_text())
        other = {
            m["id"]: np.array(m["center"])
            for m in obj["detected_markers"]
            if m.get("id") is not None
        }
        assert len(obj["detected_markers"]) == len(out.detected_markers)
        assert ref.keys() == other.keys()
        peak = max((np.linalg.norm(ref[k] - other[k]) for k in ref), default=0)
        print(name, peak, end=" ")
        assert peak < 0.01
    print()


if __name__ == "__main__":
    cases = [(32, 0, 0.8, 0), (32, 35, 0.8, 2), (20, 0, 1.6, 1), (20, 35, 1.6, 2)]
    for case in cases[:1] if "--smoke" in sys.argv else cases:
        compare(*case)
