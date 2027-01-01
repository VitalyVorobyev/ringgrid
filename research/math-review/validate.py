"""Stress-test an independently predicted dictionary selection on new board views."""

import numpy as np

from boards import H1, WORDS, N, evaluate, image
from isolated import ANGLES, BITS, SHAPES, R, basis, sample, write


def predict():
    # Nominal D=24 sigma=2.2. No access to board renderings, noise or poses.
    phase = (0.0, 0.0, 0.0)
    atoms = basis(24, 2.2, phase, "arc")
    plain = basis(24, 2.2, phase, "plain").sum(0, keepdims=True)
    loc = 4 * 12 / R * np.exp(1j * ANGLES)
    sign = SHAPES["arc"][2]
    s = sign * sample(plain, loc) + BITS @ sample(atoms, loc)
    margin = np.where(BITS, s, np.inf).min(1) - np.where(BITS, -np.inf, s).max(1)
    return margin


def sweep():
    margin = predict()
    pools = {
        "random": np.arange(len(WORDS)),
        "harmonic": np.argsort(abs(H1))[:203],
        "margin": np.argsort(-margin)[:203],
    }
    for repeat in range(10):
        rng = np.random.default_rng(13217 + repeat)
        groups = {k: rng.choice(v, N, replace=False) for k, v in pools.items()}
        for tilt, blur in [(0, 2.4), (35, 1.6), (35, 2.0)]:
            for name, ids in groups.items():
                im, truth = image(
                    20, tilt, repeat % 6, 7, ids, "arc", blur, seed=22000 + repeat
                )
                for row, _ in evaluate(im, truth, ids, 20, True):
                    yield dict(
                        tilt=tilt,
                        sigma=blur,
                        rep=repeat,
                        group=name,
                        mean_h1=abs(H1[ids]).mean(),
                        mean_margin=margin[ids].mean(),
                        **row,
                    )


if __name__ == "__main__":
    write("validation.csv", sweep())
