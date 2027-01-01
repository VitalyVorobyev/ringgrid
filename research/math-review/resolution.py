"""Repeat near-threshold decisions at higher quadrature orders."""

import numpy as np

from boards import N, image
from compare import run
from panel import display
from tables import save


def sweep():
    for kind in ("arc", "equal"):
        for test, orders in [("print", [5, 7, 9, 13]), ("gray", [8, 16])]:
            for ss in orders:
                for rep in range(4):
                    if test == "print":
                        im, t = image(20, 0, rep, ss, np.arange(N), kind, 2.4)
                    else:
                        im, t = display(30, rep, kind, 32, 0.8, "gray", ss=ss)
                    yield dict(
                        kind=kind,
                        mode=test,
                        ss=ss,
                        rep=rep,
                        **run(im, t, 20 if test == "print" else 32)[0],
                    )


if __name__ == "__main__":
    save("resolution.csv", list(sweep()))
