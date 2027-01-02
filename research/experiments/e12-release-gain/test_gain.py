"""Check of the scoring on detections whose mistakes are known."""

import gain as g
import numpy as np


def test_score_counts_each_mistake_once():
    cam, V, X = g.e06.camera("strong"), g.e06.views(0), g.e06.board()
    true = np.stack([g.hb.project(cam, R, t, X) for R, t in V])
    border, short, _ = g.outlines(cam, V, X)
    inside = np.stack([g.e06.inside(cam, R, t, X) for R, t in V])
    assert ((border > 0) == inside).mean() > 0.999  # 48 points on the rim here, 24 there

    v, k = np.nonzero(border > 0)
    xy = true[v, k] + 0.01
    clean = g.score(v, k, xy, true, border, short)
    assert clean["found cut"] == 0 < clean["visible cut"]
    assert all(clean[f"found {b}"] == clean[f"visible {b}"] > 0 for b in list(g.BINS)[1:])
    assert clean["found in range"] == clean["visible in range"] < len(v)
    assert clean["wrong_id"] == clean["wrong_position"] == clean["duplicate"] == 0

    near = np.flatnonzero((border[v, k] > 1) & (border[v, k] < 19))[:4]
    far = np.flatnonzero(border[v, k] > 100)[0]
    xy[near[0]] += [1.5, 0]  # right ID, wrong position
    xy[near[1]] = true[v[near[1]], (k[near[1]] + 40) % len(X)]  # another ring under this ID
    keep = np.arange(len(v)) != near[2]  # missing
    v, k, xy = (np.r_[a[keep], a[[far]]] for a in (v, k, xy))  # one ring twice
    bad = g.score(v, k, xy, true, border, short)
    assert (bad["wrong_id"], bad["wrong_position"], bad["duplicate"]) == (1, 1, 1)
    assert bad["found 0-20"] == clean["found 0-20"] - 3 and bad["found over 100"] == clean["found over 100"]
    assert bad["reported"] == clean["reported"]
