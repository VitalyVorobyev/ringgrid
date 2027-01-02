"""The zero case, the recovery of a known bias, the two renderers, and the estimate of blur and grey levels."""

import numpy as np
import pytest
import selfcheck as s

e06, hb = s.e06, s.hb
TRUE, VIEWS, X = e06.camera("strong"), e06.views(0), e06.board()


def pull(p):
    """A bias like those a calibration hides: a pull to the centre that grows with the distance, and a curl."""
    q = (p - [s.W / 2, s.H / 2]) / 800
    return -0.05 * q - 0.02 * q * (q**2).sum(1, keepdims=True) + 0.01 * q[:, ::-1] * [1, -1]


def sequence(detector):
    """A sequence as `run` stores it, for a detector that turns exact projections into detections."""
    seen = [np.flatnonzero(e06.inside(TRUE, R, t, X)) for R, t in VIEWS]
    xy = [detector(hb.project(TRUE, R, t, X[k])) for (R, t), k in zip(VIEWS, seen)]
    cam, views, _ = s.calibrate([X[k] for k in seen], xy)
    again = [detector(hb.project(cam, R, t, X[k])) for (R, t), k in zip(views, seen)]
    return dict(v=np.repeat(np.arange(len(seen)), [len(k) for k in seen]), k=np.concatenate(seen), xy=np.concatenate(xy),
                again=np.concatenate(again), cam=cam, order=np.arange(len(seen)), R=[R for R, _ in views], t=[t for _, t in views])


def test_exact_points_need_no_repair():
    d = sequence(lambda p: p)
    r = s.evaluate_arm(d, X)
    assert hb.ray_error(d["cam"], TRUE)[0] < 1e-4  # the start of the calibration does not know the truth
    assert np.abs(r["bias"]).max() < 1e-9 and r["self"] < 1e-4
    assert hb.ray_error(r["cam"], TRUE)[0] < 1e-4


def test_a_known_bias_is_found_and_removed():
    d = sequence(lambda p: p + pull(p))
    r = s.evaluate_arm(d, X)
    before, hidden = hb.ray_error(d["cam"], TRUE)[0], np.sqrt((r["residuals"] ** 2).sum(1).mean())
    assert before > 0.03 and hidden < 0.003
    assert r["self"] == pytest.approx(before, rel=0.02)
    assert np.abs(r["bias"] - pull(r["at"])).max() < 1e-9
    assert hb.ray_error(r["cam"], TRUE)[0] < 0.01 * before


def test_the_check_draws_rings_as_the_real_images_have_them():
    """Two renderers without common code: the same image, except where the border of the image cuts a ring."""
    R, t = VIEWS[1]
    real = e06.render(TRUE, R, t, s.pattern("R"), 0, np.random.default_rng(0), s=6)
    check = s.rendering("R", TRUE, R, t, e06.FLOOR, e06.PAPER, e06.INK)
    assert np.abs(check - real)[6:-6, 6:-6].max() < 1.5


@pytest.mark.parametrize("variant, paper", [("base", e06.PAPER), ("light", e06.PAPER)])
def test_blur_and_grey_levels_come_from_the_image(variant, paper, tmp_path, monkeypatch):
    monkeypatch.setattr(s, "OUT", tmp_path)
    sigma, white, black = s.appearance("R", variant, "strong", "sharp", 0, TRUE, [1], [VIEWS[1]])
    assert sigma == pytest.approx(e06.FLOOR, abs=0.02)
    assert white == pytest.approx(paper, abs=1) and black == pytest.approx(e06.INK, abs=1)
