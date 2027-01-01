"""Exploratory follow-up on new seeds. Compare optical selection with a constrained selection."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import BITS, H1, N, output, save
from factorial import block, scores


def select():
    _, s = scores()
    rank = np.lexsort((np.arange(len(s)), abs(H1), -s))
    kept = []
    for i in rank:
        if abs(H1[i]) > 0.12:
            continue
        rotations = np.stack([np.roll(BITS[i], a) for a in range(16)])
        if kept and np.min((BITS[kept, None] != rotations).sum(2)) < 3:
            continue
        kept.append(i)
        if len(kept) == N:
            break
    assert len(kept) == N
    return rank[:N], np.array(kept)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    out = output(__file__, smoke)
    opt, guard = select()
    save(out / "guarded_ids.csv", [{"index": j, "id": v} for j, v in enumerate(guard)])
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = []
        for part in pool.map(
            block, [(j, guard, "guard", opt) for j in range(120, 121 if smoke else 144)]
        ):
            for r in part:
                shape, book = r["arm"].split("_")
                r["arm"] = shape + ("_opt" if book == "base" else "_guard")
            rows.extend(part)
        save(out / "factor_guard.csv", rows)
