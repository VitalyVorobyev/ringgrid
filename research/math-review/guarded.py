"""Exploratory follow-up on new seeds. Compare optical selection with a constrained selection."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from boards import BITS, H1, N
from factorial import block, scores
from tables import save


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
    opt, guard = select()
    save("guarded_ids.csv", [{"index": j, "id": v} for j, v in enumerate(guard)])
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = []
        for part in pool.map(
            block, [(j, guard, "guard", opt) for j in range(120, 144)]
        ):
            for r in part:
                shape, book = r["arm"].split("_")
                r["arm"] = shape + ("_opt" if book == "base" else "_guard")
            rows.extend(part)
        save("factor_guard.csv", rows)
