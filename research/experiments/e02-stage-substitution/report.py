"""Check the per-frame records of run.py and sum them into summary7.csv and summary11.csv."""

import csv
import json
import sys
from collections import defaultdict
from math import isclose, sqrt

from build import HERE, OUT


def check(rows):
    arms = {r["arm"] for r in rows}
    keys = {(r["case"], r["rep"], r["field"], r["arm"]) for r in rows}
    assert len(keys) == len(rows) == 72 * len(arms)
    for r in rows:
        assert 0 <= int(r["read"]) <= int(r["keep"]) <= int(r["visible"])
        if "add" in r["arm"]:
            assert r["input"] == r["visible"]
        if r["arm"] in ("view", "seed"):
            assert r["paired"] == r["points"]
        assert isclose(
            sum(json.loads(r["errors"]).values()), float(r["sq"]), abs_tol=1e-12
        )
        if r["success"] == "1":
            assert r["anchor"] == "1" and r["wrong"] == r["extra"] == "0"


def summary(ss):
    groups = defaultdict(list)
    path = OUT / f"frames{ss}.csv"
    if not path.exists():
        sys.exit(f"{path} is missing: run `run.py {ss}` first")
    with path.open() as f:
        records = list(csv.DictReader(f))
    check(records)
    for r in records:
        for case in [r["case"], "all"]:
            groups[case, r["field"], r["arm"]].append(r)
    result = []
    for (case, field, arm), rows in groups.items():
        assert len(rows) == (36 if case == "all" else 6)
        total = {
            k: sum(int(r[k]) for r in rows)
            for k in [
                "visible",
                "peak",
                "prop",
                "input",
                "fit",
                "keep",
                "read",
                "off",
                "bad",
                "resolved",
                "anchor",
                "wrong",
                "extra",
                "success",
                "points",
                "paired",
            ]
        }
        for k, n in [("sq", "points"), ("base_sq", "paired"), ("arm_sq", "paired")]:
            total[k.replace("sq", "rms")] = (
                round(sqrt(sum(float(r[k]) for r in rows) / total[n]), 6)
                if total[n]
                else ""
            )
        result.append(dict(case=case, field=field, arm=arm, **total))
    with (HERE / f"summary{ss}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    return result


if __name__ == "__main__":
    for ss in (7, 11):
        summary(ss)
