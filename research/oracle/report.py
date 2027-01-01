import csv
from collections import defaultdict
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def summary(ss):
    groups = defaultdict(list)
    with (HERE / f"frames{ss}.csv").open() as f:
        for r in csv.DictReader(f):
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
