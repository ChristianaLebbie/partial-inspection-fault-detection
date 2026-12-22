"""Check the saved audit summary against paired per-seed scores. No training."""
import csv
from pathlib import Path
from statistics import mean
from math import isclose, isfinite

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def scores(exp, dataset, n):
    stem = f"exp{exp}_{dataset}"
    files = [ROOT / (stem + ".csv")]
    if exp == 57:
        files.extend(sorted(ROOT.glob(stem + "_seed[0-9]*.csv")))
    found = {}
    for path in files:
        seen = set()
        for row in read(path):
            seed = int(row["seed"])
            key = seed, row["method"]
            value = float(row["PR_AUC"])
            if (row["data"].lower() != dataset or not 0 <= seed < n
                    or not isfinite(value) or not 0 <= value <= 1 or key in seen):
                raise ValueError(f"Invalid or duplicate row in {path.name}: {key}")
            seen.add(key)
            if key in found and not isclose(value, found[key], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"Conflicting scores in {path.name}: {key}")
            found[key] = value
    methods = {method for _, method in found}
    if len(methods) != 8 or len(found) != 8*n or "SELECT" not in methods:
        raise ValueError(f"Incomplete results for {stem}")
    return [found[i, "SELECT"] for i in range(n)]


def main():
    rows = read(ROOT / "exp57_completed_summary.csv")
    if len(set(row["dataset"] for row in rows)) != len(rows) or not rows:
        raise ValueError("Missing or duplicate summary rows")
    for row in rows:
        ds = row["dataset"]
        n = 10 if ds == "ai4i" else 3
        if int(row["seeds"]) != n:
            raise ValueError(f"Incorrect seed count for {ds}")
        a, b = (mean(scores(exp, ds, n)) for exp in (52, 57))
        for name, value in (("exp52_mean_SELECT_PR_AUC", a),
                            ("exp57_mean_SELECT_PR_AUC", b), ("difference", b-a)):
            if not isclose(float(row[name]), value, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Mismatch for {ds} in {name}")
        print(f"{ds} ({n} seeds): {a:.6f} -> {b:.6f} ({b-a:+.6f})")


if __name__ == "__main__":
    main()

