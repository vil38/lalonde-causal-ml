"""Check that data/raw/lalonde_dowhy.csv holds the same people as causaldata NSW.

Usage (from the repo root):
    python scripts/verify_dowhy_csv.py                      # looks for data/raw/*dowhy*.csv
    python scripts/verify_dowhy_csv.py path/to/file.csv

DoWhy builds its table from nswre74_control.txt + nswre74_treated.txt (controls
first), names the columns married / nodegr, and adds u74, u75. causaldata has
the same Dehejia-Wahba sample under marr / nodegree. Row order differs and
the money columns differ by tiny float rounding, so we match rows, not positions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lalonde_data import load_nsw  # noqa: E402

TOL = 0.05  # dollars; float32 rounding is about 0.004
DISCRETE = ["treat", "age", "educ", "black", "hisp", "marr", "nodegree"]
MONEY = ["re74", "re75", "re78"]


def find_csv(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    root = Path(__file__).resolve().parents[1]
    hits = sorted((root / "data" / "raw").glob("*dowhy*.csv"))
    if not hits:
        sys.exit("No *dowhy*.csv in data/raw. Pass the path as an argument.")
    return hits[0]


def load_dowhy_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"married": "marr", "nodegr": "nodegree"})
    # treat may be True/False, "True"/"False", or 0/1
    if df["treat"].dtype == object:
        df["treat"] = df["treat"].map({"True": 1, "False": 0, True: 1, False: 0})
    df["treat"] = df["treat"].astype(int)
    missing = [c for c in DISCRETE + MONEY if c not in df.columns]
    if missing:
        sys.exit(f"CSV is missing columns after renaming: {missing}. Columns found: {list(df.columns)}")
    return df


def match_rows(a: pd.DataFrame, b: pd.DataFrame):
    """Match rows of a to rows of b inside identical discrete-cell groups,
    minimizing the largest money difference. Returns (max_abs_diff, n_unmatched_cells, details)."""
    worst = 0.0
    bad_cells = []
    ga = a.groupby(DISCRETE)
    gb = b.groupby(DISCRETE)
    keys = set(ga.groups) | set(gb.groups)
    for k in sorted(keys):
        ra = a.loc[ga.groups[k]] if k in ga.groups else a.iloc[0:0]
        rb = b.loc[gb.groups[k]] if k in gb.groups else b.iloc[0:0]
        if len(ra) != len(rb):
            bad_cells.append((k, len(ra), len(rb)))
            continue
        if len(ra) == 0:
            continue
        va, vb = ra[MONEY].to_numpy(float), rb[MONEY].to_numpy(float)
        cost = np.abs(va[:, None, :] - vb[None, :, :]).max(axis=2)
        r, c = linear_sum_assignment(cost)
        worst = max(worst, float(cost[r, c].max()))
    return worst, bad_cells


def main() -> None:
    path = find_csv(sys.argv[1] if len(sys.argv) > 1 else None)
    dw = load_dowhy_csv(path)
    nsw = load_nsw()

    print(f"File: {path}")
    print(f"DoWhy csv : {len(dw)} rows, treated={int(dw['treat'].sum())}, control={int((dw['treat'] == 0).sum())}")
    print(f"causaldata: {len(nsw)} rows, treated={int(nsw['treat'].sum())}, control={int((nsw['treat'] == 0).sum())}")

    ok = True
    if len(dw) != len(nsw):
        ok = False
        print("FAIL: row counts differ.")

    worst, bad_cells = match_rows(dw, nsw)
    if bad_cells:
        ok = False
        print(f"FAIL: {len(bad_cells)} covariate cells have different counts (cell, n_csv, n_causaldata):")
        for cell, na, nb in bad_cells[:10]:
            print("   ", cell, na, nb)
    print(f"Largest money difference after matching rows: {worst:.4f} dollars (tolerance {TOL})")
    if worst > TOL:
        ok = False
        print("FAIL: matched rows differ by more than the tolerance.")

    # derived columns, if present
    for u, r in [("u74", "re74"), ("u75", "re75")]:
        if u in dw.columns:
            same = (dw[u].astype(float) == (dw[r] == 0).astype(float)).all()
            print(f"{u} equals (re == 0): {bool(same)}")

    # the number everyone should recognise
    d = dw.groupby("treat")["re78"].mean()
    print(f"Experimental diff in means from csv: {d[1] - d[0]:.2f}  (expect about 1794.34)")

    print("\nRESULT:", "MATCH. Same 445 people as causaldata NSW." if ok else "MISMATCH. See messages above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
