"""Phase 2: experimental benchmark and OLS (HC2) on the experiment and on the CPS sample.

Run from the repo root:  python scripts/02_benchmark_ols.py
Writes: report/tables/table2_benchmark_ols.csv and report/figures/fig6_benchmark_ols.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lalonde_data import load_all, X_COLS, OUTCOME, TREAT  # noqa: E402
from lalonde_plots import COL, MAROON, GRAY, INK, set_style, save_fig  # noqa: E402

TAB_DIR = ROOT / "report" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

Z = 1.959964  # normal 95%, same rule that gave the benchmark CI in Phase 1

def usd(v):
    """Format dollars with the minus sign in front: -$8,498."""
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"

# ---------- data (from Phase 1 helpers, no causaldata reload) ----------
nsw, cps_obs = load_all()
for name, d in [("nsw", nsw), ("cps_obs", cps_obs)]:
    missing = [c for c in X_COLS + [TREAT, OUTCOME] if c not in d.columns]
    assert not missing, f"{name} is missing columns: {missing}"
print(f"NSW: {len(nsw)} rows ({int(nsw[TREAT].sum())} treated). "
      f"CPS sample: {len(cps_obs)} rows ({int(cps_obs[TREAT].sum())} treated).")


# ---------- estimators ----------
def diff_means(df):
    """Difference in means with the Welch (unequal variance) standard error."""
    y1 = df.loc[df[TREAT] == 1, OUTCOME]
    y0 = df.loc[df[TREAT] == 0, OUTCOME]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return est, se


def ols_hc2(df, covs):
    """OLS of the outcome on treatment plus covs. Returns the treatment coefficient and its HC2 SE."""
    X = sm.add_constant(df[[TREAT] + list(covs)].astype("float64"))
    fit = sm.OLS(df[OUTCOME].astype("float64"), X).fit(cov_type="HC2")
    return fit.params[TREAT], fit.bse[TREAT]


# ---------- 1. benchmark and checks against Phase 1 ----------
bench, bench_se = diff_means(nsw)
naive, naive_se = diff_means(cps_obs)
print(f"\nBenchmark (NSW difference in means): {bench:,.1f}  SE {bench_se:,.1f}  "
      f"95% CI [{bench - Z * bench_se:,.1f}, {bench + Z * bench_se:,.1f}]")
print(f"Naive CPS gap: {naive:,.1f}  SE {naive_se:,.1f}")
assert abs(bench - 1794.3) < 0.06 and abs(bench_se - 671.0) < 0.06, "Benchmark does not match Phase 1"
assert abs(naive - (-8497.5)) < 0.06, "Naive CPS gap does not match Phase 1"
print("Phase 1 check: PASS")

# ---------- 2. OLS with HC2 ----------
nsw_ols, nsw_ols_se = ols_hc2(nsw, X_COLS)
cps_ols, cps_ols_se = ols_hc2(cps_obs, X_COLS)
t_only, t_only_se = ols_hc2(nsw, [])  # check: should equal the benchmark, SE close to Welch SE
print(f"\nCheck, NSW OLS with no covariates (HC2): {t_only:,.1f}  SE {t_only_se:,.1f}")
assert abs(t_only - bench) < 1e-6

# ---------- 3. results table ----------
def row(estimator, sample, n, est, se):
    return {
        "estimator": estimator, "sample": sample, "n": int(n),
        "estimate": est, "se": se,
        "ci_low": est - Z * se, "ci_high": est + Z * se,
        "bias_vs_benchmark": est - bench,
    }


tbl = pd.DataFrame([
    row("Difference in means (benchmark)", "NSW experiment", len(nsw), bench, bench_se),
    row("OLS + X (HC2)", "NSW experiment", len(nsw), nsw_ols, nsw_ols_se),
    row("Difference in means (naive)", "NSW treated + CPS controls", len(cps_obs), naive, naive_se),
    row("OLS + X (HC2)", "NSW treated + CPS controls", len(cps_obs), cps_ols, cps_ols_se),
]).round(1)
tbl.to_csv(TAB_DIR / "table2_benchmark_ols.csv", index=False)
print("\n" + tbl.to_string(index=False))

# ---------- 4. figure ----------
set_style()
labels = [
    "Experiment: difference in means\n(benchmark)",
    "Experiment: OLS + X",
    "CPS: naive difference in means",
    "CPS: OLS + X",
]
colors = [COL["NSW control"], COL["NSW control"], COL["CPS control"], COL["CPS control"]]
est = tbl["estimate"].to_numpy()
lo, hi = tbl["ci_low"].to_numpy(), tbl["ci_high"].to_numpy()
ypos = np.arange(len(tbl))[::-1]

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.axvspan(bench - Z * bench_se, bench + Z * bench_se, color=MAROON, alpha=0.10, lw=0)
ax.axvline(bench, color=MAROON, ls="--", lw=1.2)
ax.axvline(0, color=GRAY, lw=0.8)
for y, e, l, h, c in zip(ypos, est, lo, hi, colors):
    ax.plot([l, h], [y, y], color=c, lw=2.5, solid_capstyle="round")
    ax.plot(e, y, "o", color=c, ms=8, zorder=3)
    ax.annotate(usd(e), (e, y), xytext=(0, 10), textcoords="offset points",
                ha="center", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=4)
ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=10)
ax.grid(axis="y", visible=False)
ax.set_ylim(-0.6, len(tbl) - 0.4)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: usd(v)))
ax.set_xlabel("Estimated effect on 1978 earnings, 95% CI (HC2 or Welch SE)")
ax.set_title(f"Covariates move the CPS estimate from {usd(naive)} to {usd(cps_ols)}")
ax.text(bench, len(tbl) - 0.45, "  benchmark CI", color=MAROON, fontsize=8, va="top")
fig.tight_layout()
fig_path = save_fig(fig, "fig6_benchmark_ols", ROOT)
print(f"\nSaved {TAB_DIR / 'table2_benchmark_ols.csv'} and {fig_path}")
