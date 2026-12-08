"""Phase 3: IPW-ATT on the CPS sample (full pool is the headline, overlap 0.1 <= e <= 0.9 is the check).

Run from the repo root:
    python scripts/03_ipw_att.py              # full run: 1,000 bootstrap reps, writes tables and figure
    python scripts/03_ipw_att.py --reps 20    # dry run: prints only, writes nothing to report/
    python scripts/03_ipw_att.py --force      # ignore saved checkpoints and recompute

Writes (full run only):
    report/tables/table3_ipw.csv              the two IPW rows, Phase 2 schema
    report/tables/results_stacked.csv         Phase 2 rows plus the IPW rows
    report/tables/table3_ipw_balance.csv      standardized differences before and after weighting
    report/tables/table3_ipw_diagnostics.csv  counts, effective sample size, bootstrap facts
    report/figures/fig7_ipw_balance.png

Method in one paragraph. The propensity model is fit_propensity from lalonde_data (scaled, unpenalized logit
on the 12 locked X columns). Treated units get weight 1. Control units get weight e / (1 - e), normalized so the
control weights sum to 1. The estimate is the treated mean of re78 minus the weighted control mean. The bootstrap
resamples all 16,177 rows with replacement, refits the propensity model on every resample, and recomputes both
the full pool and the overlap variant (the 0.1 to 0.9 trimming is re-applied on every resample).
"""
import argparse
import hashlib
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lalonde_data import load_all, X_COLS, OUTCOME, TREAT, SEED, fit_propensity  # noqa: E402
import lalonde_plots as lp  # noqa: E402

try:
    from utils import cached  # noqa: E402
except ImportError:  # repo imported as a package, like scripts/check_env.py does
    sys.path.insert(0, str(ROOT))
    from src.utils import cached  # noqa: E402

# ---------- settings ----------
parser = argparse.ArgumentParser()
parser.add_argument("--reps", type=int, default=1000)
parser.add_argument("--force", action="store_true")
args, _ = parser.parse_known_args()
B, FORCE = args.reps, args.force
FULL_RUN = B == 1000  # anything else is a dry run and writes nothing to report/

LO, HI = 0.1, 0.9          # overlap variant
EPS = 1e-12                # numerical floor only, so e / (1 - e) never divides by zero
CHUNK = 100                # bootstrap checkpoint size
Z = 1.959964
SAMPLE = "NSW treated + CPS controls"
SCHEMA = ["estimator", "sample", "n", "estimate", "se", "ci_low", "ci_high", "bias_vs_benchmark"]

TAB_DIR, FIG_DIR = ROOT / "report" / "tables", ROOT / "report" / "figures"
GOLD = lp.COL["CPS control"]
INK, GRAY = getattr(lp, "INK", "#262626"), getattr(lp, "GRAY", "#5C6663")
GRID = getattr(lp, "GRID", "#E6E3E0")
LABELS = {"age": "Age", "age2": "Age squared", "educ": "Education", "educ2": "Education squared",
          "black": "Black", "hisp": "Hispanic", "marr": "Married", "nodegree": "No degree",
          "re74": "Earnings 1974", "re75": "Earnings 1975", "u74": "Zero earnings 1974",
          "u75": "Zero earnings 1975"}

t_start = time.perf_counter()
print(f"Phase 3: IPW-ATT. Bootstrap reps = {B}" + ("" if FULL_RUN else "  (DRY RUN, nothing will be written to report/)"))

# ---------- data (from Phase 1 helpers, no causaldata reload) ----------
nsw, obs = load_all()
y_all = obs[OUTCOME].to_numpy("float64")
t_all = obs[TREAT].to_numpy()
n_obs = len(obs)
print(f"CPS sample: {n_obs} rows ({int(t_all.sum())} treated, {int((t_all == 0).sum())} CPS controls)")

# benchmark, same Welch rule as Phase 2
y1, y0 = nsw.loc[nsw[TREAT] == 1, OUTCOME], nsw.loc[nsw[TREAT] == 0, OUTCOME]
bench = y1.mean() - y0.mean()
bench_se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
assert abs(bench - 1794.3) < 0.06 and abs(bench_se - 671.0) < 0.06, "Benchmark does not match Phase 1 and 2"
print(f"Benchmark check: {bench:,.1f} (SE {bench_se:,.1f}) PASS")


# ---------- estimator pieces ----------
def get_scores(d):
    """Refit the propensity model on d and score d. Wraps lalonde_data.fit_propensity."""
    e = fit_propensity(d)
    if isinstance(e, tuple):
        e = next(x for x in e if np.ndim(x) == 1 and len(x) == len(d))
    e = np.asarray(e, dtype="float64")
    if e.shape != (len(d),) or not np.isfinite(e).all():
        raise ValueError(f"fit_propensity returned something unexpected: shape {e.shape}")
    return e


def att_weights(t, e, keep):
    """Treated weight 1, control weight e / (1 - e), zero outside the kept units. Not yet normalized."""
    e = np.clip(e, EPS, 1 - EPS)
    return np.where(keep, np.where(t == 1, 1.0, e / (1 - e)), 0.0)


def weighted_att(y, t, w):
    """Treated mean minus weighted control mean. Dividing by the weight sums is the normalization."""
    w1, w0 = w * (t == 1), w * (t == 0)
    if w1.sum() == 0 or w0.sum() == 0:
        return np.nan
    return (w1 @ y) / w1.sum() - (w0 @ y) / w0.sum()


def one_rep(rep):
    """One bootstrap rep. The seed depends only on (SEED, rep), so reps can resume in any chunking."""
    rng = np.random.default_rng([SEED, rep])
    idx = rng.integers(0, n_obs, n_obs)
    d = obs.iloc[idx].reset_index(drop=True)
    y, t = d[OUTCOME].to_numpy("float64"), d[TREAT].to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e = get_scores(d)  # propensity model refit on this resample
    full = weighted_att(y, t, att_weights(t, e, np.ones(len(d), bool)))
    ovl = weighted_att(y, t, att_weights(t, e, (e >= LO) & (e <= HI)))
    return full, ovl, len(caught)


def boot_chunk(start, stop):
    return np.array([one_rep(r) for r in range(start, stop)], dtype="float64")


def run_bootstrap():
    fp = hashlib.md5(repr((X_COLS, SEED, LO, HI, EPS, n_obs, round(float(y_all.sum()), 2), "v1")).encode()).hexdigest()[:8]
    parts, t0 = [], time.perf_counter()
    for start in range(0, B, CHUNK):
        stop = min(start + CHUNK, B)
        name = f"ipw_boot_{fp}_{start:04d}_{stop:04d}"
        parts.append(cached(name, lambda s=start, p=stop: boot_chunk(s, p), force=FORCE))
        print(f"  reps {stop:>4}/{B} done  ({time.perf_counter() - t0:,.0f}s)")
    return np.vstack(parts)


# ---------- 1. propensity scores on the full sample, checked against the Phase 1 overlap preview ----------
e_hat = get_scores(obs)
ctrl = t_all == 0
n_above = int((e_hat[ctrl] > 0.1).sum())
facts = {"CPS controls with e > 0.1": (n_above, 237),
         "max CPS score (2 dp)": (round(float(e_hat[ctrl].max()), 2), 0.89),
         "share of CPS controls below 0.01 (%)": (round(100 * float((e_hat[ctrl] < 0.01).mean())), 91),
         "share of treated above 0.5 (%)": (round(100 * float((e_hat[~ctrl] > 0.5).mean())), 37)}
for k, (got, want) in facts.items():
    print(f"Phase 1 check, {k}: {got} (expected {want}) {'PASS' if got == want else 'MISMATCH'}")
assert all(got == want for got, want in facts.values()), "Propensity scores do not match the Phase 1 overlap preview"

# ---------- 2. point estimates ----------
keep_ovl = (e_hat >= LO) & (e_hat <= HI)
w_full = att_weights(t_all, e_hat, np.ones(n_obs, bool))
w_ovl = att_weights(t_all, e_hat, keep_ovl)
est_full, est_ovl = weighted_att(y_all, t_all, w_full), weighted_att(y_all, t_all, w_ovl)

# independent check: weighted least squares of re78 on treatment gives the same number
wls = sm.WLS(y_all, sm.add_constant(t_all.astype("float64")), weights=w_full).fit().params[1]
assert abs(wls - est_full) < 1e-6, f"WLS check failed: {wls} vs {est_full}"
print(f"\nIPW-ATT, full pool : {est_full:,.1f}   (WLS cross-check PASS)")
print(f"IPW-ATT, overlap   : {est_ovl:,.1f}   (e in [{LO}, {HI}])")

# ---------- 3. bootstrap ----------
print(f"\nBootstrap, {B} reps, propensity model refit on every rep:")
boot = run_bootstrap()
t_boot = time.perf_counter() - t_start
if not FULL_RUN:
    print(f"  Dry run took {t_boot:,.1f}s in total. Rough time for 1,000 reps: {t_boot / B * 1000:,.0f}s")
n_warn = int((boot[:, 2] > 0).sum())


def summarize(col, est):
    b = boot[:, col]
    b = b[np.isfinite(b)]
    se = b.std(ddof=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=est, se=se, lo=lo, hi=hi, n_ok=len(b), bias=b.mean() - est,
                normal_lo=est - Z * se, normal_hi=est + Z * se)


s_full, s_ovl = summarize(0, est_full), summarize(1, est_ovl)
for name, s in [("full pool", s_full), ("overlap  ", s_ovl)]:
    print(f"  {name}: estimate {s['est']:,.1f}  bootstrap SE {s['se']:,.1f}  "
          f"percentile CI [{s['lo']:,.0f}, {s['hi']:,.0f}]  normal CI [{s['normal_lo']:,.0f}, {s['normal_hi']:,.0f}]  "
          f"valid reps {s['n_ok']}/{B}")
print(f"  Propensity fits that raised a warning: {n_warn} of {B}")

# ---------- 4. results table rows (Phase 2 schema) ----------
n_ovl = int(keep_ovl.sum())


def row(estimator, sample, n, s):
    return {"estimator": estimator, "sample": sample, "n": int(n), "estimate": s["est"], "se": s["se"],
            "ci_low": s["lo"], "ci_high": s["hi"], "bias_vs_benchmark": s["est"] - bench}


rows = pd.DataFrame([
    row("IPW-ATT (full pool)", SAMPLE, n_obs, s_full),
    row(f"IPW-ATT (overlap {LO} to {HI})", f"{SAMPLE}, e in [{LO}, {HI}]", n_ovl, s_ovl),
])[SCHEMA].round(1)
print("\n" + rows.to_string(index=False))
lo_b, hi_b = bench - Z * bench_se, bench + Z * bench_se
for name, s in [("full pool", s_full), ("overlap", s_ovl)]:
    print(f"  {name}: {abs(s['est'] - bench) / bench_se:.2f} benchmark SEs from the benchmark. "
          f"CI {'contains' if s['lo'] <= bench <= s['hi'] else 'does not contain'} the benchmark "
          f"and {'contains' if s['lo'] <= 0 <= s['hi'] else 'does not contain'} zero.")
in_band = 1500 <= est_full <= 1600
print(f"  Sanity band (bug detector only, not a target): full pool {'inside' if in_band else 'OUTSIDE'} 1,500 to 1,600"
      + ("" if in_band else ". Look for a bug before using this number."))

# ---------- 5. weighted balance: standardized differences ----------
X = obs[X_COLS].to_numpy("float64")
sd = np.sqrt((X[t_all == 1].var(axis=0, ddof=1) + X[ctrl].var(axis=0, ddof=1)) / 2)  # fixed denominator


def std_gap(w):
    w1, w0 = w * (t_all == 1), w * ctrl
    return ((w1 @ X) / w1.sum() - (w0 @ X) / w0.sum()) / sd


bal = pd.DataFrame({"covariate": X_COLS, "smd_unweighted": std_gap(np.ones(n_obs)),
                    "smd_ipw_full": std_gap(w_full), "smd_ipw_overlap": std_gap(w_ovl)})
print("\nStandardized differences (treated minus CPS controls, pooled SD of the unweighted groups):")
print(bal.round(3).to_string(index=False))
mx = {c: bal[c].abs().max() for c in bal.columns[1:]}
print(f"Largest |SMD|: unweighted {mx['smd_unweighted']:.2f}, full pool {mx['smd_ipw_full']:.3f}, overlap {mx['smd_ipw_overlap']:.3f}")
print(f"Covariates with |SMD| > 0.1 after weighting: full pool {int((bal['smd_ipw_full'].abs() > 0.1).sum())}, "
      f"overlap {int((bal['smd_ipw_overlap'].abs() > 0.1).sum())} (of {len(X_COLS)})")

# ---------- 6. weight diagnostics ----------
def ess(w):
    return w.sum() ** 2 / (w ** 2).sum()


wc_full, wc_ovl = w_full[ctrl], w_ovl[ctrl]
diag = [
    ("treated, full pool", int((t_all == 1).sum())),
    ("CPS controls, full pool", int(ctrl.sum())),
    ("treated kept in overlap", int((keep_ovl & (t_all == 1)).sum())),
    ("CPS controls kept in overlap", int((keep_ovl & ctrl).sum())),
    ("effective sample size of controls, full pool", round(ess(wc_full), 1)),
    ("effective sample size of controls, overlap", round(ess(wc_ovl[wc_ovl > 0]), 1)),
    ("share of control weight on the top 10 controls, full pool (%)", round(100 * np.sort(wc_full)[-10:].sum() / wc_full.sum(), 1)),
    ("largest single control weight share, full pool (%)", round(100 * wc_full.max() / wc_full.sum(), 1)),
    ("bootstrap reps", B),
    ("bootstrap reps with a propensity warning", n_warn),
    ("full pool bootstrap mean minus estimate", round(s_full["bias"], 1)),
    ("overlap bootstrap mean minus estimate", round(s_ovl["bias"], 1)),
]
diag = pd.DataFrame({"item": [k for k, _ in diag], "value": pd.Series([v for _, v in diag], dtype="object")})
print("\nDiagnostics:")
print(diag.to_string(index=False))


# ---------- 7. figure ----------
def make_figure():
    lp.set_style()
    order = bal["smd_unweighted"].abs().sort_values().index  # smallest first, so the largest gap ends on top
    b = bal.loc[order].reset_index(drop=True)
    y = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axvspan(-0.1, 0.1, color=GRID, alpha=0.8, lw=0, zorder=0)
    ax.axvline(0, color=GRAY, lw=0.8, zorder=1)
    ax.hlines(y, b[["smd_unweighted", "smd_ipw_full"]].min(axis=1), b[["smd_unweighted", "smd_ipw_full"]].max(axis=1),
              color=GRID, lw=1.2, zorder=1)
    ax.plot(b["smd_unweighted"], y, "o", mfc="white", mec=GOLD, mew=2, ms=8, zorder=3)
    ax.plot(b["smd_ipw_full"], y, "o", color=GOLD, ms=8, zorder=4)
    ax.plot(b["smd_ipw_overlap"], y, "D", mfc=GOLD, mec=INK, mew=1, ms=6, zorder=5)
    top = len(b) - 1
    ax.annotate("Unweighted", (b.loc[top, "smd_unweighted"], top), xytext=(0, 11), textcoords="offset points",
                ha="center", fontsize=9, color=INK)
    ax.annotate("After IPW, full pool", (b.loc[top, "smd_ipw_full"], top), xytext=(40, 12), textcoords="offset points",
                ha="left", fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.annotate("After IPW, overlap", (b.loc[top - 1, "smd_ipw_overlap"], top - 1), xytext=(40, -4),
                textcoords="offset points", ha="left", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8))
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS.get(c, c) for c in b["covariate"]], fontsize=10)
    ax.set_ylim(-0.7, len(b) + 0.3)
    lo_x = min(-0.25, float(b[["smd_ipw_full", "smd_ipw_overlap"]].min().min()) - 0.1)
    ax.set_xlim(lo_x, float(b["smd_unweighted"].max()) + 0.25)
    ax.set_xlabel("Standardized difference, treated minus CPS controls (shaded band is +/- 0.1)")
    ax.set_title(f"Weighting cuts the largest gap from {mx['smd_unweighted']:.1f} "
                 f"to {mx['smd_ipw_full']:.2f} standard deviations", loc="left")
    return fig


fig = make_figure()

# ---------- 8. write files (full run only) ----------
if FULL_RUN:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows.to_csv(TAB_DIR / "table3_ipw.csv", index=False)
    bal.round(4).to_csv(TAB_DIR / "table3_ipw_balance.csv", index=False)
    diag.to_csv(TAB_DIR / "table3_ipw_diagnostics.csv", index=False)

    stacked_path, p2_path = TAB_DIR / "results_stacked.csv", TAB_DIR / "table2_benchmark_ols.csv"
    base_path = stacked_path if stacked_path.exists() else p2_path
    assert base_path.exists(), "table2_benchmark_ols.csv not found. Run scripts/02_benchmark_ols.py first."
    base = pd.read_csv(base_path)
    drop = base.set_index(["estimator", "sample"]).index.isin(rows.set_index(["estimator", "sample"]).index)
    stacked = pd.concat([base[~drop], rows], ignore_index=True)[SCHEMA]
    stacked.to_csv(stacked_path, index=False)
    lp.save_fig(fig, "fig7_ipw_balance", ROOT)
    print("\nWrote: table3_ipw.csv, table3_ipw_balance.csv, table3_ipw_diagnostics.csv, results_stacked.csv, "
          "fig7_ipw_balance.png")
    print("\nStacked results table:")
    print(stacked.to_string(index=False))
else:
    plt.close(fig)

print(f"\nDone in {time.perf_counter() - t_start:,.1f}s")
