"""Phase 4: AIPW-ATT on the CPS sample (full pool is the headline, overlap 0.1 <= e <= 0.9 is the check).

Run from the repo root:
    python scripts/04_aipw_att.py              # full run: 1,000 bootstrap reps, writes tables and figure
    python scripts/04_aipw_att.py --reps 20    # dry run: prints only, writes nothing to report/
    python scripts/04_aipw_att.py --force      # ignore saved checkpoints and recompute

Writes (full run only):
    report/tables/table4_aipw.csv                the two AIPW rows, Phase 2 schema
    report/tables/results_stacked.csv            Phase 2 and 3 rows plus the AIPW rows
    report/tables/table4_aipw_decomposition.csv  outcome model only, IPW and AIPW on the full pool
    report/tables/table4_aipw_diagnostics.csv    counts, outcome model fit, bootstrap facts
    report/figures/fig8_aipw_vs_benchmark.png

Method in one paragraph. The propensity model is fit_propensity from lalonde_data (scaled, unpenalized logit
on the 12 locked X columns). The outcome model is OLS of re78 on the same 12 columns plus an intercept, fit on
the CPS controls only, then used to predict untreated earnings m0(x) for every row. There is no cross-fitting.
With residuals r = re78 - m0(x), the AIPW estimate is the treated mean of r minus the weighted control mean of r,
where treated units get weight 1 and controls get e / (1 - e), normalized so the control weights sum to 1
(the same weights as Phase 3). So AIPW equals the outcome model estimate plus a weighted correction for the
controls the outcome model fits badly. The bootstrap resamples all 16,177 rows with replacement, using the
same draws as Phase 3, and refits BOTH the propensity model and the outcome model on every resample. The
overlap variant keeps units with 0.1 <= e <= 0.9. Both nuisance models are fit on the full resample and only the
averaging is restricted, so the check differs from the headline only in which units enter the estimate.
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
from matplotlib.ticker import FuncFormatter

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
SAMPLE_OVL = f"{SAMPLE}, e in [{LO}, {HI}]"
SCHEMA = ["estimator", "sample", "n", "estimate", "se", "ci_low", "ci_high", "bias_vs_benchmark"]
EST_AIPW, EST_AIPW_OVL = "AIPW-ATT (full pool)", f"AIPW-ATT (overlap {LO} to {HI})"
EST_IPW, EST_IPW_OVL = "IPW-ATT (full pool)", f"IPW-ATT (overlap {LO} to {HI})"
EST_OLS = "OLS + X (HC2)"
# bootstrap output columns
C_AIPW, C_AIPW_O, C_IPW, C_IPW_O, C_OM, C_WARN = range(6)

TAB_DIR, FIG_DIR = ROOT / "report" / "tables", ROOT / "report" / "figures"
GOLD, MAROON = lp.COL["CPS control"], lp.MAROON
INK, GRAY = getattr(lp, "INK", "#262626"), getattr(lp, "GRAY", "#5C6663")
GRID = getattr(lp, "GRID", "#E6E3E0")

t_start = time.perf_counter()
print(f"Phase 4: AIPW-ATT. Bootstrap reps = {B}" + ("" if FULL_RUN else "  (DRY RUN, nothing will be written to report/)"))

# ---------- data (from Phase 1 helpers, no causaldata reload) ----------
nsw, obs = load_all()
y_all = obs[OUTCOME].to_numpy("float64")
t_all = obs[TREAT].to_numpy()
X = obs[X_COLS].to_numpy("float64")
n_obs = len(obs)
ctrl = t_all == 0
print(f"CPS sample: {n_obs} rows ({int(t_all.sum())} treated, {int(ctrl.sum())} CPS controls)")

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


def fit_outcome(Xm, y, t):
    """OLS of re78 on the X columns plus an intercept, fit on the controls only.
    Returns the predicted untreated earnings m0(x) for every row. Columns are standardized on the controls
    for numerical stability, which does not change the fitted values."""
    c = t == 0
    mu, sd = Xm[c].mean(axis=0), Xm[c].std(axis=0)
    sd[sd == 0] = 1.0
    Zm = np.column_stack([np.ones(len(Xm)), (Xm - mu) / sd])
    beta = np.linalg.lstsq(Zm[c], y[c], rcond=None)[0]
    return Zm @ beta


def att_weights(t, e, keep):
    """Treated weight 1, control weight e / (1 - e), zero outside the kept units. Not yet normalized."""
    e = np.clip(e, EPS, 1 - EPS)
    return np.where(keep, np.where(t == 1, 1.0, e / (1 - e)), 0.0)


def weighted_att(v, t, w):
    """Treated mean of v minus weighted control mean of v. Dividing by the weight sums is the normalization.
    With v = re78 this is the Phase 3 IPW estimate. With v = the outcome model residual it is AIPW."""
    w1, w0 = w * (t == 1), w * (t == 0)
    if w1.sum() == 0 or w0.sum() == 0:
        return np.nan
    return (w1 @ v) / w1.sum() - (w0 @ v) / w0.sum()


def one_rep(rep):
    """One bootstrap rep. The seed depends only on (SEED, rep), so reps can resume in any chunking.
    The row draws are the same as in Phase 3."""
    rng = np.random.default_rng([SEED, rep])
    idx = rng.integers(0, n_obs, n_obs)
    d = obs.iloc[idx].reset_index(drop=True)
    y, t = d[OUTCOME].to_numpy("float64"), d[TREAT].to_numpy()
    Xb = d[X_COLS].to_numpy("float64")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e = get_scores(d)  # propensity model refit on this resample
    m0 = fit_outcome(Xb, y, t)  # outcome model refit on this resample
    r = y - m0
    keep = (e >= LO) & (e <= HI)
    w_f, w_o = att_weights(t, e, np.ones(len(d), bool)), att_weights(t, e, keep)
    return (weighted_att(r, t, w_f), weighted_att(r, t, w_o),
            weighted_att(y, t, w_f), weighted_att(y, t, w_o),
            r[t == 1].mean(), len(caught))


def boot_chunk(start, stop):
    return np.array([one_rep(r) for r in range(start, stop)], dtype="float64")


def run_bootstrap():
    fp = hashlib.md5(repr((X_COLS, SEED, LO, HI, EPS, n_obs, round(float(y_all.sum()), 2), "aipw-v1")).encode()).hexdigest()[:8]
    parts, t0 = [], time.perf_counter()
    for start in range(0, B, CHUNK):
        stop = min(start + CHUNK, B)
        name = f"aipw_boot_{fp}_{start:04d}_{stop:04d}"
        parts.append(cached(name, lambda s=start, p=stop: boot_chunk(s, p), force=FORCE))
        print(f"  reps {stop:>4}/{B} done  ({time.perf_counter() - t0:,.0f}s)")
    return np.vstack(parts)


# ---------- 1. propensity scores on the full sample, checked against the Phase 1 overlap preview ----------
e_hat = get_scores(obs)
n_above = int((e_hat[ctrl] > 0.1).sum())
facts = {"CPS controls with e > 0.1": (n_above, 237),
         "max CPS score (2 dp)": (round(float(e_hat[ctrl].max()), 2), 0.89),
         "share of CPS controls below 0.01 (%)": (round(100 * float((e_hat[ctrl] < 0.01).mean())), 91),
         "share of treated above 0.5 (%)": (round(100 * float((e_hat[~ctrl] > 0.5).mean())), 37)}
for k, (got, want) in facts.items():
    print(f"Phase 1 check, {k}: {got} (expected {want}) {'PASS' if got == want else 'MISMATCH'}")
assert all(got == want for got, want in facts.values()), "Propensity scores do not match the Phase 1 overlap preview"

# ---------- 2. outcome model, point estimates ----------
keep_ovl = (e_hat >= LO) & (e_hat <= HI)
w_full = att_weights(t_all, e_hat, np.ones(n_obs, bool))
w_ovl = att_weights(t_all, e_hat, keep_ovl)
m0_hat = fit_outcome(X, y_all, t_all)
resid = y_all - m0_hat

# independent checks on the outcome model: statsmodels OLS gives the same predictions, and OLS with an
# intercept leaves the controls with residuals that average to zero
ols = sm.OLS(y_all[ctrl], sm.add_constant(X[ctrl], has_constant="add")).fit()
m0_sm = np.asarray(ols.predict(sm.add_constant(X, has_constant="add")))
assert np.max(np.abs(m0_sm - m0_hat)) < 1e-2, "Outcome model does not match statsmodels OLS"
assert abs(resid[ctrl].mean()) < 1e-6, "Control residuals do not average to zero"
print("\nOutcome model check: matches statsmodels OLS, control residuals average to zero PASS")

est_full, est_ovl = weighted_att(resid, t_all, w_full), weighted_att(resid, t_all, w_ovl)
ipw_full, ipw_ovl = weighted_att(y_all, t_all, w_full), weighted_att(y_all, t_all, w_ovl)
om_est = float(resid[~ctrl].mean())  # outcome model alone: treated mean of re78 minus m0
correction = est_full - om_est       # what the weighted control residuals add
# independent check: weighted least squares of the residual on treatment gives the same number
wls = sm.WLS(resid, sm.add_constant(t_all.astype("float64")), weights=w_full).fit().params[1]
assert abs(wls - est_full) < 1e-6, f"WLS check failed: {wls} vs {est_full}"

# the IPW numbers from the same weights must reproduce Phase 3
p3_path = TAB_DIR / "table3_ipw.csv"
p3 = pd.read_csv(p3_path).set_index("estimator") if p3_path.exists() else None
if p3 is not None and EST_IPW in p3.index:
    for lab, got in [(EST_IPW, ipw_full), (EST_IPW_OVL, ipw_ovl)]:
        want = float(p3.loc[lab, "estimate"])
        print(f"Phase 3 check, {lab}: {got:,.1f} (Phase 3 table {want:,.1f}) {'PASS' if abs(got - want) < 0.06 else 'MISMATCH'}")
        assert abs(got - want) < 0.06, "IPW from the same weights does not reproduce Phase 3. Stop and check the weights."
    n3 = int(p3.loc[EST_IPW_OVL, "n"])
    assert int(keep_ovl.sum()) == n3, f"Overlap sample size {int(keep_ovl.sum())} differs from Phase 3 ({n3})"
else:
    print("Phase 3 check skipped: report/tables/table3_ipw.csv not found")

print(f"\nOutcome model alone (treated mean of re78 minus m0)  : {om_est:,.1f}")
print(f"Weighted correction from control residuals           : {correction:+,.1f}")
print(f"AIPW-ATT, full pool                                  : {est_full:,.1f}   (WLS cross-check PASS)")
print(f"IPW-ATT, full pool (Phase 3 number, same weights)    : {ipw_full:,.1f}")
print(f"AIPW-ATT, overlap                                    : {est_ovl:,.1f}   (e in [{LO}, {HI}])")

# ---------- 3. bootstrap ----------
print(f"\nBootstrap, {B} reps, propensity model and outcome model refit on every rep:")
boot = run_bootstrap()
t_boot = time.perf_counter() - t_start
if not FULL_RUN:
    print(f"  Dry run took {t_boot:,.1f}s in total. Rough time for 1,000 reps: {t_boot / B * 1000:,.0f}s")
n_warn = int((boot[:, C_WARN] > 0).sum())


def summarize(col, est):
    b = boot[:, col]
    b = b[np.isfinite(b)]
    se = b.std(ddof=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=est, se=se, lo=lo, hi=hi, n_ok=len(b), bias=b.mean() - est,
                normal_lo=est - Z * se, normal_hi=est + Z * se)


s_full, s_ovl = summarize(C_AIPW, est_full), summarize(C_AIPW_O, est_ovl)
s_ipw, s_ipw_o = summarize(C_IPW, ipw_full), summarize(C_IPW_O, ipw_ovl)
s_om = summarize(C_OM, om_est)
for name, s in [("AIPW full pool", s_full), ("AIPW overlap  ", s_ovl)]:
    print(f"  {name}: estimate {s['est']:,.1f}  bootstrap SE {s['se']:,.1f}  "
          f"percentile CI [{s['lo']:,.0f}, {s['hi']:,.0f}]  normal CI [{s['normal_lo']:,.0f}, {s['normal_hi']:,.0f}]  "
          f"valid reps {s['n_ok']}/{B}")
print(f"  Propensity fits that raised a warning: {n_warn} of {B}")
if p3 is not None and EST_IPW in p3.index and FULL_RUN:
    for lab, s in [(EST_IPW, s_ipw), (EST_IPW_OVL, s_ipw_o)]:
        want = float(p3.loc[lab, "se"])
        same = abs(s["se"] - want) < 0.06
        print(f"  IPW bootstrap SE from these draws: {s['se']:,.1f} vs Phase 3 table {want:,.1f} "
              f"({'MATCH, same resamples as Phase 3' if same else 'DIFFERENT, informational only'})")

# paired comparison with IPW (same resamples)
ok = np.isfinite(boot[:, C_AIPW]) & np.isfinite(boot[:, C_IPW])
d_pair = boot[ok, C_AIPW] - boot[ok, C_IPW]
corr_pair = float(np.corrcoef(boot[ok, C_AIPW], boot[ok, C_IPW])[0, 1])
print(f"  AIPW minus IPW on the same resamples: mean {d_pair.mean():+,.1f}, SD {d_pair.std(ddof=1):,.1f}, "
      f"correlation of the two estimates {corr_pair:.2f}")

# ---------- 4. results table rows (Phase 2 schema) ----------
n_ovl = int(keep_ovl.sum())


def row(estimator, sample, n, s):
    return {"estimator": estimator, "sample": sample, "n": int(n), "estimate": s["est"], "se": s["se"],
            "ci_low": s["lo"], "ci_high": s["hi"], "bias_vs_benchmark": s["est"] - bench}


rows = pd.DataFrame([
    row(EST_AIPW, SAMPLE, n_obs, s_full),
    row(EST_AIPW_OVL, SAMPLE_OVL, n_ovl, s_ovl),
])[SCHEMA].round(1)
print("\n" + rows.to_string(index=False))
for name, s in [("full pool", s_full), ("overlap", s_ovl)]:
    print(f"  {name}: {abs(s['est'] - bench) / bench_se:.2f} benchmark SEs from the benchmark. "
          f"CI {'contains' if s['lo'] <= bench <= s['hi'] else 'does not contain'} the benchmark "
          f"and {'contains' if s['lo'] <= 0 <= s['hi'] else 'does not contain'} zero.")
gap_to_band = max(1500 - est_full, est_full - 1600, 0.0)
if gap_to_band == 0:
    band_msg = "inside 1,500 to 1,600"
elif gap_to_band < 100:
    band_msg = (f"just outside 1,500 to 1,600 by {gap_to_band:,.0f}. The band is rough, so the PASS checks above "
                "are the real bug test")
else:
    band_msg = f"OUTSIDE 1,500 to 1,600 by {gap_to_band:,.0f}. Look for a bug before using this number"
print(f"  Sanity band (bug detector only, not a target): full pool {band_msg}.")

# stacked table: replace rows with the same (estimator, sample), then append (reruns do not duplicate)
stacked_path, p2_path = TAB_DIR / "results_stacked.csv", TAB_DIR / "table2_benchmark_ols.csv"
base_path = stacked_path if stacked_path.exists() else p2_path
assert base_path.exists(), "table2_benchmark_ols.csv not found. Run scripts/02_benchmark_ols.py first."
base = pd.read_csv(base_path)
drop = base.set_index(["estimator", "sample"]).index.isin(rows.set_index(["estimator", "sample"]).index)
stacked = pd.concat([base[~drop], rows], ignore_index=True)[SCHEMA]

# ---------- 5. decomposition table (full pool) ----------
dec_rows = [("Outcome model only (OLS on controls)", s_om), ("IPW-ATT (Phase 3)", s_ipw), ("AIPW-ATT", s_full)]
dec = pd.DataFrame({"estimator": [k for k, _ in dec_rows],
                    "estimate": [v["est"] for _, v in dec_rows], "se": [v["se"] for _, v in dec_rows],
                    "ci_low": [v["lo"] for _, v in dec_rows], "ci_high": [v["hi"] for _, v in dec_rows]})
dec["bias_vs_benchmark"] = dec["estimate"] - bench
dec = dec.round(1)
print("\nHow AIPW is built (full pool, bootstrap percentile intervals):")
print(dec.to_string(index=False))

# ---------- 6. diagnostics ----------
unnorm = (resid[~ctrl].sum() - (w_full[ctrl] @ resid[ctrl])) / int((~ctrl).sum())
diag = [
    ("treated, full pool", int((~ctrl).sum())),
    ("CPS controls, full pool", int(ctrl.sum())),
    ("treated kept in overlap", int((keep_ovl & ~ctrl).sum())),
    ("CPS controls kept in overlap", int((keep_ovl & ctrl).sum())),
    ("outcome model R-squared on CPS controls", round(float(ols.rsquared), 3)),
    ("outcome model residual SD on CPS controls", round(float(np.sqrt(ols.mse_resid)), 0)),
    ("mean re78 of treated", round(float(y_all[~ctrl].mean()), 1)),
    ("mean predicted untreated re78 (m0) of treated", round(float(m0_hat[~ctrl].mean()), 1)),
    ("share of treated with negative m0 (%)", round(100 * float((m0_hat[~ctrl] < 0).mean()), 1)),
    ("outcome model only estimate", round(om_est, 1)),
    ("weighted correction from control residuals", round(correction, 1)),
    ("AIPW with unnormalized weights (divide by n treated)", round(float(unnorm), 1)),
    ("bootstrap reps", B),
    ("bootstrap reps with a propensity warning", n_warn),
    ("AIPW full pool bootstrap mean minus estimate", round(s_full["bias"], 1)),
    ("AIPW overlap bootstrap mean minus estimate", round(s_ovl["bias"], 1)),
    ("SD of AIPW minus IPW on the same resamples", round(float(d_pair.std(ddof=1)), 1)),
    ("correlation of AIPW and IPW across resamples", round(corr_pair, 2)),
]
diag = pd.DataFrame({"item": [k for k, _ in diag], "value": pd.Series([v for _, v in diag], dtype="object")})
print("\nDiagnostics:")
print(diag.to_string(index=False))


# ---------- 7. figure ----------
def usd(v):
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def usd_text(v):
    """Same as usd but escaped, because two dollar signs in one matplotlib string switch on math text."""
    import matplotlib
    s = usd(v)
    return s.replace("$", r"\$") if matplotlib.rcParams["text.parse_math"] else s


def make_figure(tab):
    lp.set_style()
    t = tab.set_index(["estimator", "sample"])
    spec = [  # (estimator, sample, label, y position, marker, is headline)
        (EST_OLS, SAMPLE, "OLS + X (HC2)", 5.0, "o", False),
        (EST_IPW, SAMPLE, "IPW-ATT", 4.0, "o", False),
        (EST_AIPW, SAMPLE, "AIPW-ATT", 3.0, "o", True),
        (EST_IPW_OVL, SAMPLE_OVL, f"IPW-ATT, n {int(t.loc[(EST_IPW_OVL, SAMPLE_OVL), 'n'])}" if (EST_IPW_OVL, SAMPLE_OVL) in t.index else "IPW-ATT", 1.2, "D", False),
        (EST_AIPW_OVL, SAMPLE_OVL, f"AIPW-ATT, n {int(t.loc[(EST_AIPW_OVL, SAMPLE_OVL), 'n'])}", 0.2, "D", True),
    ]
    spec = [s for s in spec if (s[0], s[1]) in t.index]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    lo_b, hi_b = bench - Z * bench_se, bench + Z * bench_se
    ax.axvspan(lo_b, hi_b, color=MAROON, alpha=0.09, lw=0, zorder=0)
    ax.axvline(bench, color=MAROON, lw=1.6, zorder=1)
    ax.axvline(0, color=GRAY, lw=0.8, zorder=1)
    for est, smp, label, y, mk, head in spec:
        r = t.loc[(est, smp)]
        ax.hlines(y, r["ci_low"], r["ci_high"], color=GOLD, lw=2.6 if head else 1.8, zorder=2)
        ax.plot(r["estimate"], y, mk, color=GOLD, mec=INK if head else GOLD, mew=1.2, ms=11 if head else 8, zorder=4)
        ax.annotate(f"{r['estimate']:,.0f}", (r["estimate"], y), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=9, color=INK, fontweight="bold" if head else "normal",
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=6)
    ax.set_yticks([s[3] for s in spec])
    ax.set_yticklabels([s[2] for s in spec], fontsize=10)
    ax.set_ylim(-0.7, 6.3)
    xmin = min(float(t.loc[(s[0], s[1]), "ci_low"]) for s in spec)
    xmax = max(float(t.loc[(s[0], s[1]), "ci_high"]) for s in spec)
    pad = 0.06 * (xmax - xmin)
    ax.set_xlim(min(xmin, lo_b) - pad, max(xmax, hi_b) + pad)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: usd(v)))
    ax.annotate(f"Experimental benchmark {usd_text(bench)}", (bench, 6.3), xytext=(6, -4), textcoords="offset points",
                ha="left", va="top", fontsize=9, color=MAROON)
    for ypos, header in [(5.8, "Full pool (headline)"), (2.0, "Overlap 0.1 to 0.9 (check)")]:
        ax.text(-0.02, ypos, header, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9, color=GRAY, style="italic")
    ax.set_xlabel("Effect on 1978 earnings, estimate with 95% interval (shaded band is the experimental interval)")
    ax.set_title(f"AIPW estimates {usd_text(est_full)}, against {usd_text(bench)} from the experiment", loc="left")
    return fig


fig = make_figure(stacked)

# ---------- 8. write files (full run only) ----------
if FULL_RUN:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows.to_csv(TAB_DIR / "table4_aipw.csv", index=False)
    dec.to_csv(TAB_DIR / "table4_aipw_decomposition.csv", index=False)
    diag.to_csv(TAB_DIR / "table4_aipw_diagnostics.csv", index=False)
    stacked.to_csv(stacked_path, index=False)
    lp.save_fig(fig, "fig8_aipw_vs_benchmark", ROOT)
    print("\nWrote: table4_aipw.csv, table4_aipw_decomposition.csv, table4_aipw_diagnostics.csv, results_stacked.csv, "
          "fig8_aipw_vs_benchmark.png")
    print("\nStacked results table:")
    print(stacked.to_string(index=False))
else:
    plt.close(fig)

print(f"\nDone in {time.perf_counter() - t_start:,.1f}s")
