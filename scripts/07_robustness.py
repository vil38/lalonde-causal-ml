"""Phase 7: robustness checks for the ATT estimates.

Run from the repo root:  python scripts/07_robustness.py

Own loops that refit (no DoWhy refuters). Cheap estimators in the loops: OLS + X, IPW-ATT, AIPW-ATT.
DoubleML (random forest) is used only where one or two fits are enough: the sensitivity analysis and one placebo fit.

Options
  --reps N        loop size for every own loop (dry run: writes nothing to report/, tables go to scratch/phase7_dry)
  --skip-dml      skip the DoubleML parts (sensitivity analysis and DML placebo)
  --dml-reps N    DoubleML repetitions (default 5 as in Phase 5, other values are a dry run)
  --trees N       trees per forest in DoubleML (other values are a dry run)
  --force         ignore saved checkpoints

Nothing here is stacked into results_stacked.csv. The file is only read, and the script checks it is unchanged.
Placebo and refuter results are bug detectors and honest checks, not targets.
"""
import argparse
import hashlib
import inspect
import sys
import textwrap
import time
import warnings
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
import sklearn
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lalonde_data import load_all, X_COLS, OUTCOME, TREAT, SEED  # noqa: E402
from lalonde_plots import COL, MAROON, INK, GRAY, GRID, set_style, save_fig  # noqa: E402

# ---------------------------------------------------------------- settings
# DoubleML random forest settings. Must match Phase 5 (see the check against the Phase 5 row below).
DML_TREES = 500
DML_RF_KW = dict(min_samples_leaf=5, max_features="sqrt")
DML_FOLDS = 5
DML_CLIP = 1e-6
SENS_GRID = [(0.01, 0.01), (0.03, 0.03), (0.05, 0.05)]

B_BOOT, B_PERM, B_RCC, B_SUB = 1000, 500, 200, 200
CHUNK = 100
SUB_FRAC = 0.9
Z95 = 1.959964
TITLE_OVERRIDE = None

parser = argparse.ArgumentParser()
parser.add_argument("--reps", type=int, default=None)
parser.add_argument("--dml-reps", type=int, default=5)
parser.add_argument("--trees", type=int, default=DML_TREES)
parser.add_argument("--skip-dml", action="store_true")
parser.add_argument("--force", action="store_true")
args, _ = parser.parse_known_args()
FORCE = args.force
if args.reps is not None:
    B_BOOT = B_PERM = B_RCC = B_SUB = args.reps
DML_REPS = args.dml_reps
DRY = args.reps is not None or args.dml_reps != 5 or args.trees != DML_TREES
TAB = ROOT / ("scratch/phase7_dry" if DRY else "report/tables")
TAB.mkdir(parents=True, exist_ok=True)
(ROOT / "scratch").mkdir(exist_ok=True)

# ---------------------------------------------------------------- checkpoints
try:
    from utils import cached as _repo_cached
    _p = list(inspect.signature(_repo_cached).parameters)
    _USE_REPO = _p[:2] == ["name", "fn"] and "force" in _p
except Exception:
    _USE_REPO = False
if not _USE_REPO:
    print("NOTE: utils.cached did not match (name, fn, force). Using a local pickle cache in scratch/cache7.")


def cached_(name, fn):
    if _USE_REPO:
        return _repo_cached(name, fn, force=FORCE)
    import pickle
    p = ROOT / "scratch" / "cache7" / f"{name}.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not FORCE:
        return pickle.load(open(p, "rb"))
    out = fn()
    pickle.dump(out, open(p, "wb"))
    return out


def stage(msg):
    print(f"\n=== {msg}", flush=True)
    return time.time()


def done(t0):
    print(f"    done in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- data and read-only inputs
STK_PATH = ROOT / "report" / "tables" / "results_stacked.csv"
STK_HASH = hashlib.md5(STK_PATH.read_bytes()).hexdigest()
STK = pd.read_csv(STK_PATH)


def pick(est_re, sample_re=None):
    m = STK["estimator"].str.contains(est_re, regex=True)
    if sample_re:
        m &= STK["sample"].str.contains(sample_re, regex=True)
    if m.sum() != 1:
        print(STK[["estimator", "sample"]].to_string())
        raise SystemExit(f"Could not find exactly one row for {est_re!r} / {sample_re!r} in results_stacked.csv")
    return STK[m].iloc[0]


nsw, obs = load_all()
t = obs[TREAT].to_numpy().astype(int)
y78 = obs[OUTCOME].to_numpy(float)
y75 = obs["re75"].to_numpy(float)
Xall = obs[X_COLS].to_numpy(float)
N = len(obs)
CI = {c: j for j, c in enumerate(X_COLS)}


def Xs(cols):
    return Xall[:, [CI[c] for c in cols]]


PLACEBO_COLS = [c for c in X_COLS if c not in ("re75", "u75")]
NOSQ_COLS = [c for c in X_COLS if c not in ("age2", "educ2")]
NOHIST_COLS = [c for c in X_COLS if c not in ("re74", "re75", "u74", "u75")]
EST_NAMES = ["OLS + X (HC2)", "IPW-ATT", "AIPW-ATT"]
COLOR_CPS, COLOR_EXP = COL["CPS control"], COL["NSW control"]

DATA_HASH = hashlib.md5(pd.util.hash_pandas_object(obs[[TREAT, OUTCOME, "re75"] + X_COLS], index=False)
                        .to_numpy().tobytes()).hexdigest()
FP = hashlib.md5(f"{DATA_HASH}|{SEED}|{sklearn.__version__}|{np.__version__}|p7v1".encode()).hexdigest()[:8]


# ---------------------------------------------------------------- estimators (same formulas as Phases 2 to 4)
def scores(X, tt):
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    m = LogisticRegression(penalty=None, max_iter=5000).fit(Z, tt)
    return np.clip(m.predict_proba(Z)[:, 1], 1e-12, 1 - 1e-12)


def est_all(X, tt, y):
    """OLS treatment coefficient, IPW-ATT and AIPW-ATT with one propensity fit."""
    e = scores(X, tt)
    c = tt == 0
    wc = (e / (1 - e))[c]
    ipw = y[~c].mean() - np.sum(wc * y[c]) / wc.sum()
    A = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(A[c], y[c], rcond=None)[0]
    mu = A @ b
    aipw = (y[~c] - mu[~c]).mean() - np.sum(wc * (y[c] - mu[c])) / wc.sum()
    ols = np.linalg.lstsq(np.column_stack([np.ones(len(y)), tt, X]), y, rcond=None)[0][1]
    return np.array([ols, ipw, aipw])


def ols_hc2(X, tt, y):
    m = sm.OLS(y, sm.add_constant(np.column_stack([tt, X]))).fit(cov_type="HC2")
    return float(m.params[1]), float(m.bse[1])


def dm(d, ycol):
    a = d.loc[d[TREAT] == 1, ycol]
    b = d.loc[d[TREAT] == 0, ycol]
    est = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(est), float(se)


def run_chunks(tag, total, one):
    parts = []
    for k0 in range(0, total, CHUNK):
        k1 = min(k0 + CHUNK, total)
        name = f"p7_{tag}_{k0}_{k1}_{FP}"
        parts.append(cached_(name, lambda a=k0, b=k1: np.array([one(k) for k in range(a, b)])))
    return np.vstack(parts)


def usd(x):
    s = f"{abs(x):,.0f}"
    return f"-${s}" if round(x) < 0 else f"${s}"


def usd_text(s):
    return s.replace("$", r"\$") if plt.rcParams.get("text.parse_math", True) else s


# ---------------------------------------------------------------- stage 0: checks against earlier phases
T0 = stage("0. Checks against Phases 1 to 4")
b_est, b_se = dm(nsw, OUTCOME)
assert abs(b_est - 1794.3) < 0.1 and abs(b_se - 671.0) < 0.1, (b_est, b_se)
e_main = scores(Xall, t)
ec = e_main[t == 0]
assert int((ec > 0.1).sum()) == 237, int((ec > 0.1).sum())
assert round(float(ec.max()), 2) == 0.89
assert round(100 * float((ec < 0.01).mean())) == 91
assert round(100 * float((e_main[t == 1] > 0.5).mean())) == 37
assert len(STK) == 15, f"results_stacked.csv has {len(STK)} rows, expected 15"
main_est = est_all(Xall, t, y78)
main_ols, main_ols_se = ols_hc2(Xall, t, y78)
ref = {
    "OLS + X (HC2)": pick(r"^OLS \+ X", r"CPS controls$"),
    "IPW-ATT": pick(r"^IPW-ATT \(full"),
    "AIPW-ATT": pick(r"^AIPW-ATT \(full"),
}
for name, val in zip(EST_NAMES, main_est):
    assert abs(val - ref[name]["estimate"]) < 0.1, (name, val, ref[name]["estimate"])
assert abs(main_ols_se - ref["OLS + X (HC2)"]["se"]) < 0.1
assert "re75" not in PLACEBO_COLS and "u75" not in PLACEBO_COLS and len(PLACEBO_COLS) == 10
print(f"    benchmark {b_est:.1f} (SE {b_se:.1f}), Phase 1 propensity facts, OLS/IPW/AIPW reproduce Phases 2 to 4: PASS")
print(f"    loops: placebo bootstrap {B_BOOT}, permuted {B_PERM}, random cause {B_RCC}, 90% subset {B_SUB}. Dry run: {DRY}")
done(T0)
SE_REF = {n: float(ref[n]["se"]) for n in EST_NAMES}
ORIG = dict(zip(EST_NAMES, main_est))

# ---------------------------------------------------------------- stage 1: placebo outcome (1975 earnings)
T0 = stage(f"1. Placebo outcome re75, X without re75 and u75 (about {B_BOOT * 0.04 / 60:.1f} min)")
Xp = Xs(PLACEBO_COLS)
plc_pt = est_all(Xp, t, y75)
plc_ols, plc_ols_se = ols_hc2(Xp, t, y75)


def boot_one(k):
    i = np.random.default_rng([SEED, k]).integers(0, N, N)
    return est_all(Xp[i], t[i], y75[i])


plc_boot = run_chunks("placebo", B_BOOT, boot_one)
rows = []
lo, hi = plc_ols - Z95 * plc_ols_se, plc_ols + Z95 * plc_ols_se
rows.append(dict(test="Placebo outcome (re75)", estimator="OLS + X (HC2)", estimate=plc_ols, se=plc_ols_se,
                 ci_low=lo, ci_high=hi, interval="normal (HC2)", expected="0", original=np.nan, shift=np.nan, reps=0))
for j, name in ((1, "IPW-ATT"), (2, "AIPW-ATT")):
    rows.append(dict(test="Placebo outcome (re75)", estimator=name, estimate=plc_pt[j], se=plc_boot[:, j].std(ddof=1),
                     ci_low=np.percentile(plc_boot[:, j], 2.5), ci_high=np.percentile(plc_boot[:, j], 97.5),
                     interval="percentile bootstrap", expected="0", original=np.nan, shift=np.nan, reps=B_BOOT))
e_est, e_se = dm(nsw, "re75")
rows.append(dict(test="Placebo outcome (re75)", estimator="Experiment: difference in means", estimate=e_est, se=e_se,
                 ci_low=e_est - Z95 * e_se, ci_high=e_est + Z95 * e_se, interval="normal (Welch)", expected="0",
                 original=np.nan, shift=np.nan, reps=0))
done(T0)

# ---------------------------------------------------------------- stage 2 to 4: loops that refit
T0 = stage(f"2. Permuted treatment, {B_PERM} draws (about {B_PERM * 0.04 / 60:.1f} min)")


def perm_one(k):
    tp = np.random.default_rng([SEED, 71, k]).permutation(t)
    return est_all(Xall, tp, y78)


perm = run_chunks("perm", B_PERM, perm_one)
done(T0)

T0 = stage(f"3. Random common cause, {B_RCC} draws (about {B_RCC * 0.04 / 60:.1f} min)")


def rcc_one(k):
    z = np.random.default_rng([SEED, 72, k]).standard_normal(N)
    return est_all(np.column_stack([Xall, z]), t, y78)


rcc = run_chunks("rcc", B_RCC, rcc_one)
done(T0)

T0 = stage(f"4. 90% subset, {B_SUB} draws (about {B_SUB * 0.04 / 60:.1f} min)")
n_sub = int(round(SUB_FRAC * N))


def sub_one(k):
    i = np.random.default_rng([SEED, 73, k]).choice(N, size=n_sub, replace=False)
    return est_all(Xall[i], t[i], y78[i])


sub = run_chunks("sub", B_SUB, sub_one)
done(T0)

diag = []


def add_d(test, est, metric, value):
    diag.append(dict(test=test, estimator=est, metric=metric, value=float(value)))


for j, name in enumerate(EST_NAMES):
    d = perm[:, j]
    rows.append(dict(test="Permuted treatment", estimator=name, estimate=d.mean(), se=d.std(ddof=1),
                     ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5),
                     interval="2.5 to 97.5 percentile of draws", expected="0", original=ORIG[name],
                     shift=np.nan, reps=len(d)))
    add_d("Permuted treatment", name, "share of draws at or above the original estimate", (d >= ORIG[name]).mean())
    add_d("Permuted treatment", name, "permutation p-value (one-sided, with +1)", (1 + (d >= ORIG[name]).sum()) / (len(d) + 1))
    add_d("Permuted treatment", name, "null SD over Phase 2 to 4 SE", d.std(ddof=1) / SE_REF[name])
    add_d("Permuted treatment", name, "null mean over its Monte Carlo SE", d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    for tag, arr, label in (("rcc", rcc, "Random common cause"), ("sub", sub, "90% subset")):
        s = arr[:, j] - ORIG[name]
        rows.append(dict(test=label, estimator=name, estimate=arr[:, j].mean(), se=arr[:, j].std(ddof=1),
                         ci_low=np.percentile(arr[:, j], 2.5), ci_high=np.percentile(arr[:, j], 97.5),
                         interval="2.5 to 97.5 percentile of draws", expected="original estimate",
                         original=ORIG[name], shift=s.mean(), reps=len(s)))
        add_d(label, name, "mean shift over SE", s.mean() / SE_REF[name])
        add_d(label, name, "SD of draws over SE", arr[:, j].std(ddof=1) / SE_REF[name])
        add_d(label, name, "largest absolute shift", np.abs(s).max())
add_d("90% subset", "all", "rough expected SD over SE under regular asymptotics", np.sqrt(1 / SUB_FRAC - 1))
for r in rows:
    if r["test"] == "Placebo outcome (re75)" and r["estimator"] in EST_NAMES:
        add_d(r["test"], r["estimator"], "estimate over SE", r["estimate"] / r["se"])
        add_d(r["test"], r["estimator"], "zero inside the interval (1 yes, 0 no)", float(r["ci_low"] <= 0 <= r["ci_high"]))

# ---------------------------------------------------------------- stage 5: sensemakr on OLS
T0 = stage("5. sensemakr robustness value on OLS (seconds)")
import sensemakr as smkr  # noqa: E402

BENCH = {"earnings history (re74, re75, u74, u75)": ["re74", "re75", "u74", "u75"],
         "age (age, age2)": ["age", "age2"], "education (educ, educ2)": ["educ", "educ2"]}
sens_rows, bound_rows = [], []
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    warnings.filterwarnings("ignore", message="The design matrix is rank-deficient")
    for label, data, bench in (("NSW treated + CPS controls", obs, BENCH), ("NSW experiment", nsw, None)):
        fml = f"{OUTCOME} ~ {TREAT} + " + " + ".join(X_COLS)
        fit = smf.ols(fml, data=data).fit()
        s = smkr.Sensemakr(fit, TREAT, benchmark_covariates=bench, kd=1, ky=None, q=1.0, alpha=0.05, reduce=True)
        st = s.sensitivity_stats
        sens_rows.append(dict(sample=label, estimate=st["estimate"], se_classical=st["se"], t_statistic=st["t_statistic"],
                              partial_r2_treat_outcome_pct=100 * st["r2yd_x"], rv_q_pct=100 * st["rv_q"],
                              rv_qa_pct=100 * st["rv_qa"], dof=st["dof"]))
        if bench is not None:
            for _, b in s.bounds.iterrows():
                bound_rows.append(dict(sample=label, benchmark=b["bound_label"], partial_r2_with_treatment_pct=100 * b["r2dz_x"],
                                       partial_r2_with_outcome_pct=100 * b["r2yz_dx"], adjusted_estimate=b["adjusted_estimate"],
                                       adjusted_ci_low=b["adjusted_lower_CI"], adjusted_ci_high=b["adjusted_upper_CI"]))
sens_tab, bound_tab = pd.DataFrame(sens_rows), pd.DataFrame(bound_rows)
assert abs(sens_tab.loc[0, "estimate"] - main_ols) < 0.01
done(T0)

# ---------------------------------------------------------------- stage 6: compact specification table
T0 = stage("6. Compact specification table (seconds)")
BENCH_EST = float(pick(r"^Difference in means \(benchmark\)")["estimate"])
spec_rows = []


def add_spec(est, spec, val, se, src):
    spec_rows.append(dict(estimator=est, spec=spec, estimate=val, se=se, bias_vs_benchmark=val - BENCH_EST, source=src))


for r_label, pat, smp in (("Experiment: difference in means", r"^Difference in means \(benchmark\)", None),
                          ("Experiment: OLS + X (HC2)", r"^OLS \+ X", "experiment"),
                          ("Experiment: causal forest", r"^CF-ATT \(experiment\)", None)):
    r = pick(pat, smp)
    add_spec(r_label, "Experiment", r["estimate"], r["se"], "results_stacked.csv")
for label, pat_full, pat_ov, smp in (("OLS + X (HC2)", r"^OLS \+ X", None, r"CPS controls$"),
                                     ("IPW-ATT", r"^IPW-ATT \(full", r"^IPW-ATT \(overlap", None),
                                     ("AIPW-ATT", r"^AIPW-ATT \(full", r"^AIPW-ATT \(overlap", None),
                                     ("DML-ATT RF", r"^DML-ATT RF \(full", r"^DML-ATT RF \(overlap", None),
                                     ("DML-ATT lasso", r"^DML-ATT lasso \(full", r"^DML-ATT lasso \(overlap", None),
                                     ("CF-ATT", r"^CF-ATT \(full", r"^CF-ATT \(overlap", None)):
    r = pick(pat_full, smp)
    add_spec(label, "Main X (12 covariates)", r["estimate"], r["se"], "results_stacked.csv")
    if pat_ov:
        r = pick(pat_ov)
        add_spec(label, "Overlap 0.1 to 0.9", r["estimate"], r["se"], "results_stacked.csv")
for spec, cols in (("No squares (10 covariates)", NOSQ_COLS), ("No earnings history (8 covariates)", NOHIST_COLS)):
    X_ = Xs(cols)
    v = est_all(X_, t, y78)
    o, o_se = ols_hc2(X_, t, y78)
    add_spec("OLS + X (HC2)", spec, o, o_se, "computed here")
    add_spec("IPW-ATT", spec, v[1], np.nan, "computed here, point estimate only")
    add_spec("AIPW-ATT", spec, v[2], np.nan, "computed here, point estimate only")
spec_tab = pd.DataFrame(spec_rows)
done(T0)

# ---------------------------------------------------------------- stage 7: DoubleML (refit, sensitivity, placebo)
dml_sens_tab = pd.DataFrame()
phase5_delta = np.nan
if not args.skip_dml:
    import doubleml as dml  # noqa: E402
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402

    def dml_fit(ycol, xcols, sens):
        data = dml.DoubleMLData(obs[[ycol, TREAT] + xcols], y_col=ycol, d_cols=TREAT, x_cols=xcols)
        np.random.seed(SEED)
        g = RandomForestRegressor(n_estimators=args.trees, n_jobs=-1, random_state=SEED, **DML_RF_KW)
        m = RandomForestClassifier(n_estimators=args.trees, n_jobs=-1, random_state=SEED, **DML_RF_KW)
        obj = dml.DoubleMLIRM(data, g, m, n_folds=DML_FOLDS, n_rep=DML_REPS, score="ATTE", trimming_threshold=DML_CLIP)
        obj.fit()
        ci = obj.confint(level=0.95)
        out = dict(theta=float(obj.coef[0]), se=float(obj.se[0]), ci_low=float(ci.iloc[0, 0]), ci_high=float(ci.iloc[0, 1]),
                   per_rep=[float(v) for v in obj.all_coef.ravel()], sens=[], summary="")
        if sens:
            for cy, cd in SENS_GRID:
                obj.sensitivity_analysis(cf_y=cy, cf_d=cd, rho=1.0, level=0.95, null_hypothesis=0.0)
                p = obj.sensitivity_params
                out["sens"].append(dict(cf_y=cy, cf_d=cd, theta_lower=float(p["theta"]["lower"][0]),
                                        theta_upper=float(p["theta"]["upper"][0]), ci_lower=float(p["ci"]["lower"][0]),
                                        ci_upper=float(p["ci"]["upper"][0]), rv_pct=100 * float(p["rv"][0]),
                                        rva_pct=100 * float(p["rva"][0])))
            out["summary"] = str(obj.sensitivity_summary)
        return out

    RFKEY = hashlib.md5(f"{sorted(DML_RF_KW.items())}|{DML_CLIP}".encode()).hexdigest()[:6]
    key = f"p7_dml_{{}}_{DML_REPS}_{args.trees}_{DML_FOLDS}_{RFKEY}_{FP}"
    T0 = stage(f"7a. DoubleML RF refit on re78 with {DML_REPS} repetitions, then sensitivity_analysis (about 1.5 min)")
    main_dml = cached_(key.format("main"), lambda: dml_fit(OUTCOME, X_COLS, True))
    p5 = pick(r"^DML-ATT RF \(full")
    phase5_delta = main_dml["theta"] - float(p5["estimate"])
    print(f"    refit theta {main_dml['theta']:.1f} (SE {main_dml['se']:.1f}) against Phase 5 {p5['estimate']:.1f} (SE {p5['se']:.1f}), difference {phase5_delta:+.1f}")
    if abs(phase5_delta) < 1.0:
        print("    REPRODUCES the Phase 5 row.")
    else:
        print("    WARNING: does not reproduce the Phase 5 row. The learner settings (DML_TREES, DML_RF_KW) or the seeding differ from Phase 5.")
        print("    Compare with: grep -nE \"RandomForest|n_estimators|min_samples|max_features|max_depth|seed\" scripts/05_dml_att.py")
    print(main_dml["summary"])
    done(T0)
    sens_df = pd.DataFrame(main_dml["sens"])
    sens_df.insert(0, "estimator", "DML-ATT RF (full pool)")
    sens_df["theta"] = main_dml["theta"]
    sens_df["se"] = main_dml["se"]
    sens_df["phase5_estimate"] = float(p5["estimate"])
    sens_df["difference_from_phase5"] = phase5_delta
    sens_df["reps"] = DML_REPS
    dml_sens_tab = sens_df

    if not (DML_REPS < 1):
        T0 = stage(f"7b. DoubleML RF placebo on re75, {DML_REPS} repetitions (about 1.5 min)")
        pl = cached_(key.format("placebo"), lambda: dml_fit("re75", PLACEBO_COLS, False))
        rows.append(dict(test="Placebo outcome (re75)", estimator="DML-ATT RF", estimate=pl["theta"], se=pl["se"],
                         ci_low=pl["ci_low"], ci_high=pl["ci_high"], interval="normal (DoubleML analytic)", expected="0",
                         original=np.nan, shift=np.nan, reps=DML_REPS))
        add_d("Placebo outcome (re75)", "DML-ATT RF", "estimate over SE", pl["theta"] / pl["se"])
        add_d("Placebo outcome (re75)", "DML-ATT RF", "zero inside the interval (1 yes, 0 no)",
              float(pl["ci_low"] <= 0 <= pl["ci_high"]))
        print(f"    placebo theta {pl['theta']:.1f} (SE {pl['se']:.1f}), by repetition {[round(v) for v in pl['per_rep']]}")
        done(T0)

# ---------------------------------------------------------------- tables
rob = pd.DataFrame(rows)
order = {"Placebo outcome (re75)": 0, "Permuted treatment": 1, "Random common cause": 2, "90% subset": 3}
rob = rob.sort_values(by="test", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
diag_tab = pd.DataFrame(diag)
settings = pd.DataFrame([
    ("estimators in loops", "OLS + X (HC2 for placebo and spec table), IPW-ATT, AIPW-ATT, same code as Phases 2 to 4, one propensity fit per draw"),
    ("placebo outcome", f"re75 as outcome, X without re75 and u75 ({len(PLACEBO_COLS)} covariates), bootstrap {B_BOOT} resamples with the Phase 3 and 4 draws, IPW and AIPW percentile CI, OLS normal CI with HC2"),
    ("permuted treatment", f"treatment labels permuted over all {N} rows, {B_PERM} draws, everything refit, band is the 2.5 to 97.5 percentile of draws"),
    ("random common cause", f"one N(0,1) column added to X, {B_RCC} draws, everything refit"),
    ("90% subset", f"simple random {int(100 * SUB_FRAC)}% of rows without replacement ({n_sub} rows), {B_SUB} draws, everything refit"),
    ("seeds", f"default_rng([{SEED}, k]) for the bootstrap, [{SEED}, 71, k] permutation, [{SEED}, 72, k] random cause, [{SEED}, 73, k] subset"),
    ("sensemakr", "PySensemakr on the OLS fit with classical standard errors, q = 1, alpha = 0.05, benchmark groups at 1x"),
    ("DoubleML", f"IRM score ATTE, RF learners n_estimators {args.trees} {DML_RF_KW}, {DML_FOLDS} folds, {DML_REPS} repetitions, clipping {DML_CLIP}, skipped: {args.skip_dml}"),
    ("DoubleML sensitivity", f"cf_y and cf_d scenarios {SENS_GRID}, rho 1, null hypothesis 0, median over repetitions"),
    ("phase 5 reproduction", f"refit minus Phase 5 estimate: {phase5_delta:+.1f}" if not np.isnan(phase5_delta) else "not run"),
    ("results_stacked.csv", "read only, unchanged by Phase 7 (15 rows)"),
    ("dry run", str(DRY)),
    ("versions", f"scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}"),
], columns=["item", "value"])

# ---------------------------------------------------------------- figure
T0 = stage("8. Figure and tables")
set_style()


def row_of(test, est):
    return rob[(rob.test == test) & (rob.estimator == est)].iloc[0]


left, right = [], []
left.append(dict(kind="header", label="Placebo outcome: 1975 earnings"))
plc_names = [n for n in EST_NAMES + ["DML-ATT RF"] if ((rob.test == "Placebo outcome (re75)") & (rob.estimator == n)).any()]
for n in plc_names:
    r = row_of("Placebo outcome (re75)", n)
    left.append(dict(kind="row", label="   " + n, est=r.estimate, lo=r.ci_low, hi=r.ci_high, color=COLOR_CPS, mark=None))
r = row_of("Placebo outcome (re75)", "Experiment: difference in means")
left.append(dict(kind="row", label="   Experiment, diff. in means", est=r.estimate, lo=r.ci_low, hi=r.ci_high, color=COLOR_EXP, mark=None))
left.append(dict(kind="header", label="Permuted treatment"))
for n in EST_NAMES:
    r = row_of("Permuted treatment", n)
    left.append(dict(kind="row", label="   " + n, est=r.estimate, lo=r.ci_low, hi=r.ci_high, color=COLOR_CPS, mark=ORIG[n]))
for test, lab in (("Random common cause", "Random common cause"), ("90% subset", "90% subset")):
    right.append(dict(kind="header", label=lab))
    for n in EST_NAMES:
        r = row_of(test, n)
        right.append(dict(kind="row", label="   " + n, est=r["shift"], lo=r["ci_low"] - r["original"], hi=r["ci_high"] - r["original"],
                          color=COLOR_CPS, mark=None))


def draw_panel(ax, rr, xlabel, subtitle, sym=True):
    n = len(rr)
    ys = [n - 1 - i for i in range(n)]
    for y_, r_ in zip(ys, rr):
        if r_["kind"] == "header":
            continue
        ax.hlines(y_, r_["lo"], r_["hi"], color=r_["color"], lw=2.4, zorder=2)
        ax.plot(r_["est"], y_, "o", color=r_["color"], ms=6.5, zorder=3)
        if r_["mark"] is not None:
            ax.plot(r_["mark"], y_, "D", mfc="white", mec=INK, ms=5.5, zorder=4)
        ax.text(r_["est"], y_ + 0.32, usd_text(usd(r_["est"])), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r_["label"] for r_ in rr], fontsize=8.5)
    for lab, r_ in zip(ax.get_yticklabels(), rr):
        if r_["kind"] == "header":
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax.axvline(0, color=GRAY, lw=1.0, ls="--", zorder=1)
    ax.grid(axis="y", visible=False)
    vals = [v for r_ in rr if r_["kind"] == "row" for v in (r_["lo"], r_["hi"], r_["est"]) + ((r_["mark"],) if r_["mark"] is not None else ())]
    m = max(abs(v) for v in vals) * 1.12
    ax.set_xlim(-m, m) if sym else ax.set_xlim(min(vals) * 1.1, max(vals) * 1.1)
    ax.set_ylim(-0.7, n - 0.2)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: usd_text(usd(v))))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title(subtitle, fontsize=9.5, fontweight="normal", color=GRAY, loc="left")


fig, (axl, axr) = plt.subplots(1, 2, figsize=(10.5, 5.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
draw_panel(axl, left, "Estimated effect, dollars of 1978 earnings", "Fake effects: zero is the right answer")
axl.plot([], [], "D", mfc="white", mec=INK, ms=5.5, label="Original estimate with the real treatment")
axl.legend(loc="upper right", fontsize=7.5, frameon=False)
draw_panel(axr, right, "Change from the original estimate", "Added noise and subsets: the estimate should stay put")

SHORT = {"OLS + X (HC2)": "OLS", "IPW-ATT": "IPW", "AIPW-ATT": "AIPW", "DML-ATT RF": "DML"}
bad = [SHORT[n] for n in plc_names
       if row_of("Placebo outcome (re75)", n).ci_low > 0 or row_of("Placebo outcome (re75)", n).ci_high < 0]
stable = all(abs(d["value"]) < 0.25 for d in diag if d["metric"] == "mean shift over SE") and \
    all(d["value"] < 0.6 for d in diag if d["metric"] == "SD of draws over SE")
c1 = ("Placebo estimates on 1975 earnings are consistent with zero" if not bad
      else "The placebo test on 1975 earnings flags " + (", ".join(bad[:-1]) + " and " + bad[-1] if len(bad) > 1 else bad[0]))
c2 = ("the main estimates barely move under added noise or a 90% subset" if stable
      else "some estimates shift under added noise or a 90% subset")
title = TITLE_OVERRIDE or f"{c1}, {'and' if (not bad) == stable else 'but'} {c2}"
fig.suptitle(usd_text(textwrap.fill(title, 80)), x=0.01, ha="left", fontweight="bold", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
if DRY:
    fig.savefig(ROOT / "scratch" / "fig11_robustness_dry.png", dpi=200, bbox_inches="tight", facecolor="white")
else:
    save_fig(fig, "fig11_robustness", ROOT)
plt.close(fig)

for name, df in (("table7_robustness", rob), ("table7_robustness_diagnostics", diag_tab), ("table7_sensemakr", sens_tab),
                 ("table7_sensemakr_bounds", bound_tab), ("table7_spec", spec_tab), ("table7_settings", settings)):
    df.round(4).to_csv(TAB / f"{name}.csv", index=False)
if len(dml_sens_tab):
    dml_sens_tab.round(4).to_csv(TAB / "table7_dml_sensitivity.csv", index=False)
done(T0)

# ---------------------------------------------------------------- final checks and print-out
assert hashlib.md5(STK_PATH.read_bytes()).hexdigest() == STK_HASH, "results_stacked.csv changed"
assert len(pd.read_csv(STK_PATH)) == 15
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("\nTITLE:", title)
print("\nROBUSTNESS TABLE")
print(rob[["test", "estimator", "estimate", "se", "ci_low", "ci_high", "shift", "reps"]].round(1).to_string(index=False))
print("\nSENSEMAKR")
print(sens_tab.round(3).to_string(index=False))
print(bound_tab.round(1).to_string(index=False))
if len(dml_sens_tab):
    print("\nDML SENSITIVITY")
    print(dml_sens_tab[["cf_y", "cf_d", "theta", "theta_lower", "theta_upper", "ci_lower", "ci_upper", "rv_pct", "rva_pct"]].round(2).to_string(index=False))
print("\nSPECIFICATION TABLE (estimates)")
print(spec_tab.pivot_table(index="estimator", columns="spec", values="estimate", sort=False).round(0).to_string())

print("\nBUG DETECTORS (loose flags, not targets)")
flags = 0
for d in diag:
    m_, v_ = d["metric"], d["value"]
    bad_ = False
    if m_ == "estimate over SE" and abs(v_) > 2:
        bad_ = True
    if m_ == "null SD over Phase 2 to 4 SE" and not (0.4 <= v_ <= 2.5):
        bad_ = True
    if m_ == "null mean over its Monte Carlo SE" and abs(v_) > 3:
        bad_ = True
    if d["test"] == "Random common cause" and ((m_ == "mean shift over SE" and abs(v_) > 0.1) or (m_ == "SD of draws over SE" and v_ > 0.2)):
        bad_ = True
    if d["test"] == "90% subset" and ((m_ == "mean shift over SE" and abs(v_) > 0.15) or (m_ == "SD of draws over SE" and not (0.15 <= v_ <= 0.7))):
        bad_ = True
    if bad_:
        flags += 1
        print(f"  CHECK  {d['test']} | {d['estimator']} | {m_} = {v_:.3f}")
print(f"  {flags} flag(s). A flag is a reason to look, not a failure.")
print("\nPHASE 7 DONE. results_stacked.csv unchanged (15 rows).", "DRY RUN, nothing written to report/." if DRY else "")
