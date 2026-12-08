"""Phase 6: causal forest (econml CausalForestDML) on the experiment and on the CPS sample.

Run from the repo root:  python scripts/06_causal_forest.py
Options:
  --reps N    repetitions of cross-fitting plus forest fit (default 5, like Phase 5)
  --trees N   trees in the causal forest (default 2000)
  --force     ignore saved checkpoints and refit
A run with a non-default --reps or --trees is a dry run: nothing is written to report/
(the figure goes to scratch/ instead).

What it does
  1. Phase 1 data and propensity checks, plus the Phase 2 benchmark.
  2. Fits CausalForestDML (2,000 trees, 5-fold cross-fitting, random forest nuisance models)
     on the NSW experiment and on NSW treated + CPS controls, with the 12 locked X columns.
     Two extra CPS refits on trimmed samples answer the overlap question.
  3. Average effect on the treated = mean of the forest's out-of-bag CATE over the treated units.
  4. Subgroup effects for u75, nodegree and age (above vs at or below the experimental median),
     compared with the experimental subgroup differences in means.
  5. Tables, one figure, and the stacked results rows for the average-effect rows only.

Intervals are econml's analytic intervals (no bootstrap), see the settings table for details.
Heterogeneity is exploratory. Nothing here is tuned toward the benchmark.
"""
import argparse
import hashlib
import inspect
import json
import pickle
import sys
import textwrap
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import econml  # noqa: E402
import sklearn  # noqa: E402
from econml.dml import CausalForestDML  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from lalonde_data import load_all, X_COLS, OUTCOME, TREAT, SEED  # noqa: E402
from lalonde_plots import COL, MAROON, INK, GRAY, GRID, set_style, save_fig  # noqa: E402
from utils import cached  # noqa: E402

# ----------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--reps", type=int, default=5)
parser.add_argument("--trees", type=int, default=2000)
parser.add_argument("--force", action="store_true")
ARGS, _ = parser.parse_known_args()
DRY = ARGS.reps != 5 or ARGS.trees != 2000
assert ARGS.trees % 4 == 0, "econml needs trees divisible by subforest_size (4)"

Z95 = 1.959964
CV_FOLDS = 5
# Nuisance learners. If scripts/05_dml_att.py used other random forest settings, edit these three lines.
NUIS_TREES, NUIS_LEAF, NUIS_MAXF = 200, 5, "sqrt"
TITLE_OVERRIDE = None  # set a string here to replace the computed figure title
SCHEMA = ["estimator", "sample", "n", "estimate", "se", "ci_low", "ci_high", "bias_vs_benchmark"]
TABLES = ROOT / "report" / "tables"
SCRATCH = ROOT / "scratch"
T0_ALL = time.time()

print(f"Phase 6 causal forest | econml {econml.__version__} | scikit-learn {sklearn.__version__} | "
      f"trees {ARGS.trees} | reps {ARGS.reps} | {'DRY RUN (nothing written to report/)' if DRY else 'full run'}")


# ----------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------
def usd(v):
    """Dollar text with the minus sign in front: -$8,498."""
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def usd_text(s):
    """Escape $ only when matplotlib would parse math text in the current style."""
    return s.replace("$", r"\$") if plt.rcParams.get("text.parse_math", True) else s


def dim(y1, y0):
    """Difference in means with Welch SE."""
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return float(est), float(se)


def ci(est, se):
    return est - Z95 * se, est + Z95 * se


def agg(ests, ses):
    """Median over repetitions. SE adds the spread across repetitions (same rule as DoubleML)."""
    ests, ses = np.asarray(ests, float), np.asarray(ses, float)
    theta = float(np.median(ests))
    return theta, float(np.sqrt(np.median(ses ** 2 + (ests - theta) ** 2)))


def logit_scores(d):
    """Scaled unpenalized logit on the 12 X columns, same recipe as the Phase 1 preview."""
    pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty=None, max_iter=10000))
    pipe.fit(d[X_COLS], d[TREAT])
    return pipe.predict_proba(d[X_COLS])[:, 1]


_NOTED = [False]


def run_cached(name, fn):
    """Call src/utils.cached whatever its argument names are. Falls back to a local pickle."""
    try:
        sig = inspect.signature(cached)
        for kwargs in ({"force": ARGS.force}, {}):
            try:
                sig.bind(name, fn, **kwargs)
            except TypeError:
                continue
            if not kwargs and ARGS.force:
                break  # cached() has no force argument, so use the local fallback to honor --force
            return cached(name, fn, **kwargs)
    except (TypeError, ValueError):
        pass
    if not _NOTED[0]:
        print("NOTE utils.cached has an unexpected signature (or --force is unsupported), using a local cache in cache/ instead")
        _NOTED[0] = True
    path = ROOT / "cache" / f"{name}.pkl"
    path.parent.mkdir(exist_ok=True)
    if path.exists() and not ARGS.force:
        return pickle.loads(path.read_bytes())
    out = fn()
    path.write_bytes(pickle.dumps(out))
    return out


def fingerprint(d):
    data = hashlib.sha1(pd.util.hash_pandas_object(d[X_COLS + [TREAT, OUTCOME]], index=False).values.tobytes())
    cfg = json.dumps({"trees": ARGS.trees, "cv": CV_FOLDS, "nuis": [NUIS_TREES, NUIS_LEAF, NUIS_MAXF],
                      "seed": SEED, "econml": econml.__version__, "sklearn": sklearn.__version__,
                      "data": data.hexdigest()}, sort_keys=True)
    return hashlib.sha1(cfg.encode()).hexdigest()[:8]


# ----------------------------------------------------------------------------------------
# 1. Data and Phase 1 / Phase 2 checks
# ----------------------------------------------------------------------------------------
print("\n== Checks against Phases 1 and 2 ==")
nsw, cps = load_all()
nsw, cps = nsw.reset_index(drop=True), cps.reset_index(drop=True)
T_nsw, T_cps = nsw[TREAT].to_numpy(), cps[TREAT].to_numpy()
assert len(nsw) == 445 and T_nsw.sum() == 185
assert len(cps) == 16177 and T_cps.sum() == 185
assert all(str(nsw[c].dtype) == "float64" for c in X_COLS + [OUTCOME]), "X and outcome should be float64"

BENCH, BENCH_SE = dim(nsw.loc[T_nsw == 1, OUTCOME], nsw.loc[T_nsw == 0, OUTCOME])
assert abs(BENCH - 1794.3) < 0.05 and abs(BENCH_SE - 671.0) < 0.05
print(f"PASS benchmark difference in means {BENCH:,.1f} (SE {BENCH_SE:,.1f}), NSW 445 rows (185 treated), CPS sample 16,177 rows")

e_logit = logit_scores(cps)
ctrl = T_cps == 0
assert round(100 * (e_logit[ctrl] < 0.01).mean()) == 91
assert int((e_logit[ctrl] > 0.1).sum()) == 237
assert round(float(e_logit[ctrl].max()), 2) == 0.89
assert round(100 * (e_logit[~ctrl] > 0.5).mean()) == 37
OV = (e_logit >= 0.1) & (e_logit <= 0.9)
assert int(OV.sum()) == 380 and int((OV & ~ctrl).sum()) == 143 and int((OV & ctrl).sum()) == 237
print("PASS propensity preview: 91% of CPS controls below 0.01, 237 above 0.1, max 0.89, 37% of treated above 0.5, "
      "overlap set 380 (143 treated + 237 controls)")

stacked_path = TABLES / "results_stacked.csv"
PHASE5 = {}
if stacked_path.exists():
    prev = pd.read_csv(stacked_path)
    for est_name in ["DML-ATT RF (full pool)", "DML-ATT RF (overlap 0.1 to 0.9)", "AIPW-ATT (full pool)", "IPW-ATT (full pool)"]:
        hit = prev[prev["estimator"] == est_name]
        if len(hit):
            PHASE5[est_name] = hit.iloc[0].to_dict()
    if "DML-ATT RF (full pool)" in PHASE5 and abs(PHASE5["DML-ATT RF (full pool)"]["estimate"] - 1558.9) < 0.15:
        print("PASS results_stacked.csv holds the Phase 5 DML-ATT RF row (1,558.9)")
    else:
        print("WARN the Phase 5 DML-ATT RF row (1,558.9) was not found in results_stacked.csv")
else:
    print("WARN report/tables/results_stacked.csv not found, relation to Phase 5 will be skipped")

# Samples for the forests. Row order is the order of the data frames, so positions line up.
SAMPLES = {
    "exp": nsw,
    "cps": cps,
    "cps_t001": cps[(T_cps == 1) | (e_logit >= 0.01)].reset_index(drop=True),
    "cps_ov": cps[OV].reset_index(drop=True),
}
print("Forest samples: " + ", ".join(f"{k} n={len(v)} (treated {int(v[TREAT].sum())})" for k, v in SAMPLES.items()))
FP = {k: fingerprint(v) for k, v in SAMPLES.items()}


# ----------------------------------------------------------------------------------------
# 2. Forest fits (checkpointed, one fit per sample and repetition)
# ----------------------------------------------------------------------------------------
def fit_one(d, rep):
    X = d[X_COLS].to_numpy(dtype=float)
    T = d[TREAT].to_numpy(dtype=int)
    Y = d[OUTCOME].to_numpy(dtype=float)
    n = len(d)
    seed = int(np.random.default_rng([SEED, rep]).integers(1, 2 ** 31 - 1))
    t0 = time.time()
    est = CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=NUIS_TREES, min_samples_leaf=NUIS_LEAF, max_features=NUIS_MAXF,
                                      n_jobs=-1, random_state=seed),
        model_t=RandomForestClassifier(n_estimators=NUIS_TREES, min_samples_leaf=NUIS_LEAF, max_features=NUIS_MAXF,
                                       n_jobs=-1, random_state=seed),
        discrete_treatment=True, n_estimators=ARGS.trees, cv=CV_FOLDS, random_state=seed, n_jobs=-1)
    est.fit(Y, T, X=X, cache_values=True)

    resid = est.residuals_  # (Y_res, T_res, X, W), same row order as the input
    t_res = np.asarray(resid[1], float).ravel()
    ehat = T - t_res  # cross-fitted random forest propensity
    if not (np.allclose(resid[2], X) and ehat.min() > -1e-9 and ehat.max() < 1 + 1e-9):
        raise RuntimeError("residuals_ rows are not in input order, stop and check")

    # Rows where we need CATE values: every row in the small experiment, only the treated in the CPS sample.
    eval_pos = np.arange(n) if n <= 2000 else np.where(T == 1)[0]
    inf = est.effect_inference(X[eval_pos])  # in-sample CATE and its per-point variance
    tau_in = np.asarray(inf.point_estimate, float).ravel()
    var = np.asarray(inf.stderr, float).ravel() ** 2
    pop = inf.population_summary()  # econml's own average and its conservative SE, kept to check my arithmetic
    econml_mean, econml_se = float(np.squeeze(pop.mean_point)), float(np.squeeze(pop.stderr_mean))

    oob = np.asarray(est.rlearner_model_final_._model.oob_predict(X), float).reshape(n)  # out-of-bag CATE
    tau_oob = oob[eval_pos]

    return {
        "eval_pos": eval_pos, "tau_oob": tau_oob, "tau_in": tau_in, "var": var, "ehat": ehat,
        "econml_mean": econml_mean, "econml_se": econml_se,
        "att_dr": float(np.squeeze(est.att_(T=1))), "att_dr_se": float(np.squeeze(est.att_stderr_(T=1))),
        "n_nan_oob": int(np.isnan(tau_oob).sum()), "seconds": time.time() - t0, "seed": seed,
    }


print("\n== Fitting forests (checkpointed) ==")
FITS = {}
for tag, d in SAMPLES.items():
    FITS[tag] = []
    for k in range(ARGS.reps):
        t0 = time.time()
        p = run_cached(f"cf_{tag}_rep{k}_{FP[tag]}", lambda d=d, k=k: fit_one(d, k))
        FITS[tag].append(p)
        print(f"  {tag:9s} rep {k + 1}/{ARGS.reps}  n={len(d):6d}  fit {p['seconds']:5.1f}s  (this call {time.time() - t0:5.1f}s)")

for tag, plist in FITS.items():
    for p in plist:
        assert p["n_nan_oob"] == 0, f"{tag}: some out-of-bag predictions are missing, raise --trees"
        assert np.all(np.isfinite(p["var"])) and np.all(p["var"] >= 0), f"{tag}: bad per-point variance"
        # my average and SE must match econml's own population summary on the in-sample predictions
        assert abs(p["tau_in"].mean() - p["econml_mean"]) < 1e-6
        assert abs(np.sqrt(p["var"].mean()) - p["econml_se"]) < 1e-6 * max(1.0, p["econml_se"])
        assert np.corrcoef(p["tau_oob"], p["tau_in"])[0, 1] > 0.5, f"{tag}: OOB and in-sample CATE disagree, rows may be misaligned"
print("PASS forest checks: residual rows in input order, no missing OOB predictions, finite variances, "
      "my average and SE match econml's own summary")


# ----------------------------------------------------------------------------------------
# 3. Average effects
# ----------------------------------------------------------------------------------------
def group_avg(p, gmask, kind="oob"):
    """Mean CATE over the evaluated rows that are in gmask, and econml's conservative SE of that mean."""
    sel = gmask[p["eval_pos"]]
    tau = p["tau_oob"] if kind == "oob" else p["tau_in"]
    return float(np.mean(tau[sel])), float(np.sqrt(np.mean(p["var"][sel]))), int(sel.sum())


def cf_average(tag, gmask, kind="oob"):
    res = [group_avg(p, gmask, kind) for p in FITS[tag]]
    est, se = agg([r[0] for r in res], [r[1] for r in res])
    return est, se, res[0][2]


def avg_row(estimator, sample, n, est, se, role, note=""):
    lo, hi = ci(est, se)
    return {"estimator": estimator, "sample": sample, "n": int(n), "estimate": round(est, 1), "se": round(se, 1),
            "ci_low": round(lo, 1), "ci_high": round(hi, 1), "bias_vs_benchmark": round(est - BENCH, 1),
            "role": role, "note": note}


S_EXP, S_CPS = "NSW experiment", "NSW treated + CPS controls"
S_OV = "NSW treated + CPS controls, e in [0.1, 0.9]"
tr_exp, tr_cps = T_nsw == 1, T_cps == 1

rows = []
e_, s_, _ = cf_average("exp", tr_exp)
rows.append(avg_row("CF-ATT (experiment)", S_EXP, len(nsw), e_, s_, "headline", "mean out-of-bag CATE over the 185 treated"))
e_, s_, _ = cf_average("cps", tr_cps)
rows.append(avg_row("CF-ATT (full pool)", S_CPS, len(cps), e_, s_, "headline", "mean out-of-bag CATE over the 185 treated"))
e_, s_, n_ov_t = cf_average("cps", tr_cps & OV)
rows.append(avg_row("CF-ATT (overlap 0.1 to 0.9)", S_OV, int(OV.sum()), e_, s_, "headline",
                    f"forest fit on the full pool, averaged over the {n_ov_t} treated units in the overlap set"))
HEAD = pd.DataFrame(rows)

# checks and variants (not stacked)
chk = []
e_, s_, _ = cf_average("exp", np.ones(len(nsw), bool))
chk.append(avg_row("CF-ATE, all units", S_EXP, len(nsw), e_, s_, "check", "mean out-of-bag CATE over all 445 units"))
e_, s_, _ = cf_average("exp", tr_exp, "in")
chk.append(avg_row("CF-ATT, in-sample CATE", S_EXP, len(nsw), e_, s_, "check", "in-sample instead of out-of-bag predictions"))
e_, s_, _ = cf_average("cps", tr_cps, "in")
chk.append(avg_row("CF-ATT, in-sample CATE", S_CPS, len(cps), e_, s_, "check", "in-sample instead of out-of-bag predictions"))
for tag, lab, samp in [("exp", "experiment", S_EXP), ("cps", "full pool", S_CPS)]:
    e_, s_ = agg([p["att_dr"] for p in FITS[tag]], [p["att_dr_se"] for p in FITS[tag]])
    chk.append(avg_row(f"CF-ATT doubly robust (econml att_), {lab}", samp, len(SAMPLES[tag]), e_, s_, "check",
                       "divides by the propensity, unstable when overlap is poor"))
e_, s_, _ = cf_average("cps_t001", SAMPLES["cps_t001"][TREAT].to_numpy() == 1)
chk.append(avg_row("CF-ATT refit, CPS controls with logit e >= 0.01 kept", "NSW treated + CPS controls, logit e >= 0.01",
                   len(SAMPLES["cps_t001"]), e_, s_, "check", "refit on the trimmed sample, all 185 treated"))
e_, s_, n_t = cf_average("cps_ov", SAMPLES["cps_ov"][TREAT].to_numpy() == 1)
chk.append(avg_row("CF-ATT refit on overlap set", S_OV, len(SAMPLES["cps_ov"]), e_, s_, "check",
                   f"refit on the 380 overlap units, {n_t} treated"))
CHK = pd.DataFrame(chk)
AVG = pd.concat([HEAD, CHK], ignore_index=True)

print("\n== Average effects on the treated (dollars of 1978 earnings, 95% normal CI from econml analytic SE) ==")
print(AVG[["estimator", "sample", "n", "estimate", "se", "ci_low", "ci_high", "bias_vs_benchmark"]].to_string(index=False))

# sanity checks, bug detectors only
cf_exp, cf_cps = HEAD.loc[0, "estimate"], HEAD.loc[1, "estimate"]
assert np.isfinite(HEAD[["estimate", "se"]].to_numpy()).all()
print("\n== Bug detector (not a target) ==")
if abs(cf_exp - BENCH) <= 3 * BENCH_SE:
    print(f"OK   experiment forest ATT {cf_exp:,.0f} is within 3 benchmark SEs of {BENCH:,.0f}")
else:
    print(f"WARN experiment forest ATT {cf_exp:,.0f} is more than 3 benchmark SEs from {BENCH:,.0f}, look for a bug")
band_lo, band_hi = 1500, 1600
where = "inside" if band_lo <= cf_cps <= band_hi else ("below" if cf_cps < band_lo else "above")
print(f"INFO CPS forest ATT {cf_cps:,.0f} is {where} the untuned band {band_lo:,} to {band_hi:,} for IPW, AIPW and DML. "
      "A forest does not have to land in it.")
if cf_cps < 0 or cf_cps > 4000:
    print("WARN CPS forest ATT is negative or above 4,000 while every Phase 2 to 5 row sits between 1,184 and 1,585, look for a bug")


# ----------------------------------------------------------------------------------------
# 4. Subgroup effects
# ----------------------------------------------------------------------------------------
AGE_CUT = float(np.median(nsw["age"]))
n_at_cut = int((nsw["age"] == AGE_CUT).sum())
SPLITS = [
    ("u75", "Zero 1975 earnings", "Positive 1975 earnings", lambda d: d["u75"].to_numpy() == 1),
    ("nodegree", "No high school degree", "High school degree", lambda d: d["nodegree"].to_numpy() == 1),
    ("age", f"Age above {AGE_CUT:g}", f"Age {AGE_CUT:g} or below", lambda d: d["age"].to_numpy() > AGE_CUT),
]
SRC_DIM, SRC_FE, SRC_FC = "Experiment, difference in means", "Forest on experiment", "Forest on CPS"
sub_rows = []


def sub_row(split, group, source, n_units, n_treated, est, se, kind="effect"):
    lo, hi = ci(est, se)
    sub_rows.append({"split": split, "group": group, "source": source, "kind": kind, "n_units": n_units,
                     "n_treated": n_treated, "estimate": round(est, 1), "se": round(se, 1),
                     "ci_low": round(lo, 1), "ci_high": round(hi, 1)})


for split, name1, name0, fmask in SPLITS:
    # experimental difference in means inside each group
    g_nsw = fmask(nsw)
    dres = {}
    for name, gm in [(name1, g_nsw), (name0, ~g_nsw)]:
        y1 = nsw.loc[(T_nsw == 1) & gm, OUTCOME]
        y0 = nsw.loc[(T_nsw == 0) & gm, OUTCOME]
        dres[name] = dim(y1, y0)
        sub_row(split, name, SRC_DIM, len(y1) + len(y0), len(y1), *dres[name])
    e1, s1 = dres[name1]
    e0, s0 = dres[name0]
    sub_row(split, f"{name1} minus {name0}", SRC_DIM, len(nsw), int(T_nsw.sum()), e1 - e0, float(np.hypot(s1, s0)), "difference")
    # forests: mean out-of-bag CATE over the treated units in each group
    for tag, d, T, src in [("exp", nsw, T_nsw, SRC_FE), ("cps", cps, T_cps, SRC_FC)]:
        gm1 = fmask(d)
        per_group = {}
        for name, gm in [(name1, gm1), (name0, ~gm1)]:
            res = [group_avg(p, (T == 1) & gm) for p in FITS[tag]]
            est, se = agg([r[0] for r in res], [r[1] for r in res])
            per_group[name] = res
            sub_row(split, name, src, res[0][2], res[0][2], est, se)
        diffs = [(a[0] - b[0], np.hypot(a[1], b[1])) for a, b in zip(per_group[name1], per_group[name0])]
        est, se = agg([x[0] for x in diffs], [x[1] for x in diffs])
        sub_row(split, f"{name1} minus {name0}", src, int(T.sum()), int(T.sum()), est, se, "difference")

SUB = pd.DataFrame(sub_rows)
print(f"\n== Subgroup effects on the treated (age cut = experimental median {AGE_CUT:g}, {n_at_cut} NSW people are exactly {AGE_CUT:g}) ==")
print(SUB[["split", "group", "source", "kind", "n_units", "n_treated", "estimate", "se", "ci_low", "ci_high"]].to_string(index=False))

# independent check of the experimental subgroup estimates (regression slope equals the difference in means)
for split, name1, name0, fmask in SPLITS:
    gm = fmask(nsw)
    slope = np.polyfit(T_nsw[gm], nsw.loc[gm, OUTCOME].to_numpy(), 1)[0]
    got = SUB[(SUB["split"] == split) & (SUB["group"] == name1) & (SUB["source"] == SRC_DIM)]["estimate"].iloc[0]
    assert abs(slope - got) < 0.06, (split, slope, got)
assert abs(SUB[(SUB["split"] == "u75") & (SUB["kind"] == "effect") & (SUB["source"] == SRC_DIM)]["n_units"].sum() - 445) < 1e-9
print("PASS experimental subgroup estimates match a regression slope, subgroup sizes add up to 445")


# ----------------------------------------------------------------------------------------
# 5. Overlap diagnostics for the CPS forest
# ----------------------------------------------------------------------------------------
def overlap_diag(tag):
    d = SAMPLES[tag]
    T = d[TREAT].to_numpy()
    out = []
    for p in FITS[tag]:
        e = p["ehat"]
        c = T == 0
        r2 = (T - e) ** 2
        rc = r2[c]
        out.append({
            "share_controls_below_001": float((e[c] < 0.01).mean()),
            "treated_below_005": int((e[T == 1] < 0.05).sum()),
            "treated_below_001": int((e[T == 1] < 0.01).sum()),
            "treated_median_e": float(np.median(e[T == 1])),
            "share_resid_var_treated": float(r2[T == 1].sum() / r2.sum()),
            "effective_controls": float(rc.sum() ** 2 / (rc ** 2).sum()),
            "top10_control_share": float(np.sort(rc)[-10:].sum() / rc.sum()),
        })
    return pd.DataFrame(out).median()


dg = overlap_diag("cps")
diag = [
    ("CPS controls with cross-fitted forest propensity below 0.01 (share)", dg["share_controls_below_001"],
     "logit gives 0.913 (Phase 1), median over repetitions"),
    ("CPS treated with forest propensity below 0.05 (count of 185)", dg["treated_below_005"],
     "these treated units have almost no comparable controls"),
    ("CPS treated with forest propensity below 0.01 (count of 185)", dg["treated_below_001"], ""),
    ("Median forest propensity of the treated", dg["treated_median_e"], ""),
    ("Share of residual treatment variance carried by the treated", dg["share_resid_var_treated"],
     "sum of (T minus e)^2, the weight each unit has in the forest's treatment-variation denominator"),
    ("Effective number of CPS controls in that variance (heuristic)", dg["effective_controls"],
     "(sum r^2)^2 / sum r^4 over controls, r = T minus e. Not the same quantity as the Phase 3 and 5 effective sample sizes (108, 134)"),
    ("Share of control variance held by the 10 heaviest controls", dg["top10_control_share"], ""),
]
dr_cps = CHK[CHK["estimator"].str.contains("doubly robust") & (CHK["sample"] == S_CPS)].iloc[0]
dr_exp = CHK[CHK["estimator"].str.contains("doubly robust") & (CHK["sample"] == S_EXP)].iloc[0]
diag += [
    ("econml doubly robust ATT, CPS full pool (estimate)", dr_cps["estimate"], f"SE {dr_cps['se']:,.0f}, divides by the propensity, treated with e near 0 blow it up"),
    ("econml doubly robust ATT, experiment (estimate)", dr_exp["estimate"], f"SE {dr_exp['se']:,.0f}"),
]
plug_cps, plug_t001, plug_ov_refit = HEAD.loc[1, "estimate"], CHK.loc[CHK["estimator"].str.contains("controls with logit e >= 0.01"), "estimate"].iloc[0], CHK.loc[CHK["estimator"] == "CF-ATT refit on overlap set", "estimate"].iloc[0]
plug_ov_avg = HEAD.loc[2, "estimate"]
diag += [
    ("Trimming check: full-pool forest ATT", plug_cps, "all 185 treated"),
    ("Trimming check: refit after dropping controls with logit e < 0.01", plug_t001, f"change {plug_t001 - plug_cps:+,.0f}"),
    ("Trimming check: full-pool forest averaged over the 143 overlap treated", plug_ov_avg, ""),
    ("Trimming check: refit on the 380 overlap units", plug_ov_refit, f"change vs the 143-treated average {plug_ov_refit - plug_ov_avg:+,.0f}"),
]
if PHASE5:
    r = PHASE5.get("DML-ATT RF (full pool)")
    if r is not None:
        diag.append(("CF-ATT (full pool) minus Phase 5 DML-ATT RF (full pool)", plug_cps - r["estimate"],
                     f"DML {r['estimate']:,.1f}, SE {r['se']:,.1f}. Forest SE is econml's conservative bound"))
    r = PHASE5.get("DML-ATT RF (overlap 0.1 to 0.9)")
    if r is not None:
        diag.append(("CF-ATT (overlap) minus Phase 5 DML-ATT RF (overlap)", plug_ov_avg - r["estimate"],
                     f"DML {r['estimate']:,.1f}, SE {r['se']:,.1f}"))
by_rep = []
for k in range(ARGS.reps):
    by_rep.append({"rep": k + 1,
                   "CF-ATT experiment": group_avg(FITS["exp"][k], tr_exp)[0],
                   "CF-ATT CPS full pool": group_avg(FITS["cps"][k], tr_cps)[0],
                   "CF-ATT CPS overlap 143": group_avg(FITS["cps"][k], tr_cps & OV)[0],
                   "fit seconds CPS": FITS["cps"][k]["seconds"]})
REPS = pd.DataFrame(by_rep).round(1)
DIAG = pd.DataFrame(diag, columns=["metric", "value", "note"])
DIAG["value"] = DIAG["value"].astype(float).round(3)
print("\n== Overlap and trimming diagnostics ==")
print(DIAG.to_string(index=False, max_colwidth=70))
print("\n== Estimates by repetition ==")
print(REPS.to_string(index=False))

SETTINGS = pd.DataFrame([
    ("estimator", f"econml {econml.__version__} CausalForestDML, discrete treatment, {ARGS.trees} trees, honest splitting, "
                  f"min_samples_leaf 5 (econml default), {CV_FOLDS}-fold cross-fitting"),
    ("nuisance models", f"RandomForestRegressor and RandomForestClassifier, {NUIS_TREES} trees, min_samples_leaf {NUIS_LEAF}, max_features {NUIS_MAXF}"),
    ("covariates", "the 12 locked X columns: " + ", ".join(X_COLS)),
    ("samples", "experiment = NSW treated + NSW control (445). CPS = NSW treated + CPS controls (16,177). Same treated units in both."),
    ("average effect", "ATT = mean of the forest's out-of-bag CATE over the treated units (plug-in average). Not the econml doubly robust att_ "
                       "because that divides by the propensity and is unstable under poor overlap."),
    ("intervals", "econml analytic, not bootstrap. Per-point variance from the forest's bootstrap of little bags. SE of an average = "
                  "sqrt(mean of per-point variances), econml's conservative upper bound. 95% normal interval. No refit bootstrap."),
    ("repetitions", f"{ARGS.reps} repetitions with different cross-fit splits and forest seeds. Estimate = median. "
                    "SE = sqrt(median(se_k^2 + (est_k - median)^2)), the DoubleML rule used in Phase 5."),
    ("subgroups", f"u75 = 1 vs 0, nodegree = 1 vs 0, age above vs at or below the experimental median ({AGE_CUT:g}, {n_at_cut} people exactly at it). "
                  "Forest subgroup effect = mean out-of-bag CATE over the treated in the group. Experiment row = difference in means in the group (Welch SE)."),
    ("differences", "group 1 minus group 0. SE = sqrt(se1^2 + se0^2), treats the two groups as independent. Conservative for the forests. "
                    "Exploratory, no multiplicity adjustment."),
    ("overlap sets", "logit e in [0.1, 0.9] from Phases 3 to 5 (380 units, 143 treated). Trimmed refit keeps all treated and controls with logit e >= 0.01."),
    ("benchmark", f"difference in means {BENCH:,.1f}, SE {BENCH_SE:,.1f}"),
], columns=["item", "value"])


# ----------------------------------------------------------------------------------------
# 6. Figure
# ----------------------------------------------------------------------------------------
def finding_title(sub):
    dd = sub[sub["kind"] == "difference"]
    dm = dd[dd["source"] == SRC_DIM].set_index("split")
    fc = dd[dd["source"] == SRC_FC].set_index("split")

    def excludes_zero(tab, s):
        return tab.loc[s, "ci_low"] > 0 or tab.loc[s, "ci_high"] < 0

    names = {"u75": "1975 earnings", "nodegree": "schooling", "age": "age"}
    excl = [s for s in dm.index if excludes_zero(dm, s)]
    fc_excl = [s for s in fc.index if excludes_zero(fc, s)]
    if excl:
        base = "The experiment shows a gap by " + " and ".join(names[s] for s in excl)
        found = all(s in fc_excl and np.sign(fc.loc[s, "estimate"]) == np.sign(dm.loc[s, "estimate"]) for s in excl)
        tail = ", and the CPS forest finds it too" if found else ", but the CPS forest cannot confirm it"
    else:
        base = "No subgroup gap in the experiment is clearly different from zero"
        tail = (", and the CPS forest finds none either" if not fc_excl
                else ", while the CPS forest reports a gap by " + " and ".join(names[s] for s in fc_excl))
    return base + tail


def make_figure(sub):
    set_style()
    eff = sub[sub["kind"] == "effect"]
    series = [(SRC_DIM, INK, "s", -0.25), (SRC_FE, COL["NSW control"], "o", 0.0), (SRC_FC, COL["CPS control"], "o", 0.25)]
    label_color = {SRC_DIM: INK, SRC_FE: COL["NSW control"], SRC_FC: "#8A6A1B"}
    layout, y = [], 0.0
    for split, name1, name0, _ in SPLITS:
        for name in (name1, name0):
            layout.append((split, name, y))
            y += 1.0
        y += 0.6
    xlo, xhi = min(eff["ci_low"].min(), 0), max(eff["ci_high"].max(), BENCH)
    span = xhi - xlo
    fig, ax = plt.subplots(figsize=(9.6, 6.0))
    ax.axvline(0, color=GRID, lw=1.2, zorder=0)
    ax.axvline(BENCH, color=MAROON, lw=1.4, ls="--", zorder=1)
    ymax = max(l[2] for l in layout)
    ax.text(BENCH + 0.012 * span, -1.0, usd_text(f"Experiment average {usd(BENCH)}"), color=MAROON, fontsize=8.5,
            ha="left", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
    for split, name, y0 in layout:
        for src, color, mk, off in series:
            r = eff[(eff["split"] == split) & (eff["group"] == name) & (eff["source"] == src)].iloc[0]
            yy = y0 + off
            ax.hlines(yy, r["ci_low"], r["ci_high"], color=color, lw=2.2, alpha=0.9, zorder=2)
            ax.plot(r["estimate"], yy, mk, color=color, ms=7.5, mec="white", mew=0.8, zorder=3)
            ax.text(r["ci_high"] + 0.012 * span, yy, usd_text(usd(r["estimate"])), color=label_color[src],
                    fontsize=7.8, ha="left", va="center")
    ntr = eff[eff["source"] == SRC_FE].set_index(["split", "group"])["n_treated"]
    ax.set_yticks([l[2] for l in layout])
    ax.set_yticklabels([f"{l[1]}\n(treated n = {int(ntr[(l[0], l[1])])})" for l in layout], fontsize=8.8)
    ax.set_xlim(xlo - 0.04 * span, xhi + 0.13 * span)
    ax.set_ylim(ymax + 0.6, -1.4)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: usd_text(usd(v))))
    ax.set_xlabel("Average effect on the treated, 1978 earnings", color=INK)
    ax.grid(axis="y", visible=False)
    for src, color, mk, _ in series:
        ax.plot([], [], mk, color=color, ms=7, label=src)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.11), ncol=3, frameon=False, fontsize=8.8)
    title = TITLE_OVERRIDE or finding_title(sub)
    ax.set_title(usd_text("\n".join(textwrap.wrap(title, 78))), loc="left", fontsize=12.5)
    fig.text(0.0, -0.075, "Bars are 95% intervals. Points are average effects on the treated in each group. Forest intervals are econml analytic and conservative.\n"
                          "Exploratory, no multiplicity adjustment.", fontsize=7.8, color=GRAY, ha="left", va="top")
    return fig, title


fig, FIG_TITLE = make_figure(SUB)
if DRY:
    SCRATCH.mkdir(exist_ok=True)
    fig.savefig(SCRATCH / "fig10_cf_subgroups_dry.png", bbox_inches="tight", facecolor="white", dpi=200)
    print("\nDry run: figure saved to scratch/fig10_cf_subgroups_dry.png")
else:
    save_fig(fig, "fig10_cf_subgroups", ROOT)
    print("\nFigure saved: report/figures/fig10_cf_subgroups.png")
plt.close(fig)
print(f"Figure title: {FIG_TITLE}")


# ----------------------------------------------------------------------------------------
# 7. Write tables and the stacked rows
# ----------------------------------------------------------------------------------------
if not DRY:
    TABLES.mkdir(parents=True, exist_ok=True)
    AVG.to_csv(TABLES / "table6_cf_average.csv", index=False)
    SUB.to_csv(TABLES / "table6_cf_subgroups.csv", index=False)
    DIAG.to_csv(TABLES / "table6_cf_diagnostics.csv", index=False)
    REPS.to_csv(TABLES / "table6_cf_reps.csv", index=False)
    SETTINGS.to_csv(TABLES / "table6_cf_settings.csv", index=False)
    if stacked_path.exists():
        base = pd.read_csv(stacked_path)
    else:
        base = pd.read_csv(TABLES / "table2_benchmark_ols.csv")[SCHEMA]
    new = HEAD[SCHEMA]
    keys = set(zip(new["estimator"], new["sample"]))
    keep = base[[(a, b) not in keys for a, b in zip(base["estimator"], base["sample"])]]
    stacked = pd.concat([keep[SCHEMA], new], ignore_index=True)
    stacked.to_csv(stacked_path, index=False)
    print(f"Wrote table6_cf_average, table6_cf_subgroups, table6_cf_diagnostics, table6_cf_reps, table6_cf_settings "
          f"and results_stacked.csv ({len(stacked)} rows)")
    SCRATCH.mkdir(exist_ok=True)
    h = HEAD.set_index("estimator")
    status = (f"Phase 6 done: causal forest, {ARGS.trees} trees, {ARGS.reps} cross-fit reps. "
              f"CF-ATT experiment {h.loc['CF-ATT (experiment)', 'estimate']:,.0f} "
              f"(CI {h.loc['CF-ATT (experiment)', 'ci_low']:,.0f} to {h.loc['CF-ATT (experiment)', 'ci_high']:,.0f}), "
              f"CPS full pool {h.loc['CF-ATT (full pool)', 'estimate']:,.0f} "
              f"(CI {h.loc['CF-ATT (full pool)', 'ci_low']:,.0f} to {h.loc['CF-ATT (full pool)', 'ci_high']:,.0f}), "
              f"CPS overlap {h.loc['CF-ATT (overlap 0.1 to 0.9)', 'estimate']:,.0f}. "
              f"Intervals are econml analytic and conservative. Subgroups exploratory. "
              f"Files: scripts/06_causal_forest.py, notebooks/06_causal_forest.ipynb, table6_cf_*.csv, fig10_cf_subgroups.png.")
    (SCRATCH / "status_06.txt").write_text(status)
    print("STATUS text saved to scratch/status_06.txt")
else:
    print("\nDry run: no tables written, results_stacked.csv unchanged")

print(f"\nPhase 6 finished in {time.time() - T0_ALL:,.0f} s")
