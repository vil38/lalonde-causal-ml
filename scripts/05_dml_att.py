"""Phase 5: double machine learning for the effect on the treated (DoubleMLIRM, score ATTE) on the CPS sample.

Run from the repo root:
    python scripts/05_dml_att.py              # full run: 5 folds, 5 repetitions, writes tables and figure
    python scripts/05_dml_att.py --reps 1     # dry run: one repetition, prints only, writes nothing to report/
    python scripts/05_dml_att.py --force      # ignore saved checkpoints and recompute

Writes (full run only):
    report/tables/table5_dml.csv              the four DML rows, Phase 2 schema
    report/tables/results_stacked.csv         Phase 2 to 4 rows plus the four DML rows
    report/tables/table5_dml_reps.csv         the estimate and SE of each of the 5 repetitions
    report/tables/table5_dml_diagnostics.csv  weights, clipping check, overlap facts, normalized version
    report/tables/table5_dml_settings.csv     learners, clipping, overlap rule, interval type (the table notes)
    report/figures/fig9_dml_vs_benchmark.png

Method in one paragraph. DoubleMLIRM with score ATTE on the 16,177 rows, the 12 locked X columns, 5 folds and
5 repetitions of cross-fitting. Two sets of nuisance models. Random forests are the headline (outcome model g0 and
propensity model m). A lasso variant (LassoCV for the outcome, L1 logistic regression with the penalty chosen by
cross-validation for the propensity) is the check. The learners are fixed in advance and not tuned. Estimates are
the median over the 5 repetitions and the standard error is DoubleML's analytic one, aggregated over repetitions.
The intervals are 95% normal intervals from that standard error. They are not bootstrap intervals, because a
bootstrap that refits 25 forests per draw is not feasible. Propensity scores are clipped at 1e-6, not at the
DoubleML default of 0.01, because 91% of CPS controls have a score below 0.01 and the default would give each of
them a control weight of about 0.01 instead of about 0. This matches Phases 3 and 4, which did not clip. The
diagnostics show the estimate with the default clipping. The overlap check uses DoubleML's own binary weights argument with the
same 380 units as Phases 3 and 4 (logit score between 0.1 and 0.9, 143 treated and 237 controls). The nuisance models are
the ones fit on the full pool, and only the averaging is restricted.
"""
import argparse
import hashlib
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import doubleml
from doubleml import DoubleMLData, DoubleMLIRM

try:
    from doubleml.utils import PSProcessorConfig
except ImportError:  # older DoubleML versions use trimming_threshold instead
    PSProcessorConfig = None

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
parser.add_argument("--reps", type=int, default=5)
parser.add_argument("--force", action="store_true")
args, _ = parser.parse_known_args()
NREP, FORCE = args.reps, args.force
FULL_RUN = NREP == 5  # anything else is a dry run and writes nothing to report/

N_FOLDS = 5
LO, HI = 0.1, 0.9          # overlap variant, same rule and same units as Phases 3 and 4
CLIP = 1e-6                # DoubleML propensity clipping used for every row (DoubleML default is 0.01)
CLIP_DEFAULT = 0.01        # only used for the sensitivity line in the diagnostics
EPS = 1e-12                # numerical floor used by the Phase 3 and 4 weights
RF_TREES, RF_LEAF = 500, 5
Z = 1.959964
SAMPLE = "NSW treated + CPS controls"
SAMPLE_OVL = f"{SAMPLE}, e in [{LO}, {HI}]"
SCHEMA = ["estimator", "sample", "n", "estimate", "se", "ci_low", "ci_high", "bias_vs_benchmark"]
EST_RF, EST_RF_OVL = "DML-ATT RF (full pool)", f"DML-ATT RF (overlap {LO} to {HI})"
EST_LA, EST_LA_OVL = "DML-ATT lasso (full pool)", f"DML-ATT lasso (overlap {LO} to {HI})"
EST_AIPW, EST_AIPW_OVL = "AIPW-ATT (full pool)", f"AIPW-ATT (overlap {LO} to {HI})"
EST_IPW, EST_IPW_OVL = "IPW-ATT (full pool)", f"IPW-ATT (overlap {LO} to {HI})"

TAB_DIR, FIG_DIR = ROOT / "report" / "tables", ROOT / "report" / "figures"
GOLD, MAROON = lp.COL["CPS control"], lp.MAROON
INK, GRAY = getattr(lp, "INK", "#262626"), getattr(lp, "GRAY", "#5C6663")

t_start = time.perf_counter()
print(f"Phase 5: double ML, ATT. Repetitions = {NREP}" + ("" if FULL_RUN else "  (DRY RUN, nothing will be written to report/)"))
print(f"doubleml {doubleml.__version__}, scikit-learn {sklearn.__version__}")

# ---------- data (from Phase 1 helpers, no causaldata reload) ----------
nsw, obs = load_all()
y_all = obs[OUTCOME].to_numpy("float64")
t_all = obs[TREAT].to_numpy()
X = obs[X_COLS].to_numpy("float64")
n_obs = len(obs)
ctrl = t_all == 0
print(f"CPS sample: {n_obs} rows ({int(t_all.sum())} treated, {int(ctrl.sum())} CPS controls)")

y1, y0 = nsw.loc[nsw[TREAT] == 1, OUTCOME], nsw.loc[nsw[TREAT] == 0, OUTCOME]
bench = y1.mean() - y0.mean()
bench_se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
assert abs(bench - 1794.3) < 0.06 and abs(bench_se - 671.0) < 0.06, "Benchmark does not match Phase 1 and 2"
print(f"Benchmark check: {bench:,.1f} (SE {bench_se:,.1f}) PASS")


# ---------- Phase 3 and 4 pieces (logit propensity, OLS outcome model), used for the overlap set and the checks ----------
def get_scores(d):
    """Propensity scores from lalonde_data.fit_propensity (scaled, unpenalized logit)."""
    e = fit_propensity(d)
    if isinstance(e, tuple):
        e = next(x for x in e if np.ndim(x) == 1 and len(x) == len(d))
    e = np.asarray(e, dtype="float64")
    if e.shape != (len(d),) or not np.isfinite(e).all():
        raise ValueError(f"fit_propensity returned something unexpected: shape {e.shape}")
    return e


def fit_outcome(Xm, y, t):
    """OLS of re78 on the X columns plus an intercept, fit on the controls only (the Phase 4 outcome model)."""
    c = t == 0
    mu, sd = Xm[c].mean(axis=0), Xm[c].std(axis=0)
    sd[sd == 0] = 1.0
    Zm = np.column_stack([np.ones(len(Xm)), (Xm - mu) / sd])
    beta = np.linalg.lstsq(Zm[c], y[c], rcond=None)[0]
    return Zm @ beta


def att_weights(t, e, keep):
    e = np.clip(e, EPS, 1 - EPS)
    return np.where(keep, np.where(t == 1, 1.0, e / (1 - e)), 0.0)


def weighted_att(v, t, w):
    w1, w0 = w * (t == 1), w * (t == 0)
    return (w1 @ v) / w1.sum() - (w0 @ v) / w0.sum()


# ---------- 1. Phase 1 propensity checks ----------
e_hat = get_scores(obs)
facts = {"CPS controls with e > 0.1": (int((e_hat[ctrl] > 0.1).sum()), 237),
         "max CPS score (2 dp)": (round(float(e_hat[ctrl].max()), 2), 0.89),
         "share of CPS controls below 0.01 (%)": (round(100 * float((e_hat[ctrl] < 0.01).mean())), 91),
         "share of treated above 0.5 (%)": (round(100 * float((e_hat[~ctrl] > 0.5).mean())), 37)}
for k, (got, want) in facts.items():
    print(f"Phase 1 check, {k}: {got} (expected {want}) {'PASS' if got == want else 'MISMATCH'}")
assert all(got == want for got, want in facts.values()), "Propensity scores do not match the Phase 1 overlap preview"

# ---------- 2. overlap set and Phase 3 and 4 reproduction ----------
keep_ovl = (e_hat >= LO) & (e_hat <= HI)
n_ovl = int(keep_ovl.sum())
resid = y_all - fit_outcome(X, y_all, t_all)
aipw_full = weighted_att(resid, t_all, att_weights(t_all, e_hat, np.ones(n_obs, bool)))
aipw_ovl = weighted_att(resid, t_all, att_weights(t_all, e_hat, keep_ovl))
p4_path = TAB_DIR / "table4_aipw.csv"
p4 = pd.read_csv(p4_path).set_index("estimator") if p4_path.exists() else None
if p4 is not None and EST_AIPW in p4.index:
    for lab, got in [(EST_AIPW, aipw_full), (EST_AIPW_OVL, aipw_ovl)]:
        want = float(p4.loc[lab, "estimate"])
        ok = abs(got - want) < 0.06
        print(f"Phase 4 check, {lab}: {got:,.1f} (Phase 4 table {want:,.1f}) {'PASS' if ok else 'MISMATCH'}")
        assert ok, "AIPW from the Phase 4 pieces does not reproduce the Phase 4 table. Stop and check."
    n4 = int(p4.loc[EST_AIPW_OVL, "n"])
    assert n_ovl == n4, f"Overlap sample size {n_ovl} differs from Phase 4 ({n4})"
    print(f"Overlap set: {n_ovl} units ({int((keep_ovl & ~ctrl).sum())} treated, {int((keep_ovl & ctrl).sum())} controls), "
          "same as Phase 3 and 4 PASS")
else:
    print("Phase 4 check skipped: report/tables/table4_aipw.csv not found")
    assert n_ovl == 380, f"Overlap sample size {n_ovl} differs from Phases 3 and 4 (380)"

# ---------- 3. learners and DoubleML helpers ----------
data = DoubleMLData(obs[[OUTCOME, TREAT] + X_COLS], y_col=OUTCOME, d_cols=TREAT, x_cols=X_COLS)


def rf_learners():
    kw = dict(n_estimators=RF_TREES, min_samples_leaf=RF_LEAF, max_features="sqrt", n_jobs=-1, random_state=SEED)
    return RandomForestRegressor(**kw), RandomForestClassifier(**kw)


def lasso_logit():
    """L1 logistic regression with the penalty chosen by 5-fold cross-validation. The API changed in scikit-learn 1.8."""
    kw = dict(Cs=10, cv=5, solver="saga", scoring="neg_log_loss", max_iter=3000, n_jobs=-1, random_state=SEED)
    major_minor = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
    if major_minor >= (1, 8):
        return LogisticRegressionCV(l1_ratios=(1.0,), **kw)
    return LogisticRegressionCV(penalty="elasticnet", l1_ratios=[1.0], **kw)


def lasso_learners():
    return (make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=SEED)),
            make_pipeline(StandardScaler(), lasso_logit()))


def make_irm(ml_g, ml_m, n_rep, weights=None, clip=CLIP):
    np.random.seed(SEED)  # DoubleML draws its sample splits from numpy's global generator
    kw = dict(n_folds=N_FOLDS, n_rep=n_rep, score="ATTE", weights=weights)
    if PSProcessorConfig is not None:
        return DoubleMLIRM(data, ml_g, ml_m, ps_processor_config=PSProcessorConfig(clipping_threshold=float(clip)), **kw)
    return DoubleMLIRM(data, ml_g, ml_m, trimming_threshold=float(clip), **kw)


def fit_dml(label, learners, n_rep):
    """Cross-fit the nuisance models once and keep the predictions. Checkpointed, so a rerun loads them."""
    fp = hashlib.md5(repr((label, X_COLS, SEED, N_FOLDS, n_rep, CLIP, RF_TREES, RF_LEAF, n_obs,
                           round(float(y_all.sum()), 2), doubleml.__version__, sklearn.__version__, "dml-v1")).encode()).hexdigest()[:8]

    def run():
        t0 = time.perf_counter()
        ml_g, ml_m = learners()
        irm = make_irm(ml_g, ml_m, n_rep)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            irm.fit(store_predictions=True)
        P = irm.predictions
        return dict(g0=P["ml_g0"][:, :, 0], g1=P["ml_g1"][:, :, 0], m_raw=irm.raw_propensity[:, :, 0],
                    seconds=time.perf_counter() - t0,
                    warnings=dict(Counter(str(w.message)[:90] for w in caught)))

    return cached(f"dml_{label}_{fp}", run, force=FORCE)


def irm_from_preds(fit, weights=None, clip=CLIP):
    """A DoubleMLIRM object that uses the stored cross-fitted predictions, so no model is refit.
    With weights=None this reproduces the original fit. With binary weights it restricts the averaging."""
    ext = {TREAT: {"ml_g0": fit["g0"], "ml_g1": fit["g1"], "ml_m": fit["m_raw"]}}
    o = make_irm(LinearRegression(), LogisticRegression(), fit["g0"].shape[1], weights=weights, clip=clip)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o.fit(external_predictions=ext, store_predictions=True)
    return o


def hand_estimate(fit, keep, clip=CLIP):
    """The ATTE estimate and standard error per repetition, written out by hand from the predictions.
    Score for a unit: keep x [D r - (1 - D) m/(1 - m) r] / p, where r = re78 - g0 and p = mean of keep x D."""
    n_rep = fit["g0"].shape[1]
    kp = keep.astype("float64")
    th, se = np.zeros(n_rep), np.zeros(n_rep)
    for k in range(n_rep):
        m = np.clip(fit["m_raw"][:, k], clip, 1 - clip)
        r = y_all - fit["g0"][:, k]
        p = np.mean(kp * t_all)
        psi_b = kp * (t_all * r - (1 - t_all) * (m / (1 - m)) * r) / p
        psi_a = -kp * t_all / p
        th[k] = -psi_b.mean() / psi_a.mean()
        psi = psi_a * th[k] + psi_b
        se[k] = np.sqrt(np.mean(psi ** 2) / psi_a.mean() ** 2 / n_obs)
    return th, se


def aggregate(th, se):
    """DoubleML 0.11 rule: median estimate, and the SE implied by the median of the upper 95% bounds."""
    coef = np.median(th)
    return coef, (np.median(th + 1.96 * se) - coef) / 1.96


def weight_stats(fit, clip=CLIP):
    """ATT weights of the controls, m / (1 - m), per repetition. Returns the median over repetitions."""
    out = []
    for k in range(fit["m_raw"].shape[1]):
        m = np.clip(fit["m_raw"][ctrl, k], clip, 1 - clip)
        w = m / (1 - m)
        out.append((w.sum(), w.sum() ** 2 / (w ** 2).sum(), np.sort(w)[-10:].sum() / w.sum(), w.max()))
    return np.median(np.array(out), axis=0)


def normalized_estimate(fit, clip=CLIP):
    """Phase 3 and 4 style: treated mean of the residual minus the control mean with weights normalized to sum to 1."""
    out = []
    for k in range(fit["m_raw"].shape[1]):
        m = np.clip(fit["m_raw"][:, k], clip, 1 - clip)
        r = y_all - fit["g0"][:, k]
        w = (m / (1 - m))[ctrl]
        out.append(r[~ctrl].mean() - (w @ r[ctrl]) / w.sum())
    return float(np.median(out))


# ---------- 4. fit the nuisance models ----------
print(f"\nCross-fitting, {N_FOLDS} folds x {NREP} repetitions, nuisance models are not tuned:")
print(f"  random forest: {RF_TREES} trees, min_samples_leaf {RF_LEAF}, max_features sqrt (outcome and propensity)")
print("  lasso: LassoCV for the outcome, L1 logistic regression with 5-fold CV penalty for the propensity, inputs standardized")
fits = {}
for label, name, learners in [("rf", "random forest", rf_learners), ("lasso", "lasso", lasso_learners)]:
    fits[label] = fit_dml(label, learners, NREP)
    print(f"  {name}: cross-fitting took {fits[label]['seconds']:,.0f}s")
    for msg, cnt in fits[label]["warnings"].items():
        print(f"    warning x{cnt}: {msg}")

# ---------- 5. estimates, native DoubleML objects ----------
keep_w = keep_ovl.astype("float64")  # binary weights for the overlap variant
irm = {}
for label, f in fits.items():
    irm[label] = irm_from_preds(f)
    irm[label + "_ovl"] = irm_from_preds(f, weights=keep_w)

# checks that do not depend on the DoubleML code path
print("\nChecks on the estimates:")
for label, f in fits.items():
    for suffix, kp, key in [("", np.ones(n_obs, bool), label), ("overlap", keep_ovl, label + "_ovl")]:
        th, se = hand_estimate(f, kp)
        o = irm[key]
        assert np.allclose(th, o.all_coef[0], rtol=1e-8, atol=1e-6), f"By hand estimate differs from DoubleML ({label} {suffix})"
        assert np.allclose(se, o.all_se[0], rtol=1e-6, atol=1e-6), f"By hand SE differs from DoubleML ({label} {suffix})"
        c_h, s_h = aggregate(th, se)
        agg_ok = abs(c_h - o.coef[0]) < 1e-6 and abs(s_h - o.se[0]) < 1e-4
        print(f"  {label:5s} {suffix or 'full pool':10s}: by hand estimate and SE per repetition match DoubleML PASS, "
              f"aggregation rule {'matches' if agg_ok else 'differs in this DoubleML version (informational)'}")
        if not agg_ok:
            print(f"      hand {c_h:,.2f} / {s_h:,.2f} vs DoubleML {o.coef[0]:,.2f} / {o.se[0]:,.2f}")

# ---------- 6. results ----------
def row(estimator, sample, n, key):
    o = irm[key]
    lo, hi = o.confint(level=0.95).to_numpy()[0]
    est = float(o.coef[0])
    return {"estimator": estimator, "sample": sample, "n": int(n), "estimate": est, "se": float(o.se[0]),
            "ci_low": float(lo), "ci_high": float(hi), "bias_vs_benchmark": est - bench}


rows = pd.DataFrame([
    row(EST_RF, SAMPLE, n_obs, "rf"),
    row(EST_RF_OVL, SAMPLE_OVL, n_ovl, "rf_ovl"),
    row(EST_LA, SAMPLE, n_obs, "lasso"),
    row(EST_LA_OVL, SAMPLE_OVL, n_ovl, "lasso_ovl"),
])[SCHEMA].round(1)
print("\nDouble ML results (95% normal intervals from the DoubleML analytic standard error):")
print(rows.to_string(index=False))
for _, r in rows.iterrows():
    print(f"  {r['estimator']}: {abs(r['estimate'] - bench) / bench_se:.2f} benchmark SEs from the benchmark. "
          f"CI {'contains' if r['ci_low'] <= bench <= r['ci_high'] else 'does not contain'} the benchmark "
          f"and {'contains' if r['ci_low'] <= 0 <= r['ci_high'] else 'does not contain'} zero.")
for lab in (EST_RF, EST_LA):
    est = float(rows.set_index("estimator").loc[lab, "estimate"])
    gap = max(1500 - est, est - 1600, 0.0)
    if gap == 0:
        band = "inside 1,500 to 1,600"
    elif gap < 100:
        band = f"just outside 1,500 to 1,600 by {gap:,.0f}. The band is rough, so the PASS checks above are the real bug test"
    else:
        band = f"OUTSIDE 1,500 to 1,600 by {gap:,.0f}. Look for a bug before using this number"
    print(f"  Sanity band (bug detector only, not a target): {lab} {band}.")

reps_tab = pd.DataFrame([{"learner": {"rf": "random forest", "lasso": "lasso"}[lab], "sample": s, "repetition": k + 1,
                          "estimate": float(irm[key].all_coef[0, k]), "se": float(irm[key].all_se[0, k])}
                         for lab in ("rf", "lasso") for s, key in [("full pool", lab), ("overlap", lab + "_ovl")]
                         for k in range(NREP)]).round(1)
print("\nEstimates by repetition (the reported estimate is the median):")
print(reps_tab.pivot_table(index=["learner", "sample"], columns="repetition", values="estimate", sort=False).round(0).to_string())

# stacked table: replace rows with the same (estimator, sample), then append (reruns do not duplicate)
stacked_path = TAB_DIR / "results_stacked.csv"
assert stacked_path.exists(), "results_stacked.csv not found. Run scripts/02 to 04 first."
base = pd.read_csv(stacked_path)
drop = base.set_index(["estimator", "sample"]).index.isin(rows.set_index(["estimator", "sample"]).index)
stacked = pd.concat([base[~drop], rows], ignore_index=True)[SCHEMA]

# ---------- 7. diagnostics ----------
f_rf, f_la = fits["rf"], fits["lasso"]
ws = {lab: weight_stats(f) for lab, f in fits.items()}
o_def = {lab: irm_from_preds(f, clip=CLIP_DEFAULT) for lab, f in fits.items()}
raw_c = {lab: f["m_raw"][ctrl] for lab, f in fits.items()}


def own_overlap(f):
    """Units whose own cross-fitted score (median over repetitions) is in [0.1, 0.9], and how many are in the logit set."""
    m = np.median(f["m_raw"], axis=1)
    k = (m >= LO) & (m <= HI)
    return int((k & ~ctrl).sum()), int((k & ctrl).sum()), int((k & keep_ovl).sum())


own = {lab: own_overlap(f) for lab, f in fits.items()}
diag = [
    ("treated, full pool", int((~ctrl).sum())),
    ("CPS controls, full pool", int(ctrl.sum())),
    ("treated kept in overlap (logit score, as in Phases 3 and 4)", int((keep_ovl & ~ctrl).sum())),
    ("CPS controls kept in overlap (logit score, as in Phases 3 and 4)", int((keep_ovl & ctrl).sum())),
    ("clipping threshold used", f"{CLIP:g}"),
    ("DoubleML default clipping threshold (not used)", f"{CLIP_DEFAULT:g}"),
    ("RF cross-fitted score exactly 0, share of CPS control predictions (%)", round(100 * float((raw_c["rf"] == 0).mean()), 1)),
    ("RF cross-fitted score above 0.9 for CPS controls, count (median repetition)", int(np.median((raw_c["rf"] > 0.9).sum(axis=0)))),
    ("RF max cross-fitted score of a CPS control (max over repetitions)", round(float(raw_c["rf"].max()), 3)),
    ("lasso max cross-fitted score of a CPS control (max over repetitions)", round(float(raw_c["lasso"].max()), 3)),
    ("RF sum of control ATT weights (median repetition)", round(float(ws["rf"][0]), 1)),
    ("RF effective sample size of the controls", round(float(ws["rf"][1]), 1)),
    ("RF share of control weight on the 10 heaviest controls", round(float(ws["rf"][2]), 3)),
    ("RF largest control weight", round(float(ws["rf"][3]), 2)),
    ("lasso sum of control ATT weights (median repetition)", round(float(ws["lasso"][0]), 1)),
    ("lasso effective sample size of the controls", round(float(ws["lasso"][1]), 1)),
    ("lasso share of control weight on the 10 heaviest controls", round(float(ws["lasso"][2]), 3)),
    ("lasso largest control weight", round(float(ws["lasso"][3]), 2)),
    ("RF full pool with DoubleML default clipping 0.01", round(float(o_def["rf"].coef[0]), 1)),
    ("lasso full pool with DoubleML default clipping 0.01", round(float(o_def["lasso"].coef[0]), 1)),
    ("RF full pool with normalized control weights (Phase 3 and 4 style)", round(normalized_estimate(f_rf), 1)),
    ("lasso full pool with normalized control weights (Phase 3 and 4 style)", round(normalized_estimate(f_la), 1)),
    ("lasso full pool minus Phase 4 AIPW (cross-fitting and penalty vs plain logit and OLS)",
     round(float(irm["lasso"].coef[0]) - aipw_full, 1)),
    ("RF own overlap set [0.1, 0.9]: treated, controls, units also in the logit set",
     f"{own['rf'][0]}, {own['rf'][1]}, {own['rf'][2]}"),
    ("lasso own overlap set [0.1, 0.9]: treated, controls, units also in the logit set",
     f"{own['lasso'][0]}, {own['lasso'][1]}, {own['lasso'][2]}"),
    ("Phase 4 AIPW bootstrap SE, full pool (for comparison with the analytic SEs)",
     round(float(p4.loc[EST_AIPW, "se"]), 1) if p4 is not None and EST_AIPW in p4.index else "not found"),
    ("cross-fitting seconds, random forest", round(f_rf["seconds"], 0)),
    ("cross-fitting seconds, lasso", round(f_la["seconds"], 0)),
]
diag = pd.DataFrame({"item": [k for k, _ in diag], "value": pd.Series([v for _, v in diag], dtype="object")})
print("\nDiagnostics:")
print(diag.to_string(index=False))

settings = pd.DataFrame([
    ("estimator", "DoubleMLIRM, score ATTE, no weights argument for the full pool"),
    ("data", f"{n_obs} rows, 12 locked X columns, outcome re78"),
    ("folds and repetitions", f"{N_FOLDS} folds, {NREP} repetitions of cross-fitting"),
    ("aggregation over repetitions", "median estimate, standard error from the median of the upper 95% bounds"),
    ("headline learners", f"random forest outcome and propensity models, {RF_TREES} trees, min_samples_leaf {RF_LEAF}, max_features sqrt, not tuned"),
    ("check learners", "LassoCV outcome model, L1 logistic propensity model with 5-fold CV penalty, inputs standardized"),
    ("propensity clipping", f"{CLIP:g}, as in Phases 3 and 4 (DoubleML default is {CLIP_DEFAULT:g}, which would lift the weight of every control scoring below 0.01 to about 0.01)"),
    ("normalize_ipw", "False (DoubleML default). The normalized version is in the diagnostics"),
    ("overlap rule", f"binary weights argument of DoubleMLIRM, 1 if the Phase 1 logit score is in [{LO}, {HI}], same {n_ovl} units as Phases 3 and 4, nuisance models fit on the full pool"),
    ("interval type", "95% normal intervals, estimate plus or minus 1.959964 x DoubleML analytic SE. Not bootstrap intervals"),
    ("seed", f"{SEED} for the sample splits and the learners"),
    ("doubleml version", doubleml.__version__),
    ("scikit-learn version", sklearn.__version__),
], columns=["item", "value"])


# ---------- 8. figure ----------
def usd(v):
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def usd_text(v):
    """Same as usd but escaped, because two dollar signs in one matplotlib string switch on math text."""
    import matplotlib
    s = usd(v)
    return s.replace("$", r"\$") if matplotlib.rcParams["text.parse_math"] else s


def make_figure(tab, est_headline):
    lp.set_style()
    t = tab.set_index(["estimator", "sample"])
    spec = [  # (estimator, sample, label, y position, marker, style)
        (EST_AIPW, SAMPLE, "AIPW-ATT (Phase 4)", 5.0, "o", "ref"),
        (EST_RF, SAMPLE, "DML-ATT, random forest", 4.0, "o", "head"),
        (EST_LA, SAMPLE, "DML-ATT, lasso", 3.0, "o", "check"),
        (EST_AIPW_OVL, SAMPLE_OVL, "AIPW-ATT (Phase 4)", 1.6, "D", "ref"),
        (EST_RF_OVL, SAMPLE_OVL, "DML-ATT, random forest", 0.6, "D", "head"),
        (EST_LA_OVL, SAMPLE_OVL, "DML-ATT, lasso", -0.4, "D", "check"),
    ]
    spec = [s for s in spec if (s[0], s[1]) in t.index]
    fig, ax = plt.subplots(figsize=(8, 4.9))
    lo_b, hi_b = bench - Z * bench_se, bench + Z * bench_se
    ax.axvspan(lo_b, hi_b, color=MAROON, alpha=0.09, lw=0, zorder=0)
    ax.axvline(bench, color=MAROON, lw=1.6, zorder=1)
    ax.axvline(0, color=GRAY, lw=0.8, zorder=1)
    for est, smp, label, y, mk, style in spec:
        r = t.loc[(est, smp)]
        head = style == "head"
        alpha = 0.55 if style == "ref" else 1.0
        ax.hlines(y, r["ci_low"], r["ci_high"], color=GOLD, lw=2.6 if head else 1.8, alpha=alpha, zorder=2)
        ax.plot(r["estimate"], y, mk, color=GOLD, mec=INK if head else GOLD, mew=1.2, ms=11 if head else 8, alpha=alpha, zorder=4)
        ax.annotate(f"{r['estimate']:,.0f}", (r["estimate"], y), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=9, color=INK, fontweight="bold" if head else "normal",
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=6)
    ax.set_yticks([s[3] for s in spec])
    ax.set_yticklabels([s[2] for s in spec], fontsize=10)
    ax.set_ylim(-1.2, 6.3)
    xmin = min(float(t.loc[(s[0], s[1]), "ci_low"]) for s in spec)
    xmax = max(float(t.loc[(s[0], s[1]), "ci_high"]) for s in spec)
    pad = 0.06 * (xmax - xmin)
    ax.set_xlim(min(xmin, lo_b) - pad, max(xmax, hi_b) + pad)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: usd(v)))
    ax.annotate(f"Experimental benchmark {usd_text(bench)}", (bench, 6.3), xytext=(6, -4), textcoords="offset points",
                ha="left", va="top", fontsize=9, color=MAROON)
    for ypos, header in [(5.8, "Full pool (headline)"), (2.3, f"Overlap {LO} to {HI} (check)")]:
        ax.text(-0.02, ypos, header, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9, color=GRAY, style="italic")
    ax.set_xlabel("Effect on 1978 earnings, estimate with 95% interval (shaded band is the experimental interval)")
    ax.text(0, -0.2, "DoubleML intervals are analytic normal intervals. The AIPW intervals are Phase 4 bootstrap percentile intervals.",
            transform=ax.transAxes, fontsize=8, color=GRAY, va="top")
    ax.set_title(f"Double ML with random forests estimates {usd_text(est_headline)}, against {usd_text(bench)} from the experiment",
                 loc="left")
    return fig


fig = make_figure(stacked, float(rows.set_index("estimator").loc[EST_RF, "estimate"]))

# ---------- 9. write files (full run only) ----------
if FULL_RUN:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows.to_csv(TAB_DIR / "table5_dml.csv", index=False)
    reps_tab.to_csv(TAB_DIR / "table5_dml_reps.csv", index=False)
    diag.to_csv(TAB_DIR / "table5_dml_diagnostics.csv", index=False)
    settings.to_csv(TAB_DIR / "table5_dml_settings.csv", index=False)
    stacked.to_csv(stacked_path, index=False)
    lp.save_fig(fig, "fig9_dml_vs_benchmark", ROOT)
    print("\nWrote: table5_dml.csv, table5_dml_reps.csv, table5_dml_diagnostics.csv, table5_dml_settings.csv, "
          "results_stacked.csv, fig9_dml_vs_benchmark.png")
    print("\nStacked results table:")
    print(stacked.to_string(index=False))
else:
    plt.close(fig)
    total = time.perf_counter() - t_start
    cf = sum(f["seconds"] for f in fits.values())
    print(f"\nDry run took {total:,.0f}s in total, cross-fitting {cf:,.0f}s. Rough time for 5 repetitions: "
          f"{cf / NREP * 5 + (total - cf):,.0f}s (loading from checkpoints makes this look shorter, use --force to time it)")

print(f"\nDone in {time.perf_counter() - t_start:,.1f}s")
