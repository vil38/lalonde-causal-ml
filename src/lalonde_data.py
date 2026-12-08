"""Data loading and feature helpers for the Lalonde project.

Everything downstream (Phases 2 to 8) should import from here so the
sample definitions never drift between notebooks.

Samples
-------
nsw       : experiment, 185 treated + 260 control (causaldata nsw_mixtape)
cps_obs   : observational benchmark, the same 185 treated + 15,992 CPS controls
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from causaldata import cps_mixtape, nsw_mixtape

SEED = 42

# Raw covariates and the locked design matrix
RAW_COVS = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"]
X_COLS = ["age", "age2", "educ", "educ2", "black", "hisp", "marr", "nodegree",
          "re74", "re75", "u74", "u75"]
OUTCOME = "re78"
TREAT = "treat"

GROUP_ORDER = ["NSW treated", "NSW control", "CPS control"]


def repo_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: cwd) until a folder with requirements.txt."""
    start = Path.cwd() if start is None else Path(start)
    for p in [start, *start.parents]:
        if (p / "requirements.txt").exists():
            return p
    raise FileNotFoundError("Could not find the repo root (no requirements.txt above here).")


def _to_float64(df: pd.DataFrame) -> pd.DataFrame:
    """causaldata stores small ints as int8 and money as float32.
    int8 overflows on age**2 (max 127), so cast everything numeric to float64."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype("float64")
    if TREAT in out.columns:
        out[TREAT] = out[TREAT].astype("int64")
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add age2, educ2, u74, u75 (locked specification)."""
    out = _to_float64(df)
    out["age2"] = out["age"] ** 2
    out["educ2"] = out["educ"] ** 2
    out["u74"] = (out["re74"] == 0).astype("float64")
    out["u75"] = (out["re75"] == 0).astype("float64")
    return out


def load_nsw() -> pd.DataFrame:
    """Experimental sample: 185 treated, 260 control."""
    df = nsw_mixtape.load_pandas().data.reset_index(drop=True)
    df = add_features(df)
    df["group"] = np.where(df[TREAT] == 1, "NSW treated", "NSW control")
    return df


def load_cps_controls() -> pd.DataFrame:
    """CPS comparison group: 15,992 people, all treat == 0."""
    df = cps_mixtape.load_pandas().data.reset_index(drop=True)
    df = add_features(df)
    df["group"] = "CPS control"
    return df


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (nsw, cps_obs). cps_obs = NSW treated + CPS controls."""
    nsw = load_nsw()
    cps = load_cps_controls()
    assert nsw.shape[0] == 445 and int(nsw[TREAT].sum()) == 185, "NSW size changed"
    assert cps.shape[0] == 15_992 and int(cps[TREAT].sum()) == 0, "CPS size changed"
    cols = ["group", TREAT, *RAW_COVS, "age2", "educ2", "u74", "u75", OUTCOME]
    cps_obs = pd.concat([nsw.loc[nsw[TREAT] == 1, cols], cps[cols]], ignore_index=True)
    return nsw, cps_obs


def smd(x_t: pd.Series, x_c: pd.Series) -> float:
    """Standardized mean difference: (mean_t - mean_c) / sqrt((var_t + var_c) / 2)."""
    s = np.sqrt((x_t.var(ddof=1) + x_c.var(ddof=1)) / 2.0)
    return float((x_t.mean() - x_c.mean()) / s) if s > 0 else 0.0


def diff_in_means(df: pd.DataFrame, y: str = OUTCOME, t: str = TREAT) -> dict:
    """Difference in means with Welch SE and a normal 95% CI."""
    a, b = df.loc[df[t] == 1, y], df.loc[df[t] == 0, y]
    est = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"estimate": est, "se": se, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
            "n_treated": len(a), "n_control": len(b)}


def balance_table(nsw: pd.DataFrame, cps_obs: pd.DataFrame,
                  cols: list[str] | None = None) -> pd.DataFrame:
    """Table 1: means by group and SMDs of treated vs each control group."""
    cols = cols or ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75", "u74", "u75"]
    t = nsw[nsw[TREAT] == 1]
    c_nsw = nsw[nsw[TREAT] == 0]
    c_cps = cps_obs[cps_obs[TREAT] == 0]
    rows = []
    for v in cols:
        rows.append({
            "variable": v,
            "NSW treated": t[v].mean(),
            "NSW control": c_nsw[v].mean(),
            "CPS control": c_cps[v].mean(),
            "SMD vs NSW control": smd(t[v], c_nsw[v]),
            "SMD vs CPS control": smd(t[v], c_cps[v]),
        })
    return pd.DataFrame(rows).set_index("variable")


def fit_propensity(df: pd.DataFrame, x_cols: list[str] = X_COLS) -> np.ndarray:
    """Scaled, unpenalized logistic regression of treat on X (locked spec).
    Returns the estimated propensity score for every row of df."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # "no penalty" is spelled differently across scikit-learn versions
    import sklearn
    from packaging.version import Version
    no_pen = {"C": np.inf} if Version(sklearn.__version__) >= Version("1.8") else {"penalty": None}
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10_000, **no_pen))
    model.fit(df[x_cols], df[TREAT])
    return model.predict_proba(df[x_cols])[:, 1]
