"""Phase 8 report figures, built only from the saved tables (no model is refit).

fig12_all_estimators : forest plot of every row in results_stacked.csv
fig7_ipw_balance     : balance plot on absolute SMDs, so no dot falls off the axis

Run from the repo root:  python scripts/08_report_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lalonde_plots import COL, MAROON, GRAY, set_style, save_fig  # noqa: E402

TAB = ROOT / "report" / "tables"
INK = "#262626"
CPS = "NSW treated + CPS controls"
OVL = "NSW treated + CPS controls, e in [0.1, 0.9]"
EXP = "NSW experiment"

# (group header, [(estimator, sample, label, is_primary), ...])
GROUPS = [
    ("Experiment (reference)", [
        ("Difference in means (benchmark)", EXP, "Difference in means (benchmark)", False),
        ("OLS + X (HC2)", EXP, "OLS + X", False),
        ("CF-ATT (experiment)", EXP, "Causal forest", False),
    ]),
    ("CPS comparison, full pool (headline)", [
        ("Difference in means (naive)", CPS, "Naive difference in means", False),
        ("OLS + X (HC2)", CPS, "OLS + X", False),
        ("IPW-ATT (full pool)", CPS, "IPW", True),
        ("AIPW-ATT (full pool)", CPS, "AIPW", True),
        ("DML-ATT RF (full pool)", CPS, "DML, random forest", True),
        ("DML-ATT lasso (full pool)", CPS, "DML, lasso", False),
        ("CF-ATT (full pool)", CPS, "Causal forest", False),
    ]),
    ("CPS overlap 0.1 to 0.9 (check, different group)", [
        ("IPW-ATT (overlap 0.1 to 0.9)", OVL, "IPW", True),
        ("AIPW-ATT (overlap 0.1 to 0.9)", OVL, "AIPW", True),
        ("DML-ATT RF (overlap 0.1 to 0.9)", OVL, "DML, random forest", True),
        ("DML-ATT lasso (overlap 0.1 to 0.9)", OVL, "DML, lasso", False),
        ("CF-ATT (overlap 0.1 to 0.9)", OVL, "Causal forest", False),
    ]),
]
XMIN, XMAX = -2600, 7600


def usd(v):
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def style():
    set_style()
    plt.rcParams["text.parse_math"] = False  # plain "$" in all labels


def forest():
    res = pd.read_csv(TAB / "results_stacked.csv").set_index(["estimator", "sample"])
    keys = [(e, s) for _, rows in GROUPS for e, s, _, _ in rows]
    assert len(res) == len(keys) == 15, f"expected 15 rows, table has {len(res)}"
    assert set(keys) == set(res.index), "row names differ from results_stacked.csv"

    bench = res.loc[("Difference in means (benchmark)", EXP)]
    b, lo, hi = bench["estimate"], bench["ci_low"], bench["ci_high"]
    adjusted = res[res.index.get_level_values("estimator") != "Difference in means (naive)"]
    assert adjusted["estimate"].between(lo, hi).all(), "title claim no longer holds"

    style()
    fig, ax = plt.subplots(figsize=(9.0, 7.2))
    fig.subplots_adjust(left=0.27, right=0.76, top=0.90, bottom=0.14)
    ax.axvspan(lo, hi, color=MAROON, alpha=0.10, lw=0, zorder=0)
    ax.axvline(b, color=MAROON, lw=1.8, zorder=1)
    ax.axvline(0, color=GRAY, lw=1.0, zorder=1)
    side = blended_transform_factory(ax.transAxes, ax.transData)

    y, ticks, labels, bold = 0.0, [], [], []
    for header, rows in GROUPS:
        ax.text(-0.02, y, header, transform=side, ha="right", va="center",
                fontsize=8.5, style="italic", color=MAROON)
        y += 1
        for est, sample, label, primary in rows:
            r = res.loc[(est, sample)]
            color = COL["NSW control"] if sample == EXP else COL["CPS control"]
            value = f"{usd(r.estimate)}  ({usd(r.ci_low)} to {usd(r.ci_high)})"
            if r.estimate < XMIN:  # off-scale row: arrow at the left edge
                ax.plot(XMIN + 220, y, marker="<", ms=9, color=color, ls="none")
                ax.text(XMIN + 450, y, "off scale", va="center", fontsize=8.5, color=GRAY)
            else:
                ax.plot([r.ci_low, r.ci_high], [y, y], color=color,
                        lw=2.8 if primary else 1.6, solid_capstyle="butt", zorder=2)
                ax.plot(r.estimate, y, marker="D" if sample == OVL else "o",
                        ms=8.5 if primary else 6.5, color=color, ls="none", zorder=3,
                        mec=INK if primary else color, mew=1.2)
            ax.text(1.02, y, value, transform=side, va="center", fontsize=8,
                    color=INK, fontweight="bold" if primary else "normal")
            ticks.append(y)
            labels.append(label)
            bold.append(primary)
            y += 1
        y += 0.35

    ax.set_yticks(ticks, labels, fontsize=9)
    for text, primary in zip(ax.get_yticklabels(), bold):
        text.set_fontweight("bold" if primary else "normal")
    ax.set_ylim(y - 0.5, -0.8)
    ax.set_xlim(XMIN, XMAX)
    ax.set_xticks([-2000, 0, 2000, 4000, 6000])
    ax.xaxis.set_major_formatter(lambda v, _: usd(v))
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Effect on 1978 earnings, estimate and 95% interval", fontsize=9.5)
    ax.text(1.02, -0.45, "Estimate (95% interval)", transform=side, fontsize=8,
            color=GRAY, va="center")
    fig.suptitle("Every adjusted CPS point estimate lands inside the experimental interval",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    handles = [Line2D([], [], color=MAROON, lw=1.8,
                      label=f"Benchmark {usd(b)} (band: {usd(lo)} to {usd(hi)})"),
               Line2D([], [], marker="o", ls="none", color=COL["CPS control"], mec=INK,
                      label="Primary estimators in bold")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.035))
    fig.text(0.02, 0.01, "Intervals: normal (difference in means, OLS), percentile bootstrap "
             "(IPW, AIPW), analytic (DML, forest, forest is conservative).",
             fontsize=7.5, color=GRAY)
    save_fig(fig, "fig12_all_estimators", ROOT)
    plt.close(fig)


def balance():
    bal = pd.read_csv(TAB / "table3_ipw_balance.csv").set_index("covariate").abs()
    names = {"age": "Age", "age2": "Age squared", "educ": "Education",
             "educ2": "Education squared", "black": "Black", "hisp": "Hispanic",
             "marr": "Married", "nodegree": "No degree", "re74": "Earnings 1974",
             "re75": "Earnings 1975", "u74": "Zero earnings 1974",
             "u75": "Zero earnings 1975"}
    bal = bal.sort_values("smd_unweighted")
    gold = COL["CPS control"]

    style()
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    y = range(len(bal))
    ax.axvline(0.1, color=GRAY, lw=1, ls="--")
    ax.hlines(y, bal.min(axis=1), bal.max(axis=1), color="#DDDAD5", lw=1.5, zorder=1)
    ax.plot(bal.smd_unweighted, y, "o", ms=8, mfc="white", mec=gold, mew=2,
            ls="none", label="Unweighted")
    ax.plot(bal.smd_ipw_full, y, "o", ms=8, color=gold, ls="none",
            label="After IPW, full pool")
    ax.plot(bal.smd_ipw_overlap, y, "D", ms=5.5, color=gold, mec=INK, ls="none",
            label="After IPW, overlap")
    ax.set_yticks(list(y), [names[c] for c in bal.index])
    ax.set_xlim(-0.05, 2.6)
    ax.set_xlabel("Absolute standardized mean difference, treated vs CPS controls "
                  "(dashed line: 0.1)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(f"Weighting cuts the largest gap from {bal.smd_unweighted.max():.1f} to "
                 f"{bal.smd_ipw_full.max():.3f} standard deviations", loc="left")
    fig.tight_layout()
    save_fig(fig, "fig7_ipw_balance", ROOT)
    plt.close(fig)


if __name__ == "__main__":
    forest()
    balance()
    print("PASS: wrote fig12_all_estimators and fig7_ipw_balance to report/figures/")
