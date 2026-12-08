# Can observational methods recover an experimental result? NSW job training and earnings

Final project for ADSP 32029 Causal Models in Data Science (University of Chicago, Autumn 2026). Victoria Li.

**Question.** What is the effect of NSW job training on participants' 1978 earnings (ATT), and can causal estimators recover the experimental answer when the randomized controls are replaced by CPS survey respondents?

**Report:** [report/Causal_Final_Report_Lalonde.pdf](report/Causal_Final_Report_Lalonde.pdf)

## Headline results

Dollars of 1978 earnings. Benchmark = experimental difference in means.

| Estimator (CPS comparison, full pool) | Estimate | 95% interval | Bias vs benchmark |
|---|---|---|---|
| Experiment (benchmark) | 1,794 | 479 to 3,110 | 0 |
| Naive difference in means | -8,498 | -9,641 to -7,354 | -10,292 |
| OLS with covariates | 1,184 | -49 to 2,417 | -611 |
| IPW | 1,584 | 104 to 3,181 | -210 |
| AIPW | 1,501 | -63 to 3,082 | -294 |
| Double ML, random forest | 1,559 | 147 to 2,971 | -235 |
| Double ML, lasso | 1,415 | -109 to 2,962 | -379 |
| Causal forest | 2,244 | -2,220 to 6,708 | 449 |

**Read with care.** A placebo test on 1975 earnings fails for OLS, IPW, AIPW and double ML, and the effective number of comparison units is small (about 108 to 134). Landing near the benchmark does not prove that selection bias is removed.

## Data

Public Lalonde data from the `causaldata` Python package, version 0.1.5. NSW experiment: 185 treated and 260 controls. CPS comparison pool: 15,992. Small CSV copies are in `data/raw`.

## Repository structure

```
src/         shared data loading, plotting style and caching helpers
scripts/     one script per analysis step
notebooks/   notebooks that run the scripts and show outputs
data/raw/    small public CSV files
report/      figures, tables and the final report
```

## Setup

```bash
conda create -n lalonde python=3.11
conda activate lalonde
pip install -r requirements.txt
python scripts/check_env.py
```

## Reproduce the results

Run from the repository root, in this order. Each script builds on the tables from earlier steps.

| Step | Command | Main outputs | Approximate time (M1 Mac) |
|---|---|---|---|
| 1. Data and EDA | run all cells in `notebooks/01_data_eda.ipynb` | fig1 to fig5, table1 | short |
| 2. Benchmark and OLS | `python scripts/02_benchmark_ols.py` | table2, fig6 | short |
| 3. IPW | `python scripts/03_ipw_att.py` | table3, fig7, results_stacked | 30 seconds |
| 4. AIPW | `python scripts/04_aipw_att.py` | table4, fig8 | 40 seconds |
| 5. Double ML | `python scripts/05_dml_att.py` | table5, fig9 | 3 minutes |
| 6. Causal forest | `python scripts/06_causal_forest.py` | table6, fig10 | 4 minutes |
| 7. Robustness | `python scripts/07_robustness.py` | table7, fig11 | 4 to 6 minutes |
| 8. Report figures | `python scripts/08_report_figures.py` | fig12, final fig7 | short |

Run step 8 after step 3, because it replaces the earlier version of fig7.

Slow steps are cached. Add `--force` to scripts 03 to 07 to recompute. The seed is 42. Cross-fitted estimates can differ slightly across machines or package versions.

`scripts/verify_dowhy_csv.py` checks that the NSW rows match the DoWhy example data. It needs an internet connection.

## AI acknowledgement

I used Claude (Anthropic), including Claude Sonnet 5.5, to help plan the analysis, write and debug the Python code, create figures, and draft and edit the report. I ran the analysis code, and all results and content have been personally reviewed and edited by me, Victoria Li.

Causal forest results may differ slightly on a fresh run. The committed tables are the ones used in the report.
