"""Phase 0 gate: run from the repo root with  python scripts/check_env.py"""
import importlib, platform, sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ok = True
print("Python", platform.python_version(), "|", platform.system(), platform.machine())

for module, dist in [("numpy", "numpy"), ("pandas", "pandas"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
                     ("statsmodels", "statsmodels"), ("causaldata", "causaldata"), ("dowhy", "dowhy"),
                     ("doubleml", "doubleml"), ("econml.dml", "econml"), ("sensemakr", "PySensemakr"),
                     ("matplotlib", "matplotlib"), ("seaborn", "seaborn"), ("joblib", "joblib")]:
    try:
        importlib.import_module(module)
        print(f"  OK    {dist} {version(dist)}")
    except Exception as err:
        ok = False
        print(f"  FAIL  {dist}: {type(err).__name__}: {str(err)[:200]}")

try:
    from causaldata import nsw_mixtape, cps_mixtape
    nsw, cps = nsw_mixtape.load_pandas().data, cps_mixtape.load_pandas().data
    assert nsw.shape == (445, 11) and cps.shape == (15992, 11), (nsw.shape, cps.shape)
    from src.utils import RAW, cached
    nsw.to_csv(RAW / "nsw_causaldata.csv", index=False)
    cps.to_csv(RAW / "cps_causaldata.csv", index=False)
    assert cached("env_check", lambda: 1, force=True) == 1
    print("  OK    data shapes, raw copies saved, checkpoint helper works")
except Exception as err:
    ok = False
    print(f"  FAIL  data or checkpoint: {type(err).__name__}: {err}")

try:
    from dowhy import datasets
    from src.utils import RAW
    path = RAW / "lalonde_dowhy.csv"
    if not path.exists():
        datasets.lalonde_dataset().to_csv(path, index=False)
    print("  OK    DoWhy Lalonde file saved")
except Exception as err:
    print(f"  WARN  DoWhy download failed ({type(err).__name__}). Retry later; it is needed in Phase 1.")

print("\nPHASE 0 PASSED" if ok else "\nPHASE 0 NOT PASSED: paste the FAIL lines to Claude")
sys.exit(0 if ok else 1)
