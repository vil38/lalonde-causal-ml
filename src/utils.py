"""Shared paths, seed, checkpointing and saving helpers."""
from pathlib import Path
import joblib

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
CKPT = ROOT / "outputs" / "checkpoints"
for folder in (RAW, PROCESSED, FIGURES, TABLES, CKPT):
    folder.mkdir(parents=True, exist_ok=True)


def cached(name, fn, force=False):
    """Run fn() once and reuse the saved result. Use force=True after code changes."""
    path = CKPT / f"{name}.joblib"
    if path.exists() and not force:
        print(f"[cached] loaded {name}")
        return joblib.load(path)
    result = fn()
    tmp = path.with_suffix(".tmp")
    joblib.dump(result, tmp)
    tmp.replace(path)  # never leaves a half-written file
    return result


def save_fig(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")


def save_table(df, name, index=False):
    df.to_csv(TABLES / f"{name}.csv", index=index)
