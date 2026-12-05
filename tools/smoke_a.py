"""Smoke-test A2 and A3 against synthetic data with the real schema (throwaway dir)."""
import shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path("/tmp/claude-0/s/329225808197/scratchpad/smoke")
rng = np.random.default_rng(0)


def concrete(n=1030):
    cem = rng.uniform(100, 540, n); water = rng.uniform(120, 250, n)
    age = rng.choice([1, 3, 7, 14, 28, 56, 90, 180, 365], n)
    strength = 10 + 0.08 * cem - 0.05 * water + 8 * np.log(age) + rng.normal(0, 5, n)
    return pd.DataFrame({"Cement": cem, "Blast Furnace Slag": rng.uniform(0, 300, n),
                         "Fly Ash": rng.uniform(0, 200, n), "Water": water,
                         "Superplasticizer": rng.uniform(0, 30, n),
                         "Coarse Aggregate": rng.uniform(800, 1100, n),
                         "Fine Aggregate": rng.uniform(600, 950, n), "Age": age,
                         "Concrete compressive strength": np.clip(strength, 2, 83)})


def dry_bean(n=4000):
    classes = ["SEKER", "BARBUNYA", "BOMBAY", "CALI", "HOROZ", "SIRA", "DERMASON"]
    lab = rng.choice(classes, n, p=[.14, .10, .04, .12, .14, .20, .26])
    base = {c: rng.uniform(2, 8, 16) for c in classes}
    X = np.vstack([base[c] + rng.normal(0, 0.8, 16) for c in lab])
    cols = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation", "Eccentricity",
            "ConvexArea", "EquivDiameter", "Extent", "Solidity", "roundness", "Compactness",
            "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"]
    df = pd.DataFrame(X, columns=cols); df["Class"] = lab
    return df


CASES = {"A2_Concrete_Strength": ("A2_notebook.ipynb", "concrete.csv", concrete),
         "A3_Dry_Bean": ("A3_notebook.ipynb", "dry_bean.csv", dry_bean)}


def run(case):
    nb, csv, gen = CASES[case]
    work = SCRATCH / case
    if work.exists():
        shutil.rmtree(work)
    (work / "task" / "data").mkdir(parents=True)
    shutil.copy(REPO / "common.py", work / "common.py")
    shutil.copy(REPO / case / nb, work / "task" / nb)
    gen().to_csv(work / "task" / "data" / csv, index=False)
    p = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                        "--inplace", nb, "--ExecutePreprocessor.timeout=1800"],
                       cwd=work / "task", capture_output=True, text=True)
    ok = (work / "task" / "results.json").exists() and p.returncode == 0
    print(f"=== {case}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("\n".join(p.stderr.strip().splitlines()[-25:]))
    return ok


if __name__ == "__main__":
    r = {c: run(c) for c in (sys.argv[1:] or list(CASES))}
    print(r); sys.exit(0 if all(r.values()) else 1)
