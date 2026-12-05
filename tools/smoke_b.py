"""Smoke-test the Pool B notebooks against synthetic data with the real schema.

Nothing here touches the repository: everything runs in a throwaway directory.
Its only purpose is to prove the notebook code runs end to end before Zaid runs
it on the real Kaggle files.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path("/tmp/claude-0/s/329225808197/scratchpad/smoke")
rng = np.random.default_rng(0)

WORDS = "great fit soft fabric cheap scam money transfer urgent remote work salary dress runs small "\
        "colour lovely poor quality return shipping fast wine cherry oak tannin finish crisp bright".split()


def sentence(n=25, seed_words=()):
    w = list(rng.choice(WORDS, n)) + list(seed_words)
    return " ".join(w)


def fake_jobs(n=1200):
    frauds = rng.random(n) < 0.08
    return pd.DataFrame({
        "job_id": range(n),
        "title": [sentence(4, ["urgent"] if f else []) for f in frauds],
        "location": rng.choice(["US, NY", "GB, London", "PK, Lahore"], n),
        "department": rng.choice(["Sales", "Eng", None], n),
        "salary_range": rng.choice(["50000-70000", None], n),
        "company_profile": ["" if f and rng.random() < 0.7 else sentence(30) for f in frauds],
        "description": [sentence(60, ["money", "transfer"] if f else []) for f in frauds],
        "requirements": [sentence(25) for _ in range(n)],
        "benefits": ["" if rng.random() < 0.4 else sentence(15) for _ in range(n)],
        "telecommuting": rng.integers(0, 2, n),
        "has_company_logo": np.where(frauds, rng.integers(0, 2, n) * 0, rng.integers(0, 2, n)),
        "has_questions": rng.integers(0, 2, n),
        "employment_type": rng.choice(["Full-time", "Part-time", "Contract", None], n),
        "required_experience": rng.choice(["Entry level", "Mid-Senior level", None], n),
        "required_education": rng.choice(["Bachelor's Degree", "High School", None], n),
        "industry": rng.choice(["IT", "Retail", "Finance", None], n),
        "function": rng.choice(["Engineering", "Sales", None], n),
        "fraudulent": frauds.astype(int),
    })


def wine(n=3000):
    pts = rng.integers(80, 101, n)
    df = pd.DataFrame({
        "country": rng.choice(["US", "France", "Italy", None], n),
        "description": [sentence(40, ["oak"] * int(p > 92)) for p in pts],
        "designation": rng.choice(["Reserve", None], n),
        "points": pts,
        "price": np.where(rng.random(n) < 0.1, np.nan, rng.integers(8, 300, n)),
        "province": rng.choice(["California", "Tuscany", "Bordeaux"], n),
        "region_1": rng.choice(["Napa", None], n),
        "region_2": rng.choice(["Central Coast", None], n),
        "taster_name": rng.choice(["Roger Voss", "Virginie Boone", None], n),
        "taster_twitter_handle": rng.choice(["@vossroger", None], n),
        "title": [sentence(5) for _ in range(n)],
        "variety": rng.choice(["Pinot Noir", "Chardonnay", "Merlot"], n),
        "winery": rng.choice([f"Winery {i}" for i in range(40)], n),
    })
    dup = df.sample(200, random_state=1)
    return pd.concat([df, dup], ignore_index=True)


def clothing(n=3000):
    rating = rng.choice([1, 2, 3, 4, 5], n, p=[0.04, 0.07, 0.12, 0.22, 0.55])
    return pd.DataFrame({
        "Clothing ID": rng.integers(0, 1000, n),
        "Age": rng.integers(18, 80, n),
        "Title": [None if rng.random() < 0.2 else sentence(4) for _ in range(n)],
        "Review Text": [None if rng.random() < 0.03 else sentence(40, ["poor"] if r <= 2 else ["lovely"])
                        for r in rating],
        "Rating": rating,
        "Recommended IND": (rating >= 4).astype(int),
        "Positive Feedback Count": rng.integers(0, 40, n),
        "Division Name": rng.choice(["General", "General Petite", "Initmates", None], n),
        "Department Name": rng.choice(["Tops", "Dresses", "Bottoms", None], n),
        "Class Name": rng.choice(["Blouses", "Dresses", "Jeans", "Knits", None], n),
    })


CASES = {
    "B1_Fake_Job_Postings": ("B1_notebook.ipynb", "fake_job_postings.csv", fake_jobs, dict(index=False)),
    "B2_Wine_Reviews": ("B2_notebook.ipynb", "winemag-data-130k-v2.csv", wine, dict(index=True)),
    "B3_Clothing_Reviews": ("B3_notebook.ipynb", "Womens Clothing E-Commerce Reviews.csv", clothing, dict(index=True)),
}


def run(case):
    nb, csv, gen, kw = CASES[case]
    work = SCRATCH / case
    if work.exists():
        shutil.rmtree(work)
    (work / "task" / "data").mkdir(parents=True)
    shutil.copy(REPO / "common.py", work / "common.py")
    shutil.copy(REPO / case / nb, work / "task" / nb)
    gen().to_csv(work / "task" / "data" / csv, **kw)
    p = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                        "--execute", "--inplace", nb, "--ExecutePreprocessor.timeout=1800"],
                       cwd=work / "task", capture_output=True, text=True)
    ok = (work / "task" / "results.json").exists() and p.returncode == 0
    print(f"=== {case}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        err = p.stderr.strip().splitlines()
        print("\n".join(err[-25:]))
    return ok


if __name__ == "__main__":
    targets = sys.argv[1:] or list(CASES)
    results = {c: run(c) for c in targets}
    print(results)
    sys.exit(0 if all(results.values()) else 1)
