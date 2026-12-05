# Data for A2 - Concrete Compressive Strength, UCI id 165

The notebook downloads this automatically and caches it as `data/concrete.csv`:

```bash
pip install ucimlrepo
```
```python
from ucimlrepo import fetch_ucirepo
ds = fetch_ucirepo(id=165)
```

Manual alternative: <https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength> (CC BY 4.0). Save the CSV as `data/concrete.csv` with the eight input columns followed by the strength column.

The dataset itself is **not** committed to this repository (see the root `.gitignore`).

## Mirror actually used for the committed run

The official host above was unreachable from the sandbox that produced the committed
`results.json`, so the file was taken from this public GitHub mirror:

    https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/concrete.csv

It was checked against the shape stated in the assignment handout before use: 1030 rows x 9 columns, strength 2.33-82.60 MPa, age 1-365 days, 0 missing, 25 exact duplicates.

**Use the official command above when reproducing this work.** The mirror is recorded only so the
provenance of the committed numbers is traceable; if the two ever disagree, the official file
governs.
