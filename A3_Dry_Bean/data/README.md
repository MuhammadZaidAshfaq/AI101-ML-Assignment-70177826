# Data for A3 - Dry Bean Dataset, UCI id 602

The notebook downloads this automatically and caches it as `data/dry_bean.csv`:

```bash
pip install ucimlrepo
```
```python
from ucimlrepo import fetch_ucirepo
ds = fetch_ucirepo(id=602)
```

Manual alternative: <https://archive.ics.uci.edu/dataset/602/dry+bean+dataset> (CC BY 4.0). Save as `data/dry_bean.csv` with the 16 feature columns plus a `Class` column.

The dataset itself is **not** committed to this repository (see the root `.gitignore`).

## Mirror actually used for the committed run

The official host above was unreachable from the sandbox that produced the committed
`results.json`, so the file was taken from this public GitHub mirror:

    https://raw.githubusercontent.com/cmustatistics/data-repository/main/data/dry-beans.csv

It was checked against the shape stated in the assignment handout before use: 13,611 rows x 17 columns, Dermason 3546 / Sira 2636 / Seker 2027 / Horoz 1928 / Cali 1630 / Barbunya 1322 / Bombay 522.

**Use the official command above when reproducing this work.** The mirror is recorded only so the
provenance of the committed numbers is traceable; if the two ever disagree, the official file
governs.
