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
