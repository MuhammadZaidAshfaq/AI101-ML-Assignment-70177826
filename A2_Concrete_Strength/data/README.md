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
