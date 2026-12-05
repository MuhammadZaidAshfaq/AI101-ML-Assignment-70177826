import json
import os
import random
from pathlib import Path

import numpy as np

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    return v


class Results:
    def __init__(self, path="results.json", reset=False):
        self.path = Path(path)
        if reset or not self.path.exists():
            self.d = {}
            self._dump()
        else:
            self.d = json.loads(self.path.read_text())

    def _dump(self):
        self.path.write_text(json.dumps(self.d, indent=2))

    def set(self, key, value):
        self.d[key] = _clean(value)
        self._dump()

    def update(self, key, value):
        cur = self.d.get(key, {})
        cur.update(_clean(value))
        self.d[key] = cur
        self._dump()


def savefig(fig, name):
    Path("figures").mkdir(exist_ok=True)
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")


def table(cols, rows, better=None):
    return {"cols": cols, "rows": rows, "better": better or []}


def need_data(path, how):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing. {how}")
    return p
