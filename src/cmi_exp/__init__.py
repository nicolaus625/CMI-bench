"""Experiment code for the CMI-Bench extension (exp-001 ... exp-004); see experiments/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def use_repo_imports() -> None:
    """Import the repository's own code the way `python model/infer.py` does: model/ first on sys.path, so `adapters` and `infer`
    are top-level modules (model/infer.py imports `adapters`, not `model.adapters`), then the repository root (data_loader).
    Our modules import them only as `adapters.*` and `infer`, so each repository module, and its adapter registry, is loaded
    once."""
    for p in (str(ROOT), str(ROOT / "model")):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
