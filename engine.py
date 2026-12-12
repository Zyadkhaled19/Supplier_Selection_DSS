"""Glue between the UI and the two technique modules.

- Weighted Decision Matrix  -> code/decision_matrix.py  (team member's file)
- TOPSIS                    -> code/TOPSIS.py           (Angham's file, function topsis())

If code/topsis.py is not there yet (or its output does not look right), a
built-in TOPSIS that follows the manual solution step by step is used, so the
app always runs. The UI tells the user which one was used.
"""
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from decision_matrix import run_decision_matrix, sensitivity_analysis  # noqa: E402,F401


def _topsis_builtin(D, W, types, names):
    D = np.asarray(D, float)
    W = np.asarray(W, float)
    norm = D / np.sqrt((D ** 2).sum(axis=0))
    v = norm * W
    is_benefit = np.array([t.strip().lower() == "benefit" for t in types])
    ideal = np.where(is_benefit, v.max(axis=0), v.min(axis=0))
    neg = np.where(is_benefit, v.min(axis=0), v.max(axis=0))
    s_plus = np.sqrt(((v - ideal) ** 2).sum(axis=1))
    s_minus = np.sqrt(((v - neg) ** 2).sum(axis=1))
    closeness = s_minus / (s_plus + s_minus)
    order = np.argsort(-closeness)
    return {
        "normalized_matrix": norm, "weighted_matrix": v,
        "ideal": ideal, "negative_ideal": neg,
        "s_plus": s_plus, "s_minus": s_minus, "scores": closeness,
        "ranking": [{"rank": r + 1, "alternative": names[i], "score": float(closeness[i])}
                    for r, i in enumerate(order)],
        "source": "built-in",
    }


def _load_team_topsis():
    """Import code/TOPSIS.py (also accepts a lower-case topsis.py on case-sensitive systems)."""
    import importlib
    for name in ("TOPSIS", "topsis"):
        try:
            mod = importlib.import_module(name)
            if hasattr(mod, "topsis"):
                return mod.topsis, name
        except ImportError:
            continue
    return None, None


def run_topsis(D, W, types, names):
    """Run the team's TOPSIS (code/TOPSIS.py::topsis) and convert its output to the format the UI uses.

    If the file is missing or fails, the built-in TOPSIS is used and the reason is stored in the result.
    """
    func, modname = _load_team_topsis()
    if func is None:
        res = _topsis_builtin(D, W, types, names)
        res["fallback_reason"] = "code/TOPSIS.py not found"
        return res
    try:
        r = func(D, W, types, names)
        closeness = np.asarray(r["closeness"], float)
        order = np.argsort(-closeness, kind="stable")
        return {
            "normalized_matrix": r["norm_matrix"], "weighted_matrix": r["weighted_matrix"],
            "ideal": r["ideal_best"], "negative_ideal": r["ideal_worst"],
            "s_plus": r["dist_best"], "s_minus": r["dist_worst"], "scores": closeness,
            "ranking": [{"rank": k + 1, "alternative": names[i], "score": float(closeness[i])}
                        for k, i in enumerate(order)],
            "source": f"code/{modname}.py",
        }
    except Exception as e:  # the app must keep running; the UI shows the reason
        res = _topsis_builtin(D, W, types, names)
        res["fallback_reason"] = f"{type(e).__name__}: {e}"
        return res


def run_both(D, weights_pct, types, names):
    W = np.asarray(weights_pct, float) / 100.0
    dm = run_decision_matrix(D, W, types, names)
    tp = run_topsis(D, W, types, names)
    return dm, tp
