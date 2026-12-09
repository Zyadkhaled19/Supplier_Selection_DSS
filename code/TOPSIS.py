# =========Imports=====================
from typing import Optional, Sequence

import numpy as np
import pandas as pd

VALID_TYPES = {"benefit", "cost"}
#==============Inputs validation==================
def validate_inputs(data:np.ndarray , weights:np.ndarray , criteria_types:Sequence[str]) -> None:

    # data must be a 2D matrix (alternatives x criteria)
    if data.ndim !=2:
        raise ValueError("data must be 2D (alternatives x criteria)")

    m,n = data.shape
    if m < 2 or n < 1:
        raise ValueError("need at least 2 alternatives and 1 criterion")

    # weights: 1D and one weight per criterion
    if weights.ndim !=1 or weights.shape[0] !=n:
        raise ValueError("weights length must equal number of criteria")

    # criteria_types: one type per criterion, each Benefit or Cost
    if len(criteria_types) != n:
        raise ValueError("criteria_types length must equal number of criteria")
    for t in criteria_types:
        if not isinstance(t, str) or t.strip().lower() not in VALID_TYPES:
            raise ValueError(
                f"criteria type must be 'Benefit' or 'Cost', got {t!r}")

    # no NaN / inf
    if not np.isfinite(data).all() or not np.isfinite(weights).all():
        raise ValueError("data/weights contain NaN or infinite values")

    # no negative values
    if np.any(data < 0):
        raise ValueError("data must not contain negative values")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")

    # weights must sum to 1
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"weights must sum to 1, got {weights.sum():.6f}")

    # no all-zero column (would divide by zero in normalization)
    if not np.all(np.sum(data ** 2, axis=0) > 0):
        raise ValueError("a criterion column is all zeros")

#===========================Normalization :r_ij = x_ij / sqrt(sum_i x_ij^2)=======================

def normalize_matrix(data: np.ndarray) -> np.ndarray:
    """Return the vector-normalized matrix"""
    denominators = np.sqrt(np.sum(data ** 2, axis=0))   # shape (n,)
    norm_matrix = data / denominators                   # broadcast over columns
    return norm_matrix

#====================Weighted normalized matrix:  v_ij = w_j * r_ij===============================

def apply_weights(norm_matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Multiply each column of the normalized matrix by its weight."""
    weighted_matrix= norm_matrix * weights
    return weighted_matrix

#======================= Ideal (A+) and negative-ideal (A-) solutions=====================

def find_ideal_solutions(weighted_matrix: np.ndarray,
                         criteria_types: Sequence[str]):
    """
    Benefit criterion: ideal_best = column max,  ideal_worst = column min.
    Cost criterion:    ideal_best = column min,  ideal_worst = column max.
    Returns (ideal_best, ideal_worst), each of shape (n,).
    """
    is_benefit = np.array(
        [t.strip().lower() == "benefit" for t in criteria_types])  # (n,) bool

    col_max = weighted_matrix.max(axis=0)
    col_min = weighted_matrix.min(axis=0)

    ideal_best = np.where(is_benefit, col_max, col_min)
    ideal_worst = np.where(is_benefit, col_min, col_max)
    return ideal_best, ideal_worst

#===================distances:  S_i = sqrt(sum_j (v_ij - A_j)^2)========================

def calculate_distances(weighted_matrix: np.ndarray,
                        ideal_best: np.ndarray,
                        ideal_worst: np.ndarray):
    """Return (dist_best, dist_worst), each of shape (m,)."""
    dist_best = np.sqrt(np.sum((weighted_matrix - ideal_best) ** 2, axis=1))
    dist_worst = np.sqrt(np.sum((weighted_matrix - ideal_worst) ** 2, axis=1))
    return dist_best, dist_worst

#================ Relative closeness:  C_i = S_i- / (S_i+ + S_i-)=================
def calculate_closeness(dist_best: np.ndarray,
                        dist_worst: np.ndarray) -> np.ndarray:
    """Closeness to the ideal solution (0..1, higher is better)."""
    denominator = dist_best + dist_worst
    closeness = np.divide(dist_worst, denominator,
                          out=np.zeros_like(denominator),
                          where=denominator != 0)       # safe division
    return closeness



#====================== Ranking (1 = best)================
def rank_alternatives(closeness: np.ndarray) -> np.ndarray:
    """Convert closeness values into ranks (largest closeness -> rank 1)."""
    ranking = (-closeness).argsort().argsort() + 1
    return ranking

#============================= Main function========================

def topsis(data,
           weights,
           criteria_types: Sequence[str],
           alternatives: Optional[Sequence[str]] = None) -> dict:
    """
    Run the full TOPSIS method.

    Parameters
    ----------
    data : array-like, shape (m, n)   decision matrix (alternatives x criteria)
    weights : array-like, shape (n,)  criteria weights, must sum to 1
    criteria_types : list of "Benefit" / "Cost", length n
    alternatives : list of names, length m (optional)

    Returns
    -------
    dict with keys: alternatives, norm_matrix, weighted_matrix, ideal_best,
    ideal_worst, dist_best, dist_worst, closeness, ranking
    """
    # 1) convert inputs
    data = np.asarray(data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    criteria_types = list(criteria_types)

    # 2) validate
    validate_inputs(data, weights, criteria_types)

    # 3) alternative names
    if alternatives is None:
        alternatives = [f"Alt {i + 1}" for i in range(data.shape[0])]
    elif len(alternatives) != data.shape[0]:
        raise ValueError("alternatives length must equal number of rows in data")

    # 4) TOPSIS steps
    norm_matrix = normalize_matrix(data)
    weighted_matrix = apply_weights(norm_matrix, weights)
    ideal_best, ideal_worst = find_ideal_solutions(weighted_matrix,
                                                   criteria_types)
    dist_best, dist_worst = calculate_distances(weighted_matrix,
                                                ideal_best, ideal_worst)
    closeness = calculate_closeness(dist_best, dist_worst)
    ranking = rank_alternatives(closeness)

    # 5) result
    return {
        "alternatives": list(alternatives),
        "norm_matrix": norm_matrix,
        "weighted_matrix": weighted_matrix,
        "ideal_best": ideal_best,
        "ideal_worst": ideal_worst,
        "dist_best": dist_best,
        "dist_worst": dist_worst,
        "closeness": closeness,
        "ranking": ranking,
    }

