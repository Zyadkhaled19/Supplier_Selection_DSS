import numpy as np


def run_decision_matrix(decision_matrix, weights, criteria_types, alternatives=None):
    """
    Weighted Decision Matrix using Linear Normalization:
    - Benefit criteria: x / max(x)
    - Cost criteria: min(x) / x
    """
    D = np.array(decision_matrix, dtype=float)
    W = np.array(weights, dtype=float)

    n_alternatives, n_criteria = D.shape

    if alternatives is None:
        alternatives = [f"Supplier {chr(65 + i)}" for i in range(n_alternatives)]

    # 1. Validate that weights sum to 1
    weights_sum = float(np.sum(W))
    is_valid_weights = bool(np.isclose(weights_sum, 1.0, atol=1e-3))
    warning_msg = (
        None
        if is_valid_weights
        else f"Warning: Criteria weights sum to {weights_sum:.4f} instead of 1.0."
    )

    # 2. Normalize the decision matrix
    normalized_matrix = np.zeros_like(D, dtype=float)

    for j in range(n_criteria):
        col = D[:, j]
        c_type = criteria_types[j].strip().lower()

        if c_type == "benefit":
            col_max = np.max(col)
            if col_max == 0:
                raise ValueError(f"Maximum value in column {j+1} is zero.")
            normalized_matrix[:, j] = col / col_max

        elif c_type == "cost":
            if np.any(col == 0):
                raise ValueError(f"Zero value found in cost column {j+1}.")
            col_min = np.min(col)
            normalized_matrix[:, j] = col_min / col

        else:
            raise ValueError(f"Invalid criterion type: {criteria_types[j]}. Use 'Benefit' or 'Cost'.")

    # 3. Calculate weighted normalized matrix
    weighted_matrix = normalized_matrix * W

    # 4. Sum rows to get total score for each alternative
    total_scores = weighted_matrix.sum(axis=1)

    # 5. Rank alternatives in descending order
    ranked_indices = np.argsort(total_scores)[::-1]
    ranking = [
        {
            "rank": rank + 1,
            "alternative": alternatives[idx],
            "score": round(float(total_scores[idx]), 4)
        }
        for rank, idx in enumerate(ranked_indices)
    ]

    return {
        "is_valid_weights": is_valid_weights,
        "weights_sum": round(weights_sum, 4),
        "warning": warning_msg,
        "normalized_matrix": np.round(normalized_matrix, 4),
        "weighted_matrix": np.round(weighted_matrix, 4),
        "scores": np.round(total_scores, 4),
        "ranking": ranking
    }


def sensitivity_analysis(
    decision_matrix,
    weights,
    criteria_types,
    criterion_index=1,
    delta=0.10,
    alternatives=None,
    criteria_names=None
):
    """
    Sensitivity analysis: adjusts the weight of one criterion by ±delta (default ±10%),
    proportionally scales the remaining weights so the total stays 1.0,
    and checks whether the ranking changes.
    """
    W = np.array(weights, dtype=float)
    n_criteria = len(W)

    if criteria_names is None:
        criteria_names = [f"Criterion {i+1}" for i in range(n_criteria)]

    baseline_result = run_decision_matrix(decision_matrix, W, criteria_types, alternatives)
    baseline_order = [item["alternative"] for item in baseline_result["ranking"]]

    scenarios = {}
    for label, change in [(f"-{int(delta*100)}%", -delta), (f"+{int(delta*100)}%", delta)]:
        new_W = W.copy()
        w_old = W[criterion_index]
        w_new = np.clip(w_old * (1.0 + change), 0.0, 1.0)
        new_W[criterion_index] = w_new

        if n_criteria > 1 and (1.0 - w_old) > 0:
            scale_factor = (1.0 - w_new) / (1.0 - w_old)
            for j in range(n_criteria):
                if j != criterion_index:
                    new_W[j] = W[j] * scale_factor

        scenario_result = run_decision_matrix(decision_matrix, new_W, criteria_types, alternatives)
        new_order = [item["alternative"] for item in scenario_result["ranking"]]

        scenarios[label] = {
            "adjusted_weights": np.round(new_W, 4),
            "scores": scenario_result["scores"],
            "ranking": scenario_result["ranking"],
            "ranking_changed": bool(new_order != baseline_order)
        }

    return {
        "tested_criterion": criteria_names[criterion_index],
        "baseline_ranking": baseline_result["ranking"],
        "scenarios": scenarios
    }


# =========================================================
# Run on Delta Electronics Egypt Data (Matches Manual Solution)
# =========================================================
if __name__ == "__main__":
    criteria = ["Cost (EGP/unit)", "Quality (0-100)", "Delivery (days)", "Risk (1-5)"]
    types = ["Cost", "Benefit", "Cost", "Cost"]
    weights = [0.30, 0.35, 0.15, 0.20]
    alternatives = ["Supplier A", "Supplier B", "Supplier C", "Supplier D"]

    data = [
        [120, 85, 7, 2],   # Supplier A
        [100, 75, 10, 3],  # Supplier B
        [140, 92, 5, 2],   # Supplier C
        [90, 68, 14, 4]    # Supplier D
    ]

    result = run_decision_matrix(data, weights, types, alternatives)

    if result["warning"]:
        print(result["warning"])

    print("=== Normalized Matrix ===")
    print(result["normalized_matrix"])

    print("\n=== Weighted Matrix ===")
    print(result["weighted_matrix"])

    print("\n=== Final Ranking (Weighted Decision Matrix) ===")
    for item in result["ranking"]:
        print(f"Rank {item['rank']}: {item['alternative']} -> Score = {item['score']:.4f}")

    # Sensitivity Analysis (±10% on Quality weight)
    sens = sensitivity_analysis(
        data,
        weights,
        types,
        criterion_index=1,
        delta=0.10,
        alternatives=alternatives,
        criteria_names=criteria
    )

    print(f"\n=== Sensitivity Analysis on {sens['tested_criterion']} (±10%) ===")
    for label, sc in sens["scenarios"].items():
        print(f"\nScenario {label} | Adjusted Weights: {sc['adjusted_weights']}")
        print(f"Ranking Changed: {sc['ranking_changed']}")
        for item in sc["ranking"]:
            print(f"  Rank {item['rank']}: {item['alternative']} -> Score = {item['score']:.4f}")
