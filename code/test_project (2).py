"""
Integration test for the DSS project.

Expected project files in the same folder:
- DSS_Project_Data.xlsx
- load_data.py
- TOPSIS.py
- decision_matrix.py  (Ahmed's code)

What it does:
1. Loads the shared data once and runs BOTH methods on the same inputs.
2. Prints a "Manual vs Program" table for each method (scores and ranks).
3. Checks every number against the team's manual solution.
4. Prints a short comparison between the two methods + sensitivity result.
5. Prints every intermediate TOPSIS table and checks it against the manual
   solution (set SHOW_STEPS = False to hide the tables; the checks still run).
"""

import numpy as np

from load_data import load_project_data
from TOPSIS import topsis
from decision_matrix import run_decision_matrix, sensitivity_analysis

ATOL = 0.0001  # the manual solution is rounded to 4 decimals
SHOW_STEPS = True  # print the intermediate TOPSIS tables

# Expected values transcribed from the team's manual solution.
# Order = A, B, C, D.
EXPECTED_TOPSIS_CLOSENESS = np.array([0.6882, 0.5241, 0.6298, 0.3702])
EXPECTED_TOPSIS_RANKING = np.array([1, 3, 2, 4])
EXPECTED_MATRIX_SCORES = np.array([0.8555, 0.7637, 0.8929, 0.7123])
EXPECTED_MATRIX_RANKING = np.array([2, 3, 1, 4])

# TOPSIS intermediate tables (rows = A, B, C, D; columns = Cost, Quality,
# Delivery, Risk).
EXPECTED_NORM = np.array([[0.5257, 0.5278, 0.3639, 0.3482],
                          [0.4381, 0.4657, 0.5199, 0.5222],
                          [0.6134, 0.5712, 0.2599, 0.3482],
                          [0.3943, 0.4222, 0.7278, 0.6963]])
EXPECTED_WEIGHTED = np.array([[0.1577, 0.1847, 0.0546, 0.0696],
                              [0.1314, 0.1630, 0.0780, 0.1044],
                              [0.1840, 0.1999, 0.0390, 0.0696],
                              [0.1183, 0.1478, 0.1092, 0.1393]])
EXPECTED_IDEAL_BEST = np.array([0.1183, 0.1999, 0.0390, 0.0696])
EXPECTED_IDEAL_WORST = np.array([0.1840, 0.1478, 0.1092, 0.1393])
EXPECTED_DIST_BEST = np.array([0.0450, 0.0653, 0.0657, 0.1118])
EXPECTED_DIST_WORST = np.array([0.0994, 0.0720, 0.1118, 0.0657])


def print_comparison_table(title, score_label, names, manual_scores,
                           program_scores, manual_ranks, program_ranks):
    """Print Manual vs Program for one method."""
    print(f"\n{title}")
    header = (f"{'Alt':<6}{'Manual ' + score_label:>20}"
              f"{'Program ' + score_label:>20}{'Manual rank':>14}"
              f"{'Program rank':>14}")
    print(header)
    print("-" * len(header))
    for i, name in enumerate(names):
        print(f"{name:<6}{manual_scores[i]:>20.4f}{program_scores[i]:>20.4f}"
              f"{int(manual_ranks[i]):>14}{int(program_ranks[i]):>14}")


def print_topsis_steps(result, alternatives):
    """Print every intermediate TOPSIS table (same order as the manual)."""
    cols = ["Cost", "Quality", "Delivery", "Risk"]
    np.set_printoptions(precision=4, suppress=True)

    def show(title, array, rows):
        print(f"\n{title}")
        print(f"{'':<12}" + "".join(f"{c:>10}" for c in cols))
        for name, row in zip(rows, array):
            print(f"{name:<12}" + "".join(f"{v:>10.4f}" for v in row))

    print("\n========== TOPSIS STEPS ==========")
    show("Step 1: Normalized matrix", result["norm_matrix"], alternatives)
    show("Step 2: Weighted matrix", result["weighted_matrix"], alternatives)
    show("Step 3: Ideal / Negative ideal",
         np.vstack([result["ideal_best"], result["ideal_worst"]]),
         ["A+ (ideal)", "A- (worst)"])
    print("\nStep 4: Distances and closeness")
    print(f"{'':<12}{'S+':>10}{'S-':>10}{'C':>10}{'Rank':>8}")
    for i, name in enumerate(alternatives):
        print(f"{name:<12}{result['dist_best'][i]:>10.4f}"
              f"{result['dist_worst'][i]:>10.4f}"
              f"{result['closeness'][i]:>10.4f}"
              f"{int(result['ranking'][i]):>8}")


def main():
    data, weights, criteria_types, alternatives = load_project_data()

    # Run both methods on the SAME original inputs.
    topsis_result = topsis(data, weights, criteria_types, alternatives)
    matrix_result = run_decision_matrix(
        data, weights, criteria_types, alternatives
    )

    # Decision Matrix returns its ranking as a list sorted by rank;
    # convert it to "rank per alternative" in the original A, B, C, D order.
    rank_by_name = {item["alternative"]: item["rank"]
                    for item in matrix_result["ranking"]}
    matrix_ranking = np.array([rank_by_name[a] for a in alternatives])

    print_comparison_table(
        "========== WEIGHTED DECISION MATRIX ==========", "score",
        alternatives, EXPECTED_MATRIX_SCORES, matrix_result["scores"],
        EXPECTED_MATRIX_RANKING, matrix_ranking,
    )
    print_comparison_table(
        "==================== TOPSIS ====================", "closeness",
        alternatives, EXPECTED_TOPSIS_CLOSENESS, topsis_result["closeness"],
        EXPECTED_TOPSIS_RANKING, topsis_result["ranking"],
    )

    if SHOW_STEPS:
        print_topsis_steps(topsis_result, alternatives)

    # ---------------- Manual-solution checks ----------------
    checks = {
        "Decision Matrix scores match manual solution": np.allclose(
            matrix_result["scores"], EXPECTED_MATRIX_SCORES, atol=ATOL),
        "Decision Matrix ranking matches manual solution": np.array_equal(
            matrix_ranking, EXPECTED_MATRIX_RANKING),
        "TOPSIS normalized matrix matches manual solution": np.allclose(
            topsis_result["norm_matrix"], EXPECTED_NORM, atol=ATOL),
        "TOPSIS weighted matrix matches manual solution": np.allclose(
            topsis_result["weighted_matrix"], EXPECTED_WEIGHTED, atol=ATOL),
        "TOPSIS ideal solution (A+) matches manual solution": np.allclose(
            topsis_result["ideal_best"], EXPECTED_IDEAL_BEST, atol=ATOL),
        "TOPSIS negative ideal (A-) matches manual solution": np.allclose(
            topsis_result["ideal_worst"], EXPECTED_IDEAL_WORST, atol=ATOL),
        "TOPSIS distances S+ match manual solution": np.allclose(
            topsis_result["dist_best"], EXPECTED_DIST_BEST, atol=ATOL),
        "TOPSIS distances S- match manual solution": np.allclose(
            topsis_result["dist_worst"], EXPECTED_DIST_WORST, atol=ATOL),
        "TOPSIS closeness matches manual solution": np.allclose(
            topsis_result["closeness"], EXPECTED_TOPSIS_CLOSENESS, atol=ATOL),
        "TOPSIS ranking matches manual solution": np.array_equal(
            topsis_result["ranking"], EXPECTED_TOPSIS_RANKING),
    }

    print("\n================ MANUAL CHECK =================")
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    # ---------------- Comparison between the two methods ----------------
    best_matrix = alternatives[int(np.argmin(matrix_ranking))]
    best_topsis = alternatives[int(np.argmin(topsis_result["ranking"]))]
    print("\n============ METHODS COMPARISON ============")
    print(f"Best by Decision Matrix: {best_matrix}")
    print(f"Best by TOPSIS:          {best_topsis}")
    if best_matrix == best_topsis:
        print("Both methods agree on the best alternative.")
    else:
        print("The methods recommend DIFFERENT alternatives "
              "(this must be explained in the comparison slide).")

    # ---------------- Sensitivity analysis (Decision Matrix) ----------------
    # criterion_index=1 -> Quality, +/-10% as in Ahmed's code.
    sens = sensitivity_analysis(
        data, weights, criteria_types, criterion_index=1, delta=0.10,
        alternatives=alternatives,
    )
    print("\n====== SENSITIVITY (Quality weight +/-10%) ======")
    for label, scenario in sens["scenarios"].items():
        order = " > ".join(item["alternative"] for item in scenario["ranking"])
        print(f"{label}: {order} | ranking changed: "
              f"{scenario['ranking_changed']}")

    if not all(checks.values()):
        raise AssertionError(
            "At least one program result differs from the manual solution. "
            "Check inputs, criteria order/types, weights, and calculations."
        )

    print("\nAll manual-solution checks passed.")


if __name__ == "__main__":
    main()
