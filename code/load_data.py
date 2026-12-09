"""
Shared data loader for the DSS project.

Reads the team's original supplier data and criteria settings from
DSS_Project_Data.xlsx. It does not normalize, scale, or otherwise change
the decision-matrix values or weights.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Keep the Excel file in the same folder as this Python file.
DATA_FILE = Path(__file__).resolve().parent / "DSS_Project_Data.xlsx"


def load_project_data(file_path=DATA_FILE):
    """
    Load the shared project inputs.

    Returns:
        decision_matrix: NumPy array, shape (alternatives, criteria)
        weights: NumPy array, shape (criteria,)
        criteria_types: list[str], e.g. ["Cost", "Benefit", ...]
        alternatives: list[str], e.g. ["A", "B", "C", "D"]
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find {file_path}. Put DSS_Project_Data.xlsx "
            "in the same folder as load_data.py, or pass its path."
        )

    decision_df = pd.read_excel(file_path, sheet_name="DecisionMatrix")
    criteria_df = pd.read_excel(file_path, sheet_name="Criteria")

    required_decision_columns = [
        "Supplier",
        "Cost (EGP/unit)",
        "Quality (0-100)",
        "Delivery (days)",
        "Risk (1-5)",
    ]
    required_criteria_columns = ["Criterion", "Weight", "Type"]

    missing_decision = [
        col for col in required_decision_columns if col not in decision_df.columns
    ]
    missing_criteria = [
        col for col in required_criteria_columns if col not in criteria_df.columns
    ]

    if missing_decision:
        raise ValueError(f"Missing columns in DecisionMatrix sheet: {missing_decision}")
    if missing_criteria:
        raise ValueError(f"Missing columns in Criteria sheet: {missing_criteria}")

    # Preserve the exact order of criteria in the Excel sheets.
    criteria_names = criteria_df["Criterion"].astype(str).tolist()
    matrix_criteria_names = required_decision_columns[1:]

    if criteria_names != matrix_criteria_names:
        raise ValueError(
            "Criteria order/names in Criteria sheet must match the decision "
            "matrix columns exactly. Check both sheets in the Excel file."
        )

    alternatives = decision_df["Supplier"].astype(str).tolist()
    decision_matrix = decision_df[matrix_criteria_names].to_numpy(dtype=float)
    weights = criteria_df["Weight"].to_numpy(dtype=float)
    criteria_types = criteria_df["Type"].astype(str).tolist()

    # Basic checks: detect incomplete or inconsistent source data.
    if decision_df.isna().any().any() or criteria_df.isna().any().any():
        raise ValueError("The Excel file contains empty cells in the required data.")

    if len(alternatives) != decision_matrix.shape[0]:
        raise ValueError("Supplier names do not match the number of decision-matrix rows.")

    if len(weights) != decision_matrix.shape[1]:
        raise ValueError("There must be exactly one weight and type per criterion.")

    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"Criteria weights must sum to 1.0; current sum is {weights.sum():.4f}."
        )

    if not all(t.strip().lower() in {"benefit", "cost"} for t in criteria_types):
        raise ValueError("Each criterion Type must be either 'Benefit' or 'Cost'.")

    return decision_matrix, weights, criteria_types, alternatives


if __name__ == "__main__":
    data, weights, types, alternatives = load_project_data()

    print("Decision Matrix:")
    print(data)
    print("\nWeights:", weights)
    print("Criteria Types:", types)
    print("Alternatives:", alternatives)
