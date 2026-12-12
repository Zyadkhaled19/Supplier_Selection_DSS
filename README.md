# Supplier Selection DSS - Delta Electronics Egypt

Weighted Decision Matrix + TOPSIS on the same data and the same weights.

## Run
```
py -m pip install -r requirements.txt
py -m streamlit run app.py
```
On Windows you can also double-click `run_app.bat`.

## Files
- `app.py`: Streamlit interface (Overview, Problem Definition, Data Input, Apply Techniques, Results incl. bar chart + sensitivity analysis, Export).
  Data Input supports adding/removing suppliers (2 or more), and uploading a CSV/Excel file (columns: Supplier + the 4 criteria; an optional `Criteria` sheet sets weights and types).
- `engine.py`: calls both techniques with the same inputs (adapts `TOPSIS.topsis()` output for the UI).
- `code/decision_matrix.py`: Weighted Decision Matrix + sensitivity analysis (Ahmed Hazem).
- `code/TOPSIS.py`: TOPSIS (Angham).
- `code/load_data.py`, `code/DSS_Project_Data.xlsx`: shared team data source.
- `code/test_project (2).py`: integration test against the manual solution (run from inside `code/`).
- `doc/`: problem description, manual solution, method explanation.

Reference result: Decision Matrix -> C (0.8929); TOPSIS -> A (0.6882). Final recommendation: A.
