
# Diabetes Risk Classification - Reproducible ML Pipeline

Repository containing a full reproducible pipeline for a diabetes risk classification project.
Includes data preprocessing, training, evaluation, prediction API, a Jupyter EDA notebook, and tests.

## What is included
- `src/` : pipeline source code (preprocessing, training, evaluation, prediction)
- `notebooks/` : EDA and modeling notebook (Jupyter .ipynb)
- `models/` : model artifacts will be saved here (gitignored)
- `data/` : place your `diabetes_dataset.csv` here
- `tests/` : pytest unit tests for preprocessing and prediction functions
- `requirements.txt` : Python dependencies

## Quickstart
1. Create a virtualenv: `python -m venv .venv && source .venv/bin/activate`
2. Install dependencies: `pip install -r requirements.txt`
3. Place your dataset at `data/diabetes_dataset.csv`
4. Train models: `python src/train.py --data-path data/diabetes_dataset.csv --out-dir models/`
5. Run tests: `pytest -q`

## Design notes
- Numeric zeros in common clinical measurement columns (Glucose, BloodPressure, SkinThickness, Insulin, BMI)
  are treated as missing values and imputed with median.
- Logistic Regression and Random Forest are used as baseline models.
- Scaler and imputers are saved to `models/` for reproducible inference.
- See notebooks/eda.ipynb for EDA visualizations and the model evaluation flow.

## Next steps (recommendations)
- Add SHAP explainability and a Streamlit demo for non-technical stakeholders.
- Add CI (GitHub Actions) to run tests and linting automatically.
- Add model monitoring and calibration pipelines when deploying.
