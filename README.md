# Diabetes Prediction Web App

A complete, production-ready machine learning web application for diabetes risk assessment built with **scikit-learn**, **FastAPI**, and a responsive dark-mode **HTML/CSS/JS** frontend.

## Project Structure

```text
.
├── requirements.txt   # Python dependencies
├── train_model.py     # Dataset loader/fallback, 5-fold CV, plots, and pipeline export
├── api.py             # FastAPI backend with /, /metrics, and /predict endpoints
├── index.html         # Single-file responsive dark-mode web frontend with presets & XAI
├── test_api.py        # Automated unit tests for API validation and prediction
├── plots/             # Auto-generated ROC curves, confusion matrix, and feature importance
└── README.md          # Project documentation and usage guide
```

## Key Features

- **Strict Dataset Fallback (`train_model.py`)**:
  - Checks for a local `diabetes.csv` first (supports both headered CSVs with `Outcome` and headerless 9-column Pima format).
  - If missing, downloads the Pima Indians Diabetes Database and saves a local `diabetes.csv` copy for offline reproducibility.
- **ML Pipeline, Cross-Validation & Plots**:
  - Replaces medically impossible `0` values in `[Glucose, BloodPressure, SkinThickness, Insulin, BMI]` with `NaN`.
  - Stratified 80/20 train-test split (`random_state=42`) + **5-Fold Stratified Cross-Validation**.
  - Compares `LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingClassifier` using `SimpleImputer(strategy="median")` (plus `StandardScaler` for logistic regression).
  - Selects the best pipeline by **ROC-AUC** and saves evaluation charts (`roc_curves.png`, `confusion_matrix.png`, `feature_importance.png`) to `plots/`.
- **Explainable FastAPI Backend (`api.py`)**:
  - `GET /`: Health check returning API status, `model_name`, and `loaded` state.
  - `GET /metrics`: Returns model comparison metrics and feature importances.
  - `POST /predict`: Pydantic-validated endpoint returning `prediction`, `label`, `probability`, `risk_tier`, `model`, and `top_factors`.
- **Interactive Frontend (`index.html`)**:
  - Responsive 2-column dark-mode form with **Quick Demo Presets**, normal clinical reference hints, risk tier badge, animated probability bar, top contributing factors, and live model benchmark table.

## Quick Start

1. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

2. **Train the model & generate evaluation plots**:
   ```powershell
   python train_model.py
   ```

3. **Run automated tests**:
   ```powershell
   python -m unittest test_api.py -v
   ```

4. **Start the FastAPI server**:
   ```powershell
   uvicorn api:app --reload
   ```

5. **Open the web interface**:
   ```powershell
   start index.html
   ```
