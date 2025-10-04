# California Housing Price Regressor (Random Forest)

End-to-end regression project: load a standard dataset, build a clean Pipeline, tune with CV, evaluate with proper metrics, save the model, and (optionally) test new data via a tiny UI.

---

## Problem & Data

**Task:** Predict California district median house value (continuous).

**Dataset:** `fetch_california_housing` — 20,640 rows, 8 numeric features; the target is in units of \$100,000.

**Target:** `MedHouseVal` (float)  
**Features:** 8 numeric columns provided by the loader (e.g., MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude)

---

## Approach

- **Load & split:** Use `train_test_split` with a fixed `random_state` for reproducibility.
- **Baseline:** Fit a `DummyRegressor` (e.g., median) to set a floor for performance.
- **Pipeline:** `SimpleImputer(strategy="median")` → `RandomForestRegressor` (trees don’t need scaling). RF averages many trees to improve accuracy and control overfitting.
- **Tuning:** `RandomizedSearchCV` over key RF hyperparameters with K-fold CV. Randomized search lets you set a fixed budget and sample settings efficiently.
- **Metrics:** Report RMSE, MAE, R² on the held-out test set. (R² best is 1.0 and can be negative.)
- **Explainability:** Permutation feature importance on the fitted model to see which features drive predictions.
- **Persist:** Save the trained Pipeline (imputer + RF) with joblib so preprocessing stays tied to the model.
- **Serve (optional):** A minimal Streamlit app loads the saved model and scores an uploaded CSV with the same 8 columns; output is converted to dollars by multiplying by 100,000.

---

## Why Random Forest for this problem?

- Handles non-linear relationships and interactions without manual feature engineering.
- Generally robust to outliers; little/no feature scaling required for trees.
- Bagging + averaging many trees helps control overfitting; tune `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`, `min_samples_split`.

---

## How to run (local)

```sh
# (optional) create & activate venv, then:

pip install -r requirements.txt

# 1) Train + evaluate (prints RMSE/MAE/R²; saves models/rf_model.pkl)
python src/train.py

# 2) (Optional) Test your own CSV in a small UI
streamlit run app.py
```

**What to upload in the UI:**  
A CSV with the same 8 feature columns shown in the app; predictions are returned in US dollars (target × 100,000).

---

## Key terms (at a glance)

- **train_test_split:** Utility to create reproducible train/test subsets.
- **RandomForestRegressor:** Ensemble of decision trees with averaging to improve accuracy and reduce overfitting.
- **RandomizedSearchCV:** Cross-validated random hyperparameter search; efficient with a fixed evaluation budget.
- **DummyRegressor:** Trivial baseline (e.g., predict median) to contextualize model gains.
- **RMSE / MAE / R²:** Standard regression metrics; R² ranges up to 1.0 and may be negative on poor fits.
- **Permutation importance:** Model-agnostic measure of each feature’s contribution by shuffling its values and observing score drop.

---

## Notes & limitations

California Housing is a benchmark dataset; real-world deployment will require additional checks (data drift, fairness, monitoring, CI/CD).

Keep the training schema (exact column names/order) consistent at inference; the saved Pipeline assumes the same features.
