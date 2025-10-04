import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import PredictionErrorDisplay
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.model_selection import learning_curve, validation_curve
import numpy as np
import pandas as pd

# Optional: permutation importance for explainability
from sklearn.inspection import permutation_importance

RANDOM_STATE = 42
MODEL_PATH = Path("models/rf_model.pkl")


def rmse(y_true, y_pred):
    # Try native RMSE if available (sklearn >= 1.4), else fallback
    try:
        from sklearn.metrics import root_mean_squared_error
        return float(root_mean_squared_error(y_true, y_pred))
    except Exception:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def load_data():
    data = fetch_california_housing(as_frame=True)
    X = data.frame.drop(columns=["MedHouseVal"])
    y = data.frame["MedHouseVal"]
    feature_names = X.columns.tolist()
    return X, y, feature_names


def build_pipeline():
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])
    return pipe


def tune_hyperparams(pipe, X_train, y_train):
    # Use lists (no SciPy dependency). RandomizedSearchCV samples from these.
    param_distributions = {
        "rf__n_estimators": [200, 300, 400, 600, 800, 1000],
        "rf__max_depth": [None, 8, 12, 16, 20, 24],
        "rf__max_features": [1.0, "sqrt", "log2"],
        "rf__min_samples_leaf": [1, 2, 4, 8],
        "rf__min_samples_split": [2, 5, 10]
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_distributions,
        n_iter=25,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        verbose=1,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
    search.fit(X_train, y_train)
    return search


def evaluate(model, X_test, y_test, label="model"):
    y_pred = model.predict(X_test)
    metrics = {
        "RMSE": rmse(y_test, y_pred),
        "MAE": float(mean_absolute_error(y_test, y_pred)),
        "R2": float(r2_score(y_test, y_pred))
    }
    print(f"\n[{label}] Metrics:", metrics)
    return metrics


def run_permutation_importance(model, X_test, y_test, feature_names, n_repeats=10):
    try:
        result = permutation_importance(
            model, X_test, y_test, n_repeats=n_repeats, random_state=RANDOM_STATE, n_jobs=-1)
        importances = pd.DataFrame({
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std
        }).sort_values("importance_mean", ascending=False)
        print("\nTop permutation importances:")
        print(importances.head(10).to_string(index=False))
        return importances
    except Exception as e:
        print(f"Permutation importance skipped: {e}")
        return None


def plot_reg_charts(model, X_train, y_train, X_test, y_test, out_dir="reports"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 1) Prediction error (actual vs predicted) + residuals
    y_pred = model.predict(X_test)
    PredictionErrorDisplay.from_predictions(
        y_test, y_pred, kind="actual_vs_predicted")
    plt.title("Prediction error (actual vs predicted)")
    plt.savefig(f"{out_dir}/prediction_error.png", bbox_inches="tight")
    plt.close()

    PredictionErrorDisplay.from_predictions(
        y_test, y_pred, kind="residual_vs_predicted")
    plt.title("Residuals vs predicted")
    plt.savefig(f"{out_dir}/residuals.png", bbox_inches="tight")
    plt.close()

    # 2) Permutation feature importance on held-out set
    pi = permutation_importance(
        model, X_test, y_test, n_repeats=10, n_jobs=-1, random_state=42)
    order = np.argsort(pi.importances_mean)[::-1]
    names = np.array(X_test.columns)[order]
    means = pi.importances_mean[order]
    stds = pi.importances_std[order]
    plt.bar(range(len(names)), means, yerr=stds)
    plt.xticks(range(len(names)), names, rotation=60, ha="right")
    plt.title("Permutation feature importance")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/perm_importance.png", bbox_inches="tight")
    plt.close()

    # 3) Learning curve (does more data help?)
    X_full = pd.concat([X_train, X_test], axis=0)
    y_full = pd.concat([y_train, y_test], axis=0)
    sizes, train_s, val_s = learning_curve(
        model, X_full, y_full, cv=5,
        scoring="neg_root_mean_squared_error", n_jobs=-1, random_state=42
    )
    plt.plot(sizes, -train_s.mean(axis=1), label="train RMSE")
    plt.plot(sizes, -val_s.mean(axis=1), label="cv RMSE")
    plt.xlabel("Training samples")
    plt.ylabel("RMSE ↓")
    plt.title("Learning curve")
    plt.legend()
    plt.savefig(f"{out_dir}/learning_curve.png", bbox_inches="tight")
    plt.close()


def plot_validation_curve_max_depth(X_train, y_train, out_dir="reports"):
    # Optional: bias–variance vs capacity (RandomForest max_depth)
    from sklearn.ensemble import RandomForestRegressor
    base = RandomForestRegressor(random_state=42, n_estimators=300, n_jobs=-1)
    param_range = [2, 4, 6, 8, 10, 12, 16, 20, None]
    train_s, val_s = validation_curve(
        base, X_train, y_train,
        param_name="max_depth", param_range=param_range,
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    plt.plot([str(p) for p in param_range], -
             train_s.mean(axis=1), label="train RMSE")
    plt.plot([str(p) for p in param_range], -
             val_s.mean(axis=1), label="cv RMSE")
    plt.xlabel("max_depth")
    plt.ylabel("RMSE ↓")
    plt.title("Validation curve (max_depth)")
    plt.legend()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(f"{out_dir}/validation_curve_max_depth.png",
                bbox_inches="tight")
    plt.close()


def main():
    X, y, feature_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # Baseline for context
    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    evaluate(baseline, X_test, y_test, label="baseline_median")

    pipe = build_pipeline()
    search = tune_hyperparams(pipe, X_train, y_train)
    best_model = search.best_estimator_
    print("\nBest params:", search.best_params_)

    evaluate(best_model, X_test, y_test, label="random_forest")
    plot_reg_charts(best_model, X_train, y_train, X_test, y_test)

    # Explainability (permutation importance on the fitted pipeline)
    # The RF is in the last step; use the pipeline directly for PI.
    run_permutation_importance(best_model, X_test, y_test, feature_names)

    # Persist
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": best_model, "feature_names": feature_names}, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()
