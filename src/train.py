"""Train and compare regression models for used-laptop prices.

Usage:
    python src/train.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "laptops.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
FIG_DIR = ROOT / "images"

TARGET = "price_ngn"
NUMERIC = ["cpu_gen", "ram_gb", "storage_gb", "screen_size", "age_years", "battery_health"]
CATEGORICAL = ["brand", "cpu", "storage_type", "gpu", "condition"]


def load_data():
    if not DATA_PATH.exists():
        from generate_data import generate
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    return df.dropna(subset=[TARGET])


def build_pipeline(regressor, scale=False):
    pre = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    # Predict log(price) so errors scale with price, then convert back to Naira.
    model = TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", pre), ("model", model)])


def make_plots(best_name, pipe, X_test, y_test, preds, importances):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    FIG_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test / 1000, preds / 1000, s=8, alpha=0.4)
    lim = [0, max(y_test.max(), preds.max()) / 1000]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("Actual price (₦ thousands)")
    ax.set_ylabel("Predicted price (₦ thousands)")
    ax.set_title(f"{best_name}: actual vs predicted")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    names, vals = zip(*sorted(importances.items(), key=lambda kv: kv[1]))
    ax.barh(names, vals)
    ax.set_xlabel("Permutation importance (drop in R²)")
    ax.set_title("What drives the price?")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def main():
    df = load_data()
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": build_pipeline(LinearRegression(), scale=True),
        "Random Forest": build_pipeline(RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
        "Gradient Boosting": build_pipeline(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=42)),
    }

    results, fitted = {}, {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results[name] = {
            "mae_ngn": round(float(mean_absolute_error(y_test, preds)), 0),
            "r2": round(float(r2_score(y_test, preds)), 4),
            "mape_pct": round(float(np.mean(np.abs(preds - y_test) / y_test) * 100), 2),
        }
        fitted[name] = pipe
        print(f"{name:20s} MAE=₦{results[name]['mae_ngn']:>10,.0f}  R²={results[name]['r2']:.3f}  MAPE={results[name]['mape_pct']:.1f}%")

    best_name = min(results, key=lambda k: results[k]["mae_ngn"])
    best = fitted[best_name]
    preds = best.predict(X_test)
    print(f"\nBest model: {best_name}")

    # Typical error band: ratio of actual/predicted at the 10th and 90th percentile
    ratio = (y_test / preds).to_numpy()
    q10, q90 = np.quantile(ratio, [0.10, 0.90])

    imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
    importances = {col: round(float(v), 4) for col, v in zip(X_test.columns, imp.importances_mean)}

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "best_model": best_name,
        "n_rows": int(len(df)),
        "test_size": int(len(X_test)),
        "results": results,
        "range_ratio_q10": round(float(q10), 3),
        "range_ratio_q90": round(float(q90), 3),
        "feature_importance": importances,
    }, indent=2))
    make_plots(best_name, best, X_test, y_test, preds, importances)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
