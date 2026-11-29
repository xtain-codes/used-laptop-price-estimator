"""Load the trained model and estimate a price from laptop specs."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

FEATURES = [
    "cpu_gen", "ram_gb", "storage_gb", "screen_size", "age_years", "battery_health",
    "brand", "cpu", "storage_type", "gpu", "condition",
]


@lru_cache(maxsize=1)
def _load():
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text())
    return model, metrics


def estimate_price(specs: dict) -> dict:
    """Return {'estimate', 'low', 'high'} in NGN for one laptop.

    `specs` must contain every key in FEATURES.
    """
    missing = [f for f in FEATURES if f not in specs]
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    model, metrics = _load()
    est = float(model.predict(pd.DataFrame([specs])[FEATURES])[0])
    return {
        "estimate": est,
        "low": est * metrics["range_ratio_q10"],
        "high": est * metrics["range_ratio_q90"],
    }


if __name__ == "__main__":
    example = {
        "brand": "Dell", "cpu": "Intel Core i5", "cpu_gen": 8, "ram_gb": 8,
        "storage_gb": 256, "storage_type": "SSD", "gpu": "Integrated",
        "screen_size": 14.0, "age_years": 4, "condition": "Good", "battery_health": 80,
    }
    r = estimate_price(example)
    print(f"Estimate: ₦{r['estimate']:,.0f}  (typical range ₦{r['low']:,.0f} – ₦{r['high']:,.0f})")
