"""Generate a synthetic used-laptop listings dataset.

The data is simulated (not scraped) so the project runs anywhere with no
downloads. Prices are in Nigerian Naira (NGN). To use real data instead,
see "Using a real dataset" in the README.

Usage:
    python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "laptops.csv"

BRANDS = ["HP", "Dell", "Lenovo", "Apple", "Asus", "Acer", "Toshiba"]
BRAND_P = [0.24, 0.22, 0.22, 0.08, 0.10, 0.10, 0.04]
BRAND_MULT = {
    "HP": 1.00, "Dell": 1.05, "Lenovo": 1.03, "Apple": 1.55,
    "Asus": 1.00, "Acer": 0.92, "Toshiba": 0.85,
}

# Base price (NGN) contributed by the processor tier
CPU_BASE = {
    "Intel Celeron": 90_000,
    "Intel Core i3": 140_000,
    "Intel Core i5": 220_000,
    "Intel Core i7": 330_000,
    "AMD Ryzen 5": 240_000,
    "AMD Ryzen 7": 340_000,
    "Apple M1": 480_000,
}

RAM_ADD = {4: 0, 8: 35_000, 16: 90_000, 32: 190_000}
SSD_ADD = {128: 20_000, 256: 45_000, 512: 85_000, 1024: 150_000}
CONDITION_MULT = {"Fair": 0.85, "Good": 1.00, "Excellent": 1.10}


def _pick_cpu(rng, brand):
    if brand == "Apple":
        return rng.choice(["Intel Core i5", "Intel Core i7", "Apple M1"], p=[0.35, 0.25, 0.40])
    return rng.choice(
        ["Intel Celeron", "Intel Core i3", "Intel Core i5", "Intel Core i7", "AMD Ryzen 5", "AMD Ryzen 7"],
        p=[0.08, 0.17, 0.32, 0.23, 0.12, 0.08],
    )


def _cpu_generation(rng, cpu, age):
    if cpu == "Apple M1":
        return 1
    if cpu.startswith("AMD"):
        return int(np.clip(round(7 - age * 0.6) + rng.integers(-1, 2), 2, 7))
    return int(np.clip(12 - age + rng.integers(-1, 2), 4, 12))


def generate(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        brand = rng.choice(BRANDS, p=BRAND_P)
        cpu = _pick_cpu(rng, brand)
        age = int(rng.integers(1, 9))
        if cpu == "Apple M1":
            age = int(rng.integers(1, 6))
        cpu_gen = _cpu_generation(rng, cpu, age)

        ram = int(rng.choice([4, 8, 16, 32], p=[0.20, 0.45, 0.28, 0.07]))
        storage = int(rng.choice([128, 256, 512, 1024], p=[0.15, 0.38, 0.32, 0.15]))
        storage_type = "SSD" if (cpu == "Apple M1" or rng.random() < 0.80) else "HDD"
        gpu = "Dedicated" if (cpu not in ("Intel Celeron", "Apple M1") and rng.random() < 0.20) else "Integrated"
        screen = float(rng.choice([13.3, 14.0, 15.6, 17.3], p=[0.15, 0.30, 0.45, 0.10]))
        condition = rng.choice(["Fair", "Good", "Excellent"], p=[0.25, 0.50, 0.25])
        battery = int(rng.integers(40, 101))

        storage_add = SSD_ADD[storage] * (1.0 if storage_type == "SSD" else 0.3)
        gpu_add = 150_000 if gpu == "Dedicated" else 0
        gen_factor = 1 + 0.03 * (cpu_gen - 8) if cpu != "Apple M1" else 1.0

        price = (CPU_BASE[cpu] * gen_factor + RAM_ADD[ram] + storage_add + gpu_add)
        price *= BRAND_MULT[brand]
        price *= np.exp(-0.16 * age)
        price *= CONDITION_MULT[condition]
        price *= 0.90 + 0.20 * battery / 100
        price *= rng.lognormal(mean=0.0, sigma=0.08)
        price = max(40_000, round(price, -3))

        rows.append({
            "brand": brand, "cpu": cpu, "cpu_gen": cpu_gen, "ram_gb": ram,
            "storage_gb": storage, "storage_type": storage_type, "gpu": gpu,
            "screen_size": screen, "age_years": age, "condition": condition,
            "battery_health": battery, "price_ngn": int(price),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to {DATA_PATH}")
    print(df.head())
