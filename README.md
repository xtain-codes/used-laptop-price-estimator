# 💻 Used Laptop Price Estimator

A machine-learning project that estimates the resale price (in Nigerian Naira, ₦) of a used laptop from its specs, with a simple Streamlit web app on top.

## Problem

Buying or selling a used laptop is hard to price: brand, processor, RAM, storage, age and condition all matter. This project trains regression models on laptop listing data to predict a fair price and a typical price range.

## Dataset

The repo ships with a **synthetic dataset** (`data/laptops.csv`, 3,000 rows) created by `src/generate_data.py`. It simulates listings with realistic price drivers (processor tier, RAM, storage, GPU, brand, age-based depreciation, condition, battery health) plus random noise.

| Column | Description |
|---|---|
| `brand` | HP, Dell, Lenovo, Apple, Asus, Acer, Toshiba |
| `cpu`, `cpu_gen` | Processor family and generation |
| `ram_gb`, `storage_gb`, `storage_type` | Memory and storage (SSD/HDD) |
| `gpu` | Integrated or Dedicated |
| `screen_size` | Inches |
| `age_years`, `condition`, `battery_health` | Wear and tear |
| `price_ngn` | **Target** — listing price in ₦ |

> **Note:** Because the data is simulated from a pricing formula, the scores below are higher than you would see on real marketplace data. See *Using a real dataset* to swap it out.

## Approach

1. Load data and split 80/20 into train and test sets.
2. Preprocess: scale numeric features (for linear model), one-hot encode categoricals.
3. Predict `log(price)` so errors scale with price, then convert back to ₦.
4. Compare three models: Linear Regression, Random Forest, Gradient Boosting.
5. Keep the model with the lowest test MAE, report permutation feature importance, and save it.

## Results (test set, 600 rows)

| Model | MAE (₦) | R² | MAPE |
|---|---|---|---|
| Linear Regression | 17,646 | 0.959 | 8.7% |
| Random Forest | 24,627 | 0.922 | 11.7% |
| **Gradient Boosting** | **17,552** | **0.959** | **8.1%** |

Laptop **age** is by far the strongest price driver, followed by RAM, storage and processor generation.

![Actual vs predicted](images/actual_vs_predicted.png)
![Feature importance](images/feature_importance.png)

The app shows a typical range alongside the estimate, taken from the 10th–90th percentile of the model's errors on the test set.

## Run it

```bash
git clone https://github.com/<your-username>/laptop-price-estimator.git
cd laptop-price-estimator
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py   # (optional) regenerate the dataset
python src/train.py           # train, compare models, save models/model.joblib
python src/predict.py         # quick command-line example
streamlit run app.py          # launch the web app
```

## Using a real dataset

1. Download a laptop-price dataset (e.g. search "laptop price prediction" on Kaggle) or collect listings from Jiji / Jumia Renewed.
2. Rename or map its columns to the ones in the table above, and save it as `data/laptops.csv`.
3. Add or remove features in the `NUMERIC` / `CATEGORICAL` lists in `src/train.py` (and the inputs in `app.py`) to match your columns.
4. Re-run `python src/train.py`.

## Project structure

```
laptop-price-estimator/
├── app.py                 # Streamlit web app
├── data/laptops.csv       # dataset
├── images/                # result plots
├── models/                # saved model + metrics.json
├── src/
│   ├── generate_data.py   # synthetic dataset generator
│   ├── train.py           # training + model comparison
│   └── predict.py         # load model, estimate a price
├── requirements.txt
└── README.md
```

## Limitations and next steps

- Trained on simulated data, so it reflects the assumptions in `generate_data.py`, not the real market.
- Prices change over time; a real deployment would need regular retraining.
- Ideas: add real scraped data, try XGBoost/LightGBM, tune hyperparameters with cross-validation, deploy on Streamlit Community Cloud.

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, Streamlit.


## Group Members

| S/N | Full Name | Matric Number |
|:---:|---|:---:|
| 1 | Ibiam Brian | 24/1352 |
| 2 | Chinecheta Prosper | 24/0200 |
| 3 | DANIELS OPEMIPO FAHD | 24/2739 |
| 4 | Moshood Jamiah | 24/0356 |
| 5 | Edema-sillo Eyimofe Derick | 24/1260 |
| 6 | Chinedu Chikwado Michael | 24/1341 |
| 7 | Disu Eniibukunoluwanimi | 24/0870 |
| 8 | Ifeagwazi Christian Chinonso | 24/0010 |
| 9 | Jolayemi Olanrewaju David | 24/1183 |
| 10 | Kalu-Nsi Goodluck Nnanna | 24/1160 |
