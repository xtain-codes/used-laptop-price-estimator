"""Streamlit app: estimate the price of a used laptop.

Run with:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from predict import estimate_price  # noqa: E402

st.set_page_config(page_title="Used Laptop Price Estimator", page_icon="💻")
st.title("💻 Used Laptop Price Estimator")
st.caption("Enter the laptop's specs to get an estimated resale price in Naira (₦).")

col1, col2 = st.columns(2)
with col1:
    brand = st.selectbox("Brand", ["HP", "Dell", "Lenovo", "Apple", "Asus", "Acer", "Toshiba"])
    cpu = st.selectbox("Processor", [
        "Intel Celeron", "Intel Core i3", "Intel Core i5", "Intel Core i7",
        "AMD Ryzen 5", "AMD Ryzen 7", "Apple M1",
    ])
    cpu_gen = st.slider("Processor generation", 1, 12, 8,
                        help="e.g. Intel 8th-gen = 8. Use 1 for Apple M1.")
    ram_gb = st.selectbox("RAM (GB)", [4, 8, 16, 32], index=1)
    storage_gb = st.selectbox("Storage (GB)", [128, 256, 512, 1024], index=1)
    storage_type = st.radio("Storage type", ["SSD", "HDD"], horizontal=True)
with col2:
    gpu = st.radio("Graphics", ["Integrated", "Dedicated"], horizontal=True)
    screen_size = st.selectbox("Screen size (inches)", [13.3, 14.0, 15.6, 17.3], index=2)
    age_years = st.slider("Age (years)", 1, 8, 3)
    condition = st.select_slider("Condition", ["Fair", "Good", "Excellent"], value="Good")
    battery_health = st.slider("Battery health (%)", 40, 100, 80)

if st.button("Estimate price", type="primary"):
    result = estimate_price({
        "brand": brand, "cpu": cpu, "cpu_gen": cpu_gen, "ram_gb": ram_gb,
        "storage_gb": storage_gb, "storage_type": storage_type, "gpu": gpu,
        "screen_size": screen_size, "age_years": age_years,
        "condition": condition, "battery_health": battery_health,
    })
    st.metric("Estimated price", f"₦{result['estimate']:,.0f}")
    st.write(f"Typical range: **₦{result['low']:,.0f} – ₦{result['high']:,.0f}**")
    st.caption("Estimate from a machine-learning model trained on laptop listing data. "
               "Real prices vary by seller, location and market conditions.")
