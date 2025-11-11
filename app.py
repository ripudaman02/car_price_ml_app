import streamlit as st
import pandas as pd
import numpy as np
import json
import os

from src.config import load_config
from src.pipelines.predict_pipeline import predict
from src.logger import get_logger
from src.models.model_registry import ModelRegistry
from src.utils.io import load_artifact

# ==========================
# Streamlit setup
# ==========================
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

cfg = load_config()
logger = get_logger("app", str(cfg.log_dir), cfg.log_level)

st.title(cfg.app_title)
st.write("Upload a CSV of car features *or* enter one record below to predict price.")

tab1, tab2 = st.tabs(["Upload CSV", "Single Record"])

# ==========================================================
# TAB 1 — UPLOAD CSV MODE
# ==========================================================
with tab1:
    file = st.file_uploader("📂 Upload CSV with feature columns", type=["csv"])
    if file is not None:
        df = pd.read_csv(file, low_memory=False)
        st.write("Preview of uploaded data:")
        st.dataframe(df.head())

        if st.button("Predict for CSV"):
            try:
                df_clean = df.copy()
                df_clean.replace('?', np.nan, inplace=True)

                for col in df_clean.columns:
                    df_clean[col] = pd.to_numeric(df_clean[col], errors='ignore')

                if cfg.target_column in df_clean.columns:
                    df_clean = df_clean.drop(columns=[cfg.target_column])

                for col in df_clean.select_dtypes(include=['object']).columns:
                    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

                records = df_clean.to_dict(orient="records")
                preds = predict(records)

                out = df.copy()
                out["predicted_price"] = preds
                st.success("✅ Predictions complete.")
                st.dataframe(out.head())

                csv_bytes = out.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download predictions.csv", csv_bytes, file_name="predictions.csv")

            except Exception as e:
                logger.exception("Prediction failed: %s", e)
                st.error(f"Prediction failed: {e}")

# ==========================================================
# TAB 2 — SINGLE RECORD MODE WITH DROPDOWNS
# ==========================================================
with tab2:
    st.subheader("🔹 Enter Features for a Single Car")
    st.caption("Categorical fields have dropdowns; numeric fields can be typed.")

    # --- Dropdown options ---
    make_options = ["honda", "audi", "bmw", "toyota", "nissan", "mazda", "porsche", "maruti"]
    fuel_type_options = ["gas", "diesel", "petrol"]
    aspiration_options = ["std", "turbo"]
    num_doors_options = ["two", "four"]
    body_style_options = ["sedan", "hatchback", "convertible", "hardtop", "wagon"]
    drive_wheels_options = ["fwd", "rwd", "4wd"]
    engine_location_options = ["front", "rear"]
    engine_type_options = ["ohc", "ohcf", "ohcv", "dohc", "l", "rotor"]
    num_cylinders_options = ["two", "three", "four", "five", "six", "eight", "twelve"]
    fuel_system_options = ["mpfi", "2bbl", "1bbl", "spfi", "4bbl", "idi", "mfi"]

    # --- Input Fields (EXACT model order) ---
    symboling = st.number_input("symboling", value=0)
    normalized_losses = st.number_input("normalized-losses", value=100)
    make = st.selectbox("make", make_options)
    fuel_type = st.selectbox("fuel-type", fuel_type_options)
    aspiration = st.selectbox("aspiration", aspiration_options)
    num_of_doors = st.selectbox("num-of-doors", num_doors_options)
    body_style = st.selectbox("body-style", body_style_options)
    drive_wheels = st.selectbox("drive-wheels", drive_wheels_options)
    engine_location = st.selectbox("engine-location", engine_location_options)
    wheel_base = st.number_input("wheel-base", value=90.0)
    length = st.number_input("length", value=150.0)
    width = st.number_input("width", value=60.0)
    height = st.number_input("height", value=55.0)
    curb_weight = st.number_input("curb-weight", value=2000)
    engine_type = st.selectbox("engine-type", engine_type_options)
    num_of_cylinders = st.selectbox("num-of-cylinders", num_cylinders_options)
    engine_size = st.number_input("engine-size", value=1200)
    fuel_system = st.selectbox("fuel-system", fuel_system_options)
    bore = st.number_input("bore", value=3.0)
    stroke = st.number_input("stroke", value=3.2)
    compression_ratio = st.number_input("compression-ratio", value=9.0)
    horsepower = st.number_input("horsepower", value=100)
    peak_rpm = st.number_input("peak-rpm", value=5500)
    city_mpg = st.number_input("city-mpg", value=20)
    highway_mpg = st.number_input("highway-mpg", value=25)

    # --- Build record dictionary (exactly matching training features) ---
    rec = {
        "symboling": symboling,
        "normalized-losses": normalized_losses,
        "make": make,
        "fuel-type": fuel_type,
        "aspiration": aspiration,
        "num-of-doors": num_of_doors,
        "body-style": body_style,
        "drive-wheels": drive_wheels,
        "engine-location": engine_location,
        "wheel-base": wheel_base,
        "length": length,
        "width": width,
        "height": height,
        "curb-weight": curb_weight,
        "engine-type": engine_type,
        "num-of-cylinders": num_of_cylinders,
        "engine-size": engine_size,
        "fuel-system": fuel_system,
        "bore": bore,
        "stroke": stroke,
        "compression-ratio": compression_ratio,
        "horsepower": horsepower,
        "peak-rpm": peak_rpm,
        "city-mpg": city_mpg,
        "highway-mpg": highway_mpg
    }

    if st.button("🚀 Predict single record"):
        try:
            # 1️⃣ Load trained model pipeline
            reg = ModelRegistry(cfg.artifacts_dir)
            pipe = load_artifact(reg.model_path)

            # 2️⃣ Retrieve expected columns
            expected_cols = []
            try:
                preproc = pipe.named_steps.get("preprocessor")
                if preproc is not None:
                    try:
                        expected_cols = list(preproc.feature_names_in_)
                    except Exception:
                        pass
            except Exception:
                expected_cols = []

            # 3️⃣ Create DataFrame and reindex correctly
            record_df = pd.DataFrame([rec])
            record_df = record_df.reindex(columns=expected_cols, fill_value=np.nan)

            # 4️⃣ Predict
            preds = pipe.predict(record_df)
            predicted_value = preds[0]

            # Format prediction as rupee-style
            formatted_value = f"${predicted_value:,.0f}"
            st.success(f"✅ Predicted Car Price: {formatted_value}")

        except Exception as e:
            logger.exception("Single record prediction failed: %s", e)
            st.error(f"Prediction failed: {e}")

st.caption("Ensure you've trained and saved artifacts via `python -m src.pipelines.train_pipeline`.")
