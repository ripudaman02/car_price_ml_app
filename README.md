# Car Price Prediction — Modular ML App

This repository is a production-leaning, **modular** machine learning project for car price prediction.
It includes:
- `.env` support
- Centralized **logging**
- Custom **exception** handling
- **Data preprocessing** and **transformation** utilities
- Quick **EDA** helpers
- Train/evaluate/predict **pipelines**
- A **Streamlit** app (`app.py`) for local use and easy deployment

## Quickstart

```bash
# 1) Create and activate a virtual environment (recommended)
python3 -m venv .venv && source .venv/bin/activate   # (Windows: .venv\Scripts\activate)

# 2) Install dependencies
pip install -r requirements.txt

# 3) Create your .env from the example
cp .env.example .env
# then edit .env with your values

# 4) If you have data, drop CSVs into ./data and set DATA_PATH in .env
# Example: DATA_PATH=./data/cars.csv

# 5) Train the model
python -m src.pipelines.train_pipeline

# 6) Run the app
streamlit run app.py
```

## Project Structure

```
car_price_ml_app/
├── app.py
├── artifacts/                # saved models/encoders/metrics
├── configs/
│   └── config.yaml           # global config knobs
├── data/                     # place your raw/clean data here
├── logs/                     # logs live here
├── notebooks/                # your notebooks (original notebook copied here)
├── requirements.txt
├── src/
│   ├── data/
│   │   ├── eda.py
│   │   ├── preprocessing.py
│   │   └── transform.py
│   ├── models/
│   │   ├── evaluate.py
│   │   ├── model_registry.py
│   │   ├── predict.py
│   │   └── train.py
│   ├── pipelines/
│   │   ├── predict_pipeline.py
│   │   └── train_pipeline.py
│   ├── utils/
│   │   ├── io.py
│   │   └── validation.py
│   ├── config.py
│   ├── exceptions.py
│   └── logger.py
├── .env.example
└── README.md
```

## Deployment

- **Streamlit Community Cloud**: push to GitHub, set `app.py` as the entry point, add your `.env` secrets in the UI, and deploy.
- **Docker**: build an image and run (see notes in the README bottom).

