import pandas as pd
import numpy as np
from src.pipelines.predict_pipeline import predict  # reuse your existing model pipeline

# 1️⃣ Load your dataset for prediction (use cleaned one)
df = pd.read_csv("data/cars_clean.csv", low_memory=False)

# 2️⃣ Replace '?' with NaN (handle missing markers)
df.replace('?', np.nan, inplace=True)

# 3️⃣ Convert numeric-like strings to numbers safely
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='ignore')

# 4️⃣ Drop target column if it exists (since we’re predicting it)
if 'price' in df.columns:
    df = df.drop(columns=['price'])

# 5️⃣ Prepare data and make predictions (using first 5 rows)
records = df.to_dict(orient='records')
preds = predict(records[:5])  # just predict first 5 samples
print("✅ Predicted Prices:", preds)
