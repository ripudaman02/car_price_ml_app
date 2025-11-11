import pandas as pd

def basic_info(df: pd.DataFrame, sample_rows: int = 1000) -> dict:
    n_rows, n_cols = df.shape
    sample = df.sample(min(sample_rows, len(df)), random_state=42).to_dict(orient="records")
    return {
        "shape": (n_rows, n_cols),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "na_perc": (df.isna().mean()*100).round(2).to_dict(),
        "sample": sample,
        "desc": df.describe(include='all').transpose().fillna("NA").to_dict(orient="index"),
    }
