import pandas as pd

def split_features_target(df: pd.DataFrame, target_col: str):
    y = df[target_col]
    X = df.drop(columns=[target_col])
    return X, y

def get_feature_types(df: pd.DataFrame):
    numeric_cols = df.select_dtypes(include=['int64','float64','int32','float32']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object','category','bool']).columns.tolist()
    return numeric_cols, categorical_cols
