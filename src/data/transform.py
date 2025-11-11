from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

def build_preprocessor(numeric_cols, categorical_cols, imputer_strategy="median", scale_numeric=True):
    numeric_steps = []
    if imputer_strategy:
        numeric_steps.append(("imputer", SimpleImputer(strategy=imputer_strategy)))
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ]

    from sklearn.pipeline import Pipeline
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(categorical_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )
    return preprocessor
