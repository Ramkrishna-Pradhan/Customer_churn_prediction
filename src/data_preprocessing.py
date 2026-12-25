
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "dataset" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = ROOT_DIR / "saved_models"


def load_data():

    df = pd.read_csv(DATA_PATH)

    # Convert TotalCharges into numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Remove customerID
    df.drop(columns=["customerID"], inplace=True)

    # Convert target into binary values
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    return df


def prepare_data():

    df = load_data()

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Identify numerical and categorical columns
    numerical_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore",sparse_output=False))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    # First split: 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Second split: 15% validation, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation and test data
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    # Ensure ANN receives float32 arrays
    X_train_processed = np.asarray(
        X_train_processed, dtype=np.float32
    )
    X_val_processed = np.asarray(
        X_val_processed, dtype=np.float32
    )
    X_test_processed = np.asarray(
        X_test_processed, dtype=np.float32
    )

    y_train = y_train.to_numpy(dtype=np.float32)
    y_val = y_val.to_numpy(dtype=np.float32)
    y_test = y_test.to_numpy(dtype=np.float32)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save preprocessing pipeline
    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.pkl"
    )

    # Save processed datasets
    np.savez_compressed(
        MODEL_DIR / "processed_data.npz",
        X_train=X_train_processed,
        X_val=X_val_processed,
        X_test=X_test_processed,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test
    )

    print("Preprocessing completed successfully!")

    print("Training shape:", X_train_processed.shape)
    print("Validation shape:", X_val_processed.shape)
    print("Testing shape:", X_test_processed.shape)

    return (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        y_train,
        y_val,
        y_test
    )


if __name__ == "__main__":
    prepare_data()
