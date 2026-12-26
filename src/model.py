from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate the notebook's Units/Bill dataset."""
    df = pd.read_csv(csv_path)
    required = {"Units", "Bill"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("The electricity dataset is empty.")
    return df


def train_model(df: pd.DataFrame):
    """Train the same LinearRegression workflow used in the Colab notebook."""
    X = df[["Units"]]
    y = df["Bill"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "mse": mean_squared_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
    }
    return model, X_train, X_test, y_train, y_test, metrics


def predict_bill(model: LinearRegression, units: float) -> float:
    """Return a bill estimate for a given number of units."""
    input_df = pd.DataFrame({"Units": [float(units)]})
    return float(model.predict(input_df)[0])
