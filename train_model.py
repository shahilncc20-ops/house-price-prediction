"""House Price Prediction - Week 4 (training script)
Steps: load data -> clean -> explore -> train Linear Regression
       -> evaluate -> save model
Run in Google Colab or locally:  python train_model.py
"""

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

DATA_FILE = "housing.csv"
MODEL_FILE = "house_price_model.joblib"
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_km", "parking"]


def create_sample_data(rows=600):
    """Sample housing data (price in lakhs). Replace with a real CSV if you have one."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "area_sqft": rng.integers(500, 3500, rows),
        "bedrooms": rng.integers(1, 6, rows),
        "bathrooms": rng.integers(1, 5, rows),
        "age_years": rng.integers(0, 40, rows),
        "distance_km": rng.uniform(1, 30, rows).round(1),
        "parking": rng.integers(0, 3, rows),
    })
    price = (0.045 * df["area_sqft"] + 6 * df["bedrooms"] + 4 * df["bathrooms"]
             - 0.6 * df["age_years"] - 1.2 * df["distance_km"] + 5 * df["parking"]
             + 20 + rng.normal(0, 8, rows))
    df["price_lakhs"] = price.round(2)
    # add messy data on purpose, to practise cleaning
    df.loc[df.sample(frac=0.03, random_state=1).index, "age_years"] = np.nan
    df.loc[df.sample(frac=0.02, random_state=2).index, "area_sqft"] = np.nan
    df.loc[df.sample(5, random_state=3).index, "area_sqft"] = 25000   # outliers
    return df


def clean_data(df):
    print("Missing values before:\n", df.isnull().sum(), "\n")
    df = df.drop_duplicates()
    for col in ["age_years", "area_sqft"]:
        df[col] = df[col].fillna(df[col].median())
    # remove unrealistic outliers using the IQR rule on area
    q1, q3 = df["area_sqft"].quantile([0.25, 0.75])
    iqr = q3 - q1
    df = df[df["area_sqft"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]
    print("Missing values after:\n", df.isnull().sum().sum(), "| rows left:", len(df), "\n")
    return df


def train():
    try:
        df = pd.read_csv(DATA_FILE)
    except FileNotFoundError:
        df = create_sample_data()
        df.to_csv(DATA_FILE, index=False)

    df = clean_data(df)

    print("Correlation with price:\n", df.corr()["price_lakhs"].sort_values(ascending=False), "\n")

    X, y = df[FEATURES], df["price_lakhs"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(f"R2 score: {r2:.3f} | MAE: {mae:.2f} lakhs | RMSE: {rmse:.2f} lakhs\n")

    print("Feature impact (coefficients):")
    for name, coef in sorted(zip(FEATURES, model.coef_), key=lambda t: -abs(t[1])):
        print(f"  {name:<12} {coef:+.3f}")

    joblib.dump(model, MODEL_FILE)
    print(f"\nModel saved to {MODEL_FILE}")

    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, pred, alpha=0.6, color="steelblue")
    lims = [y_test.min(), y_test.max()]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlabel("Actual price (lakhs)"); plt.ylabel("Predicted price (lakhs)")
    plt.title(f"Actual vs Predicted (R2 = {r2:.2f})"); plt.legend()
    plt.tight_layout(); plt.savefig("actual_vs_predicted.png", dpi=120)
    return model


if __name__ == "__main__":
    train()
