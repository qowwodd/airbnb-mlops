"""Обучение модели цены аренды: S3 -> Pipeline -> метрики -> model.pkl."""
import io
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "price"
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]


def load_data():
    """Читает CSV из S3. Все параметры берутся из переменных окружения."""
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.environ.get("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    body = io.BytesIO(response["Body"].read())
    return pd.read_csv(body, dtype={"listing_id": "string"})


def split_data(df):
    """Отбирает признаки и делит данные на train (80%) и test (20%)."""
    data = df[df[TARGET] > 0]
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_pipeline(n_estimators=200, min_samples_leaf=2):
    """Собирает предобработку и модель в один Pipeline."""
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    model = TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def evaluate(pipeline, X_test, y_test):
    """Считает метрики на тестовой выборке."""
    pred = pipeline.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }


def save_model(pipeline, path):
    """Сохраняет обученный Pipeline в файл."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def main():
    print("1. Читаем данные из S3", flush=True)
    df = load_data()
    print("   Размер таблицы:", df.shape)

    print("2. Делим на train и test")
    X_train, X_test, y_train, y_test = split_data(df)
    print("   Train:", X_train.shape, "Test:", X_test.shape)

    print("3. Обучаем Pipeline", flush=True)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    print("4. Метрики на test")
    for name, value in evaluate(pipeline, X_test, y_test).items():
        print(f"   {name}: {value:.3f}")

    model_path = os.environ.get("MODEL_PATH", "model.pkl")
    save_model(pipeline, model_path)
    print("5. Модель сохранена:", model_path)


if __name__ == "__main__":
    main()
