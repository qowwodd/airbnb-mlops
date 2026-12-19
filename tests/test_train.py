import io
import pickle

import numpy as np
import pandas as pd

from train import (
    load_data,
    split_data,
    build_pipeline,
    save_model
)


def make_dataframe(n=12):
    """Создаёт небольшой набор данных для тестирования."""
    return pd.DataFrame({
        "listing_id": [str(i) for i in range(n)],
        "snapshot_date": ["2025-01-01"] * n,
        "latitude": np.linspace(51.4, 51.6, n),
        "longitude": np.linspace(-0.2, 0.1, n),
        "accommodates": [2 + i % 3 for i in range(n)],
        "bathrooms": [1.0] * n,
        "bedrooms": [1.0 + i % 2 for i in range(n)],
        "beds": [1.0 + i % 2 for i in range(n)],
        "minimum_nights": [1 + i % 3 for i in range(n)],
        "neighbourhood_cleansed": [
            "Westminster" if i % 2 == 0 else "Camden"
            for i in range(n)
        ],
        "property_type": [
            "Entire rental unit" if i % 2 == 0 else "Private room"
            for i in range(n)
        ],
        "room_type": [
            "Entire home/apt" if i % 2 == 0 else "Private room"
            for i in range(n)
        ],
        "price": [80 + i * 10 for i in range(n)]
    })


def test_load_data(monkeypatch):
    """Проверяет загрузку CSV с помощью mock S3."""
    csv_data = pd.DataFrame({
        "listing_id": ["101", "102"],
        "price": [100, 150]
    }).to_csv(index=False).encode("utf-8")

    class FakeS3:
        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(csv_data)}

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test/train.csv")

    monkeypatch.setattr(
        "train.boto3.client",
        lambda *args, **kwargs: FakeS3()
    )

    df = load_data()

    assert len(df) == 2
    assert "price" in df.columns
    assert str(df["listing_id"].dtype) == "string"


def test_split_data():
    """Проверяет разделение данных и исключение нулевых цен."""
    df = make_dataframe()
    df.loc[0, "price"] = 0

    X_train, X_test, y_train, y_test = split_data(df)

    assert len(X_train) + len(X_test) == 11
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)
    assert "price" not in X_train.columns
    assert X_train.shape[1] == 10


def test_pipeline_predictions():
    """Проверяет обучение Pipeline и количество предсказаний."""
    df = make_dataframe()
    X_train, X_test, y_train, y_test = split_data(df)

    pipeline = build_pipeline(
        n_estimators=10,
        min_samples_leaf=2
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_save_and_load_model(tmp_path):
    """Проверяет сохранение и загрузку Pipeline."""
    df = make_dataframe()
    X_train, X_test, y_train, y_test = split_data(df)

    pipeline = build_pipeline(
        n_estimators=10,
        min_samples_leaf=2
    )

    pipeline.fit(X_train, y_train)
    expected_predictions = pipeline.predict(X_test)

    model_path = tmp_path / "model.pkl"
    save_model(pipeline, model_path)

    with model_path.open("rb") as file:
        loaded_pipeline = pickle.load(file)

    actual_predictions = loaded_pipeline.predict(X_test)

    np.testing.assert_allclose(
        expected_predictions,
        actual_predictions
    )
