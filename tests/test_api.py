import numpy as np
from fastapi.testclient import TestClient
from train import build_pipeline, save_model
from tests.test_train import make_dataframe
from api import app

def test_predict_endpoint(tmp_path, monkeypatch):
    """Проверяет работу POST /predict."""
    df = make_dataframe()
    X = df[["latitude", "longitude", "accommodates",
            "bathrooms", "bedrooms", "beds",
            "minimum_nights", "neighbourhood_cleansed",
            "property_type", "room_type"]]
    y = df["price"]

    pipeline = build_pipeline(
        n_estimators = 10,
        min_samples_leaf = 2)

    pipeline.fit(X, y)
    model_path = tmp_path / "model.pkl"
    save_model(pipeline, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json = {"latitude": 51.5141,
                "longitude": -0.1768,
                "accommodates": 2,
                "bathrooms": 1.0,
                "bedrooms": 1.0,
                "beds": 1.0,
                "minimum_nights": 2,
                "neighbourhood_cleansed": "Westminster",
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt"})
    assert response.status_code == 200
    result = response.json()
    assert "predicted_price" in result
    assert isinstance(result["predicted_price"], float)
    assert np.isfinite(result["predicted_price"])
