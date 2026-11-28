"""API для прогноза цены аренды: загружает готовый model.pkl и отвечает на POST /predict"""
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights"]


class Listing(BaseModel):
    """Описание одного объявления"""
    model_config = ConfigDict(json_schema_extra = {"examples": [{
        "latitude": 51.5141,
        "longitude": -0.1768,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"}]})

    latitude: float = Field(ge = -90, le = 90)
    longitude: float = Field(ge = -180, le = 180)
    accommodates: int = Field(ge = 1)
    # эти значения можно не передавать: пайплайн заполнит их медианой
    bathrooms: float | None = Field(default = None, ge = 0)
    bedrooms: float | None = Field(default = None, ge = 0)
    beds: float | None = Field(default = None, ge = 0)
    minimum_nights: float | None = Field(default = None, ge = 1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Один раз при запуске загружает обученный пайплайн. Обучения здесь нет"""
    model_path = Path(os.environ.get("MODEL_PATH", "model.pkl"))
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield

app = FastAPI(title = "Airbnb price API", lifespan = lifespan)

@app.post("/predict")
def predict(listing: Listing, request: Request):
    """Возвращает прогноз цены для одного объявления"""
    data = pd.DataFrame([listing.model_dump()])
    # пропущенные значения превращаем в NaN
    data[NUMERIC_FEATURES] = data[NUMERIC_FEATURES].astype(float)
    price = request.app.state.pipeline.predict(data)[0]
    return {"predicted_price": round(float(price), 2)}
