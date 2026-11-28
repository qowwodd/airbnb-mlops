# ДЗ1. ML-пайплайн и Docker

Индивидуальный ML-проект: чтение данных из S3, обучение и сохранение sklearn Pipeline, два Docker-контейнера, объединённых Docker Compose и общим volume.

## Задача

По характеристикам объявления предсказать цену аренды `price` - это задача регрессии.

## Данные

Снимок объявлений Inside Airbnb по Лондону: CSV-файл в S3-совместимом хранилище курса, 5724 строки и 13 колонок. Код читает его напрямую из S3 через `boto3`.

| Колонки | Использование |
|---|---|
| `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights` | числовые признаки |
| `neighbourhood_cleansed`, `property_type`, `room_type` | категориальные признаки |
| `price` | целевая переменная |
| `listing_id`, `snapshot_date` | в модель не входят |

Имя bucket, ключ объекта и ключи доступа выдаются в рамках курса и в репозитории не хранятся.

## Модель и результаты

`Pipeline`: `ColumnTransformer` и `RandomForestRegressor`, который обучается на логарифме цены. Разбиение train/test 80/20, `random_state=42`.

| Модель | MAE | RMSE | R2 |
|---|---|---|---|
| Медиана (базовый прогноз) | 133.8 | 324.8 | -0.04 |
| Случайный лес | 80.5 | 268.5 | 0.29 |

## Структура

```
01_training.ipynb        обучение: чтение из S3, преобразования, модель, метрики
02_pipeline.ipynb        sklearn Pipeline, сохранение и загрузка model.pkl
train.py                 скрипт обучения для Docker
api.py                   FastAPI-сервис с POST /predict
Dockerfile.train         образ для обучения
Dockerfile.api           образ для API
compose.yaml             сервисы train и api, общий volume
requirements.txt         зависимости для ноутбуков
requirements-docker.txt  зависимости Docker-образов
```

## Настройка доступа к S3

Создайте в корне проекта файл `.env`:

```
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
S3_ENDPOINT_URL=https://storage.yandexcloud.net
AWS_DEFAULT_REGION=ru-central1
S3_BUCKET=
S3_KEY=
```

| Переменная | Назначение |
|---|---|
| `AWS_ACCESS_KEY_ID` | идентификатор ключа доступа |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ |
| `S3_ENDPOINT_URL` | адрес хранилища |
| `AWS_DEFAULT_REGION` | регион |
| `S3_BUCKET` | имя bucket |
| `S3_KEY` | путь к CSV-файлу внутри bucket |

## Запуск в Docker

Нужен Docker с Compose (например, Docker Desktop).

```bash
docker compose up --build
```

1. Сервис `train` читает данные из S3, обучает модель, выводит метрики, сохраняет `model.pkl` в volume `model-data` и завершается с кодом 0.
2. После этого запускается сервис `api`: он загружает модель из того же volume и не обучает ее.

Документация API: <http://localhost:8000/docs>.

## Пример запроса

Linux, macOS или Git Bash:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude": 51.5141, "longitude": -0.1768, "accommodates": 2, "bathrooms": 1, "bedrooms": 1, "beds": 1, "minimum_nights": 2, "neighbourhood_cleansed": "Westminster", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
```

Windows PowerShell:

```powershell
$body = @'
{"latitude": 51.5141, "longitude": -0.1768, "accommodates": 2, "bathrooms": 1, "bedrooms": 1, "beds": 1, "minimum_nights": 2, "neighbourhood_cleansed": "Westminster", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}
'@
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType "application/json" -Body $body
```

Пример ответа:

```json
{"predicted_price": 148.22}
```

Поля `bathrooms`, `bedrooms`, `beds` и `minimum_nights` можно не передавать: пропуски заполнит Pipeline.

## Запуск ноутбуков

Локально (Python 3.12), из корня проекта с заполненным `.env`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux и macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

В Google Colab: добавьте в Секретах `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_BUCKET`, `S3_KEY`, включите Notebook access и выполните все ячейки сверху вниз.

Файл `model.pkl` в Git не хранится: он создается при запуске `02_pipeline.ipynb` или сервиса `train`.
