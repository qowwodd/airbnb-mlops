
# Airbnb Price Prediction: ML-проект

Индивидуальный ML-проект по прогнозированию стоимости аренды жилья на Airbnb. Проект включает разработку ML-пайплайна, обучение и сохранение модели, контейнеризацию приложения, отслеживание экспериментов, автоматическое тестирование, CI и пользовательский интерфейс.

# ДЗ1. ML-пайплайн и Docker

## Задача

По характеристикам объявления предсказать цену аренды `price` - это задача регрессии.

## Данные

Снимок объявлений Inside Airbnb по Лондону: CSV-файл в S3-совместимом хранилище курса, 5724 строки и 13 колонок. Код читает его напрямую из S3 через boto3.

| Колонки | Использование |
|---|---|
| `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights` | Числовые признаки |
| `neighbourhood_cleansed`, `property_type`, `room_type` | Категориальные признаки |
| `price` | Целевая переменная |
| `listing_id`, `snapshot_date` | В модель не входят |

Имя bucket, ключ объекта и ключи доступа в репозитории не хранятся.

## Модель и результаты

Используется `Pipeline`: `ColumnTransformer` и `RandomForestRegressor`, который обучается на логарифме цены.

Разбиение train/test — 80/20, `random_state = 42`.

| Модель | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Медиана (базовый прогноз) | 133.8 | 324.8 | -0.04 |
| Случайный лес | 80.5 | 268.5 | 0.29 |

## Настройка доступа к S3

Создайте в корне проекта файл `.env`:

```env
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
S3_ENDPOINT_URL=https://storage.yandexcloud.net
AWS_DEFAULT_REGION=ru-central1
S3_BUCKET=
S3_KEY=
```

| Переменная | Назначение |
|---|---|
| `AWS_ACCESS_KEY_ID` | Идентификатор ключа доступа |
| `AWS_SECRET_ACCESS_KEY` | Секретный ключ |
| `S3_ENDPOINT_URL` | Адрес хранилища |
| `AWS_DEFAULT_REGION` | Регион |
| `S3_BUCKET` | Имя bucket |
| `S3_KEY` | Путь к CSV-файлу внутри bucket |

Файл `.env` не должен загружаться в GitHub.

## Запуск в Docker

Нужен Docker с Compose (например, Docker Desktop).

```bash
docker compose up --build
```

В первой версии проекта запускались два сервиса:

1. `train` читает данные из S3, обучает модель, выводит метрики и сохраняет `model.pkl` в общий volume `model-data`.
2. `api` загружает модель из того же volume и предоставляет API для предсказаний.

Документация API: http://localhost:8000/docs

## Пример запроса к API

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

Локально (Python 3.12), из корня проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

В Google Colab: добавьте в Секретах `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_BUCKET`, `S3_KEY`, включите Notebook access и выполните все ячейки сверху вниз.

Файл `model.pkl` в Git не хранится: он создается при запуске `02_pipeline.ipynb` или сервиса `train`.

---

# ДЗ2. MLOps

Во второй части проекта реализованы инструменты для управления ML-экспериментами, тестирования, автоматизации проверок и взаимодействия с моделью.

## 1. MLflow

Для отслеживания экспериментов используется MLflow.

В рамках работы:
- проведено несколько экспериментов с RandomForestRegressor;
- изменялись гиперпараметры модели;
- сохранялись параметры и метрики экспериментов;
- сравнивались результаты разных конфигураций модели.

Для экспериментов использовались метрики MAE, RMSE и R2.

| Эксперимент | n_estimators | min_samples_leaf | MAE | RMSE | R2 |
|---|---:|---:|---:|---:|---:|
| Random Forest 1 | 100 | 2 | 80.42 | 270.66 | 0.278 |
| Random Forest 2 | 200 | 5 | 81.01 | 277.64 | 0.240 |

## 2. Тестирование

Для проверки корректности проекта реализованы автоматические тесты с помощью Pytest.

Проверяются:
- загрузка данных;
- разбиение данных на обучающую и тестовую выборки;
- работа ML-пайплайна и получение предсказаний;
- сохранение и загрузка модели;
- работа endpoint `/predict` API.

## 3. CI: GitHub Actions

Для автоматизации тестирования настроен GitHub Actions.

При отправке изменений в репозиторий запускается workflow, который:
1. Устанавливает Python.
2. Устанавливает зависимости из `requirements-test.txt`.
3. Запускает автоматические тесты с помощью Pytest.

Конфигурация находится в `.github/workflows/tests.yml`.

## 4. Streamlit

Для взаимодействия с моделью реализовано приложение на Streamlit.

Пользователь может:
- ввести характеристики объекта недвижимости;
- отправить данные в API;
- получить прогноз стоимости аренды.

Интерфейс обращается к FastAPI через endpoint `POST /predict`.

Streamlit доступен по адресу:

http://localhost:8501

## 5. Docker Compose

В итоговой версии проекта Docker Compose запускает три сервиса:

| Сервис | Назначение |
|---|---|
| `train` | Загрузка данных из S3, обучение модели и сохранение `model.pkl` |
| `api` | Загрузка обученной модели и предоставление API |
| `streamlit` | Пользовательский интерфейс для получения прогнозов |

Модель передается между контейнерами `train` и `api` через общий Docker volume `model-data`.

### Запуск приложения

Из корневой папки проекта выполните:

```bash
docker compose up --build
```

После успешного запуска доступны:

- Streamlit: http://localhost:8501
- FastAPI: http://localhost:8000
- Документация API: http://localhost:8000/docs

Для остановки приложения:

```bash
docker compose down
```

## 6. Запуск тестов

Установите тестовые зависимости:

```bash
pip install -r requirements-test.txt
```

Запустите тесты:

```bash
pytest -v
```

---

# Структура проекта

```text
airbnb-mlops/
│
├── 01_training.ipynb
├── 02_pipeline.ipynb
│
├── train.py
├── api.py
├── streamlit_app.py
│
├── Dockerfile.train
├── Dockerfile.api
├── Dockerfile.streamlit
├── compose.yaml
│
├── requirements.txt
├── requirements-docker.txt
├── requirements-test.txt
│
├── tests/
│   ├── __init__.py
│   ├── test_api.py
│   └── test_train.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── .gitignore
└── README.md
```

# Технологический стек

- Python
- Pandas, NumPy
- Scikit-learn
- Boto3
- MLflow
- FastAPI
- Streamlit
- Pytest
- Git и GitHub
- GitHub Actions
- Docker и Docker Compose
- Yandex Cloud Object Storage (S3)
