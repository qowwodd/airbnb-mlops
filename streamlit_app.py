
import streamlit as st
import requests

st.set_page_config(
    page_title = "Прогноз стоимости аренды Airbnb",
    page_icon = "🏠",
    layout = "centered")

API_URL = "http://api:8000/predict"

st.title("Прогноз стоимости аренды Airbnb")
st.write("Введите характеристики жилья, чтобы получить прогноз стоимости аренды.")
st.header("Характеристики жилья")

with st.form("listing_form"):
    col1, col2 = st.columns(2)

    with col1:
        latitude = st.number_input(
            "Широта", min_value = -90.0, max_value = 90.0, value = 51.5141)
        accommodates = st.number_input( 
            "Количество гостей", min_value = 1, value = 2)
        bedrooms = st.number_input(
            "Количество спален", min_value = 0.0, value = 1.0)
        beds = st.number_input(
            "Количество кроватей", min_value = 0.0, value = 1.0)

    with col2:
        longitude = st.number_input(
            "Долгота", min_value = -180.0, max_value = 180.0, value = -0.1768)
        bathrooms = st.number_input(
            "Количество ванных комнат", min_value = 0.0, value = 1.0)
        minimum_nights = st.number_input(
            "Минимальное количество ночей", min_value = 1.0, value = 2.0)

    neighbourhood = st.text_input(
        "Район", value = "Westminster")
    property_type = st.text_input(
        "Тип недвижимости", value = "Entire rental unit")
    room_type = st.text_input(
        "Тип помещения", value = "Entire home/apt")

    submitted = st.form_submit_button("Получить прогноз")

if submitted:
    listing_data = {
        "latitude": latitude,
        "longitude": longitude,
        "accommodates": accommodates,
        "bathrooms": bathrooms,
        "bedrooms": bedrooms,
        "beds": beds,
        "minimum_nights": minimum_nights,
        "neighbourhood_cleansed": neighbourhood,
        "property_type": property_type,
        "room_type": room_type}

    try:
        response = requests.post(
            API_URL,
            json=listing_data,
            timeout = 30)
        response.raise_for_status()

        predicted_price = response.json()["predicted_price"]

        st.success("Прогноз успешно получен!")
        st.metric(
            label = "Предсказанная стоимость аренды",
            value = f"{predicted_price:.2f}")

    except requests.exceptions.RequestException as error:
        st.error(f"Не удалось получить прогноз от API: {error}")

    except (KeyError, ValueError):
        st.error("API вернул ответ в неожиданном формате.")
