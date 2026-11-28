import streamlit as st
import pickle 
import pandas as pd

st.title('Оценка стоимости автомобиля')

with open('model.pickle', 'rb') as f:
    artifact = pickle.load(f)

model = artifact['model']
st.success('Модель загружена')

with st.form("car_form"):
    car = {
        "year": st.number_input("Год выпуска", min_value=1900, value=None, placeholder='1900 - 2026 гг.'),
        "km_driven": st.number_input("Пробег, км", min_value=0, value=None, placeholder='0 - 1000000'),
        "mileage": st.number_input("Экономичность, км/л или км/кг", min_value=0.1, value=None, placeholder='0.1 - 100'),
        "engine": st.number_input("Объём двигателя, см³", min_value=1, value=None, placeholder='1 - 10000'),
        "max_power": st.number_input("Мощность, bhp", min_value=0.1, value=None, placeholder='0.1 - 1000'),
        "seats": st.number_input("Количество мест", min_value=1, value=None, placeholder='1 - 10'),
    }
    submitted = st.form_submit_button("Рассчитать цену")

if submitted:
    if None in car.values():
        st.warning("Заполни все поля, чтобы рассчитать цену.")
    else:
        car_df = pd.DataFrame([car], columns=artifact["feature_names"])
        price = model.predict(car_df)[0]
        st.write(f"Прогноз цены: {price:.0f} деревянных")

with st.expander("Коэффициенты модели"):
    estimator = model[-1]
    weights = pd.DataFrame({
        "Признак": artifact["feature_names"],
        "Коэффициент": estimator.coef_,
    })
    st.bar_chart(weights, x="Признак", y="Коэффициент", horizontal=True)
    st.caption(
        "При прочих равных положительный коэффициент повышает прогноз цены, "
        "отрицательный снижает его. Коэффициенты относятся к масштабированным признакам."
    )