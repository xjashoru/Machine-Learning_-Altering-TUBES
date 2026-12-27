from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
SALE_YEAR = 2014  # harus sama dengan notebook

st.set_page_config(page_title="Prediksi Harga Rumah", page_icon="🏠")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model_harga_rumah.joblib")


@st.cache_data
def load_lokasi():
    df = pd.read_csv(BASE / "data.csv", usecols=["city", "statezip"])
    return {c: sorted(g["statezip"].unique()) for c, g in df.groupby("city")}


st.title("Prediksi harga rumah")
st.caption("Berdasarkan data penjualan rumah di negara bagian Washington, USA, tahun 2014.")

try:
    model, lokasi = load_model(), load_lokasi()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e.filename}. Letakkan di folder yang sama dengan app.py.")
    st.stop()

st.subheader("Lokasi")
kiri, kanan = st.columns(2)
daftar_kota = sorted(lokasi)
city = kiri.selectbox("Kota", daftar_kota, index=daftar_kota.index("Seattle"))
statezip = kanan.selectbox("Kode pos", lokasi[city])

st.subheader("Ukuran dan ruangan")
kiri, kanan = st.columns(2)
sqft_above = kiri.number_input("Luas di atas tanah (sqft)", 300, 10000, 1600, step=50)
sqft_basement = kanan.number_input("Luas basement (sqft)", 0, 5000, 0, step=50)
sqft_lot = kiri.number_input("Luas lahan (sqft)", 500, 1_100_000, 7500, step=100)
floors = kanan.selectbox("Jumlah lantai", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
bedrooms = kiri.number_input("Kamar tidur", 1, 9, 3)
bathrooms = kanan.number_input("Kamar mandi", 0.75, 8.0, 2.0, step=0.25)
sqft_living = sqft_above + sqft_basement
st.write(f"Total luas bangunan: **{sqft_living:,} sqft** (sekitar {sqft_living * 0.0929:,.0f} m²)")

st.subheader("Kondisi")
kiri, kanan = st.columns(2)
yr_built = kiri.number_input("Tahun dibangun", 1900, SALE_YEAR, 1975)
condition = kanan.slider("Kondisi rumah (1 buruk, 5 sangat baik)", 1, 5, 3)
view = kiri.slider("Kualitas pemandangan (0 sampai 4)", 0, 4, 0)
waterfront = kanan.checkbox("Berada di tepi air")
renovasi = kanan.checkbox("Pernah direnovasi")
yr_renovated = 0
if renovasi:
    yr_renovated = kiri.number_input("Tahun renovasi", yr_built, SALE_YEAR, SALE_YEAR)

if st.button("Prediksi harga", type="primary", use_container_width=True):
    data = pd.DataFrame([{
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "sqft_living": sqft_living,
        "sqft_lot": sqft_lot,
        "floors": floors,
        "waterfront": int(waterfront),
        "view": view,
        "condition": condition,
        "sqft_above": sqft_above,
        "sqft_basement": sqft_basement,
        "yr_renovated": yr_renovated,
        "city": city,
        "statezip": statezip,
        "house_age": SALE_YEAR - yr_built,
        "is_renovated": int(renovasi),
    }])
    harga = float(model.predict(data)[0])
    st.metric("Perkiraan harga (USD, nilai tahun 2014)", f"${harga:,.0f}")
    st.caption("Ini perkiraan model, bukan penilaian resmi. Harga sebenarnya bisa berbeda cukup jauh.")
