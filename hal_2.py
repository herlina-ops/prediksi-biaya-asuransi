import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(layout="wide")

MODEL_PATH = Path(__file__).parent / "model_biaya.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()
st.sidebar.markdown("#### Halaman Prediksi 💡")
st.title("Prediksi Biaya Asuransi")
st.write("Masukkan data peserta untuk memperoleh estimasi biaya asuransi.")

col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Umur", min_value=18, max_value=64, value=30)
    sex = st.selectbox("Jenis Kelamin", ["female", "male"])
with col2:
    bmi = st.number_input("BMI", min_value=15.0, max_value=54.0, value=25.0, step=0.1)
    smoker = st.selectbox("Perokok", ["no", "yes"])
with col3:
    children = st.number_input("Jumlah Anak", min_value=0, max_value=5, value=0)
    region = st.selectbox("Wilayah", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Prediksi Biaya", type="primary"):
    # Nama kolom harus sama dengan data training
    data_baru = pd.DataFrame([{
        "age": age, "sex": sex, "bmi": bmi,
        "children": children, "smoker": smoker, "region": region,
    }])
    hasil = float(model.predict(data_baru)[0])

    st.subheader("Hasil Prediksi")
    st.metric("Estimasi Biaya (USD)", f"{hasil:,.2f}")
    if hasil >= 0:
        st.success(f"Estimasi biaya asuransi adalah USD {hasil:,.2f}.")
    else:
        st.warning("Model menghasilkan nilai negatif. Hasil perlu ditinjau.")

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(data_baru)

st.caption("Hasil merupakan estimasi model, bukan tagihan sebenarnya.")
