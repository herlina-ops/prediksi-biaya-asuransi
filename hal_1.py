import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

st.set_page_config(layout="wide")

DATA_PATH = Path(__file__).parent / "insurance.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def tampilkan(fig):
    st.pyplot(fig)
    plt.close(fig)


df = load_data()
st.sidebar.markdown("#### Halaman EDA 🔍")
st.title("Exploratory Data Analysis")
st.write("Eksplorasi data peserta asuransi dan biaya yang ditagihkan.")

# Ringkasan data
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah Data", len(df))
c2.metric("Jumlah Atribut", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))
c4.metric("Data Duplikat", int(df.duplicated().sum()))

st.subheader("Sampel Data")
st.dataframe(df.head())
st.subheader("Statistik Deskriptif")
st.dataframe(df.describe().T)

# Visualisasi 1: distribusi biaya
st.subheader("1. Distribusi Biaya Asuransi")
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=df, x="charges", bins=30, kde=True, ax=ax)
ax.set_xlabel("Biaya (charges)")
ax.set_ylabel("Frekuensi")
tampilkan(fig)

# Visualisasi 2: umur dan BMI terhadap biaya
st.subheader("2. Hubungan Umur dan BMI dengan Biaya")
for kolom, label in [("age", "Umur"), ("bmi", "BMI")]:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x=kolom, y="charges", hue="smoker", ax=ax)
    ax.set_xlabel(label)
    ax.set_ylabel("Biaya (charges)")
    tampilkan(fig)

# Visualisasi 3: korelasi
st.subheader("3. Korelasi Antarvariabel")
data_angka = df[["age", "bmi", "children", "charges"]].copy()
data_angka["perokok"] = (df["smoker"] == "yes").astype(int)
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(data_angka.corr(), annot=True, cmap="Blues", vmin=-1, vmax=1, ax=ax)
tampilkan(fig)
st.info("Catatan: korelasi tidak menunjukkan hubungan sebab akibat.")

# Perbandingan model (angka dari hasil train_model.py)
st.subheader("4. Perbandingan Model")
tabel = pd.DataFrame(
    {
        "MAE": [4177.05, 2431.66],
        "RMSE": [5956.34, 4253.97],
        "R2": [0.8069, 0.9015],
    },
    index=["Linear Regression", "Random Forest"],
)
st.dataframe(tabel)

kiri, kanan = st.columns(2)
with kiri:
    st.write("MAE dan RMSE (semakin kecil semakin baik)")
    st.bar_chart(tabel[["MAE", "RMSE"]], stack=False)
with kanan:
    st.write("R² (semakin besar semakin baik)")
    st.bar_chart(tabel[["R2"]])
st.success("Model terpilih: Random Forest")
