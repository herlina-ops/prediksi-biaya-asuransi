import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Membaca data dan membuang duplikat
path = "insurance.csv" if Path("insurance.csv").exists() else "dataset/insurance.csv"
df = pd.read_csv(path).drop_duplicates()

# 2. Fitur dan target
X = df[["age", "sex", "bmi", "children", "smoker", "region"]]
y = df["charges"]

# 3. Data latih 80%, data uji 20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Melatih dan membandingkan dua model
daftar_model = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=5, random_state=42
    ),
}
hasil = {}
model_terlatih = {}
for nama, algoritma in daftar_model.items():
    ubah_teks = ColumnTransformer(
        [("kategori", OneHotEncoder(drop="first"), ["sex", "smoker", "region"])],
        remainder="passthrough",
    )
    model = Pipeline([("ubah", ubah_teks), ("regresi", algoritma)])
    model.fit(X_train, y_train)
    prediksi = model.predict(X_test)
    hasil[nama] = {
        "MAE": mean_absolute_error(y_test, prediksi),
        "RMSE": mean_squared_error(y_test, prediksi) ** 0.5,
        "R2": r2_score(y_test, prediksi),
    }
    model_terlatih[nama] = model

tabel = pd.DataFrame(hasil).T
print(tabel.round(4))

# 5. Memilih model dengan RMSE terkecil
terbaik = tabel["RMSE"].idxmin()
print("Model terpilih:", terbaik)

# 6. Menyimpan model terpilih
joblib.dump(model_terlatih[terbaik], "model_biaya.pkl")
print("Model berhasil disimpan sebagai model_biaya.pkl")
