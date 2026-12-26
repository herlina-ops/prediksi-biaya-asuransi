import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Membaca data dan membuang baris duplikat
df = pd.read_csv("dataset/insurance.csv").drop_duplicates()

# 2. Menentukan fitur dan target
fitur = ["age", "sex", "bmi", "children", "smoker", "region"]
X = df[fitur]
y = df["charges"]

# 3. Membagi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Kolom teks diubah menjadi angka, lalu model dilatih
ubah_teks = ColumnTransformer(
    [("kategori", OneHotEncoder(drop="first"), ["sex", "smoker", "region"])],
    remainder="passthrough",
)
model = Pipeline([("ubah", ubah_teks), ("regresi", LinearRegression())])
model.fit(X_train, y_train)

# 5. Evaluasi pada data uji
prediksi_test = model.predict(X_test)
mae = mean_absolute_error(y_test, prediksi_test)
rmse = mean_squared_error(y_test, prediksi_test) ** 0.5
r2 = r2_score(y_test, prediksi_test)
print("MAE :", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2  :", round(r2, 4))

# 6. Simpan model
joblib.dump(model, "model_biaya.pkl")
print("Model berhasil disimpan sebagai model_biaya.pkl")
