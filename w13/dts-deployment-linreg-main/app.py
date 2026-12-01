"""Deploy model Regresi Linier (prediksi biaya asuransi) dengan Flask di Vercel.

Urutan fitur model: [Age, Sex(Female), Sex(Male), Smoker(No), Smoker(Yes)]
Contoh: usia 20, Laki-laki, Tidak merokok -> [20, 0, 1, 1, 0] -> USD 3146.79
"""
from pathlib import Path
import pickle

from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent

# Folder public/ disajikan di root URL ("/images/...").
# Di Vercel, public/ otomatis disajikan lewat CDN; di laptop disajikan oleh Flask.
app = Flask(__name__, static_folder="public", static_url_path="")

with open(BASE_DIR / "model.pkl", "rb") as model_file:
    model = pickle.load(model_file)


def to_features(age, sex, smoker):
    """Ubah input form menjadi vektor fitur sesuai urutan saat training."""
    sex_features = [0, 1] if sex == "Laki-laki" else [1, 0]
    smoker_features = [0, 1] if smoker == "Ya" else [1, 0]
    return [age, *sex_features, *smoker_features]


@app.route("/")
def index():
    return render_template("index.html", insurance_cost=0)


@app.route("/predict", methods=["POST"])
def predict():
    sex = request.form.get("Jenis Kelamin", "")
    smoker = request.form.get("Perokok", "")

    try:
        age = int(request.form.get("Usia", ""))
    except ValueError:
        return render_template(
            "index.html", insurance_cost=0, error="Usia harus berupa angka bulat."
        ), 400

    prediction = model.predict([to_features(age, sex, smoker)])
    insurance_cost = round(float(prediction[0]), 2)

    return render_template(
        "index.html",
        insurance_cost=insurance_cost,
        age=age,
        sex=sex,
        smoker=smoker,
    )


if __name__ == "__main__":
    app.run(debug=True)