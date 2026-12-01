"""Deploy model ANN/CNN Cat vs Dog dengan Flask di Vercel.

Gambar diproses di memori (tidak disimpan ke disk), karena filesystem Vercel
read-only dan tiap request bisa ditangani instance yang berbeda.
"""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

from flask import Flask, render_template, request
from PIL import UnidentifiedImageError

from cnn import load_weights, predict_proba, preprocess

BASE_DIR = Path(__file__).resolve().parent
CLASS_NAMES = {0: "Cat (Kucing)", 1: "Dog (Anjing)"}

# Folder public/ disajikan di root URL ("/images/...").
app = Flask(__name__, static_folder="public", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # batas body request Vercel 4.5 MB

weights = load_weights(BASE_DIR / "model.h5")


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    image = request.files.get("image")
    if image is None or image.filename == "":
        return render_template("index.html", error="Pilih gambar terlebih dahulu."), 400

    data = image.read()
    try:
        x = preprocess(BytesIO(data))
    except UnidentifiedImageError:
        return render_template("index.html", error="File bukan gambar yang valid."), 400

    probability = predict_proba(weights, x)
    prediction = CLASS_NAMES[int(round(probability))]
    image_url = f"data:{image.mimetype};base64,{b64encode(data).decode()}"

    return render_template("index.html", image_url=image_url, prediction=prediction)


@app.errorhandler(413)
def file_too_large(_error):
    return render_template("index.html", error="Ukuran gambar maksimal 4 MB."), 413


if __name__ == "__main__":
    app.run(debug=True)