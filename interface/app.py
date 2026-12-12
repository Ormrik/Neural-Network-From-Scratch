import base64
import io
import os

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from scipy import ndimage

from neural_network.forward import forward

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "..", "results", "model.npz")

app = Flask(__name__, static_folder=HERE, static_url_path="")
params = dict(np.load(MODEL_PATH))


def preprocess(data_url):
    """Turn the browser canvas image into a 28x28 MNIST-style input, or None if blank."""
    raw = base64.b64decode(data_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw)).convert("L")
    arr = np.array(img, dtype=np.uint8)

    rows = np.where(arr.max(axis=1) > 20)[0]
    cols = np.where(arr.max(axis=0) > 20)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None

    # 1. Crop to the drawn digit
    arr = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    # 2. Scale so the longest side is 20 px (keeping the aspect ratio)
    h, w = arr.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = np.array(Image.fromarray(arr).resize((new_w, new_h), Image.LANCZOS), dtype=np.float32)

    # 3. Paste into the middle of a 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = small

    # 4. Shift so the centre of mass sits at the centre (this is how MNIST was prepared)
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (13.5 - cy, 13.5 - cx), order=1)

    return (canvas / 255.0).reshape(1, 784)


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    x = preprocess(request.get_json()["image"])
    if x is None:
        return jsonify({"error": "Draw a digit first"}), 400
    probs, _ = forward(x, params)
    probs = probs[0]
    return jsonify({
        "prediction": int(np.argmax(probs)),
        "probabilities": [float(p) for p in probs],
    })


if __name__ == "__main__":
    app.run(debug=False)