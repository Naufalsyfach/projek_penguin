from flask import Flask, request, jsonify, render_template  # type: ignore
from flask_cors import CORS  # type: ignore
import pickle
import numpy as np  # type: ignore

app = Flask(__name__)
CORS(app)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Route for homepage
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([[ 
        data["bill_length"],
        data["bill_depth"],
        data["flipper_length"],
        data["body_mass"]
    ]])

    prediction = model.predict(features)[0]

    return jsonify({
        "species": prediction
    })

if __name__ == "__main__":
    app.run(debug=True)