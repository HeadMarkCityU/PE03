
from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("model/iris_model.pkl")

# Iris class names
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = data.get("features")

    if not features or len(features) != 4:
        return jsonify({"error": "Please provide 4 features in 'features' list."}), 400

    pred = model.predict([features])[0]
    species = CLASS_NAMES[int(pred)]

    return jsonify({"prediction": int(pred), "species": species})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)