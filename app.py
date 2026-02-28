"""
Game Win Predictor - Flask REST API
Endpoint: POST /predict  → predicts win/loss from player stats
Endpoint: GET  /health   → health check
Endpoint: GET  /         → welcome + usage info
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model & scaler at startup
MODEL_PATH  = os.getenv("MODEL_PATH",  "model/game_predictor.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "model/scaler.pkl")

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

FEATURES = ["kills", "deaths", "assists", "headshot_pct",
            "damage_dealt", "damage_taken", "match_time",
            "accuracy", "healing_done"]


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "project": "🎮 Game Win Predictor",
        "description": "ML model that predicts whether a player WINS or LOSES based on in-game stats.",
        "model": "Random Forest Classifier (85% accuracy)",
        "endpoints": {
            "GET  /":        "This info page",
            "GET  /health":  "Health check",
            "POST /predict": "Predict win/loss"
        },
        "predict_payload_example": {
            "kills":        8,
            "deaths":       3,
            "assists":      5,
            "headshot_pct": 0.42,
            "damage_dealt": 1200.0,
            "damage_taken": 600.0,
            "match_time":   18.5,
            "accuracy":     0.45,
            "healing_done": 150.0
        }
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": True}), 200


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    # Validate all required features
    missing = [f for f in FEATURES if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        values = np.array([[data[f] for f in FEATURES]])
        scaled = scaler.transform(values)

        prediction   = model.predict(scaled)[0]
        probabilities = model.predict_proba(scaled)[0]

        result = "WIN 🏆" if prediction == 1 else "LOSE 💀"
        win_prob  = round(float(probabilities[1]) * 100, 2)
        lose_prob = round(float(probabilities[0]) * 100, 2)

        # KDA ratio
        kda = round((data["kills"] + data["assists"]) / max(data["deaths"], 1), 2)

        return jsonify({
            "prediction":    result,
            "win_prob_%":    win_prob,
            "lose_prob_%":   lose_prob,
            "kda_ratio":     kda,
            "input_stats":   {f: data[f] for f in FEATURES}
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    print(f"🚀 Game Win Predictor API running on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)
