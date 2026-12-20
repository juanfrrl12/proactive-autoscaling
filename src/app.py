import numpy as np
import torch
import joblib
from flask import Flask, request, jsonify

app = Flask(__name__)

# Model configuration
LOOKBACK = 12
DEVICE = torch.device("cpu")

# LSTM architecture must match training
class CPUForecaster(torch.nn.Module):
    def __init__(self, input_size=1, hidden_size=32):
        super().__init__()
        self.lstm = torch.nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )
        self.fc = torch.nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :]).squeeze(-1)


# Load trained model and scaler
model = CPUForecaster().to(DEVICE)
model.load_state_dict(
    torch.load("models/lstm_cpu.pt", map_location=DEVICE, weights_only=True)
)
model.eval()

scaler = joblib.load("models/cpu_scaler.joblib")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Proactive CPU Forecasting API",
        "status": "running",
        "lookback": LOOKBACK,
        "forecast_horizon": "5 minutes"
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Expected a JSON object"}), 400

        observations = data.get("cpu_usage")

        if not isinstance(observations, list) or len(observations) != LOOKBACK:
            return jsonify({
                "error": f"Provide exactly {LOOKBACK} CPU observations."
            }), 400

        values = np.asarray(observations, dtype=np.float64)

        if not np.isfinite(values).all():
            return jsonify({"error": "All observations must be finite numbers."}), 400

        if np.any(values < 0):
            return jsonify({"error": "CPU observations cannot be negative."}), 400

        scaled = scaler.transform(values.reshape(-1, 1))

        input_tensor = torch.tensor(
            scaled.reshape(1, LOOKBACK, 1),
            dtype=torch.float32,
            device=DEVICE
        )

        with torch.no_grad():
            prediction_scaled = model(input_tensor).cpu().numpy().reshape(-1, 1)

        prediction = float(
            scaler.inverse_transform(prediction_scaled)[0, 0]
        )

        return jsonify({
            "predicted_cpu_usage": prediction,
            "forecast_horizon": "5 minutes",
            "model": "LSTM"
        })

    except (TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
