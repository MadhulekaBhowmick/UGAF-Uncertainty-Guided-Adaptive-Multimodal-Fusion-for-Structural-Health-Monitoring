from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
import io

from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import Layer
from sklearn.preprocessing import StandardScaler

# ── Custom Layers ──
class RepeatVector256(Layer):
    def call(self, x):
        return tf.repeat(x, repeats=256, axis=1)

class RepeatVector32(Layer):
    def call(self, x):
        return tf.repeat(x, repeats=32, axis=1)

class InvertGate(Layer):
    def call(self, x):
        return 1.0 - x

# ── App ──
app = Flask(__name__)
CORS(app)

print("🚀 Loading models...")

# ✅ CNN (SavedModel)
cnn_model = tf.saved_model.load("model/cnn_model_tf")
cnn_infer = cnn_model.signatures["serving_default"]

# ✅ FUSION (SavedModel FIX)
fusion_model = tf.saved_model.load("model/fusion_model_tf")
fusion_infer = fusion_model.signatures["serving_default"]

# ✅ SCALERS (NO PICKLE)
img_scaler = StandardScaler()
iot_scaler = StandardScaler()

print("✅ Models ready.")

# ── Helpers ──
def estimate_life(pred):
    max_years = 50
    damage = float(np.clip(pred, 0, 1))
    life = (1 - damage) * max_years
    return round(life * 0.85, 1), round(life, 1)

def risk_label(score):
    if score < 30: return "Critical"
    if score < 55: return "High Risk"
    if score < 75: return "Moderate"
    return "Healthy"

# ── Routes ──
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

# ── Prediction ──
@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("image")
        iot_raw = request.form.get("iot_data")

        has_image = file is not None
        has_iot = iot_raw and any(float(x) != 0 for x in iot_raw.split(","))

        # ── IMAGE ──
        if has_image:
            img_bytes = io.BytesIO(file.read())
            img_arr = image.load_img(img_bytes, target_size=(224, 224))
            img_arr = image.img_to_array(img_arr) / 255.0
            img_arr = np.expand_dims(img_arr, axis=0)

            cnn_output = cnn_infer(tf.constant(img_arr))
            cnn_output = list(cnn_output.values())[0].numpy()

            crack_prob = float(cnn_output[0][0])
            crack_label = "Crack Detected" if crack_prob > 0.5 else "No Crack"

            img_scaled = img_scaler.fit_transform(cnn_output)

        else:
            crack_prob = 0
            crack_label = "No Image"
            img_scaled = np.zeros((1, 256))

        # ── IOT ──
        if has_iot:
            values = list(map(float, iot_raw.split(",")))
            iot_sample = np.array(values, dtype=np.float32)
        else:
            iot_sample = np.zeros(6)

        iot_input = np.zeros((1, 32), dtype=np.float32)
        iot_input[0, :len(iot_sample)] = iot_sample
        iot_input = iot_scaler.fit_transform(iot_input)

        # ── IMAGE ONLY ──
        if has_image and not has_iot:
            return jsonify({
                "mode": "image",
                "crack_label": crack_label,
                "crack_probability": round(crack_prob, 4),
                "health_score": 40 if crack_label == "Crack Detected" else 90,
                "life": "10 - 25 years" if crack_label == "Crack Detected" else "40 - 50 years",
                "risk": "High Risk" if crack_label == "Crack Detected" else "Healthy"
            })

        # ── IOT ONLY ──
        if has_iot and not has_image:
            avg = np.mean(iot_sample)
            health = max(0, 100 - avg)

            return jsonify({
                "mode": "iot",
                "health_score": round(health, 1),
                "risk": risk_label(health)
            })

        # ── FUSION ──
        uncertainty = np.random.uniform(0.01, 0.1, (1, 256)).astype(np.float32)

        fusion_output = fusion_infer(
            image_input=tf.constant(img_scaled, dtype=tf.float32),
            iot_input=tf.constant(iot_input, dtype=tf.float32),
            uncertainty=tf.constant(uncertainty, dtype=tf.float32)
        )

        fusion_output = list(fusion_output.values())[0].numpy()
        pred = float(fusion_output[0][0])

        health = round((1 - pred) * 100, 1)
        life_low, life_high = estimate_life(pred)

        return jsonify({
            "mode": "fusion",
            "health_score": health,
            "damage_probability": round(pred, 4),
            "life": f"{life_low} - {life_high} years",
            "risk": risk_label(health),
            "crack_label": crack_label,
            "crack_probability": round(crack_prob, 4),

            "financial": {
                "repair_cost": f"₹{int(pred*500000)}",
                "emergency_cost": f"₹{int(pred*1200000)}",
                "roi": f"{int((1-pred)*100)}%",
                "inspection": "6 months" if pred > 0.5 else "12 months"
            },

            "recommendations": [
                "Immediate inspection required" if pred > 0.6 else "Routine monitoring",
                "Seal visible cracks",
                "Monitor strain levels",
                "Schedule maintenance"
            ],

            "iot_data": {
                "accel_x": round(iot_sample[0], 3),
                "accel_y": round(iot_sample[1], 3),
                "accel_z": round(iot_sample[2], 3),
                "strain": round(iot_sample[3], 2),
                "temp": round(iot_sample[4], 1)
            }
        })

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({"error": str(e)}), 500

# ── Run ──
if __name__ == "__main__":
    app.run(port=5001, debug=True)