from flask import Flask, request, jsonify, render_template
import joblib
import re
import os

app = Flask(__name__)

# Load model once at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "email_classifier_nb_final.pkl")
model = joblib.load(MODEL_PATH)

CATEGORY_ICONS = {
    "Academic":   {"icon": "🎓", "color": "#185FA5"},
    "Personal":   {"icon": "👤", "color": "#0F6E56"},
    "Promotions": {"icon": "🏷️",  "color": "#854F0B"},
    "Spam":       {"icon": "🚫", "color": "#A32D2D"},
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    subject = data.get("subject", "").strip()
    body    = data.get("body", "").strip()

    if not body:
        return jsonify({"error": "Email body is required."}), 400

    combined = clean_text(subject + " " + body)
    prediction = model.predict([combined])[0]
    probs      = model.predict_proba([combined])[0]
    classes    = model.classes_.tolist()

    scores = [
        {
            "label": cls,
            "probability": round(float(prob) * 100, 1),
            "icon":  CATEGORY_ICONS.get(cls, {}).get("icon",  "📧"),
            "color": CATEGORY_ICONS.get(cls, {}).get("color", "#333"),
        }
        for cls, prob in zip(classes, probs)
    ]
    scores.sort(key=lambda x: x["probability"], reverse=True)

    result = CATEGORY_ICONS.get(prediction, {})

    return jsonify({
        "prediction": prediction,
        "icon":       result.get("icon",  "📧"),
        "color":      result.get("color", "#333"),
        "confidence": round(float(max(probs)) * 100, 1),
        "scores":     scores,
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
