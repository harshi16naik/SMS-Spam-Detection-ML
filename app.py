from flask import Flask, render_template, request, jsonify
import joblib
import os
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

# Load trained model
MODEL_PATH = "models/best_spam_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run python train_model.py first."
    )

nltk.download("stopwords", quiet=True)

model = joblib.load(MODEL_PATH)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# Apply exactly the same preprocessing used during training
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        message = data.get("message", "").strip()

        if not message:
            return jsonify({
                "error": "Please enter an SMS message."
            }), 400

        cleaned_message = clean_text(message)

        if not cleaned_message:
            return jsonify({
                "error": "Please enter a message containing readable words."
            }), 400

        prediction = int(model.predict([cleaned_message])[0])

        if prediction == 1:
            result = "SPAM"
            description = "This message is classified as spam."
        else:
            result = "HAM"
            description = "This message is classified as a normal message."

        return jsonify({
            "prediction": result,
            "description": description
        })

    except Exception:
        app.logger.exception("Prediction error")
        return jsonify({
            "error": "Prediction failed. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
