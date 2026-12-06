import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fake_news_model.pkl")


def model_status():
    return os.path.exists(MODEL_PATH)


def predict_news(text):
    """
    Uses a trained TF-IDF + Logistic Regression model.
    The model is created by train_news_model.py after adding a labelled dataset.
    """
    if not model_status():
        return {
            "label": "Model not trained",
            "confidence": None,
            "message": "Add a labelled dataset and run train_news_model.py. See README.md.",
            "is_ready": False
        }

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    prediction = model.predict([text])[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = round(float(max(model.predict_proba([text])[0])) * 100, 2)

    label_text = "Likely Real" if str(prediction).lower() in ("real", "1", "true") else "Likely Fake"
    return {
        "label": label_text,
        "confidence": confidence,
        "message": "This is an AI model prediction, not a verified fact-check.",
        "is_ready": True
    }
