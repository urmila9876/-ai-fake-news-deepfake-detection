"""
Train the Fake News text classifier.

Dataset format: CSV file named data/news.csv with two columns:
    text,label
Labels should be Real or Fake.
Example:
    "The city council published its annual budget report.",Real
    "A secret pill makes everyone rich overnight.",Fake

Use a properly sourced and labelled dataset for meaningful results.
The tiny sample file in data/ is only for testing the training pipeline.
"""
import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "news.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "fake_news_model.pkl")

df = pd.read_csv(DATA_PATH)
required = {"text", "label"}
if not required.issubset(df.columns):
    raise ValueError("CSV must contain columns named: text,label")

df = df.dropna(subset=["text", "label"])
df["label"] = df["label"].astype(str).str.strip().str.title()
df = df[df["label"].isin(["Real", "Fake"])]

if len(df) < 4 or df["label"].nunique() < 2:
    raise ValueError("Add at least 4 rows and examples for both Real and Fake labels.")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"].astype(str), df["label"], test_size=0.25,
    random_state=42, stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
    ("classifier", LogisticRegression(max_iter=1000))
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print(classification_report(y_test, predictions, zero_division=0))

os.makedirs(MODEL_DIR, exist_ok=True)
with open(MODEL_PATH, "wb") as file:
    pickle.dump(model, file)
print("Model saved to:", MODEL_PATH)
