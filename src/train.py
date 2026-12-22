from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/processed/financial_news_events_clean.csv")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "sentiment_baseline.joblib"


def train_baseline() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df["Headline"].astype(str)
    y = df["Sentiment"].astype(str)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_val)

    macro_f1 = f1_score(y_val, preds, average="macro")
    print(f"Validation Macro F1: {macro_f1:.4f}")
    print(classification_report(y_val, preds))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model artifact to {MODEL_PATH}")


if __name__ == "__main__":
    train_baseline()