from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/all-data.csv")
PROCESSED_PATH = Path("data/processed/financial_news_events_clean.csv")
SENTIMENT_MAP = {
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
}


def load_and_clean_events(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(
        raw_path,
        encoding="latin-1",
        header=None,
        names=["Sentiment", "Headline"],
    )
    initial_rows = len(df)

    df["Headline"] = df["Headline"].astype("string").str.strip()
    df = df.replace({"Headline": {"": pd.NA}})
    df = df.dropna(subset=["Headline"]).copy()
    after_headline_rows = len(df)

    df["Sentiment"] = (
        df["Sentiment"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(SENTIMENT_MAP)
    )
    df = df.dropna(subset=["Sentiment"]).copy()

    print(
        f"Loaded {initial_rows} rows | "
        f"dropped {initial_rows - after_headline_rows} missing headlines | "
        f"dropped {after_headline_rows - len(df)} invalid/missing sentiments | "
        f"final labeled rows: {len(df)}"
    )
    print(df["Sentiment"].value_counts())
    return df


if __name__ == "__main__":
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df = load_and_clean_events()
    cleaned_df.to_csv(PROCESSED_PATH, index=False)