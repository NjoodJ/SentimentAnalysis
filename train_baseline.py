import argparse
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import DATA_PATH, MAX_FEATURES, MODEL_DIR, RANDOM_STATE, RESULTS_DIR, TEST_SIZE
from text_utils import clean_review


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["review", "sentiment"]).drop_duplicates(subset=["review"])
    df["review"] = df["review"].map(clean_review)
    return df


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=MAX_FEATURES, sublinear_tf=True)),
        ("model", LogisticRegression(C=4, max_iter=2000)),
    ])


def top_words(pipeline: Pipeline, n: int = 15) -> dict:
    vocabulary = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = pipeline.named_steps["model"].coef_[0]
    order = weights.argsort()
    classes = pipeline.named_steps["model"].classes_

    return {
        classes[0]: [vocabulary[i] for i in order[:n]],
        classes[1]: [vocabulary[i] for i in order[::-1][:n]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    args = ap.parse_args()

    print("=" * 60)
    print("  IMDB Sentiment — TF-IDF + Logistic Regression")
    print("=" * 60)

    df = load_data(args.data)
    x_train, x_test, y_train, y_test = train_test_split(
        df["review"], df["sentiment"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["sentiment"],
    )
    print(f"Train: {len(x_train)} | Test: {len(x_test)}")

    pipeline = build_pipeline().fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    results = {
        "test_size":     len(x_test),
        "test_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "test_macro_f1": round(float(f1_score(y_test, predictions, average="macro")), 4),
        "top_words":     top_words(pipeline),
    }

    print(classification_report(y_test, predictions, digits=4))
    for label, words in results["top_words"].items():
        print(f"{label:<9}: {', '.join(words)}")

    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "tfidf_logreg.joblib")
    (RESULTS_DIR / "baseline_results.json").write_text(json.dumps(results, indent=2))

    print("=" * 60)
    print(f"Saved : {MODEL_DIR / 'tfidf_logreg.joblib'}")


if __name__ == "__main__":
    main()
