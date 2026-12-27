import argparse

import joblib

from config import MODEL_DIR
from text_utils import clean_review


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reviews", nargs="+")
    args = ap.parse_args()

    pipeline = joblib.load(MODEL_DIR / "tfidf_logreg.joblib")
    cleaned = [clean_review(review) for review in args.reviews]

    for review, label, probabilities in zip(args.reviews, pipeline.predict(cleaned), pipeline.predict_proba(cleaned)):
        print(f"{label:<9} {probabilities.max():.0%}  {review[:80]}")


if __name__ == "__main__":
    main()
