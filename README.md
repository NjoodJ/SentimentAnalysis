<p align="center"><img src="assets/banner.png" width="100%"></p>

# Sentiment Analysis on IMDB Movie Reviews

Classifying 50,000 IMDB movie reviews as positive or negative, with two models side by side: an LSTM trained from scratch, and a TF-IDF + logistic regression baseline.

---

## Overview

| Model | File | Idea |
|-------|------|------|
| LSTM | `SentimentAnalysis.ipynb` | Word embeddings (32-d) → LSTM (50 units) → sigmoid |
| TF-IDF + Logistic Regression | `train_baseline.py` | Word and two-word phrase weights → linear classifier |

A strong linear baseline answers the first question any reviewer asks of a deep model: *is the extra complexity buying anything?* On IMDB, TF-IDF with bigrams is known to be hard to beat without pretrained models, and its weights show exactly which words drive each prediction.

---

## Pipeline

```mermaid
flowchart LR
    A[IMDB 50K reviews] --> B[drop duplicates<br/>strip HTML]
    B --> L[Keras Tokenizer · pad 200] --> M[Embedding 32 → LSTM 50 → sigmoid]
    B --> T[TF-IDF 1–2 grams<br/>100K features] --> R[Logistic Regression]
    M --> E[validation accuracy]
    R --> E2[test accuracy · macro F1<br/>top words per class]
    style R fill:#6a3fb5,color:#fff
```

---

## Project Structure

```
SentimentAnalysis/
│
├── train_baseline.py
├── predict.py
├── text_utils.py
├── config.py
├── SentimentAnalysis.ipynb
├── requirements.txt
├── README.md
│
└── data/
    └── IMDB Dataset.csv   (download, not stored in the repo)
```

---

## Data

**IMDB Dataset of 50K Movie Reviews** (Kaggle): columns `review` and `sentiment` (`positive` / `negative`), 25,000 of each. Download `IMDB Dataset.csv` into `data/`.

Cleaning in `train_baseline.py`: drop duplicate reviews, remove HTML tags such as `<br />`, lowercase.

---

## Results

### LSTM (from the notebook run)

| Setting | Value |
|---------|-------|
| Vocabulary | 5,000 most frequent words |
| Sequence length | 200 tokens (padded / truncated) |
| Parameters | 3,992,747 |
| Validation split | 20% |

| Epoch | Train accuracy | Validation accuracy | Validation loss |
|-------|----------------|---------------------|-----------------|
| 2 | 0.880 | **0.885** | 0.274 |
| 3 | 0.894 | 0.880 | 0.315 |
| 5 | 0.904 | 0.884 | 0.303 |

Validation loss was lowest at epoch 2 and rose afterwards, while training accuracy kept climbing: the model starts to overfit after two epochs.

### TF-IDF + Logistic Regression

| Setting | Value |
|---------|-------|
| Features | Unigrams + bigrams, min document frequency 2, up to 100,000 features, sublinear TF |
| Split | 80 / 20 stratified, `random_state=42` |

Run `python train_baseline.py` to fill in the test accuracy and macro F1; results are saved to `results/baseline_results.json`, together with the 15 words that push most strongly towards each class.

---

## Installation & Running

```bash
conda create -n imdb-sentiment python=3.11 -y
conda activate imdb-sentiment

pip install -r requirements.txt

python train_baseline.py
```

---

## CLI Runner

```bash
python predict.py "We had fun at the beginning of the movie, but when the hero was killed it became naive."

python predict.py "Brilliant acting and a moving story." "Two hours I will never get back."
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Deep model | TensorFlow / Keras LSTM |
| Baseline | scikit-learn `TfidfVectorizer` + `LogisticRegression` |
| Data | pandas |

---

## References

- Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011 (the IMDB dataset)
