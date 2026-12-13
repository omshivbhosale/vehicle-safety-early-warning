"""Multi-label TF-IDF + logistic regression baseline on complaint-level data.

Each complaint can have several component labels, so one logistic regression is
trained per label (one-vs-rest). Use the train/test frames from
models.classifier.data (split by filing date).
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from models.classifier.data import (
    best_threshold,
    multilabel_scores,
    per_label_f1,
    validation_split,
)


def train_multilabel_baseline(
    train: pd.DataFrame, test: pd.DataFrame, sample: int | None = None, seed: int = 42
) -> dict:
    """Fit on train (optionally a random sample of it) and score on test.

    Both frames need CDESCR and LABELS columns.
    """
    if sample is not None and sample < len(train):
        train = train.sample(n=sample, random_state=seed)
    # The newest 10% of training rows are used only to pick the cutoff.
    val = None
    if "FILED" in train.columns:
        train, val = validation_split(train)

    binarizer = MultiLabelBinarizer()
    y_train = binarizer.fit_transform(train["LABELS"])
    classes = list(binarizer.classes_)

    # Labels never seen in training are ignored in the test set.
    def to_matrix(frame: pd.DataFrame) -> np.ndarray:
        kept = frame["LABELS"].map(lambda labels: [x for x in labels if x in classes])
        return MultiLabelBinarizer(classes=classes).fit_transform(kept)

    y_test = to_matrix(test)

    vectorizer = TfidfVectorizer(
        min_df=5, ngram_range=(1, 2), max_features=200_000, sublinear_tf=True
    )
    x_train = vectorizer.fit_transform(train["CDESCR"])
    x_test = vectorizer.transform(test["CDESCR"])

    model = OneVsRestClassifier(
        LogisticRegression(max_iter=1000, class_weight="balanced"), n_jobs=-1
    )
    model.fit(x_train, y_train)
    scores = model.predict_proba(x_test)

    threshold = 0.5
    if val is not None and len(val):
        val_scores = model.predict_proba(vectorizer.transform(val["CDESCR"]))
        threshold = best_threshold(to_matrix(val), val_scores)

    result = multilabel_scores(y_test, scores)
    result["threshold"] = threshold
    result["tuned"] = multilabel_scores(y_test, scores, threshold=threshold)
    result.update(
        {
            "train_rows": len(train),
            "test_rows": len(test),
            "classes": classes,
            "per_label": per_label_f1(y_test, scores, classes, threshold=threshold),
            "vectorizer": vectorizer,
            "model": model,
        }
    )
    return result


def labels_per_complaint(frame: pd.DataFrame) -> float:
    """Average number of labels per complaint (useful for the README)."""
    return float(np.mean(frame["LABELS"].map(len)))
