"""Build one training row per complaint, with all of its component labels.

NHTSA's complaint file has one row per complaint *per component*, so the same
complaint text appears several times with different labels. Training on those
rows directly puts identical text in both the training and test sets (leakage)
and gives the model conflicting answers for the same input.

Here each complaint (ODINO) becomes one row with a list of labels, and the
train/test split is by filing date: train on older complaints, test on newer ones.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

OTHER = "OTHER"
UNKNOWN = "UNKNOWN OR OTHER"


def merge_component(label: object) -> object:
    """Merge NHTSA component names that describe the same system.

    "SERVICE BRAKES, HYDRAULIC" -> "SERVICE BRAKES", "ENGINE AND ENGINE COOLING" ->
    "ENGINE", any "FUEL..." -> "FUEL SYSTEM". Returns None for missing labels.
    """
    if not isinstance(label, str) or not label.strip():
        return None
    name = label.strip().upper()
    if name.startswith("SERVICE BRAKES"):
        return "SERVICE BRAKES"
    if name.startswith("ENGINE"):
        return "ENGINE"
    if name.startswith("FUEL"):
        return "FUEL SYSTEM"
    return name


def parse_filing_date(values: pd.Series) -> pd.Series:
    """Parse the YYYYMMDD filing date (DATEA) into dates; bad values become missing."""
    return pd.to_datetime(
        values.astype(str).str.strip(), format="%Y%m%d", errors="coerce"
    )


def complaint_level_frame(
    df: pd.DataFrame, top_n: int = 15, drop_unknown: bool = True
) -> pd.DataFrame:
    """Return one row per complaint with columns ODINO, CDESCR, FILED, LABELS.

    LABELS is a sorted list of merged component names. Labels outside the top_n
    most common become OTHER. With drop_unknown, the 'UNKNOWN OR OTHER' label is
    removed, and complaints that only had that label are dropped.
    """
    out = df[["ODINO", "CDESCR", "COMPONENT", "DATEA"]].dropna(subset=["CDESCR"]).copy()
    out["CDESCR"] = out["CDESCR"].astype(str).str.strip()
    out = out[out["CDESCR"] != ""]
    out["LABEL"] = out["COMPONENT"].map(merge_component)
    out = out.dropna(subset=["LABEL"])
    if drop_unknown:
        out = out[out["LABEL"] != UNKNOWN]

    # Count each label once per complaint when picking the most common ones.
    per_complaint = out.drop_duplicates(["ODINO", "LABEL"])
    top = per_complaint["LABEL"].value_counts().head(top_n).index
    out["LABEL"] = out["LABEL"].where(out["LABEL"].isin(top), OTHER)
    out["FILED"] = parse_filing_date(out["DATEA"])

    out = out.drop_duplicates(["ODINO", "LABEL"]).sort_values(["ODINO", "LABEL"])
    grouped = out.groupby("ODINO", sort=False).agg(
        CDESCR=("CDESCR", "first"),
        FILED=("FILED", "min"),
        LABELS=("LABEL", list),
    )
    return grouped.reset_index()


def time_split(
    frame: pd.DataFrame, test_share: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split by filing date: the newest test_share of complaints become the test set.

    Complaints without a filing date are left out. Returns (train, test, cutoff).
    """
    dated = frame.dropna(subset=["FILED"]).sort_values("FILED")
    cutoff = dated["FILED"].quantile(1 - test_share)
    train = dated[dated["FILED"] < cutoff].reset_index(drop=True)
    test = dated[dated["FILED"] >= cutoff].reset_index(drop=True)
    return train, test, cutoff


def multilabel_scores(
    y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> dict:
    """Score multi-label predictions.

    y_true: 0/1 array (complaints x labels). scores: probabilities, same shape.
    A label is predicted when its score is at least the threshold; every complaint
    gets at least its top-scoring label.

    Returns micro-F1, macro-F1, top1 (the top label is a true label) and
    top3 (at least one true label is among the 3 highest scores).
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    best = scores.argmax(axis=1)
    pred[np.arange(len(pred)), best] = 1

    top3 = np.argsort(-scores, axis=1)[:, :3]
    hit3 = np.take_along_axis(y_true, top3, axis=1).max(axis=1)
    return {
        "micro_f1": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "top1": float(y_true[np.arange(len(y_true)), best].mean()),
        "top3": float(hit3.mean()),
    }


def per_label_f1(
    y_true: np.ndarray, scores: np.ndarray, classes: list[str], threshold: float = 0.5
) -> pd.DataFrame:
    """F1 and support for each label, lowest F1 first."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    pred[np.arange(len(pred)), scores.argmax(axis=1)] = 1
    f1 = f1_score(y_true, pred, average=None, zero_division=0)
    table = pd.DataFrame({"f1": f1, "support": y_true.sum(axis=0)}, index=classes)
    return table.sort_values("f1").round(3)


def validation_split(
    train: pd.DataFrame, share: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the newest share of the (date-sorted) training rows for validation."""
    train = train.sort_values("FILED").reset_index(drop=True)
    cut = int(len(train) * (1 - share))
    return train.iloc[:cut], train.iloc[cut:]


def best_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    grid: tuple[float, ...] = tuple(round(0.1 + 0.05 * i, 2) for i in range(17)),
) -> float:
    """Pick the cutoff that gives the highest micro-F1 on validation data.

    Tune it on validation, never on the test set, then apply it to the test set.
    """
    results = {
        t: multilabel_scores(y_true, scores, threshold=t)["micro_f1"] for t in grid
    }
    return max(results, key=results.get)
