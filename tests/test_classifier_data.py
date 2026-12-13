import math

import numpy as np
import pandas as pd

from models.classifier.baseline_multilabel import train_multilabel_baseline
from models.classifier.data import (
    complaint_level_frame,
    merge_component,
    multilabel_scores,
    time_split,
)


def raw_rows() -> pd.DataFrame:
    # Complaint 1 has two component rows with the same text.
    return pd.DataFrame(
        {
            "ODINO": ["1", "1", "2", "3", "4", "5"],
            "CDESCR": [
                "brakes and airbag",
                "brakes and airbag",
                "engine stalls",
                "unknown noise",
                "seat broke",
                None,
            ],
            "COMPONENT": [
                "SERVICE BRAKES, HYDRAULIC",
                "AIR BAGS",
                "ENGINE",
                "UNKNOWN OR OTHER",
                "SEATS",
                "ENGINE",
            ],
            "DATEA": [
                "20200101",
                "20200101",
                "20210101",
                "20220101",
                "20230101",
                "20240101",
            ],
        }
    )


def test_one_row_per_complaint_with_all_labels():
    out = complaint_level_frame(raw_rows(), top_n=3)
    first = out[out["ODINO"] == "1"].iloc[0]

    assert out["ODINO"].is_unique
    assert first["LABELS"] == ["AIR BAGS", "SERVICE BRAKES"]


def test_unknown_only_and_blank_text_are_dropped():
    out = complaint_level_frame(raw_rows(), top_n=10)
    assert set(out["ODINO"]) == {"1", "2", "4"}


def test_unknown_can_be_kept():
    out = complaint_level_frame(raw_rows(), top_n=10, drop_unknown=False)
    assert "3" in set(out["ODINO"])


def test_rare_labels_become_other():
    out = complaint_level_frame(raw_rows(), top_n=2)
    labels = {label for labels in out["LABELS"] for label in labels}
    assert "OTHER" in labels


def test_time_split_puts_newest_in_test():
    frame = pd.DataFrame(
        {
            "ODINO": [str(i) for i in range(10)],
            "FILED": pd.date_range("2020-01-01", periods=10, freq="30D"),
            "CDESCR": ["x"] * 10,
            "LABELS": [["A"]] * 10,
        }
    )
    train, test, cutoff = time_split(frame, test_share=0.2)

    assert len(train) + len(test) == 10
    assert train["FILED"].max() < test["FILED"].min()
    assert (test["FILED"] >= cutoff).all()


def test_multilabel_scores_perfect_and_top3():
    y = np.array([[1, 0, 0], [0, 1, 1]])
    scores = np.array([[0.9, 0.1, 0.1], [0.1, 0.8, 0.7]])
    result = multilabel_scores(y, scores)

    assert result["micro_f1"] == 1.0
    assert result["top1"] == 1.0
    assert result["top3"] == 1.0


def test_multilabel_scores_always_predicts_one_label():
    y = np.array([[0, 1]])
    scores = np.array([[0.1, 0.3]])  # nothing above 0.5
    assert multilabel_scores(y, scores)["micro_f1"] == 1.0


def test_multilabel_baseline_runs_on_small_data():
    texts = [
        "brake pedal soft",
        "brakes fail",
        "air bag light on",
        "airbag did not deploy",
    ] * 10
    labels = [
        ["SERVICE BRAKES"],
        ["SERVICE BRAKES"],
        ["AIR BAGS"],
        ["AIR BAGS", "SERVICE BRAKES"],
    ] * 10
    frame = pd.DataFrame({"CDESCR": texts, "LABELS": labels})
    result = train_multilabel_baseline(frame.iloc[:32], frame.iloc[32:])

    assert 0.0 <= result["micro_f1"] <= 1.0
    assert result["classes"] == ["AIR BAGS", "SERVICE BRAKES"]
    assert set(result["per_label"].index) == {"AIR BAGS", "SERVICE BRAKES"}


def test_best_threshold_prefers_cutoff_that_fits_validation():
    from models.classifier.data import best_threshold

    y = np.array([[1, 0], [0, 1], [1, 1]])
    scores = np.array([[0.3, 0.1], [0.1, 0.3], [0.3, 0.3]])  # true labels score 0.3
    assert best_threshold(y, scores) <= 0.3


def test_validation_split_uses_newest_rows():
    from models.classifier.data import validation_split

    frame = pd.DataFrame(
        {"FILED": pd.date_range("2020-01-01", periods=10, freq="D")[::-1]}
    )
    fit, val = validation_split(frame, share=0.2)
    assert len(val) == 2
    assert fit["FILED"].max() < val["FILED"].min()


def test_baseline_tunes_cutoff_when_dates_exist():
    texts = [
        "brake pedal soft",
        "brakes fail",
        "air bag light on",
        "airbag did not deploy",
    ] * 20
    labels = [["SERVICE BRAKES"], ["SERVICE BRAKES"], ["AIR BAGS"], ["AIR BAGS"]] * 20
    frame = pd.DataFrame(
        {
            "CDESCR": texts,
            "LABELS": labels,
            "FILED": pd.date_range("2020-01-01", periods=80, freq="D"),
        }
    )
    result = train_multilabel_baseline(frame.iloc[:64], frame.iloc[64:])
    assert 0.0 < result["threshold"] < 1.0
    assert set(result["tuned"]) == {"micro_f1", "macro_f1", "top1", "top3"}


def test_merge_component_combines_variants():
    assert merge_component("SERVICE BRAKES, HYDRAULIC") == "SERVICE BRAKES"
    assert merge_component("ENGINE AND ENGINE COOLING") == "ENGINE"
    assert merge_component("FUEL/PROPULSION SYSTEM") == "FUEL SYSTEM"
    assert merge_component("AIR BAGS") == "AIR BAGS"


def test_merge_component_treats_missing_as_none():
    assert merge_component(math.nan) is None
    assert merge_component("  ") is None
