import numpy as np
import pandas as pd

from models.early_warning.explain import add_reasons, explain, reason_text


def test_reason_text_quotes_the_value():
    row = {"MAKE": "FORD", "COMP": "POWER TRAIN"}
    assert reason_text("c3", 41, row) == "41 complaints in 3 mo"
    assert reason_text("c1", 1, row) == "1 complaint last month"
    assert reason_text("months_since_recall", 3, row) == "recalled 3 mo ago"
    assert reason_text("months_since_recall", 0, row) == "recalled this month"
    assert reason_text("months_since_recall", np.nan, row) == "no recall on record"
    assert (
        reason_text("make_comp_inv_open", 1, row)
        == "1 open probe into FORD power train"
    )
    assert reason_text("not_a_feature", 2.5, row) == "not_a_feature = 2.5"


class FakeBooster:
    """Contributions = feature values; the last column is the bias."""

    def predict(self, X, pred_contrib=False):
        values = X.to_numpy(dtype=float)
        return np.hstack([values, np.zeros((len(values), 1))])


def test_explain_keeps_the_largest_positive_contributions():
    rows = pd.DataFrame(
        {"c1": [5.0, -1.0], "c3": [1.0, -2.0], "c12": [3.0, -3.0], "kw_stall3": [4.0, 0.5],
         "MAKE": ["MK", "MK"], "COMP": ["ENGINE", "ENGINE"]}
    )  # fmt: skip
    features = ["c1", "c3", "c12", "kw_stall3"]
    first, second = explain(FakeBooster(), rows, features, top=3)
    assert [r["feature"] for r in first] == ["c1", "kw_stall3", "c12"]
    assert [r["feature"] for r in second] == ["kw_stall3"]  # negatives are not reasons


def test_add_reasons_uses_each_lists_model():
    alerts = pd.DataFrame(
        {
            "LIST": ["A", "B"],
            "SID": [1, 2],
            "MAKE": ["MK", "MK"],
            "COMP": ["ENGINE"] * 2,
        }
    )
    latest = pd.DataFrame({"SID": [1, 2], "c1": [3.0, 0.0], "c3": [0.0, 9.0]})
    out = add_reasons(alerts, latest, (FakeBooster(), ["c1"]), (FakeBooster(), ["c3"]))
    assert out["WHY"].tolist() == [
        "3 complaints last month",
        "9 complaints in 3 mo",
    ]
