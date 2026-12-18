"""Why each alert was raised: the top reasons behind its score.

LightGBM's built-in SHAP values (``pred_contrib=True``) split every score into one
contribution per feature, in log-odds, which add up exactly to the model's output.
The largest positive contributions become short plain-language reasons that quote
the feature's actual value, for example "33 mention stalling (3 mo)".

    python -m models.early_warning.explain

adds the reasons to data/results/current_alerts.json using the saved models in
data/models/early_warning/ (run_recall adds them automatically when it trains).
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

TOP_REASONS = 3


def _n(value: float) -> str:
    return f"{round(value):,}"


def _plural(value: float, one: str, many: str) -> str:
    return f"{_n(value)} {one if round(value) == 1 else many}"


def _pct(value: float) -> str:
    return f"{value:.0%}"


def _months_ago(value: float, what: str, never: str) -> str:
    if value is None or math.isnan(value):
        return never
    if round(value) == 0:
        return f"{what} this month"
    return f"{what} {_n(value)} mo ago"


# feature -> function(value, alert row) -> reason text. Kept short so three fit on
# one line of the dashboard table; "3 mo" = the last 3 months.
REASON_TEXT = {
    "c1": lambda v, r: f"{_plural(v, 'complaint', 'complaints')} last month",
    "c3": lambda v, r: f"{_plural(v, 'complaint', 'complaints')} in 3 mo",
    "c12": lambda v, r: f"{_plural(v, 'complaint', 'complaints')} in 12 mo",
    "growth": lambda v, r: f"complaint rate {v:.1f}x usual",
    "zscore": lambda v, r: f"last month {v:+.1f} SD vs usual",
    "crash3": lambda v, r: f"{_plural(v, 'crash', 'crashes')} in 3 mo",
    "fire3": lambda v, r: f"{_plural(v, 'fire', 'fires')} in 3 mo",
    "injured3": lambda v, r: f"{_plural(v, 'injury report', 'injury reports')} in 3 mo",
    "severe_share3": lambda v, r: f"{_pct(v)} with crash, fire or injury",
    "age3": lambda v, r: f"vehicles ~{v:.1f} yrs old",
    "cum": lambda v, r: f"{_plural(v, 'complaint', 'complaints')} since 2010",
    "months_active": lambda v, r: f"{_plural(v, 'month', 'months')} of complaints",
    "make_growth": lambda v, r: f"all {r['MAKE']} complaints {v:.1f}x usual",
    "comp_growth": lambda v, r: (
        f"{r['COMP'].lower()} complaints (all makes) {v:.1f}x usual"
    ),
    "share_of_make3": lambda v, r: f"{_pct(v)} of {r['MAKE']} complaints (3 mo)",
    "prior_recalls": lambda v, r: f"{_plural(v, 'past recall', 'past recalls')}",
    "months_since_recall": lambda v, r: _months_ago(
        v, "recalled", "no recall on record"
    ),
    "kw_fire3": lambda v, r: f"{_n(v)} mention fire/smoke (3 mo)",
    "kw_stall3": lambda v, r: f"{_n(v)} mention stalling (3 mo)",
    "kw_no_deploy3": lambda v, r: f"{_n(v)} say airbag did not deploy (3 mo)",
    "kw_steering3": lambda v, r: f"{_n(v)} mention steering loss (3 mo)",
    "kw_accel3": lambda v, r: f"{_n(v)} mention sudden acceleration (3 mo)",
    "kw_known3": lambda v, r: f"{_n(v)} cite a TSB/known issue (3 mo)",
    "text_severe_share3": lambda v, r: f"{_pct(v)} describe a serious failure",
    "inv_open": lambda v, r: _plural(v, "open NHTSA probe", "open NHTSA probes"),
    "inv_opened6": lambda v, r: (
        f"{_plural(v, 'NHTSA probe', 'NHTSA probes')} opened in 6 mo"
    ),
    "months_since_inv": lambda v, r: _months_ago(
        v, "NHTSA probe opened", "no NHTSA probe on record"
    ),
    "make_comp_inv_open": lambda v, r: (
        f"{_plural(v, 'open probe', 'open probes')} into {r['MAKE']} {r['COMP'].lower()}"
    ),
    "peer_make_comp12": lambda v, r: (
        f"{_plural(v, 'recall', 'recalls')} on other {r['MAKE']} {r['COMP'].lower()} (12 mo)"
    ),
    "peer_model12": lambda v, r: (
        f"{_plural(v, 'recall', 'recalls')} on other {r['MODEL']} parts (12 mo)"
    ),
    "peer_make12": lambda v, r: (
        f"{_plural(v, 'recall', 'recalls')} on other {r['MAKE']} vehicles and parts (12 mo)"
    ),
    "peer_comp12": lambda v, r: (
        f"{_plural(v, 'recall', 'recalls')} for {r['COMP'].lower()}, all makes (12 mo)"
    ),
}


def reason_text(feature: str, value: float, row: dict) -> str:
    """One feature value as a short sentence; falls back to 'feature = value'."""
    to_text = REASON_TEXT.get(feature)
    if to_text is None:
        return f"{feature} = {value:.3g}"
    return to_text(float(value), row)


def explain(
    booster, rows: pd.DataFrame, features: list[str], top: int = TOP_REASONS
) -> list[list[dict]]:
    """Top positive SHAP contributions for each row, as reason dicts.

    booster: a lightgbm.Booster (or LGBMClassifier.booster_).
    rows: must contain the model's features plus MAKE and COMP.
    Each reason: {"feature", "value", "impact" (log-odds), "text"}.
    """
    if rows.empty:
        return []
    contrib = booster.predict(rows[features], pred_contrib=True)[:, :-1]
    reasons = []
    for i, row in enumerate(rows.to_dict(orient="records")):
        order = np.argsort(-contrib[i])
        picked = [j for j in order[:top] if contrib[i, j] >= 0.0005]
        reasons.append(
            [
                {
                    "feature": features[j],
                    "value": None
                    if pd.isna(row[features[j]])
                    else float(row[features[j]]),
                    "impact": round(float(contrib[i, j]), 3),
                    "text": reason_text(features[j], row[features[j]], row),
                }
                for j in picked
            ]
        )
    return reasons


def add_reasons(
    alerts: pd.DataFrame,
    latest: pd.DataFrame,
    list_a: tuple,
    list_b: tuple,
) -> pd.DataFrame:
    """Add REASONS (list of reason dicts) and WHY (one line) to the alerts.

    latest: panel rows of the alert month, with SID and every model feature
        (its own MAKE/COMP columns are ignored; the alerts' are used).
    list_a / list_b: (booster, features) for the follow-up and new-problem models.
    """
    alerts = alerts.copy()
    context = ["SID", "LIST", "MAKE", "COMP"]
    features = latest.drop(columns=[c for c in context[1:] if c in latest.columns])
    rows = alerts[context].merge(features, on="SID", how="left")
    reasons: list = [None] * len(alerts)
    for code, (booster, features) in (("A", list_a), ("B", list_b)):
        mask = (rows["LIST"] == code).to_numpy()
        found = explain(booster, rows[mask], features)
        for position, item in zip(np.flatnonzero(mask), found):
            reasons[position] = item
    alerts["REASONS"] = [r or [] for r in reasons]
    alerts["WHY"] = [" · ".join(x["text"] for x in r) for r in alerts["REASONS"]]
    return alerts


def load_models(model_dir: Path) -> tuple[tuple, tuple]:
    """The saved list A and list B boosters with their feature lists."""
    import lightgbm as lgb

    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text())
    a = lgb.Booster(model_file=str(model_dir / "list_a_model.txt"))
    b = lgb.Booster(model_file=str(model_dir / "list_b_model.txt"))
    return (a, manifest["list_a_features"]), (b, manifest["list_b_features"])


def explain_saved_alerts(
    alerts_path: Path, panel_path: Path, model_dir: Path
) -> pd.DataFrame:
    """Add reasons to an existing current_alerts.json in place, using the saved models."""
    data = json.loads(Path(alerts_path).read_text())
    alerts = pd.DataFrame(data["alerts"])
    list_a, list_b = load_models(model_dir)
    needed = sorted(set(list_a[1]) | set(list_b[1]) | {"SID", "MONTH", "MAKE", "COMP"})
    panel = pd.read_parquet(panel_path, columns=needed)
    latest = panel[panel["MONTH"] == pd.Timestamp(data["month"])]
    alerts = alerts.drop(columns=["REASONS", "WHY"], errors="ignore")
    alerts = add_reasons(alerts, latest, list_a, list_b)
    data["alerts"] = alerts.to_dict(orient="records")
    Path(alerts_path).write_text(json.dumps(data, indent=2, default=str))
    return alerts


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[2]
    done = explain_saved_alerts(
        ROOT / "data" / "results" / "current_alerts.json",
        ROOT / "data" / "processed" / "recall_panel.parquet",
        ROOT / "data" / "models" / "early_warning",
    )
    for row in done.groupby("LIST").head(5).itertuples():
        print(f"{row.LIST}{row.RANK:>3} {row.MAKE} {row.MODEL} {row.COMP}: {row.WHY}")
