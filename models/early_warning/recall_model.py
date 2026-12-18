"""Recall early-warning model: which vehicle components will be recalled soon?

Each row of the panel is one series (make, model, component) in one month.
The label is 1 when NHTSA receives a recall report for that series in the next
HORIZON months. Features use only complaints *filed* up to the end of that month
(the filing date, not the failure date, so nothing is used before it was known)
and recalls received up to that month.

The model is checked with a yearly backtest: train on everything whose label
window ends before 1 January of a year, then score that year month by month.
Each month the top K series by score become "alerts". A recall counts as caught
when its series was alerted in at least one of the HORIZON months before it.
A recall is a "new problem" when its series had no recall in the previous
NEW_PROBLEM_GAP months; those are reported separately.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from models.classifier.data import merge_component, parse_filing_date
from models.early_warning.explain import add_reasons
from pipelines.normalize import normalize_make

KEY = ["MAKE", "MODEL", "COMP"]
HORIZON = 6
MIN_COMPLAINTS = 30
START = "2010-01-01"
NEW_PROBLEM_GAP = 24

# Phrases in the complaint text that point to a serious defect. Each group becomes
# a monthly count of complaints that mention it (case-insensitive regex).
TEXT_SIGNALS = {
    "kw_fire": r"\bfire\b|smoke|burn|melt|flame",
    "kw_stall": r"stall|loss of power|lost power|lose power|shuts? (?:off|down)",
    "kw_no_deploy": r"(?:did ?n[o']?t|failed to|not) deploy",
    "kw_steering": r"(?:loss|lost) (?:of )?steering|steering (?:lock|failure)",
    "kw_accel": r"(?:sudden(?:ly)?|unintended|unexpected(?:ly)?) accelerat|surg(?:e|ed|ing)",
    "kw_known": r"\btsb\b|service bulletin|known (?:issue|problem|defect)|common problem",
}
TEXT_FEATURES = [f"{name}3" for name in TEXT_SIGNALS] + ["text_severe_share3"]
RECALL_FEATURES = ["prior_recalls", "months_since_recall"]
# From NHTSA defect investigations: only what was public at the time
# (when an investigation opened and whether it was still open), never its outcome.
INV_FEATURES = ["inv_open", "inv_opened6", "months_since_inv", "make_comp_inv_open"]
# Recalls in the last 12 months on OTHER series that share the make and component,
# the model, the make, or the component. Sister vehicles often share the faulty part.
# Used by list B only. They say nothing about the series' own recall history.
PEER_FEATURES = [
    "peer_make_comp12",
    "peer_model12",
    "peer_make12",
    "peer_comp12",
]
PEER_KEYS = [["MAKE", "COMP"], ["MAKE", "MODEL"], ["MAKE"], ["COMP"]]


def complaint_features(features: list[str]) -> list[str]:
    """Features built from complaints alone: no recall history, no investigations.

    Used by the complaints-only model and, with PEER_FEATURES added, by list B (new
    problems). Investigations are left out because they are matched to series by top-level component only, so
    an unrelated probe (for example EV pedestrian alert sounds) can count as an open
    investigation on a vehicle's whole electrical system.
    """
    return [f for f in features if f not in RECALL_FEATURES + INV_FEATURES]


FEATURES = [
    "c1",
    "c3",
    "c12",
    "growth",
    "zscore",
    "crash3",
    "fire3",
    "injured3",
    "severe_share3",
    "age3",
    "cum",
    "months_active",
    "make_growth",
    "comp_growth",
    "share_of_make3",
    "prior_recalls",
    "months_since_recall",
]

METHODS = [
    "model",
    "model_complaints_only",
    "rule_volume",
    "rule_growth",
    "two_list",
    "two_list_before",
    "two_list_rule_b",
]
# Share of the monthly alerts reserved for "quiet" series (no recall in the gap).
NEW_SHARE = 0.5
# An alert needs at least this many complaints in the last 3 months, so a series is
# never flagged on recall history alone (nothing new for an investigator to read).
MIN_RECENT_COMPLAINTS = 3
# List B flags a series once, then not again for this many months, so every month's
# slots go to vehicles a reviewer has not just looked at. An alert counts for the
# next HORIZON months, so repeating it sooner would only use up a slot.
REPEAT_GAP = HORIZON - 1


def _month(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("M").dt.to_timestamp()


def months_between(later: pd.Series, earlier: pd.Series) -> pd.Series:
    """Whole months from earlier to later (both month-start dates)."""
    years = later.dt.year - earlier.dt.year
    return years * 12 + (later.dt.month - earlier.dt.month)


def complaint_months(complaints: pd.DataFrame, start: str = START) -> pd.DataFrame:
    """Count complaints per make, model, component and filing month.

    Expects the cleaned complaints (MAKE, MODEL, YEAR, COMPONENT, DATEA, CRASH,
    FIRE, INJURED, ODINO). Also sums crash, fire and injury complaints and the
    vehicle age at filing. When CDESCR (the complaint text) is present, also
    counts complaints that mention each group in TEXT_SIGNALS.
    """
    columns = ["ODINO", "MAKE", "MODEL", "YEAR", "COMPONENT", "DATEA"]
    columns += ["CRASH", "FIRE", "INJURED"]
    with_text = "CDESCR" in complaints.columns
    d = complaints[columns + (["CDESCR"] if with_text else [])].copy()
    d["FILED"] = parse_filing_date(d["DATEA"])
    d["COMP"] = d["COMPONENT"].map(merge_component)
    d = d.dropna(subset=["FILED", "MAKE", "MODEL", "COMP"])
    d = d[d["FILED"] >= pd.Timestamp(start)]
    d["MONTH"] = _month(d["FILED"])
    d["CRASH"] = (d["CRASH"].astype(str).str.strip() == "Y").astype(int)
    d["FIRE"] = (d["FIRE"].astype(str).str.strip() == "Y").astype(int)
    injured = pd.to_numeric(d["INJURED"], errors="coerce").fillna(0)
    d["INJURED"] = (injured > 0).astype(int)
    age = d["FILED"].dt.year - pd.to_numeric(d["YEAR"], errors="coerce")
    d["AGE"] = age.where(age.between(-1, 40))

    sums = {
        "COMPLAINTS": ("ODINO", "size"),
        "CRASH": ("CRASH", "sum"),
        "FIRE": ("FIRE", "sum"),
        "INJURED": ("INJURED", "sum"),
        "AGE_SUM": ("AGE", "sum"),
        "AGE_N": ("AGE", "count"),
    }
    if with_text:
        text = d["CDESCR"].fillna("").astype(str).str.lower()
        names = list(TEXT_SIGNALS)
        for name in names:
            d[name] = text.str.contains(TEXT_SIGNALS[name], regex=True).astype(int)
        d["kw_any"] = d[names].max(axis=1)
        sums.update({name: (name, "sum") for name in names + ["kw_any"]})
    return d.groupby(KEY + ["MONTH"], as_index=False).agg(**sums)


def recall_events(recalls: pd.DataFrame) -> pd.DataFrame:
    """One row per vehicle recall campaign and make/model/component.

    Uses the date NHTSA received the defect report (RCDATE) as the recall date.
    """
    r = recalls[recalls["RCLTYPECD"].astype(str).str.strip() == "V"].copy()
    r["MAKE"] = r["MAKETXT"].map(normalize_make)
    r["MODEL"] = r["MODELTXT"].astype(str).str.strip().str.upper()
    top = r["COMPNAME"].astype(str).str.split(":").str[0].str.strip()
    r["COMP"] = top.map(merge_component)
    r["DATE"] = parse_filing_date(r["RCDATE"])
    r = r.dropna(subset=KEY + ["DATE"]).drop_duplicates(["CAMPNO"] + KEY)
    r["MONTH"] = _month(r["DATE"])
    return r[KEY + ["MONTH", "DATE", "CAMPNO"]].reset_index(drop=True)


def _group_totals(
    monthly: pd.DataFrame, by: str, months: pd.DatetimeIndex
) -> pd.DataFrame:
    """3- and 12-month complaint totals for every value of `by` (MAKE or COMP)."""
    wide = (
        monthly.groupby([by, "MONTH"])["COMPLAINTS"]
        .sum()
        .unstack(fill_value=0)
        .reindex(columns=months, fill_value=0)
    )
    name = by.lower()
    c3 = wide.T.rolling(3, min_periods=1).sum().T.stack().rename(f"{name}_c3")
    c12 = wide.T.rolling(12, min_periods=1).sum().T.stack().rename(f"{name}_c12")
    out = pd.concat([c3, c12], axis=1).reset_index()
    return out.rename(columns={out.columns[1]: "MONTH"})


def investigation_events(investigations: pd.DataFrame) -> pd.DataFrame:
    """One row per investigation and make/model/component, with open and close months.

    The CAMPNO column (the recall an investigation led to) is deliberately dropped:
    it is only known after the fact.
    """
    inv = investigations.copy()
    inv["MAKE"] = inv["MAKE"].map(normalize_make)
    inv["MODEL"] = inv["MODEL"].astype(str).str.strip().str.upper()
    top = inv["COMPNAME"].astype(str).str.split(":").str[0].str.strip()
    inv["COMP"] = top.map(merge_component)
    inv["OPEN_MONTH"] = _month(parse_filing_date(inv["ODATE"]))
    inv["CLOSE_MONTH"] = _month(parse_filing_date(inv["CDATE"]))
    inv = inv.dropna(subset=KEY + ["OPEN_MONTH"])
    inv = inv.drop_duplicates(["ACTION_NUMBER"] + KEY)
    return inv[KEY + ["ACTION_NUMBER", "OPEN_MONTH", "CLOSE_MONTH"]].reset_index(
        drop=True
    )


def _open_counts(
    inv: pd.DataFrame, keys: list[str], months: pd.DatetimeIndex
) -> pd.DataFrame:
    """Investigations open in each month (opened on or before it, not closed before it).

    Returns long format: keys + MONTH + OPEN + OPENED (opened that month).
    Investigations opened before the first month count from the first month.
    """
    first, last = months[0], months[-1]
    opened = inv.assign(MONTH=inv["OPEN_MONTH"].clip(lower=first))
    after_close = inv["CLOSE_MONTH"] + pd.DateOffset(months=1)
    closed = inv.assign(MONTH=after_close.clip(lower=first)).dropna(subset=["MONTH"])
    opened = opened[opened["MONTH"] <= last]
    closed = closed[closed["MONTH"] <= last]
    delta = pd.concat(
        [opened[keys + ["MONTH"]].assign(D=1), closed[keys + ["MONTH"]].assign(D=-1)]
    )
    wide = delta.pivot_table(index=keys, columns="MONTH", values="D", aggfunc="sum")
    wide = wide.reindex(columns=months, fill_value=0).fillna(0)
    wide.columns.name = "MONTH"
    open_now = wide.cumsum(axis=1).stack().rename("OPEN").reset_index()
    new = opened.groupby(keys + ["MONTH"]).size().rename("OPENED").reset_index()
    out = open_now.merge(new, on=keys + ["MONTH"], how="left")
    return out.fillna({"OPENED": 0})


def build_panel(
    monthly: pd.DataFrame,
    events: pd.DataFrame,
    min_complaints: int = MIN_COMPLAINTS,
    horizon: int = HORIZON,
    end: pd.Timestamp | None = None,
    investigations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the month-by-series table with features and the recall label.

    investigations: optional output of investigation_events, for INV_FEATURES.

    Series with fewer than min_complaints complaints in total are left out.
    Each kept series has one row for every month from its first complaint to `end`.
    LABEL is missing for the last `horizon` months, where the future is not known.
    """
    end = pd.Timestamp(end) if end is not None else monthly["MONTH"].max()
    months = pd.date_range(monthly["MONTH"].min(), end, freq="MS")

    totals = monthly.groupby(KEY)["COMPLAINTS"].sum()
    keep = totals[totals >= min_complaints].index.to_frame(index=False)
    series = monthly.merge(keep, on=KEY)
    first = series.groupby(KEY, as_index=False)["MONTH"].min()
    first = first.rename(columns={"MONTH": "FIRST"})

    grid = first.merge(pd.DataFrame({"MONTH": months}), how="cross")
    grid = grid[grid["MONTH"] >= grid["FIRST"]].drop(columns="FIRST")
    panel = grid.merge(series, on=KEY + ["MONTH"], how="left")
    text_cols = [c for c in [*TEXT_SIGNALS, "kw_any"] if c in panel.columns]
    counts = ["COMPLAINTS", "CRASH", "FIRE", "INJURED", "AGE_SUM", "AGE_N"]
    counts += text_cols
    panel[counts] = panel[counts].fillna(0)

    rcl = events.groupby(KEY + ["MONTH"]).size().rename("RECALLS").reset_index()
    panel = panel.merge(rcl, on=KEY + ["MONTH"], how="left")
    panel["RECALLS"] = panel["RECALLS"].fillna(0)

    panel = panel.sort_values(KEY + ["MONTH"]).reset_index(drop=True)
    panel["SID"] = panel.groupby(KEY, sort=False).ngroup()
    sid = panel["SID"]

    def rolling_sum(col: str, window: int) -> pd.Series:
        total = panel.groupby("SID")[col].cumsum()
        return total - total.groupby(sid).shift(window).fillna(0)

    def rolling_stat(values: pd.Series, stat: str) -> pd.Series:
        return values.groupby(sid).transform(
            lambda s: getattr(s.rolling(12, min_periods=3), stat)()
        )

    panel["c1"] = panel["COMPLAINTS"]
    panel["c3"] = rolling_sum("COMPLAINTS", 3)
    panel["c12"] = rolling_sum("COMPLAINTS", 12)
    panel["growth"] = (panel["c3"] / 3 + 0.5) / (panel["c12"] / 12 + 0.5)
    prev = panel.groupby("SID")["COMPLAINTS"].shift(1)
    mean12 = rolling_stat(prev, "mean")
    std12 = rolling_stat(prev, "std")
    panel["zscore"] = (panel["c1"] - mean12) / (std12.fillna(0) + 1)
    panel["crash3"] = rolling_sum("CRASH", 3)
    panel["fire3"] = rolling_sum("FIRE", 3)
    panel["injured3"] = rolling_sum("INJURED", 3)
    severe = panel["crash3"] + panel["fire3"] + panel["injured3"]
    panel["severe_share3"] = severe / (panel["c3"] + 1)
    age_n = rolling_sum("AGE_N", 3)
    panel["age3"] = (rolling_sum("AGE_SUM", 3) / age_n).where(age_n > 0)
    for name in text_cols:
        if name != "kw_any":
            panel[f"{name}3"] = rolling_sum(name, 3)
    if "kw_any" in text_cols:
        panel["text_severe_share3"] = rolling_sum("kw_any", 3) / (panel["c3"] + 1)
    panel["cum"] = panel.groupby("SID")["COMPLAINTS"].cumsum()
    panel["months_active"] = panel.groupby("SID").cumcount()

    for by in ("MAKE", "COMP"):
        totals_by = _group_totals(monthly, by, months)
        panel = panel.merge(totals_by, on=[by, "MONTH"], how="left")
        name = by.lower()
        recent = panel[f"{name}_c3"] / 3 + 0.5
        usual = panel[f"{name}_c12"] / 12 + 0.5
        panel[f"{name}_growth"] = recent / usual
    panel["share_of_make3"] = panel["c3"] / (panel["make_c3"] + 1)

    if investigations is not None and len(investigations):
        series_inv = _open_counts(investigations, KEY, months)
        panel = panel.merge(series_inv, on=KEY + ["MONTH"], how="left")
        panel[["OPEN", "OPENED"]] = panel[["OPEN", "OPENED"]].fillna(0)
        panel["inv_open"] = panel["OPEN"]
        panel["OPENED_INV"] = panel["OPENED"]
        panel["inv_opened6"] = rolling_sum("OPENED_INV", 6)
        opened_month = panel["MONTH"].where(panel["OPENED_INV"] > 0)
        last_open = opened_month.groupby(sid).ffill()
        since = months_between(panel["MONTH"], last_open).astype(float)
        panel["months_since_inv"] = since
        make_comp = _open_counts(investigations, ["MAKE", "COMP"], months)
        make_comp = make_comp.rename(columns={"OPEN": "make_comp_inv_open"})
        panel = panel.drop(columns=["OPEN", "OPENED"]).merge(
            make_comp[["MAKE", "COMP", "MONTH", "make_comp_inv_open"]],
            on=["MAKE", "COMP", "MONTH"],
            how="left",
        )
        panel["make_comp_inv_open"] = panel["make_comp_inv_open"].fillna(0)

    # Recall history known by the end of each month.
    panel["prior_recalls"] = panel.groupby("SID")["RECALLS"].cumsum()
    recall_month = panel["MONTH"].where(panel["RECALLS"] > 0)
    last = recall_month.groupby(sid).ffill()
    panel["months_since_recall"] = months_between(panel["MONTH"], last).astype(float)
    # A recall is a "new problem" when the series had no recall in the gap before it.
    previous = last.groupby(sid).shift(1)
    gap = months_between(panel["MONTH"], previous)
    no_recent = previous.isna() | (gap > NEW_PROBLEM_GAP)
    panel["NEW_PROBLEM"] = (panel["RECALLS"] > 0) & no_recent

    # Label: any recall received in months t+1 .. t+horizon.
    total = panel.groupby("SID")["RECALLS"].cumsum()
    future = total.groupby(sid).shift(-horizon) - total
    panel["FUTURE_RECALLS"] = future
    panel["LABEL"] = (future > 0).astype(float).where(future.notna())
    unknown = panel["MONTH"] > end - pd.DateOffset(months=horizon)
    panel.loc[unknown, "LABEL"] = np.nan
    panel = add_peer_recalls(panel)
    return panel.sort_values(["SID", "MONTH"]).reset_index(drop=True)


def add_peer_recalls(panel: pd.DataFrame) -> pd.DataFrame:
    """Add PEER_FEATURES: recalls on other series in the last 12 months.

    Counts recalls received up to the end of each month, minus the series' own.
    """
    panel = panel.copy()
    total = panel.groupby("SID")["RECALLS"].cumsum()
    own = total - total.groupby(panel["SID"]).shift(12).fillna(0)
    for name, keys in zip(PEER_FEATURES, PEER_KEYS):
        wide = panel.groupby(keys + ["MONTH"])["RECALLS"].sum().unstack(fill_value=0)
        last12 = wide.T.rolling(12, min_periods=1).sum().T.stack().rename(name)
        panel = panel.merge(last12.reset_index(), on=keys + ["MONTH"], how="left")
        panel[name] = panel[name].to_numpy() - own.to_numpy()
    return panel


def new_problem_alerts(
    scored: pd.DataFrame,
    score: str,
    k: int,
    gap: int = REPEAT_GAP,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The k highest-scored series each month that were not alerted in the last `gap` months.

    history: earlier alerts (SID, MONTH) to count as already reviewed.
    """
    last: dict[int, pd.Period] = {}
    if history is not None:
        for sid, month in zip(history["SID"], history["MONTH"]):
            period = pd.Timestamp(month).to_period("M")
            last[sid] = max(period, last.get(sid, period))
    picked = []
    ranked = scored.sort_values(["MONTH", score], ascending=[True, False])
    for month, rows in ranked.groupby("MONTH", sort=True):
        now = month.to_period("M")
        fresh = [s not in last or (now - last[s]).n > gap for s in rows["SID"]]
        chosen = rows[fresh].head(k)
        last.update({sid: now for sid in chosen["SID"]})
        picked.append(chosen)
    return pd.concat(picked) if picked else ranked


def top_k_alerts(scored: pd.DataFrame, score: str, k: int) -> pd.DataFrame:
    """The k highest-scored series in each month."""
    ranked = scored.sort_values(["MONTH", score], ascending=[True, False])
    return ranked.groupby("MONTH").head(k)


def _lead_times(events: pd.DataFrame, alerts: pd.DataFrame, horizon: int) -> pd.Series:
    """For each recall (SID, RECALL_MONTH) that was alerted in time, the lead in months."""
    hits = events[["SID", "RECALL_MONTH"]].merge(alerts[["SID", "MONTH"]], on="SID")
    gap = months_between(hits["RECALL_MONTH"], hits["MONTH"])
    hits = hits[(gap >= 1) & (gap <= horizon)].assign(LEAD=gap)
    return hits.groupby(["SID", "RECALL_MONTH"])["LEAD"].max()


def evaluate_alerts(
    scored: pd.DataFrame,
    score: str | None,
    events: pd.DataFrame,
    test_months: tuple[pd.Timestamp, pd.Timestamp],
    k: int,
    horizon: int = HORIZON,
    alerts: pd.DataFrame | None = None,
) -> dict:
    """Score one way of choosing alerts.

    scored: panel rows covering test_months plus the following `horizon` months,
    with SID, MONTH and LABEL (and the score column, if score is given).
    Either give `score` (the top k per month become alerts) or ready-made `alerts`
    (rows with SID, MONTH, LABEL), e.g. from two separate lists.
    events: recall events with SID and MONTH (and NEW_PROBLEM, if available).
    """
    start, stop = test_months
    if alerts is None:
        alerts = top_k_alerts(scored, score, k)
    alert_window = (alerts["MONTH"] >= start) & (alerts["MONTH"] < stop)
    test_alerts = alerts[alert_window & alerts["LABEL"].notna()]

    # Recalls whose full look-back window lies inside the scored months.
    first_event = start + pd.DateOffset(months=horizon)
    last_event = stop + pd.DateOffset(months=horizon)
    ev = events[(events["MONTH"] >= first_event) & (events["MONTH"] < last_event)]
    ev = ev[ev["MONTH"] <= scored["MONTH"].max()]
    keep = ["SID", "MONTH"] + (["NEW_PROBLEM"] if "NEW_PROBLEM" in ev.columns else [])
    ev = ev[keep].drop_duplicates(["SID", "MONTH"])
    ev = ev.rename(columns={"MONTH": "RECALL_MONTH"})
    lead = _lead_times(ev, alerts, horizon)

    pr_auc = float("nan")
    if score is not None:
        known = scored["LABEL"].notna()
        in_window = (scored["MONTH"] >= start) & (scored["MONTH"] < stop)
        in_test = scored[in_window & known]
        y = in_test["LABEL"].to_numpy()
        if y.sum():
            pr_auc = float(average_precision_score(y, in_test[score]))

    def share(part: int, whole: int) -> float:
        return float(part / whole) if whole else float("nan")

    def median(values: pd.Series) -> float:
        return float(values.median()) if len(values) else float("nan")

    precision = float(test_alerts["LABEL"].mean()) if len(test_alerts) else np.nan
    result = {
        "precision_at_k": float(precision),
        "pr_auc": pr_auc,
        "recalls": len(ev),
        "recalls_caught": len(lead),
        "recall_catch_rate": share(len(lead), len(ev)),
        "median_lead_months": median(lead),
    }
    if "NEW_PROBLEM" in ev.columns:
        new_ev = ev[ev["NEW_PROBLEM"]]
        new_lead = _lead_times(new_ev, alerts, horizon)
        result.update(
            {
                "new_recalls": len(new_ev),
                "new_caught": len(new_lead),
                "new_catch_rate": share(len(new_lead), len(new_ev)),
                "new_median_lead_months": median(new_lead),
            }
        )
    return result


def is_quiet(panel: pd.DataFrame) -> pd.Series:
    """True for rows whose series had no recall in the last NEW_PROBLEM_GAP months."""
    since = panel["months_since_recall"]
    return since.isna() | (since > NEW_PROBLEM_GAP)


def two_list_alerts(
    scored: pd.DataFrame,
    follow_up_score: str,
    new_score: str,
    k: int,
    gap: int = REPEAT_GAP,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Split the k monthly alerts into two lists.

    List A (follow-up risk): series with a recent recall, ranked by follow_up_score.
    List B (new problems): quiet series, ranked by new_score, each flagged at most
    once in gap + 1 months (see new_problem_alerts).
    Series with fewer than MIN_RECENT_COMPLAINTS complaints in the last 3 months
    are not alerted.
    """
    k_new = round(k * NEW_SHARE)
    scored = scored[scored["c3"] >= MIN_RECENT_COMPLAINTS]
    quiet = is_quiet(scored)
    list_a = top_k_alerts(scored[~quiet], follow_up_score, k - k_new).assign(LIST="A")
    list_b = new_problem_alerts(scored[quiet], new_score, k_new, gap, history)
    list_b = list_b.assign(LIST="B")
    return pd.concat([list_a, list_b], ignore_index=True)


def rule_scores(panel: pd.DataFrame) -> dict[str, pd.Series]:
    """Simple alert rules to compare the model against."""
    return {
        "rule_volume": panel["c3"],
        "rule_growth": panel["growth"] * np.log1p(panel["c3"]),
    }


def _lgbm(seed: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )


def backtest(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    years: list[int],
    k: int = 50,
    horizon: int = HORIZON,
    seed: int = 42,
) -> dict:
    """Train before each year, score that year, and compare methods.

    Methods:
    - model: one LightGBM model with all features;
    - model_complaints_only: the same without recall-history features;
    - rule_volume, rule_growth: simple rules;
    - two_list: list A from `model` for recently recalled series, list B from a
      specialist model trained only on quiet series (no recall in the gap), using
      complaint features and recalls on sister vehicles (PEER_FEATURES), each
      series flagged at most once in 6 months;
    - two_list_before: the earlier list B, with complaint features only and the same
      series allowed every month;
    - two_list_rule_b: like two_list, but list B uses the growth rule, to show
      what the specialist model adds.
    events must have SID and MONTH (use attach_series_ids).
    """
    candidates = FEATURES + TEXT_FEATURES + INV_FEATURES
    features = [f for f in candidates if f in panel.columns]
    complaint_only = complaint_features(features)
    list_b_features = complaint_only + PEER_FEATURES
    per_year = []
    out_of_sample = []
    kept_alerts = []
    importance = pd.Series(0.0, index=features)
    importance_new = pd.Series(0.0, index=list_b_features)
    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        stop = start + pd.DateOffset(months=12)
        cutoff = start - pd.DateOffset(months=horizon)
        train = panel[(panel["MONTH"] < cutoff) & panel["LABEL"].notna()]
        scored_window = (panel["MONTH"] >= start) & (
            panel["MONTH"] < stop + pd.DateOffset(months=horizon)
        )
        scored = panel[scored_window].copy()
        if scored.empty or train["LABEL"].sum() == 0:
            continue

        model = _lgbm(seed).fit(train[features], train["LABEL"])
        scored["model"] = model.predict_proba(scored[features])[:, 1]
        simple = _lgbm(seed).fit(train[complaint_only], train["LABEL"])
        only = simple.predict_proba(scored[complaint_only])[:, 1]
        scored["model_complaints_only"] = only
        quiet_train = train[is_quiet(train)]
        specialist = _lgbm(seed).fit(quiet_train[list_b_features], quiet_train["LABEL"])
        scored["model_new"] = specialist.predict_proba(scored[list_b_features])[:, 1]
        before = _lgbm(seed).fit(quiet_train[complaint_only], quiet_train["LABEL"])
        scored["before"] = before.predict_proba(scored[complaint_only])[:, 1]
        for name, values in rule_scores(scored).items():
            scored[name] = values
        importance += pd.Series(
            model.booster_.feature_importance("gain"), index=features
        )
        gain_new = specialist.booster_.feature_importance("gain")
        importance_new += pd.Series(gain_new, index=list_b_features)
        in_year = scored["MONTH"] < stop
        out_of_sample.append(
            scored.loc[in_year, ["SID", "MONTH", "model", "model_new"]]
        )

        lists = {
            "two_list": two_list_alerts(scored, "model", "model_new", k),
            "two_list_before": two_list_alerts(scored, "model", "before", k, gap=0),
            "two_list_rule_b": two_list_alerts(scored, "model", "rule_growth", k),
        }
        two = lists["two_list"]
        kept_alerts.append(two.loc[two["MONTH"] < stop, ["SID", "MONTH", "LIST"]])

        row = {
            "year": year,
            "train_rows": len(train),
            "quiet_train_rows": len(quiet_train),
        }
        for method in METHODS:
            if method in lists:
                metrics = evaluate_alerts(
                    scored,
                    None,
                    events,
                    (start, stop),
                    k,
                    horizon,
                    alerts=lists[method],
                )
            else:
                metrics = evaluate_alerts(
                    scored, method, events, (start, stop), k, horizon
                )
            row.update({f"{method}_{name}": value for name, value in metrics.items()})
        per_year.append(row)

    def normalize(values: pd.Series) -> pd.Series:
        return (values / values.sum()).sort_values(ascending=False).round(4)

    return {
        "per_year": pd.DataFrame(per_year),
        "importance": normalize(importance),
        "importance_new": normalize(importance_new),
        "scores": pd.concat(out_of_sample, ignore_index=True)
        if out_of_sample
        else None,
        "two_list_alerts": pd.concat(kept_alerts, ignore_index=True)
        if kept_alerts
        else None,
    }


def attach_series_ids(events: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Add each recall event's series id (SID) and NEW_PROBLEM flag.

    Events for series not in the panel are dropped.
    """
    ids = panel[KEY + ["SID"]].drop_duplicates()
    out = events.merge(ids, on=KEY)
    if "NEW_PROBLEM" in panel.columns:
        flags = panel.loc[panel["RECALLS"] > 0, ["SID", "MONTH", "NEW_PROBLEM"]]
        out = out.merge(flags, on=["SID", "MONTH"], how="left")
        out["NEW_PROBLEM"] = out["NEW_PROBLEM"].astype("boolean").fillna(False)
        out["NEW_PROBLEM"] = out["NEW_PROBLEM"].astype(bool)
    return out


def caught_examples(
    panel: pd.DataFrame,
    alerts: pd.DataFrame,
    events: pd.DataFrame,
    horizon: int = HORIZON,
    n: int = 10,
    new_only: bool = False,
) -> pd.DataFrame:
    """Recalls flagged earliest by a set of out-of-sample alerts (for the README).

    alerts: rows with SID and MONTH (and LIST), e.g. backtest()["two_list_alerts"].
    With new_only, only "new problem" recalls are listed.
    """
    if new_only and "NEW_PROBLEM" in events.columns:
        events = events[events["NEW_PROBLEM"]]
    ev = events[["SID", "MONTH", "CAMPNO"]].rename(columns={"MONTH": "RECALL_MONTH"})
    hits = ev.merge(alerts, on="SID")
    gap = months_between(hits["RECALL_MONTH"], hits["MONTH"])
    hits = hits[(gap >= 1) & (gap <= horizon)].assign(LEAD=gap)
    best = hits.sort_values("LEAD", ascending=False)
    best = best.drop_duplicates(["SID", "RECALL_MONTH"]).head(n)
    names = panel[["SID"] + KEY].drop_duplicates()
    best = best.merge(names, on="SID")
    columns = KEY + ["CAMPNO", "RECALL_MONTH", "MONTH", "LEAD"]
    columns += ["LIST"] if "LIST" in best.columns else []
    return best[columns].rename(columns={"MONTH": "FIRST_ALERT"})


ALERT_COLUMNS = [
    "c1",
    "c3",
    "c12",
    "growth",
    "crash3",
    "fire3",
    "injured3",
    "prior_recalls",
    "months_since_recall",
    "inv_open",
    "make_comp_inv_open",
    *PEER_FEATURES,
    "kw_fire3",
    "kw_stall3",
    "kw_no_deploy3",
]


def save_models(
    save_dir: Path,
    model,
    features: list[str],
    specialist,
    list_b_features: list[str],
    train: pd.DataFrame,
) -> None:
    """Save the list A and list B models (LightGBM text format) and a small manifest."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(save_dir / "list_a_model.txt"))
    specialist.booster_.save_model(str(save_dir / "list_b_model.txt"))
    manifest = {
        "list_a_features": features,
        "list_b_features": list_b_features,
        "trained_through": str(train["MONTH"].max().date()),
        "training_rows": len(train),
        "horizon_months": HORIZON,
        "new_problem_gap_months": NEW_PROBLEM_GAP,
    }
    (save_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def current_alerts(
    panel: pd.DataFrame,
    k: int = 50,
    horizon: int = HORIZON,
    seed: int = 42,
    save_dir: Path | None = None,
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Train on all labelled history and score the latest month: this month's alerts.

    history: list B alerts already issued in earlier months (MAKE, MODEL, COMP, MONTH),
    so a series is not flagged again too soon. Without it, the months the model was
    not trained on are scored in order to work out what would have been flagged.

    Returns the two alert lists (A: follow-up risk, B: new problems) with each
    series' score, rank within its list, the main signals behind it, and the top 3
    reasons for its score (REASONS and WHY, from LightGBM's SHAP values).
    If save_dir is given, both LightGBM models are saved there with their features.
    """
    candidates = FEATURES + TEXT_FEATURES + INV_FEATURES
    features = [f for f in candidates if f in panel.columns]
    list_b_features = complaint_features(features) + PEER_FEATURES
    train = panel[panel["LABEL"].notna()]
    month = panel["MONTH"].max()
    latest = panel[panel["MONTH"] == month].copy()

    model = _lgbm(seed).fit(train[features], train["LABEL"])
    quiet_train = train[is_quiet(train)]
    specialist = _lgbm(seed).fit(quiet_train[list_b_features], quiet_train["LABEL"])
    latest["model"] = model.predict_proba(latest[features])[:, 1]
    latest["model_new"] = specialist.predict_proba(latest[list_b_features])[:, 1]
    if save_dir is not None:
        save_models(save_dir, model, features, specialist, list_b_features, train)

    if history is None:
        past = panel[panel["LABEL"].isna() & (panel["MONTH"] < month)].copy()
        past = past[is_quiet(past) & (past["c3"] >= MIN_RECENT_COMPLAINTS)]
        if len(past):
            past["s"] = specialist.predict_proba(past[list_b_features])[:, 1]
            history = new_problem_alerts(past, "s", round(k * NEW_SHARE))
    else:
        ids = panel[KEY + ["SID"]].drop_duplicates()
        history = history[pd.to_datetime(history["MONTH"]) < month].merge(ids, on=KEY)
    alerts = two_list_alerts(latest, "model", "model_new", k, history=history)
    alerts["SCORE"] = alerts["model"].where(alerts["LIST"] == "A", alerts["model_new"])
    alerts["RANK"] = alerts.groupby("LIST")["SCORE"].rank(ascending=False).astype(int)
    shown = [c for c in ALERT_COLUMNS if c in alerts.columns]
    columns = ["LIST", "RANK", "SCORE", "SID", "MONTH"] + KEY + shown
    alerts = alerts.sort_values(["LIST", "RANK"])[columns].reset_index(drop=True)
    return add_reasons(
        alerts,
        latest,
        (model.booster_, features),
        (specialist.booster_, list_b_features),
    )


def recent_complaints(
    complaints: pd.DataFrame,
    alerts: pd.DataFrame,
    months: int = 6,
    per_series: int = 3,
) -> pd.DataFrame:
    """A few recent complaint texts for each alerted series (for the dashboard).

    complaints: the cleaned complaints with CDESCR. Only complaints filed in the
    last `months` months before the alert month are used.
    """
    d = complaints[["MAKE", "MODEL", "COMPONENT", "DATEA", "CDESCR"]].copy()
    d["COMP"] = d["COMPONENT"].map(merge_component)
    d["FILED"] = parse_filing_date(d["DATEA"])
    month = alerts["MONTH"].max()
    since = month - pd.DateOffset(months=months - 1)
    d = d[(d["FILED"] >= since) & d["CDESCR"].notna()]
    d = d.merge(alerts[KEY].drop_duplicates(), on=KEY)
    d = d.sort_values("FILED", ascending=False).groupby(KEY).head(per_series)
    return d[KEY + ["FILED", "CDESCR"]].reset_index(drop=True)
