# Tableau Public dashboard: build guide

A one-page dashboard for analyst roles, built from the CSV files in `tableau/`.
About 60–90 minutes the first time.

**What it shows:** complaint trends by brand and component, this month's alerts with
the reasons behind each one, how well the alerts did in the 2019–2025 backtest, and
the Hyundai Ioniq 5 case study.

## 0. Get the files and the app

1. Create the CSV files (they are not in git):
   ```
   python -m reports.case_study
   python -m reports.tableau_export
   ```
   This writes 10 files to `tableau/`.
2. Install **Tableau Desktop Public Edition** (free) from
   tableau.com/products/public/download, then sign in with your Tableau Public account
   (create one if you don't have it).
3. Everything you publish to Tableau Public is public. That's fine here, because all of
   this data is public NHTSA data.

| File | Rows | Use it for |
|---|---|---|
| `complaints_monthly.csv` | 390k | Trend line and brand filter (full months only; the partial latest month is left out) |
| `top_components.csv` | 10 | Ready-made top 10 components of the last 12 months (simpler than Sheet 2's filters) |
| `precision_by_year.csv` | 28 | Ready-made precision lines: final method, two rules, and random alerts |
| `alerts_current.csv` | 50 | Alerts table |
| `alert_reasons.csv` | 150 | "Why flagged" bars (SHAP) |
| `backtest_by_year.csv` | 42 | Precision by year vs random |
| `caught_examples.csv` | 20 | Recalls flagged early (optional table) |
| `ioniq5_case_study.csv` | 15 | Ioniq 5 rank over time |
| `classifier_by_component.csv` | 16 | Classifier F1 by component (optional) |
| `feature_importance.csv` | 50 | What the models rely on (optional) |

## 1. Connect the data

1. Open Tableau → **Connect → To a File → Text file** → pick `complaints_monthly.csv`.
2. Check that the `month` column shows a calendar icon (date). If it doesn't, click
   the icon above the column → **Date**.
3. Add each other file as its **own data source**: **Data → New Data Source → Text
   file**. Don't join them; each sheet uses one source.
4. Tableau Public saves data as extracts: after connecting each file, choose **Extract** (top right of the Data Source page) before building sheets.
5. In `complaints_monthly`: drag **component** to the Filters shelf on each sheet that
   uses it and leave out **EQUIPMENT**, **CHILD SEAT** and **TIRES** if you want vehicles only.
6. The partial latest month (December 2026) is already left out of `complaints_monthly.csv`.

## 2. Sheets (one per chart)

### Sheet 1 – "Complaint trend"
- Source: `complaints_monthly`.
- Columns: `month` → right-click → **Month (continuous, the second "Month")**.
- Rows: `SUM(complaints)`. Then drag `SUM(recalls)` to the right edge of the chart to
  make a **dual axis**; set its mark type to **Bar**, the complaints mark to **Line**.
- Filters: `make` → **Show Filter** (single value dropdown, include "All").
- Title: *Monthly complaints and recalls, 2010–2026*.

### Sheet 2 – "Top components (last 12 months)"
- Source: `complaints_monthly`.
- Filter `month`: **Range of dates** 2025-12-01 to 2026-11-30.
- Rows: `component`; Columns: `SUM(complaints)`; sort descending; keep the top 10
  (Filter on component → **Top** → By field → Top 10 by SUM(complaints)).
- Color: `SUM(crash_complaints)` (sequential) so crash-heavy components stand out.

### Sheet 3 – "This month's alerts"
- Source: `alerts_current`.
- Rows: `list`, `rank`, `vehicle`, `why_flagged` (all as dimensions: right-click
  `rank` → **Convert to Dimension**).
- Text: `risk_score` (format as number, 2 decimals).
- Color: `list` (A and B in two clearly different colors).
- Sort `rank` ascending. Title: *Alerts for December 2026: top 25 per list*.

### Sheet 4 – "Why flagged"
- Source: `alert_reasons`.
- Rows: `reason` (sort by SUM(shap_impact) descending); Columns: `SUM(shap_impact)`.
- Filters: `vehicle` → Show Filter (single value) – the dashboard action in step 3
  will drive it.
- Axis title: *Push toward a recall alert (SHAP, log-odds)*.
- Caption (Worksheet → Show Caption): *Top 3 signals that raised this alert's score,
  from the LightGBM model's SHAP values.*

### Sheet 5 – "Backtest: precision by year"
- Source: `backtest_by_year`.
- Filter `method`: keep *Two lists (final)*, *Rule: most complaints*,
  *Rule: fastest growth*.
- Columns: `year` (dimension); Rows: `AVG(precision_at_50)`, formatted as %.
- Color: `method`. Mark: **Line** with markers.
- Reference line: Analytics pane → **Reference Line** → Table → Value
  `AVG(base_rate)`, label *Random alerts (4.1%)*.
- Title: *Share of alerts followed by a recall within 6 months*.

### Sheet 6 – "Ioniq 5 case study"
- Source: `ioniq5_case_study`.
- Columns: `month` (convert to Date if needed, continuous month); Rows: `AVG(rank)`.
- Right-click the rank axis → **Edit Axis → Reversed**, so #1 is at the top.
- Reference line: Constant **25**, label *List B cutoff (top 25)*.
- Label: drag `event` to Label, so the three key months are annotated
  (first alert Mar 2023 · investigation Jun 2023 · recall Mar 2024).
- Title: *Complaints alone flagged the Ioniq 5 electrical system 3 months before
  NHTSA's investigation*.

### Sheet 7 – KPI tiles (optional but nice)
Create four small text sheets (one number each, big font):
- `complaints_monthly`: calculated field `COUNTD([make] + "|" + [model] + "|" + [component])`
  → *5,522 vehicle/component series tracked*.
- `complaints_monthly`: `SUM(recalls)` → *7,538 recalls matched to those series*.
- `backtest_by_year`: calculated field
  `AVG(IF [final_method] THEN [precision_at_50] END) / AVG([base_rate])`
  → *4.6x better than random*.
- `alerts_current`: `COUNT(vehicle)` → *50 alerts this month*.

## 3. Dashboard

1. **New Dashboard**. Size: **Fixed → 1200 × 1500** (fits most screens when scrolled).
2. Layout (top to bottom):
   - Title text: **Vehicle Safety Early-Warning: NHTSA complaints → recall alerts**,
     and a subtitle line: *Data: NHTSA ODI complaints, recalls and investigations,
     2010–Dec 2026. Alerts are risk signals, not confirmed defects.*
   - KPI tiles in one row.
   - Row 2: Complaint trend (left, 60%) · Top components (right, 40%).
   - Row 3: This month's alerts (left, 60%) · Why flagged (right, 40%).
   - Row 4: Backtest precision (left) · Ioniq 5 case study (right).
3. **Action:** Dashboard → Actions → Add Action → **Filter**. Source sheet *This
   month's alerts*, run on **Select**, target *Why flagged*, Target Filters →
   **Selected Fields**: `vehicle` = `vehicle`. Clicking an alert now shows its reasons.
4. Hide the vehicle filter card on Sheet 4 (the action replaces it).
5. Add a small text at the bottom: *Live app and code: (your GitHub repo link)*.

## 4. Publish

1. **File → Save to Tableau Public As…** (or Server → Tableau Public → Save to Tableau
   Public). Title: *Vehicle Safety Early-Warning (NHTSA)*.
2. On the Tableau Public page: **Edit Details** → add a one-line description and the
   GitHub link; turn on **Show Viz on Profile**.
3. Send me the link and I'll add it to the README.

## Checks before you publish
- Complaint trend ends at **Nov 2026**.
- Alerts table shows **25 rows per list**; F-150 power train is list A rank 1.
- Two-list precision averages **19%** vs a **4.1%** base rate.
- Ioniq 5: rank **5** in March 2023, **1** in July and September 2023.
