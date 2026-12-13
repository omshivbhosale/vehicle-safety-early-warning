# Vehicle Safety Early-Warning

[![CI](https://github.com/omshivbhosale/vehicle-safety-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/omshivbhosale/vehicle-safety-early-warning/actions/workflows/ci.yml)

**Spotting vehicle safety defects in NHTSA complaint data months before a recall.**

**Live demo: [nhtsa-recall-early-warning.streamlit.app](https://nhtsa-recall-early-warning.streamlit.app)** (this month's alerts, vehicle histories, backtest results, and the tool-using agent)

Every year owners file tens of thousands of safety complaints with the U.S. National Highway Traffic Safety Administration (NHTSA). Recalls often come months after the complaints start piling up. This project reads 1.6 million complaints, 13,800 vehicle recall campaigns and 5,400 defect investigations, and each month flags the vehicle model and component combinations most likely to be recalled in the next 6 months.

It has four parts:

1. **Complaint classifier:** fine-tuned DistilBERT that reads a complaint and names the vehicle component(s) involved.
2. **Recall early-warning model:** a monthly LightGBM risk score for 5,522 make / model / component series, with two alert lists.
3. **Agent and API:** a tool-using LLM agent that answers questions like *"What are this month's top new-problem alerts for Honda?"* from the data and models.
4. **Dashboard:** a Streamlit app with this month's alerts, complaint history per vehicle, model results, a live classifier, and the agent with its tool calls shown.

![Demo: this month's alerts with their reasons, the Ioniq 5 case study, and the agent answering with a tool call](docs/demo.gif)

```bash
docker compose up --build    # API on :8000, dashboard on :8501
```

---

## Results at a glance

| | Result |
|---|---|
| Complaint classifier (DistilBERT, 1.13M training complaints) | **micro-F1 0.73** vs 0.69 for TF-IDF + logistic regression; the correct component is in the **top 3 for 96.6%** of complaints |
| Early warning, 7 yearly backtests (2019 to 2025), 50 alerts a month | **Precision 0.19**, about **4.6x the base rate** (0.04); flagged recalls a median of **5.1 months** before NHTSA received the recall report |
| Biggest lesson | A single model mostly predicted *follow-up* recalls (2.2% of new problems caught). Splitting alerts into two lists with a complaints-only specialist for new problems catches **about 2.6x more new defects** (5.7% vs 2.2%) |
| LLM agent with 5 tools | **47 / 50** on a held-out question set, including **5 / 5** on refusing to invent numbers for vehicles not in the data |

All numbers are measured on data the models never saw during training, split by time (see [How it was evaluated](#how-it-was-evaluated)).

## Case study: Hyundai Ioniq 5 loss of drive power

![Ioniq 5 electrical complaints, alerts, investigation and recall](docs/case_study_ioniq5.png)

In March 2024 Hyundai recalled the Ioniq 5 and related EVs (**24V-204**): the Integrated Charging Control Unit (ICCU) can stop charging the 12-volt battery, and the car loses drive power. NHTSA had opened an investigation into the same problem (**PE23011**) on 8 June 2023.

Retrained for the 2023 backtest year on data before July 2022, the new-problem model, using **complaints and complaint text only** (no investigations, no recall history), put the Ioniq 5 electrical system at **#5 of 1,196** quiet vehicles in **March 2023**. That was inside the 25 monthly alerts, **3 months before NHTSA opened its investigation and 12 months before the recall**. It stayed on the list every month through September 2023. Complaints filed in February and March 2023 already described the defect: a bang from the rear and sudden loss of power, a "low battery" warning while the main battery was full, and charging that kept stopping.

Reproduce: `python -m reports.case_study`.

**Checking my own best example.** The first version of the model also flagged the Ioniq early, but partly for the wrong reason. Investigations are matched to vehicles by top-level component, so an unrelated January 2023 probe into EV pedestrian alert sounds counted as an open investigation on the Ioniq's whole electrical system. I removed investigation features from the new-problem list. The backtest barely moved (precision 0.194 to 0.190, new problems caught 5.6% to 5.7%) and the median lead time improved from 4.6 to 5.1 months. Several other "caught" recalls in the backtest turned out to be coincidences, with the alert and the recall about different problems, so they are not shown as examples.

---

## Architecture

```mermaid
flowchart LR
    A[NHTSA complaints<br/>1.6M] --> P[pipelines/<br/>load, clean, normalize]
    B[NHTSA recalls<br/>13.8k campaigns] --> P
    C[NHTSA investigations<br/>5.4k] --> P
    P --> D[(parquet tables)]
    D --> E[Complaint classifier<br/>DistilBERT multi-label]
    D --> F[Monthly panel<br/>5,522 series x months]
    F --> G[Early-warning models<br/>LightGBM, two alert lists]
    E --> H[Agent tools]
    G --> H
    H --> I[FastAPI<br/>/classify /alerts /ask]
    G --> J[Streamlit dashboard]
    E --> J
```

---

## 1. Complaint classifier

**Task:** given a complaint's text, predict which component(s) it is about (16 labels: engine, air bags, service brakes, electrical system, and so on).

**Data fix that mattered:** NHTSA's complaints file has one row per complaint *per component*, so 47% of rows share their exact text with another row, and 23% of complaints name more than one component (21% after merging variants such as the different *service brakes* labels). A random row split puts the same text in both training and test sets (leakage) with conflicting labels. I rebuilt the data as **one row per complaint with all its labels (multi-label)** and split **by filing date**: train on older complaints, test on the newest 20% (314,520 complaints filed after 10 Nov 2021).

| Model | Training complaints | Micro-F1 | Macro-F1 | Top-1 | Top-3 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 1.13M | 0.695 | 0.676 | 78.6% | 95.2% |
| DistilBERT (sample, cutoff not tuned) | 270k | 0.720 | 0.699 | 81.8% | 96.3% |
| **DistilBERT** | **1.13M** | **0.728** | **0.698** | **81.8%** | **96.6%** |

Notes:
- The prediction cutoff was tuned on a validation set (the newest 10% of the training period), never on the test set. Tuning added 4 points of F1 to the baseline.
- Four times more data improved DistilBERT only slightly (0.720 to 0.728): the model is close to its ceiling for this task.
- Validation micro-F1 was 0.750 against 0.728 on the later test set: complaint wording drifts over time.
- Hardest labels: *visibility* and *vehicle speed control* (often written like engine or powertrain problems).

## 2. Recall early-warning model

**Setup.** Each row is one series (make, model, component) in one month, from 2010 to December 2026 (958k rows). The label is 1 if NHTSA receives a recall report for that series in the next 6 months. Features use only information public at the end of that month:

- complaint counts and trends, *by filing date* (using the failure date would leak, because 45% of complaints are filed more than 4 weeks after the failure, and 14% more than a year after);
- crash, fire and injury counts; vehicle age;
- text signals: complaints mentioning fire or smoke, stalling or loss of power, air bags not deploying, loss of steering, sudden acceleration, "known issue" or service bulletins;
- make- and component-wide trends;
- recall history; NHTSA investigations open (open and close dates only, never the recall an investigation led to).

**Two alert lists.** Each month 50 alerts are issued:
- **List A, follow-up risk (25):** series with a recall in the last 2 years, ranked by the full model.
- **List B, possible new problems (25):** series with no recall in 2 years, ranked by a specialist model trained only on such series, using complaint features only (no recall history, no investigations).

An alert needs at least 3 complaints in the last 3 months.

**Why each alert.** Every alert comes with the top 3 reasons behind its score, from the LightGBM model's own SHAP values (`pred_contrib`), written with the actual numbers, for example *"27 past recalls · recalled 3 mo ago · 1,852 complaints in 12 mo"* (list A) or *"404 complaints in 12 mo · vehicles ~6.3 yrs old · 34 complaints in 3 mo"* (list B). The SHAP values add up exactly to each score, so the reasons describe the real model, not a separate explainer (`models/early_warning/explain.py`).

**Backtest.** For each year from 2019 to 2025: train on everything whose 6-month label window ends before 1 January, then issue alerts month by month through that year. A recall counts as caught if its series was alerted in any of the 6 months before it.

| Method | Precision@50 | Recalls caught | New-problem recalls caught | Median lead |
|---|---|---|---|---|
| Rule: most complaints | 0.166 | 5.7% | 3.4% | 6.0 months |
| Rule: fastest complaint growth | 0.139 | 8.6% | 5.2% | 4.6 months |
| One model, all features | **0.260** | **11.6%** | 2.2% | 5.6 months |
| **Two lists (final system)** | 0.190 | 9.7% | **5.7%** | 5.1 months |

Base rate (random alerts): 0.041. A "new problem" is a recall on a series with no recall in the previous 24 months (4,131 of 7,745 recall events).

A recall counts as caught when its series was alerted, even if the complaints were about a different problem than the recall, so the catch rates are an upper bound. The [case study](#case-study-hyundai-ioniq-5-loss-of-drive-power) checks one catch in detail.

### What I learned
1. **Averages hid the real behaviour.** The single model had the best overall precision, but its top features were *months since the last recall* and *number of previous recalls*. It was mostly predicting follow-up recalls and caught only 1 to 2% of new problems. Splitting the results by new and follow-up recalls exposed this, and the two-list design fixed it, at the cost of some overall precision.
2. **New defects are hard to see in complaints.** Even the specialist list catches about 6% of new-problem recalls. Many recalls come from manufacturers' own testing, with no rise in complaints first; no complaint-based model can see those.
3. **Each extra signal added less.** Text signals and investigations each improved precision by less than a point; the bigger gains came from fixing the evaluation and the alert design.
4. **Audit the examples, not just the metrics.** Tracing my best example back to the raw data found an investigation feature matching the wrong problem; the metrics alone never showed it.
5. **Results vary by year**, from 0.09 precision in 2020 (COVID disruption) to 0.27 in 2025.

## 3. Agent and API

A tool-using agent (Groq-hosted LLM) answers questions with five tools: complaint counts, complaint search, component prediction, **this month's alerts**, and a **vehicle's risk history** (recent complaints, recalls, open investigations by component). It is told to use a tool for every number and to say that alerts are risk signals, not confirmed defects.

**Evaluation.** 50 questions with answers computed straight from the data, not from the agent's tools (`evals/build_questions.py`, scored by `evals/run_eval.py`):

| Question type | Correct |
|---|---|
| Complaint counts | 10 / 10 |
| Alert list (A or B) for a vehicle | 10 / 10 |
| Vehicle history: recalls, recent complaints, open investigations | 15 / 15 |
| No data: questions about a make that does not exist | 5 / 5 |
| Classify a complaint (via the DistilBERT tool) | 7 / 10 |
| **Total** | **47 / 50** |

The evaluation found three real bugs, all fixed: the agent counted "the last 3 months" by failure date instead of filing date; a component typed as "Powertrain" did not match "POWER TRAIN"; and "F-250" did not find NHTSA's "F-250 SD" (names now match loosely, and the tool reports which model it used). The three misses are the classifier's own errors, such as an instrument-cluster complaint NHTSA filed under fuel system that the model called electrical.

| Endpoint | What it does |
|---|---|
| `GET /health` | Health check |
| `POST /classify` | Components for a complaint text |
| `POST /counts` | Complaint counts by make, model, component, date |
| `GET /alerts` | This month's alerts (`alert_list=A\|B\|both`, `make`, `limit`) |
| `POST /ask` | Ask the agent a question; returns the answer and the tools it used |

## 4. Dashboard

`streamlit run dashboard/app.py`:
- **This month's alerts:** both lists with the top 3 reasons for each alert; pick an alert to see its SHAP chart, key counts and recent complaint texts.
- **Vehicle history:** monthly complaints for any make / model / component, with recalls and investigations marked. Pages can be linked directly, for example `?page=history&make=HYUNDAI&model=IONIQ 5&comp=ELECTRICAL SYSTEM`.
- **Model results:** backtest table, precision by year, the Ioniq 5 case study, classifier comparison.
- **Complaint classifier:** paste a complaint, get components with probabilities.
- **Ask the agent:** ask a question and see the answer with every tool call (5 questions per session).

![Ioniq 5 electrical complaints, with the investigation (orange) and recalls (red)](docs/dashboard_history_ioniq5.png)

![Backtest results page](docs/dashboard_results.png)

![This month's alerts with the top 3 reasons for each](docs/dashboard_alerts.png)

**Tableau version:** `python -m reports.tableau_export` writes tidy CSV files to `tableau/`, and [docs/tableau_guide.md](docs/tableau_guide.md) walks through building the same story as a Tableau Public dashboard.

The hosted version reads a small `demo_data/` folder (built with `python -m pipelines.demo`): exact complaint counts, complaint text from the last 12 months, and every result file. The 257 MB DistilBERT model runs in the local version only.

---

## How it was evaluated
- **No future information:** complaints are counted by filing date; recalls by the date NHTSA received the report; investigations only by open and close dates.
- **Time-based splits everywhere:** the classifier is tested on complaints filed after the training period; the early-warning model is retrained for each backtest year on earlier data only.
- **Baselines:** TF-IDF + logistic regression for the classifier; complaint-volume and complaint-growth rules for early warning.
- **Tuning on validation data only:** classifier cutoffs; the test sets were never used for choices.

## Run it

Data: download the complaints, recalls (post-2010) and investigations flat files from [NHTSA's datasets page](https://www.nhtsa.gov/nhtsa-datasets-and-apis) into `data/raw/`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pipelines.build                                 # raw complaints -> data/processed/complaints_clean.parquet
python -m models.classifier.run baseline --tag full
python -m models.classifier.run distilbert --epochs 1 --tag full --val-size 30000 --eval-every 5000
python -m models.early_warning.run_recall --tag final     # backtest, this month's alerts, saved models
python -m reports.case_study                              # Ioniq 5 case study chart
python -m reports.tableau_export                          # CSV files for Tableau (tableau/)

python -m evals.build_questions && python -m evals.run_eval   # agent evaluation (needs GROQ_API_KEY in .env)
streamlit run dashboard/app.py
uvicorn api.main:app --reload
pytest -q                                                 # 74 tests
```

Notebooks: `notebooks/01_data_exploration.ipynb` (what the data looks like and the problems that shaped the models) and `notebooks/02_results.ipynb` (every result in this README, with charts).

Or with Docker (data is mounted read-only, the API key is read from `.env`):

```bash
docker compose up --build
```

## Project structure

```
pipelines/            load, clean and normalize NHTSA files; build.py makes the cleaned table
models/classifier/    multi-label data prep, TF-IDF baseline, DistilBERT fine-tuning, run.py
models/early_warning/ monthly panel, features, two-list alerts, backtest, run_recall.py
agent/                LLM agent loop and tools
api/                  FastAPI service
dashboard/            Streamlit app
evals/                agent evaluation: 50 questions, answers and scoring
reports/              Ioniq 5 case study, Tableau export
notebooks/            data exploration and results, with charts
docs/                 images for this README
tests/                74 tests (pytest), run in GitHub Actions with ruff
```

## Limitations
- Matching is by make, model and component name; model years are not used, and naming differs a little between NHTSA files.
- Many recalls start from manufacturers' own testing with no complaint signal; the system cannot anticipate those.
- Complaint volume depends on how many vehicles are on the road, which the data does not include.
- Alerts are statistical risk signals for prioritising review, not findings of a defect.

## Data
Public data from NHTSA's Office of Defects Investigation: consumer complaints, recalls and defect investigations.
