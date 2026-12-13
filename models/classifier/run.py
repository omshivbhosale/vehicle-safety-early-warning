"""Run the classifier experiments on the cleaned complaints and save the results.

Examples (from the project folder):
    python -m models.classifier.run baseline
    python -m models.classifier.run baseline --sample 300000
    python -m models.classifier.run distilbert --sample 300000 --epochs 3
    python -m models.classifier.run distilbert --epochs 3
    python -m models.classifier.run distilbert --epochs 1 --tag full --val-size 30000 --eval-every 5000

Results are written to data/results/classifier_<model>[_<tag>].json, so tagged runs do not overwrite each other.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from models.classifier.data import complaint_level_frame, time_split

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "processed" / "complaints_clean.parquet"
RESULTS = ROOT / "data" / "results"


def load_frames(
    top_n: int, keep_unknown: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, dict]:
    raw = pd.read_parquet(CLEAN, columns=["ODINO", "CDESCR", "COMPONENT", "DATEA"])
    frame = complaint_level_frame(raw, top_n=top_n, drop_unknown=not keep_unknown)
    train, test, cutoff = time_split(frame)
    info = {
        "component_rows": len(raw),
        "complaints": len(frame),
        "multi_label_share": round(float((frame["LABELS"].map(len) > 1).mean()), 4),
        "test_cutoff": str(cutoff.date()),
    }
    return train, test, cutoff, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["baseline", "distilbert"])
    parser.add_argument(
        "--sample", type=int, default=None, help="train on a random subset"
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--keep-unknown", action="store_true")
    parser.add_argument("--tag", default=None, help="added to the result file name")
    parser.add_argument(
        "--val-size", type=int, default=None, help="cap validation rows"
    )
    parser.add_argument(
        "--eval-every", type=int, default=2000, help="steps between checks"
    )
    args = parser.parse_args()

    start = time.time()
    train, test, _, info = load_frames(args.top_n, args.keep_unknown)
    print("data:", info, "| train:", len(train), "| test:", len(test))

    if args.model == "baseline":
        from models.classifier.baseline_multilabel import train_multilabel_baseline

        result = train_multilabel_baseline(train, test, sample=args.sample)
        result.pop("model")
        result.pop("vectorizer")
    else:
        from models.classifier.distilbert_multilabel import fine_tune_multilabel

        folder = "distilbert_multilabel" + (f"_{args.tag}" if args.tag else "")
        result = fine_tune_multilabel(
            train,
            test,
            str(ROOT / "data" / folder),
            epochs=args.epochs,
            max_length=args.max_length,
            sample=args.sample,
            eval_every=args.eval_every,
            val_size=args.val_size,
        )

    per_label = result.pop("per_label")
    result.update(info)
    result["minutes"] = round((time.time() - start) / 60, 1)
    result["settings"] = vars(args)
    result["per_label"] = per_label.reset_index(names="label").to_dict(orient="records")

    RESULTS.mkdir(parents=True, exist_ok=True)
    name = f"classifier_{args.model}" + (f"_{args.tag}" if args.tag else "")
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    headline = {
        k: round(result[k], 4) for k in ("micro_f1", "macro_f1", "top1", "top3")
    }
    print("results at cutoff 0.5:", headline)
    tuned = {k: round(v, 4) for k, v in result["tuned"].items()}
    print(f"results at tuned cutoff {result['threshold']}:", tuned)
    print(per_label.to_string())
    print("saved:", path)


if __name__ == "__main__":
    main()
