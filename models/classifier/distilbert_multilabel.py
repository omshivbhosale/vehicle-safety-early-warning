"""Fine-tune DistilBERT as a multi-label complaint classifier.

Changes from distilbert.py:
- one row per complaint with all its labels (sigmoid outputs, not softmax);
- train/validation/test split by filing date (see models.classifier.data);
- texts are tokenized once up front, not again in every batch;
- batches are grouped by length so less time is spent on padding;
- the model is scored on a validation set during training, the best
  checkpoint is kept, and training stops early when it stops improving.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from models.classifier.data import (
    best_threshold,
    multilabel_scores,
    per_label_f1,
    validation_split,
)

MODEL_NAME = "distilbert-base-uncased"


def pick_device() -> str:
    """Return the best available device name: mps (Apple GPU), cuda, or cpu."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class TokenizedComplaints(torch.utils.data.Dataset):
    """Holds pre-tokenized texts and 0/1 label vectors."""

    def __init__(self, input_ids: list[np.ndarray], labels: np.ndarray):
        self.input_ids = input_ids
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict:
        return {"input_ids": self.input_ids[i], "labels": self.labels[i]}


class PadCollator:
    """Pad a batch of pre-tokenized items and stack their label vectors.

    A class (not a nested function) so DataLoader worker processes on macOS can pickle it.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch: list[dict]) -> dict:
        padded = self.tokenizer.pad(
            {"input_ids": [item["input_ids"].tolist() for item in batch]},
            return_tensors="pt",
        )
        padded["labels"] = torch.tensor(np.stack([item["labels"] for item in batch]))
        return padded


def fine_tune_multilabel(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: str,
    epochs: int = 3,
    max_length: int = 256,
    sample: int | None = None,
    batch_size: int = 32,
    learning_rate: float = 3e-5,
    eval_every: int = 2000,
    patience: int = 3,
    val_size: int | None = None,
    seed: int = 42,
) -> dict:
    """Fine-tune on train, pick the best checkpoint on validation, score on test.

    train/test need CDESCR, FILED and LABELS columns. Use sample to train on a
    random subset of train for quicker experiments.
    """
    if sample is not None and sample < len(train):
        train = train.sample(n=sample, random_state=seed)
    fit, val = validation_split(train)
    if val_size is not None and val_size < len(val):
        # A smaller validation set makes each check during training faster.
        val = val.sample(n=val_size, random_state=seed)

    binarizer = MultiLabelBinarizer()
    y_fit = binarizer.fit_transform(fit["LABELS"])
    classes = list(binarizer.classes_)

    def to_matrix(frame: pd.DataFrame) -> np.ndarray:
        kept = frame["LABELS"].map(lambda labels: [x for x in labels if x in classes])
        return MultiLabelBinarizer(classes=classes).fit_transform(kept)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def encode(frame: pd.DataFrame, chunk: int = 50_000) -> list[np.ndarray]:
        """Tokenize in chunks and keep each text as a compact int32 array.

        Plain Python lists of token ids use several GB of memory for a million texts.
        """
        texts = frame["CDESCR"].tolist()
        out: list[np.ndarray] = []
        for start in range(0, len(texts), chunk):
            ids = tokenizer(
                texts[start : start + chunk],
                truncation=True,
                max_length=max_length,
                return_attention_mask=False,
            )["input_ids"]
            out.extend(np.asarray(x, dtype=np.int32) for x in ids)
        return out

    fit_ds = TokenizedComplaints(encode(fit), y_fit)
    val_ds = TokenizedComplaints(encode(val), to_matrix(val))
    test_ds = TokenizedComplaints(encode(test), to_matrix(test))

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(classes),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(classes)),
        label2id={c: i for i, c in enumerate(classes)},
    )

    def compute_metrics(prediction) -> dict:
        probs = 1 / (1 + np.exp(-prediction.predictions))
        return multilabel_scores(prediction.label_ids, probs)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=0.06,  # a value below 1 is a share of all steps (transformers 5)
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="micro_f1",
        greater_is_better=True,
        train_sampling_strategy="group_by_length",  # transformers 5 name
        dataloader_num_workers=2,
        dataloader_pin_memory=False,
        logging_steps=200,
        seed=seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=fit_ds,
        eval_dataset=val_ds,
        data_collator=PadCollator(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.train()
    trainer.save_model(f"{output_dir}/best")
    tokenizer.save_pretrained(f"{output_dir}/best")

    # Tune the cutoff on validation, then score the test set with it.
    val_pred = trainer.predict(val_ds)
    threshold = best_threshold(
        val_pred.label_ids, 1 / (1 + np.exp(-val_pred.predictions))
    )

    prediction = trainer.predict(test_ds)
    probs = 1 / (1 + np.exp(-prediction.predictions))
    result = multilabel_scores(prediction.label_ids, probs)
    result["threshold"] = threshold
    result["tuned"] = multilabel_scores(
        prediction.label_ids, probs, threshold=threshold
    )
    result.update(
        {
            "device": pick_device(),
            "classes": classes,
            "train_rows": len(fit),
            "val_rows": len(val),
            "test_rows": len(test),
            "epochs_run": float(trainer.state.epoch or 0),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "per_label": per_label_f1(
                prediction.label_ids, probs, classes, threshold=threshold
            ),
        }
    )
    return result
