"""
Train, version, and test a sklearn classifier for message trust labels.

Labels:
  - trust
  - untrust

Expected training/test CSV format:
  message,label
  "normal support question",trust
  "message containing illegal intent",untrust

Examples:
  python message_classifier.py train --data data/train.csv --alpha 1.0 --test-size 0.2
  python message_classifier.py tune --data data/messages.csv --scoring macro_f1
  python message_classifier.py version --note "baseline illegal-context classifier"
  python message_classifier.py test --data data/test.csv
  python message_classifier.py test --text "How do I reset my password?"
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


LABELS = ("trust", "untrust")
UNTRUST_LABEL = "untrust"
DEFAULT_MODEL_PATH = Path("models/message_classifier.joblib")
DEFAULT_VERSIONS_DIR = Path("models/versions")


@dataclass
class ModelMetadata:
    labels: tuple[str, str] = LABELS
    created_at: str = field(default_factory=lambda: utc_now())
    updated_at: str = field(default_factory=lambda: utc_now())
    training_runs: int = 0
    examples_seen: int = 0
    last_training_file: str | None = None
    smoothing_alpha: float = 1.0
    test_size: float = 0.2
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    threshold: float | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_labeled_csv(path: Path, text_column: str, label_column: str) -> tuple[list[str], list[str]]:
    messages: list[str] = []
    labels: list[str] = []

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        missing = {text_column, label_column} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required column(s): {', '.join(sorted(missing))}")

        for row_number, row in enumerate(reader, start=2):
            message = (row.get(text_column) or "").strip()
            label = (row.get(label_column) or "").strip().lower()

            if not message:
                raise ValueError(f"Row {row_number} has an empty message.")
            if label not in LABELS:
                raise ValueError(
                    f"Row {row_number} has invalid label {label!r}. "
                    f"Expected one of: {', '.join(LABELS)}."
                )

            messages.append(message)
            labels.append(label)

    if not messages:
        raise ValueError("CSV has no training examples.")

    return messages, labels


def require_sklearn() -> dict[str, Any]:
    try:
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            make_scorer,
            recall_score,
        )
        from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline
        from sklearn.svm import LinearSVC
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: scikit-learn. Install it with:\n"
            "  pip install -r requirements.txt"
        ) from exc

    return {
        "HashingVectorizer": HashingVectorizer,
        "LogisticRegression": LogisticRegression,
        "MultinomialNB": MultinomialNB,
        "Pipeline": Pipeline,
        "LinearSVC": LinearSVC,
        "GridSearchCV": GridSearchCV,
        "StratifiedKFold": StratifiedKFold,
        "train_test_split": train_test_split,
        "accuracy_score": accuracy_score,
        "classification_report": classification_report,
        "confusion_matrix": confusion_matrix,
        "make_scorer": make_scorer,
        "recall_score": recall_score,
    }


def build_model(alpha: float = 1.0) -> Any:
    sklearn = require_sklearn()
    HashingVectorizer = sklearn["HashingVectorizer"]
    MultinomialNB = sklearn["MultinomialNB"]
    Pipeline = sklearn["Pipeline"]

    return Pipeline(
        steps=[
            (
                "vectorizer",
                HashingVectorizer(
                    alternate_sign=False,
                    n_features=2**20,
                    ngram_range=(1, 2),
                    norm=None,
                    lowercase=True,
                ),
            ),
            (
                "classifier",
                MultinomialNB(alpha=alpha),
            ),
        ]
    )


def resolve_model_path(model_path: Path) -> Path:
    resolved = model_path.resolve()
    allowed_root = (Path.cwd() / "models").resolve()

    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(
            f"Model path must stay inside {allowed_root} because pickle model files "
            "must not be loaded from arbitrary locations."
        ) from exc

    return resolved


def load_bundle(model_path: Path) -> tuple[Any, ModelMetadata, bool]:
    model_path = resolve_model_path(model_path)
    if not model_path.exists():
        return build_model(), ModelMetadata(), False

    with model_path.open("rb") as file:
        bundle = pickle.load(file)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"{model_path} is not a valid model bundle.")

    metadata = ModelMetadata(**bundle.get("metadata", {}))
    return bundle["model"], metadata, True


def save_bundle(model_path: Path, model: Any, metadata: ModelMetadata) -> None:
    model_path = resolve_model_path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump({"model": model, "metadata": asdict(metadata)}, file)


def validation_summary(labels: list[str], predictions: list[str]) -> dict[str, Any]:
    sklearn = require_sklearn()
    report = sklearn["classification_report"](
        labels,
        predictions,
        labels=list(LABELS),
        zero_division=0,
        output_dict=True,
    )
    matrix = sklearn["confusion_matrix"](labels, predictions, labels=list(LABELS))

    return {
        "accuracy": float(sklearn["accuracy_score"](labels, predictions)),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": list(LABELS),
    }


def print_metrics(metrics: dict[str, Any]) -> None:
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print("\nClassification report:")
    for label in LABELS:
        row = metrics["classification_report"][label]
        print(
            f"{label:>8}  precision={row['precision']:.4f} "
            f"recall={row['recall']:.4f} f1={row['f1-score']:.4f} "
            f"support={int(row['support'])}"
        )
    print("Confusion matrix:")
    print(f"labels={metrics['labels']}")
    print(metrics["confusion_matrix"])


def validate_fraction(value: float, name: str) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be greater than 0 and less than 1.")


def validate_non_negative(value: float, name: str) -> None:
    if value < 0.0:
        raise ValueError(f"{name} must be greater than or equal to 0.")


def train(args: argparse.Namespace) -> None:
    validate_fraction(args.test_size, "--test-size")
    validate_non_negative(args.alpha, "--alpha")
    if args.threshold is not None:
        validate_fraction(args.threshold, "--threshold")

    data_path = Path(args.data)
    model_path = resolve_model_path(Path(args.model))
    messages, labels = read_labeled_csv(data_path, args.text_column, args.label_column)
    sklearn = require_sklearn()
    train_messages, validation_messages, train_labels, validation_labels = sklearn[
        "train_test_split"
    ](
        messages,
        labels,
        test_size=args.test_size,
        stratify=labels,
        random_state=42,
    )
    model, metadata, loaded_existing = load_bundle(model_path)
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "alpha"):
        classifier.alpha = args.alpha

    features = model.named_steps["vectorizer"].transform(train_messages)
    classifier.partial_fit(features, train_labels, classes=list(LABELS))
    validation_predictions = predict_labels(model, validation_messages, args.threshold)
    metrics = validation_summary(validation_labels, list(validation_predictions))

    metadata.updated_at = utc_now()
    metadata.training_runs += 1
    metadata.examples_seen += len(train_messages)
    metadata.last_training_file = str(data_path)
    metadata.smoothing_alpha = args.alpha
    metadata.test_size = args.test_size
    metadata.validation_metrics = metrics
    metadata.threshold = args.threshold

    save_bundle(model_path, model, metadata)

    source = "updated existing" if loaded_existing else "created new"
    print(f"Training complete: {source} model at {model_path}")
    print(f"Training examples used this run: {len(train_messages)}")
    print(f"Validation examples held out: {len(validation_messages)}")
    print(f"Total examples seen: {metadata.examples_seen}")
    print_metrics(metrics)


def build_tuning_candidates(alpha: float) -> list[dict[str, Any]]:
    sklearn = require_sklearn()
    HashingVectorizer = sklearn["HashingVectorizer"]
    LogisticRegression = sklearn["LogisticRegression"]
    MultinomialNB = sklearn["MultinomialNB"]
    Pipeline = sklearn["Pipeline"]
    LinearSVC = sklearn["LinearSVC"]

    def vectorizer() -> Any:
        return HashingVectorizer(
            alternate_sign=False,
            n_features=2**20,
            ngram_range=(1, 2),
            norm=None,
            lowercase=True,
        )

    return [
        {
            "name": "multinomial_nb",
            "pipeline": Pipeline([("vectorizer", vectorizer()), ("classifier", MultinomialNB())]),
            "params": {"classifier__alpha": [0.25, 0.5, alpha, 1.5, 2.0]},
        },
        {
            "name": "logistic_regression",
            "pipeline": Pipeline(
                [
                    ("vectorizer", vectorizer()),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "params": {"classifier__C": [0.25, 0.5, 1.0, 2.0]},
        },
        {
            "name": "linear_svc",
            "pipeline": Pipeline(
                [
                    ("vectorizer", vectorizer()),
                    ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
                ]
            ),
            "params": {"classifier__C": [0.25, 0.5, 1.0, 2.0]},
        },
    ]


def scorer_for(name: str) -> str | Any:
    if name == "macro_f1":
        return "f1_macro"
    if name == "untrust_recall":
        sklearn = require_sklearn()
        return sklearn["make_scorer"](sklearn["recall_score"], pos_label=UNTRUST_LABEL)
    if name == "accuracy":
        return "accuracy"
    raise ValueError("Scoring must be one of: macro_f1, untrust_recall, accuracy.")


def tune(args: argparse.Namespace) -> None:
    validate_non_negative(args.alpha, "--alpha")

    messages, labels = read_labeled_csv(
        Path(args.data),
        args.text_column,
        args.label_column,
    )
    sklearn = require_sklearn()
    cv = sklearn["StratifiedKFold"](n_splits=args.cv, shuffle=True, random_state=42)
    scoring = scorer_for(args.scoring)

    best_name = ""
    best_score = -1.0
    best_estimator = None
    results: list[dict[str, Any]] = []

    for candidate in build_tuning_candidates(args.alpha):
        search = sklearn["GridSearchCV"](
            candidate["pipeline"],
            candidate["params"],
            cv=cv,
            scoring=scoring,
            n_jobs=args.n_jobs,
        )
        search.fit(messages, labels)
        result = {
            "model": candidate["name"],
            "best_score": float(search.best_score_),
            "best_params": search.best_params_,
        }
        results.append(result)
        print(json.dumps(result, indent=2))

        if search.best_score_ > best_score:
            best_name = candidate["name"]
            best_score = float(search.best_score_)
            best_estimator = search.best_estimator_

    summary = {
        "scoring": args.scoring,
        "cv": args.cv,
        "best_model": best_name,
        "best_score": best_score,
        "results": results,
    }

    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Tuning summary written to {args.output}")

    if args.save_best:
        if best_estimator is None:
            raise RuntimeError("No tuned estimator was produced.")
        model_path = resolve_model_path(Path(args.model))
        metadata = ModelMetadata(
            updated_at=utc_now(),
            training_runs=1,
            examples_seen=len(messages),
            last_training_file=str(args.data),
            smoothing_alpha=args.alpha,
            validation_metrics=summary,
        )
        save_bundle(model_path, best_estimator, metadata)
        print(f"Best tuned model saved to {model_path}")


def create_version(args: argparse.Namespace) -> None:
    model_path = resolve_model_path(Path(args.model))
    versions_dir = Path(args.versions_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"No model found at {model_path}. Train a model first.")

    _, metadata, _ = load_bundle(model_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    version = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    version_dir = versions_dir / version
    version_dir.mkdir(parents=True, exist_ok=False)

    version_model_path = version_dir / model_path.name
    version_metadata_path = version_dir / "metadata.json"
    shutil.copy2(model_path, version_model_path)

    version_metadata = asdict(metadata)
    version_metadata["version"] = version
    version_metadata["note"] = args.note
    version_metadata["source_model"] = str(model_path)
    version_metadata["version_model"] = str(version_model_path)

    version_metadata_path.write_text(
        json.dumps(version_metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(f"Version created: {version}")
    print(f"Model: {version_model_path}")
    print(f"Metadata: {version_metadata_path}")


def predict_labels(model: Any, texts: list[str], threshold: float | None = None) -> list[str]:
    if threshold is None:
        return list(model.predict(texts))

    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "predict_proba"):
        raise ValueError("Threshold-based prediction requires a model with predict_proba.")
    if UNTRUST_LABEL not in classifier.classes_:
        raise ValueError(f"Model classes do not include {UNTRUST_LABEL!r}.")

    probabilities = model.predict_proba(texts)
    untrust_index = list(classifier.classes_).index(UNTRUST_LABEL)
    return [
        UNTRUST_LABEL if row[untrust_index] >= threshold else "trust"
        for row in probabilities
    ]


def predict_texts(
    model: Any,
    texts: Iterable[str],
    threshold: float | None = None,
) -> list[dict[str, object]]:
    text_list = list(texts)
    predictions = predict_labels(model, text_list, threshold)

    classifier = model.named_steps["classifier"]
    results: list[dict[str, object]] = []

    if hasattr(classifier, "predict_proba"):
        probabilities = model.predict_proba(text_list)
        for text, label, row in zip(text_list, predictions, probabilities):
            scores = dict(zip(classifier.classes_, row))
            results.append(
                {
                    "message": text,
                    "prediction": label,
                    "confidence": round(float(scores[label]), 4),
                    "threshold": threshold,
                    "scores": {key: round(float(value), 4) for key, value in scores.items()},
                }
            )
    else:
        for text, label in zip(text_list, predictions):
            results.append({"message": text, "prediction": label})

    return results


def test(args: argparse.Namespace) -> None:
    if args.threshold is not None:
        validate_fraction(args.threshold, "--threshold")

    model_path = resolve_model_path(Path(args.model))
    if not model_path.exists():
        raise FileNotFoundError(f"No model found at {model_path}. Train a model first.")

    model, _, _ = load_bundle(model_path)

    if args.text:
        for result in predict_texts(model, [args.text], args.threshold):
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if not args.data:
        raise ValueError("Provide either --text or --data for testing.")

    messages, labels = read_labeled_csv(Path(args.data), args.text_column, args.label_column)
    predictions = predict_labels(model, messages, args.threshold)
    metrics = validation_summary(labels, predictions)

    print_metrics(metrics)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, version, and test a trust/untrust message classifier."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help=f"Model bundle path. Default: {DEFAULT_MODEL_PATH}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train or update a model.")
    train_parser.add_argument("--data", required=True, help="CSV with message and label columns.")
    train_parser.add_argument("--text-column", default="message", help="CSV text column name.")
    train_parser.add_argument("--label-column", default="label", help="CSV label column name.")
    train_parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Laplace smoothing value for MultinomialNB. Default: 1.0",
    )
    train_parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split size for each training run. Default: 0.2",
    )
    train_parser.add_argument(
        "--threshold",
        type=float,
        help="Optional untrust probability threshold to store in model metadata.",
    )
    train_parser.set_defaults(func=train)

    tune_parser = subparsers.add_parser("tune", help="Compare and tune candidate models.")
    tune_parser.add_argument("--data", required=True, help="CSV with message and label columns.")
    tune_parser.add_argument("--text-column", default="message", help="CSV text column name.")
    tune_parser.add_argument("--label-column", default="label", help="CSV label column name.")
    tune_parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Laplace smoothing value included in the Naive Bayes grid. Default: 1.0",
    )
    tune_parser.add_argument(
        "--scoring",
        choices=("macro_f1", "untrust_recall", "accuracy"),
        default="macro_f1",
        help="Metric used to choose the best model. Default: macro_f1",
    )
    tune_parser.add_argument("--cv", type=int, default=5, help="Cross-validation folds.")
    tune_parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Parallel jobs for GridSearchCV. Default: sklearn default.",
    )
    tune_parser.add_argument("--output", help="Optional JSON file for tuning results.")
    tune_parser.add_argument(
        "--save-best",
        action="store_true",
        help="Save the best tuned model to --model.",
    )
    tune_parser.set_defaults(func=tune)

    version_parser = subparsers.add_parser("version", help="Create an immutable model version.")
    version_parser.add_argument(
        "--versions-dir",
        default=str(DEFAULT_VERSIONS_DIR),
        help=f"Directory for versioned models. Default: {DEFAULT_VERSIONS_DIR}",
    )
    version_parser.add_argument("--note", default="", help="Optional version note.")
    version_parser.set_defaults(func=create_version)

    test_parser = subparsers.add_parser("test", help="Test model with CSV data or one message.")
    test_parser.add_argument("--data", help="CSV with message and label columns.")
    test_parser.add_argument("--text", help="Single message to classify.")
    test_parser.add_argument("--text-column", default="message", help="CSV text column name.")
    test_parser.add_argument("--label-column", default="label", help="CSV label column name.")
    test_parser.add_argument(
        "--threshold",
        type=float,
        help="Optional untrust probability threshold for classification.",
    )
    test_parser.set_defaults(func=test)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
