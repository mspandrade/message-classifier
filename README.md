# Message Trust Classifier

Python/scikit-learn CLI for classifying messages as:

- `trust`
- `untrust`

The dataset must be a CSV with these columns:

```csv
message,label
"normal support question",trust
"message containing illegal context",untrust
```

## Install

```powershell
pip install -r requirements.txt
```

## Train

Training updates the previous model at `models/message_classifier.joblib` when it exists.
Each run keeps a stratified validation split so metrics are reported on held-out data.

```powershell
python message_classifier.py train --data data/messages.csv --test-size 0.2 --alpha 1.0
```

`--alpha` controls Laplace smoothing for `MultinomialNB`. The default is `1.0`.

## Tune Models

Compare `MultinomialNB`, `LogisticRegression`, and `LinearSVC` with cross-validation.

```powershell
python message_classifier.py tune --data data/messages.csv --scoring macro_f1 --output tuning_results.json
```

For this use case, `untrust_recall` can be a better target when missing illegal context is more costly than false positives.

```powershell
python message_classifier.py tune --data data/messages.csv --scoring untrust_recall --save-best
```

## Test

Evaluate a labeled CSV:

```powershell
python message_classifier.py test --data data/messages.csv
```

Classify one message:

```powershell
python message_classifier.py test --text "How do I reset my password?"
```

Use `--threshold` to classify as `untrust` when the model probability reaches that value.

```powershell
python message_classifier.py test --text "example message" --threshold 0.7
```

## Version

Create a timestamped immutable copy of the current model:

```powershell
python message_classifier.py version --note "baseline validation run"
```

## Safety Note

The model is stored as a pickle file because sklearn estimators are Python objects.
Only load model files you created and keep model paths inside the project `models/` directory.
