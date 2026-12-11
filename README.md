# Telco Customer Churn Prediction

This project trains a binary classifier to estimate whether a telecommunications customer will churn. It includes a data cleaning and training workflow, exploratory notebooks, a saved scikit-learn pipeline, and a FastAPI service for predictions.

## Project contents

```text
.
├── artifacts/
│   └── churn_prediction_pipeline.joblib  # Fitted preprocessing and model pipeline
├── notebooks/
│   ├── 01_data_exploration.ipynb          # Churn patterns and feature exploration
│   └── 02_model_experimentation.ipynb     # Model training and evaluation notes
├── src/
│   ├── config.py                         # Dataset URL and feature lists
│   ├── data_ingestion.py                 # CSV loading
│   ├── data_cleaning.py                  # Column, value, and target cleanup
│   ├── validation.py                     # Dataset splitting and feature/target separation
│   ├── preprocessing.py                  # Scaling and one-hot encoding
│   ├── model_training.py                 # Logistic Regression pipeline
│   ├── cross_validation.py               # Stratified cross-validation
│   ├── model_evaluation.py                # Held-out metrics
│   └── model_persistence.py                # Save/load helpers
├── tests/                                 # Currently contains empty test files
├── predict.py                             # FastAPI prediction service
├── train.py                               # Training and evaluation entry point
└── requirements.txt
```

## Data and cleaning

The source CSV URL is defined in `src/config.py`. Training downloads the dataset at runtime, so it needs network access. The CSV is not stored in this repository.

The cleaning step lowercases column names and string values, replaces spaces in values with underscores, converts `TotalCharges` to numeric, fills invalid or missing total charges with `0`, encodes `Churn` values (`yes` → `1`, `no` → `0`), and removes `customerID`. Target labels are trimmed and normalized before encoding; unrecognized labels raise an error rather than being treated as non-churn.

The configured numerical features are `tenure`, `monthlycharges`, and `totalcharges`. Remaining model inputs are treated as categorical features. The preprocessing pipeline standardizes numerical values and one-hot encodes categorical values, ignoring categories not seen during fitting.

## Setup

Use Python 3.12 or newer. The dependency versions in `requirements.txt` are pinned, and the `alpha` argument used by this project’s Logistic Regression estimator requires scikit-learn 1.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate

From the repository root, run:

```bash
python train.py
```

The workflow uses a fixed random seed (`1`) to create a 60% training, 20% validation, and 20% test split. The script tunes against the complete 80% development split using five-fold stratified cross-validation, comparing Logistic Regression `C` values of `0.01`, `0.1`, `1.0`, and `10.0` by mean ROC-AUC. It then fits the best setting on the full 80% development split and evaluates once on the held-out test split. The individual 60% and 20% training/validation partitions are prepared by the split module but are not used by `train.py` for model selection.

The model code converts each `C` setting to the equivalent `alpha = 1 / C` parameter expected by recent scikit-learn versions.

The script reports fold ROC-AUC scores, their mean and standard deviation for each setting, and test accuracy, precision, recall, F1, ROC-AUC, and the confusion matrix. It writes the fitted pipeline to:

```text
artifacts/churn_prediction_pipeline.joblib
```

One recorded run on the configured dataset selected `C=1.0` (mean cross-validation ROC-AUC `0.8420`) and produced these held-out test metrics:

| Metric | Result |
|---|---:|
| Accuracy | 0.8119 |
| Precision | 0.6269 |
| Recall | 0.5891 |
| F1 | 0.6074 |
| ROC-AUC | 0.8584 |

The confusion matrix, with actual classes as rows (`0`, `1`) and predicted classes as columns (`0`, `1`), was `[[939, 122], [143, 205]]`. Results can vary with dataset or dependency changes.

The repository includes a fitted pipeline so the API can run without training first. Retraining replaces that artifact. It is a pickle-based file: only load an artifact from a trusted source, and use a compatible scikit-learn version.

## Run the prediction API

Start the service from the repository root:

```bash
uvicorn predict:app --host 127.0.0.1 --port 8000
```

The service loads `artifacts/churn_prediction_pipeline.joblib` when `predict.py` is imported. The interactive API documentation is at <http://127.0.0.1:8000/docs>.

Check that the service is running:

```bash
curl http://127.0.0.1:8000/ping
```

Send all 19 customer features to `POST /predict`:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "gender": "Female",
    "seniorcitizen": 0,
    "partner": "Yes",
    "dependents": "No",
    "tenure": 12,
    "phoneservice": "Yes",
    "multiplelines": "No",
    "internetservice": "DSL",
    "onlinesecurity": "Yes",
    "onlinebackup": "No",
    "deviceprotection": "No",
    "techsupport": "No",
    "streamingtv": "No",
    "streamingmovies": "No",
    "contract": "Month-to-month",
    "paperlessbilling": "Yes",
    "paymentmethod": "Electronic check",
    "monthlycharges": 55.5,
    "totalcharges": 666.0
  }'
```

The API trims and normalizes categorical strings to lowercase with spaces replaced by underscores, matching training-time normalization. The response has a `churn_probability` between `0` and `1`, a `prediction` (`0` or `1`), and a `churn_label` (`Will Not Churn` or `Will Churn`).

## Notebooks and tests

The exploration notebook examines churn imbalance, categorical feature associations, numerical correlations, and churn rates by tenure group. The experimentation notebook records the base model work and the final training pipeline evaluation.

Open the notebooks from the repository root with:

```bash
jupyter lab
```

Run the automated data-cleaning, preprocessing, and data-splitting tests from the repository root with:

```bash
python -m pytest
```
