# Telco Customer Churn Prediction

A machine learning project that estimates whether a telecommunications customer is likely to leave. It includes a data preparation and model training workflow, a saved scikit-learn pipeline, exploratory notebooks, and a FastAPI prediction service.

## What the project does

- Downloads the Telco Customer Churn CSV configured in `src/config.py`.
- Cleans the data, normalizes feature values, converts `Churn` into a binary target, and removes the customer ID from the model inputs.
- Splits the data into training, validation, and test partitions. The training script uses the full 80% development partition for model selection and final training, and keeps the 20% test partition for final evaluation.
- Builds a scikit-learn pipeline that standardizes numerical features and one-hot encodes categorical features before fitting Logistic Regression.
- Compares `C` values `0.01`, `0.1`, `1.0`, and `10.0` using five-fold stratified cross-validation and mean ROC-AUC, evaluates the selected model, and saves the fitted pipeline.
- Serves churn probability and a binary prediction through a FastAPI endpoint.

## Repository layout

```text
.
├── artifacts/
│   └── churn_prediction_pipeline.joblib  # Fitted pipeline used by the API
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_experimentation.ipynb
├── src/
│   ├── config.py                         # Dataset URL and feature lists
│   ├── data_ingestion.py                 # CSV loading
│   ├── data_cleaning.py                  # Cleaning and target preparation
│   ├── validation.py                     # Train/validation/test splitting
│   ├── preprocessing.py                   # Feature transformations
│   ├── model_training.py                  # Logistic Regression pipeline
│   ├── cross_validation.py                # Stratified model selection
│   ├── model_evaluation.py                 # Classification metrics
│   └── model_persistence.py                # Save/load helpers
├── tests/                                 # Data cleaning and preprocessing tests
├── predict.py                             # FastAPI application
├── train.py                               # Training entry point
└── requirements.txt
```

## Requirements and setup

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Training downloads the dataset from the URL in `src/config.py`, so it requires network access. The dataset is not stored in this repository.

## Train and evaluate the model

Run:

```bash
python train.py
```

The script prints each cross-validation fold's ROC-AUC, the mean and standard deviation for each `C`, and the final test metrics (accuracy, precision, recall, F1, ROC-AUC, and confusion matrix). It saves the fitted preprocessing and classification pipeline to:

```text
artifacts/churn_prediction_pipeline.joblib
```

The repository includes a trained pipeline at that path so the API can be started without first running training. Retraining replaces that artifact. The artifact is a Python pickle-based file; load it only from a trusted source, and use a compatible scikit-learn version when loading it.

## Run the prediction API

From the repository root, start the service with:

```bash
uvicorn predict:app --host 127.0.0.1 --port 8000
```

The interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### Health check

```bash
curl http://127.0.0.1:8000/ping
```

### Make a prediction

Send all customer features as JSON. Categorical values are normalized to lowercase with spaces replaced by underscores before prediction.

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

The response contains `churn_probability` (between 0 and 1), `prediction` (0 or 1), and `churn_label` (`Will Not Churn` or `Will Churn`).

## Notebooks and tests

The notebooks document exploratory data analysis and model experimentation. Open them from the repository root in Jupyter:

```bash
jupyter lab
```

The project includes tests for data cleaning and preprocessing. Install `pytest` if it is not already available, then run:

```bash
python -m pip install pytest
python -m pytest
```

## Data and privacy

Raw and processed datasets, local environment files, logs, caches, and other generated artifacts are excluded from version control by `.gitignore`. Do not commit customer data, credentials, or secrets.
