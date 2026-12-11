# Telco Customer Churn Prediction

This project trains a binary classifier to estimate whether a telecommunications customer will churn. It includes a data cleaning and training workflow, exploratory notebooks, a saved scikit-learn pipeline, and a FastAPI service for predictions.

The FastAPI service also provides a responsive retention dashboard. It displays held-out model performance and lets a customer care user submit a profile for churn propensity scoring and human-reviewed retention suggestions. It does not send communications or determine whether an offer will work.

## Project contents

This repository keeps the data workflow, model, API, browser dashboard, tests, and deployment files separate so each has a clear role.

| File | Purpose |
|---|---|
| `.gitignore` | Excludes local environments, caches, generated files, and other machine-specific data from Git. |
| `.dockerignore` | Keeps notebooks, tests, Git metadata, local environments, and caches out of the Docker build context while allowing the required model and metrics artifacts through. |
| `Dockerfile` | Builds the version 1.2 API image, installs only API dependencies, copies the model, metrics, and dashboard, and runs as a non-root user. |
| `README.md` | Project overview, data and model workflow, metrics, API and dashboard usage, Docker instructions, and deployment command examples. |
| `requirements.txt` | Pinned dependencies for training, notebooks, exploration, and tests. |
| `requirements-api.txt` | Pinned runtime dependencies needed by the FastAPI service and dashboard. |
| `pyproject.toml` | Pytest discovery and reporting configuration. |
| `train.py` | Runs the data split, five-fold Logistic Regression selection, final held-out evaluation, and saves the model with matching metrics. |
| `predict.py` | FastAPI application: loads and validates the model and metrics, serves the homepage and health/model-info endpoints, validates customer inputs, and returns predictions and retention guidance. |
| `templates/index.html` | Responsive browser dashboard for held-out performance, the 19-feature customer form, prediction results, and human-reviewed next steps. |
| `src/__init__.py` | Marks `src` as the project’s importable Python package. |
| `src/config.py` | Central dataset URL and numerical/categorical feature definitions shared by training and serving. |
| `src/data_ingestion.py` | Retrieves and loads the telco churn CSV used by the training workflow. |
| `src/data_cleaning.py` | Normalizes columns and values, cleans charges, encodes churn labels, and removes the customer identifier. |
| `src/validation.py` | Creates reproducible train, validation, and held-out test partitions and separates features from the target. |
| `src/preprocessing.py` | Builds the column transformations used by the model: scaling for numeric inputs and one-hot encoding for categorical inputs. |
| `src/model_training.py` | Constructs and fits the Logistic Regression preprocessing/classification pipeline. |
| `src/cross_validation.py` | Measures candidate Logistic Regression settings with stratified cross-validation. |
| `src/model_evaluation.py` | Calculates classification metrics and the confusion matrix on the supplied evaluation split. |
| `src/model_persistence.py` | Saves/loads the fitted pipeline and writes/validates held-out metrics bound to the model file’s SHA-256 digest. |
| `artifacts/churn_prediction_pipeline.joblib` | Serialized fitted preprocessing and Logistic Regression pipeline loaded by the API. Only load this trusted pickle-based artifact. |
| `artifacts/model_metrics.json` | Held-out test metrics and model metadata, including sample count, threshold, evaluation time, and model digest. |
| `notebooks/01_data_exploration.ipynb` | Learning and exploratory analysis of churn patterns, feature relationships, and customer groups. |
| `notebooks/02_model_experimentation.ipynb` | Records model experiments, cross-validation, selection, and evaluation learning context. |
| `tests/__init__.py` | Marks the test directory as a Python package. |
| `tests/test_data_cleaning.py` | Checks data normalization and churn target handling. |
| `tests/test_preprocessing.py` | Checks preprocessing behavior and transformed feature handling. |
| `tests/test_validation.py` | Checks dataset splitting and feature/target validation behavior. |
| `tests/test_predict.py` | Checks homepage, health and model-info endpoints, prediction validation and responses, retention guidance, and metrics integrity. |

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
The dashboard is available at <http://127.0.0.1:8000/>.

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

The response also includes `risk_classification`, `recommended_retention_action`, `suggested_actions`, and `decision_threshold` (currently `0.5`). A positive classification suggests a human review of customer experience and possible retention options. A negative classification suggests standard engagement, service quality, and periodic monitoring. These are decision-support suggestions only: a person must review them and confirm applicable marketing consent before outreach. Churn propensity does not predict a customer's response to a promotion.

### Model performance and metadata

`GET /model-info` returns accuracy, precision, recall, F1, and ROC-AUC from the held-out test set, together with model version, sample count, threshold, evaluation timestamp, and a SHA-256 digest of the exact served model. `train.py` writes these metrics to `artifacts/model_metrics.json` beside the serialized pipeline. The API rejects metrics when the digest does not match the model artifact. Aggregate test metrics describe overall model performance and are separate from an individual customer's probability.

The currently saved model was selected with `C=1.0` (five-fold mean cross-validation ROC-AUC `0.8420`) and evaluated on 1,409 held-out customers at threshold `0.5`:

| Metric | Held-out test result |
|---|---:|
| Accuracy | 0.8119 |
| Precision | 0.6269 |
| Recall | 0.5891 |
| F1 score | 0.6074 |
| ROC-AUC | 0.8584 |

These are aggregate model metrics, not the probability or result for any one customer. After retraining, restart the API process so it loads the newly saved model and corresponding metrics together. The hash check prevents the API from starting with metrics produced for a different model artifact.

### Docker

Build and run the immutable local image tag with:

```bash
docker build -t telco-churn-api:1.2 .
docker run --rm -p 8000:8000 telco-churn-api:1.2
```

The image runs as a non-root user and includes the API, dashboard, model pipeline, and matching metrics file. Both files under `artifacts/` must be available in the build context.

To publish version `1.2` to ECR and update an EC2 host, fill in the account, region, host, SSH key, and existing container name below. Review those deployment-specific values before running the commands. The EC2 steps replace the named container; they are documented here and have not been run.

```bash
export AWS_REGION=<your-region>
export AWS_ACCOUNT_ID=<your-account-id>
export ECR_REPOSITORY=telco-churn-api
export EC2_HOST=<ec2-user@your-ec2-host>
export SSH_KEY=<path-to-ssh-private-key>
export CONTAINER_NAME=telco-churn-api

aws ecr describe-repositories --repository-names "$ECR_REPOSITORY" --region "$AWS_REGION" >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$ECR_REPOSITORY" --region "$AWS_REGION"
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
docker build -t telco-churn-api:1.2 .
docker tag telco-churn-api:1.2 "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:1.2"
docker push "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:1.2"

ssh -i "$SSH_KEY" "$EC2_HOST" "aws ecr get-login-password --region '$AWS_REGION' | docker login --username AWS --password-stdin '$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com'"
ssh -i "$SSH_KEY" "$EC2_HOST" "docker pull '$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:1.2'"
ssh -i "$SSH_KEY" "$EC2_HOST" "docker stop '$CONTAINER_NAME' || true"
ssh -i "$SSH_KEY" "$EC2_HOST" "docker rm '$CONTAINER_NAME' || true"
ssh -i "$SSH_KEY" "$EC2_HOST" "docker run -d --name '$CONTAINER_NAME' --restart unless-stopped -p 8000:8000 '$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:1.2'"
```

The local AWS identity needs ECR push permissions, and the EC2 instance role needs ECR pull permissions. Use the operating-system login and port mapping configured for the instance.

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
