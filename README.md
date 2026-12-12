# Telco Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?logo=render&logoColor=white)

An end-to-end machine learning application that predicts the likelihood of telecom customer churn using Logistic Regression. The application combines a reusable scikit-learn pipeline, a FastAPI backend, Docker containerisation, and an interactive web dashboard.

**Live Demo:** https://telco-churn-api-vwfk.onrender.com/

**API Documentation:** https://telco-churn-api-vwfk.onrender.com/docs

> **Note:** The application is hosted on Render's free tier. The service may sleep after a period of inactivity. The first request after inactivity can take approximately a minute while the application starts.
>
> This project uses a public sample dataset and is intended for educational and demonstration purposes. Do not enter real or personally identifiable customer information.

---

## Table of Contents

1. [Project Background and Learning Motivation](#1-project-background-and-learning-motivation)
2. [Problem Description](#2-problem-description)
3. [Dataset and Exploratory Data Analysis](#3-dataset-and-exploratory-data-analysis)
4. [Machine Learning Workflow](#4-machine-learning-workflow)
5. [Model Performance](#5-model-performance)
6. [Application Architecture](#6-application-architecture)
7. [Running the Project Locally](#7-running-the-project-locally)
8. [API Reference](#8-api-reference)
9. [Docker and Cloud Deployment](#9-docker-and-cloud-deployment)
10. [Project Structure](#10-project-structure)
11. [Engineering Decisions](#11-engineering-decisions)
12. [Limitations and Responsible Use](#12-limitations-and-responsible-use)
13. [Future Improvements](#13-future-improvements)
14. [Author](#author)

---

## 1. Project Background and Learning Motivation

This project was inspired by the [DataTalks.Club Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp), which I am using as part of a deliberate effort to revisit machine learning and strengthen my understanding of its foundations.

I wanted to approach machine learning differently: not simply learning how to use libraries, train models, or reproduce notebook examples, but developing a deeper understanding of the reasoning and engineering principles behind each stage of the process.

The objective is to move beyond experimentation and understand how machine learning systems are developed, evaluated, packaged, deployed, and maintained as real software applications.

Through this project, I focused on:

- Understanding the problem and data before selecting an algorithm.
- Developing a structured and reproducible machine learning workflow.
- Understanding model evaluation metrics and their practical implications.
- Organising code into reusable and maintainable Python modules.
- Separating model training from model serving.
- Building a REST API to expose machine learning predictions.
- Developing an interactive interface for users to interact with the model.
- Containerising the application using Docker.
- Deploying the application to a publicly accessible cloud environment.

The broader objective is to develop the engineering discipline required to turn machine learning ideas into functional, deployable, and maintainable intelligent applications.

This project is one step in that journey.

## 2. Problem Description

Customer churn occurs when a customer stops using a company's products or services.

For telecommunications companies, retaining existing customers is an important business objective. However, retention teams have limited resources and need to identify customers who are more likely to leave so that they can prioritise appropriate retention efforts.

This project approaches the problem as a **binary classification task**.

Given a customer's demographic information, subscribed services, contract details, and billing information, the model estimates the likelihood that the customer will churn.

The application provides:

- A churn probability between 0 and 1.
- A binary prediction based on a decision threshold.
- A risk classification for dashboard display.
- Suggested retention actions to support human decision-making.

The application is designed as a decision-support tool. It does not automatically contact customers or issue retention offers.

## 3. Dataset and Exploratory Data Analysis

The project uses the public IBM Telco Customer Churn sample dataset.

Each record represents a telecom customer, with `Churn` serving as the target variable.

The dataset contains information relating to:

- Customer demographics.
- Account tenure.
- Telephone and internet services.
- Additional subscribed services.
- Contract type.
- Payment method.
- Monthly charges.
- Total charges.

### Data preparation

The data preparation workflow includes:

1. Loading the dataset.
2. Normalising column names and categorical values.
3. Converting `TotalCharges` into a numeric representation.
4. Preparing the target variable for binary classification.
5. Separating features from the target.
6. Splitting the data into development and test sets.

Exploratory analysis and model experimentation are documented in the notebooks directory.

**Notebooks:**
- `notebooks/01_data_exploration.ipynb`
- `notebooks/02_model_experimentation.ipynb`

## 4. Machine Learning Workflow

The selected algorithm is **Logistic Regression**, implemented using scikit-learn.

The training workflow is separated into reusable Python modules rather than being confined to a notebook.

### Training pipeline

```mermaid
flowchart TD
    A[Dataset] --> B[Data Ingestion]
    B --> C[Data Cleaning]
    C --> D[Development and Test Split]
    D --> E[Preprocessing]
    E --> F[Cross Validation and Model Selection]
    F --> G[Final Model Training]
    G --> H[Model Evaluation]
    H --> I[Save Trained Pipeline]
    I --> J[FastAPI Application]
    J --> K[Dashboard and Prediction API]
```

### Main stages

**1. Data splitting**

The dataset is divided into a development set and a held-out test set. The test set is reserved for final evaluation.

**2. Model selection**

Logistic Regression is evaluated using stratified cross-validation, with regularisation strength `C` considered during model selection.

**3. Preprocessing**

The scikit-learn pipeline combines:

- Standard scaling for numerical features.
- One-hot encoding for categorical features.
- Logistic Regression for classification.

Keeping preprocessing inside the pipeline ensures that the transformations used during training are also applied during prediction.

**4. Model persistence**

The fitted pipeline is saved as:

`artifacts/churn_prediction_pipeline.joblib`

The API loads this trained pipeline to generate predictions without retraining the model whenever the application starts.

## 5. Model Performance

The following results were obtained from the held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 81.19% |
| Precision | 62.69% |
| Recall | 58.91% |
| F1 Score | 60.74% |
| ROC-AUC | 85.84% |
| Decision Threshold | 0.50 |

### Understanding the results

**Accuracy — 81.19%**

The proportion of all test observations classified correctly.

**Precision — 62.69%**

Among customers predicted to churn, approximately 62.69% actually churned.

**Recall — 58.91%**

The model identified approximately 58.91% of the customers who actually churned.

**F1 Score — 60.74%**

The harmonic mean of precision and recall, providing a combined measure of the two.

**ROC-AUC — 85.84%**

Measures how effectively the model distinguishes between churners and non-churners across different classification thresholds.

### Interpretation

Accuracy alone is insufficient for evaluating churn prediction because the target classes are imbalanced.

Precision and recall provide additional insight into the model's ability to identify customers at risk of leaving.

The decision threshold of 0.50 determines how the predicted probability is converted into a binary classification. Different business objectives may require a different threshold.

The application also exposes model evaluation information through the `/model-info` endpoint.

## 6. Application Architecture

The project separates model development from model serving.

The trained machine learning pipeline is loaded by a FastAPI application, which exposes prediction endpoints and serves the web dashboard.

```mermaid
flowchart LR
    A[User] --> B[Web Dashboard]
    B --> C[FastAPI]
    C --> D[Input Validation]
    D --> E[Trained ML Pipeline]
    E --> F[Prediction]
    F --> G[Risk Classification]
    G --> H[Dashboard Response]
```

### Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy and Pandas | Data manipulation |
| scikit-learn | Preprocessing and machine learning |
| Joblib | Model persistence |
| FastAPI | REST API development |
| Pydantic | Request validation |
| HTML | Dashboard structure |
| CSS | Dashboard styling |
| JavaScript | Dashboard interactions |
| Docker | Application containerisation |
| Render | Cloud hosting |

## 7. Running the Project Locally

### Prerequisites

- Python environment compatible with the project dependencies.
- Git.
- Internet connection for downloading the dataset during training.

### Clone the repository

```bash
git clone https://github.com/Vincent-kiptoo/Telco-Customer-Churn-Prediction.git

cd Telco-Customer-Churn-Prediction
```

### Create a virtual environment

```bash
python -m venv env
```

Activate it on Linux:

```bash
source env/bin/activate
```

On Windows:

```bash
env\Scripts\activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Train the model

```bash
python train.py
```

This executes the training workflow and saves the trained pipeline under the `artifacts/` directory.

A trained pipeline is already included in the repository, so retraining is not necessary just to run the application.

### Start the API

```bash
uvicorn predict:app --host 127.0.0.1 --port 8000
```

Open the following addresses:

| Resource | URL |
|---|---|
| Dashboard | http://127.0.0.1:8000/ |
| API documentation | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/ping |
| Model information | http://127.0.0.1:8000/model-info |

### Run tests

```bash
python -m pip install pytest

python -m pytest
```

## 8. API Reference

The FastAPI application exposes the following endpoints.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the web dashboard |
| GET | `/ping` | Application health check |
| GET | `/model-info` | Returns model information and evaluation metrics |
| POST | `/predict` | Generates a churn prediction |
| GET | `/docs` | Interactive API documentation |

### Prediction request

The `/predict` endpoint accepts customer information as JSON.

Example:

```bash
curl -X POST https://telco-churn-api-vwfk.onrender.com/predict \
  -H "Content-Type: application/json" \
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

### Prediction response fields

The API returns information including:

| Field | Description |
|---|---|
| `churn_probability` | Estimated churn score |
| `prediction` | Binary prediction |
| `churn_label` | Human-readable prediction label |
| `decision_threshold` | Threshold used for classification |
| `risk_classification` | Assigned risk category |
| `recommended_retention_action` | Suggested retention action |
| `suggested_actions` | Additional follow-up suggestions |
| `marketing_notice` | Human-review and consent reminder |

Invalid request data is handled through FastAPI/Pydantic validation.

For complete request and response schemas, visit the [interactive API documentation](https://telco-churn-api-vwfk.onrender.com/docs).

## 9. Docker and Cloud Deployment

The application is containerised using Docker and deployed as a Render web service.

### Containerisation

The Dockerfile defines the application environment, installs the API dependencies, and copies the required application files into the image.

The image includes:

- `predict.py`
- `src/`
- `artifacts/`
- `templates/`
- `static/`

The application runs under a non-root user inside the container.

### Build the Docker image locally

```bash
docker build -t telco-churn-api:1.2 .
```

### Run the container locally

```bash
docker run --rm -p 8000:8000 telco-churn-api:1.2
```

Open:

http://localhost:8000/

### Cloud deployment

| Setting | Value |
|---|---|
| Hosting platform | Render |
| Service type | Web service |
| Runtime | Docker |
| Deployment branch | `main` |
| Health check | `/ping` |
| Public application | https://telco-churn-api-vwfk.onrender.com/ |

The repository is connected to Render. Pushing changes to the connected GitHub branch triggers an automatic deployment.

### Deployment considerations

- **Cold starts:** Free services can sleep after inactivity. The first request may take longer.
- **Container image:** The Dockerfile defines the environment used to run the application.
- **Model persistence:** The trained model is packaged into the image from the repository.
- **Automatic deployment:** New commits pushed to the connected branch trigger a redeployment.
- **Availability:** Free-tier hosting is suitable for demonstrations and learning, not guaranteed production availability.

## 10. Project Structure

```text
Telco-Customer-Churn-Prediction/
│
├── artifacts/
│   ├── churn_prediction_pipeline.joblib
│   └── model_metrics.json
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_experimentation.ipynb
│
├── src/
│   ├── config.py
│   ├── data_ingestion.py
│   ├── data_cleaning.py
│   ├── validation.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── cross_validation.py
│   ├── model_evaluation.py
│   └── model_persistence.py
│
├── static/
│   ├── app.js
│   └── styles.css
│
├── templates/
│   └── index.html
│
├── tests/
│
├── predict.py
├── train.py
├── Dockerfile
├── requirements.txt
├── requirements-api.txt
├── pyproject.toml
├── .dockerignore
├── .gitignore
└── README.md
```

## 11. Engineering Decisions

### Why Logistic Regression?

Logistic Regression provides a useful baseline for binary classification. It is computationally efficient and offers a relatively interpretable starting point for understanding customer churn.

### Why use a scikit-learn Pipeline?

Combining preprocessing and the estimator in a single pipeline helps maintain consistency between training and inference.

It also helps prevent preprocessing leakage during cross-validation.

### Why separate training and prediction?

Training and serving have different responsibilities.

`train.py` handles the model training workflow, while `predict.py` loads the persisted pipeline and serves predictions.

This separation makes the application easier to maintain and deploy.

### Why FastAPI?

FastAPI provides request validation, automatic API documentation, and a convenient way to expose the trained model through HTTP endpoints.

### Why Docker?

Docker packages the application and its dependencies into a consistent runtime environment.

This makes it easier to reproduce the application across development and deployment environments.

### Why Render?

Render provides a straightforward way to deploy a Docker-based web application and expose it through a public HTTPS URL.

## 12. Limitations and Responsible Use

This project is an educational demonstration, not a production-ready churn management system.

Important limitations include:

- **Dataset limitations:** The model uses a public sample dataset. Performance on a real telecom operator's customer base may differ.
- **Class imbalance:** Accuracy does not fully describe performance on the minority churn class.
- **Probability calibration:** Model scores should not automatically be interpreted as perfectly calibrated probabilities.
- **Sensitive features:** The dataset includes demographic variables such as gender and senior-citizen status. Their use requires fairness and impact assessment.
- **Human oversight:** Retention recommendations should be reviewed by a person before action.
- **Security:** The public demonstration does not implement authentication or rate limiting.
- **Monitoring:** Production use would require monitoring for data drift, model degradation, and changes in customer behaviour.
- **Model compatibility:** The persisted Joblib artifact should be loaded using compatible dependency versions and only from trusted sources.

## 13. Future Improvements

- [ ] Add automated CI testing with GitHub Actions.
- [ ] Compare Logistic Regression with Random Forest and gradient-boosting models.
- [ ] Investigate decision-threshold optimisation using retention costs.
- [ ] Evaluate probability calibration.
- [ ] Add model explainability to show influential customer features.
- [ ] Implement model and data drift monitoring.
- [ ] Introduce authentication and rate limiting.
- [ ] Improve deployment observability and automated health monitoring.

## Author

**Vincent Kiptoo**

Gmail: vincentkiptoo2232@gmail.com

---

*This project represents practical learning in machine learning, software engineering, API development, containerisation, and cloud deployment.*