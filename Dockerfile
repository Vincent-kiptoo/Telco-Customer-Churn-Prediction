FROM python:3.14.11-slim

LABEL org.opencontainers.image.title="Telco Customer Churn API" \
      org.opencontainers.image.version="1.2"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app \
       --create-home --home-dir /home/app app

COPY requirements-api.txt .

RUN python -m pip install --no-cache-dir \
    -r requirements-api.txt

COPY --chown=app:app predict.py ./predict.py
COPY --chown=app:app src/ ./src/
COPY --chown=app:app artifacts/churn_prediction_pipeline.joblib artifacts/model_metrics.json ./artifacts/
COPY --chown=app:app templates/ ./templates/
COPY --chown=app:app static/ ./static/

USER app

EXPOSE 8000

CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]
