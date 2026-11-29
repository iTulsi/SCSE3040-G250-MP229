# SCSE3040 MLOps Mini Project — G250

**Problem:** MP229 — Parcel Delivery Days (Guwahati)  
**Faculty:** Dr. Upasna Joshi  
**Batch:** 76

## Members

| Enrolment number | Member |
| --- | --- |
| S24CSEU0084 | Tulsi Sanskrati Tomar |
| S24CSEU1977 | Abhay Verma Raj |
| S24CSEU1536 | Harshiv Batra |
| S24CSEU2429 | Satyajeet |
| S24CSEU1988 | Harsh Khandelwal |

## Goal

Predict `delivery_days` for parcels using an end-to-end MLOps pipeline.

## Setup

Use Python 3.12 and run commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training requires the original MP229 `train.csv` and `later.csv` in
`data/raw/`. These files are tracked through DVC and are not committed
directly. Obtain the original files from the group dataset package.

## Data inspection and tests

```bash
python -m src.mp229.inspect_data
python -m pytest -q
```

Training-only corrections remove duplicate copies, convert Rural weights
from grams to kilograms, mark transfer sentinel values as missing, and
correct the identified target typos. Median imputation is fitted within
the model pipeline. The post-delivery tracking column is excluded.

## Training and tracking

```bash
python -m src.mp229.train
```

Model settings are read from `params.yaml`. Three random forest settings
are compared on a chronological validation split. MLflow records
experiments in `mlflow.db` and registers the original and retrained models.

Retraining uses cleaned training data plus the first 210 date-sorted later
records. Both models are evaluated on the remaining 90 records.
Version 2 achieved MAE 0.780564 days versus 2.107378 days for version 1,
meeting the required 15% improvement. Version 2 received the `champion`
alias. The selected pipeline is saved to `models/model.joblib`.

Each training execution creates additional runs and registry versions.

## Holdout predictions

```bash
python -m src.mp229.predict_holdout
```

This command loads the MLflow champion and requires its local MLflow
artifacts, which are excluded from Git. A fresh clone must regenerate
those artifacts through training before using this command.

The committed `predictions/holdout_predictions.csv` contains 250 records
with columns `record_id,prediction`. Its predictions were verified against
`models/model.joblib`. Holdout MAE is unknown because labels are withheld.

## Findings

Data findings, monitoring results and registry details are recorded in
`reports/findings.yaml`. Recalculate them if the model or data changes.

## Data validation

```bash
python -m src.mp229.validate_data
```

The canonical cleaner is `src/mp229/data_checks.py`. Training-specific
corrections apply only to the original training data. Numeric imputation
is fitted inside the model pipeline.

## Prediction API

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive documentation: http://127.0.0.1:8000/docs

GET /health returns service status. POST /predict accepts the eight
booking-time fields. It rejects distance_km above 4500 and weight_kg
below zero. The API loads `models/model.joblib`.

## Holdout prediction without MLflow artifacts

```bash
python -m src.parcel.predict
```

This uses the committed champion pipeline without retraining.

## Docker

Start Docker Desktop, then build and run:

```bash
docker build -t mp229-api:1.0 .
docker run -d --name mp229-api-check \
  -p 127.0.0.1:8029:8000 mp229-api:1.0
```

API documentation: http://127.0.0.1:8029/docs
Health endpoint: http://127.0.0.1:8029/health

Local container verification passed for health, prediction agreement
with the saved model, rejection of distance 4501 and weight -1, and
acceptance of distance 4500 and weight 0.

View logs and stop the verification container:

```bash
docker logs --tail 30 mp229-api-check
docker stop mp229-api-check
```

To restart the existing verification container:

```bash
docker start mp229-api-check
```

## Structured prediction logging

The API uses Python logging with a JSON formatter and a stdout handler.
Each successful prediction emits one JSON line containing:

- timestamp: Unix timestamp in seconds
- level: INFO
- event: prediction
- delivery_days: the returned prediction

Full request bodies and personal details are not logged. Health checks
and requests rejected by validation do not emit prediction events.

Tests cover JSON formatting, one event per successful prediction, and
the absence of prediction events for health and invalid requests.
The same behaviour was verified through the Docker container's stdout.

Rebuild the image and recreate the container after API code changes.
