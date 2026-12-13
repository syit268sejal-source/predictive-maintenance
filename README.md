# Predictive Maintenance Dashboard with Real-Time Alerts

A student-ready end-to-end demonstration using simulated industrial sensor data,
a Random Forest binary classifier, Streamlit, Plotly, optional webhook/email alerts,
and Docker.

## Features

- Five sensor metrics: temperature, vibration, pressure, rotational speed, and current.
- Historical labeled data generation for a failure-within-24-hours classification task.
- Missing-value handling with a median imputer inside the model pipeline.
- Random Forest model training and evaluation.
- Live simulated readings for six machines.
- Interactive dashboard with sensor values, failure probabilities, trends, and alert threshold.
- Optional user-triggered webhook or SMTP email notifications.
- Dockerfile and Docker Compose deployment.

## Important scope note

The included data is synthetic. Its labels are generated using a simulated risk formula
for learning and demonstration. This is NOT an industrially validated predictive model.
For real use, replace the generated dataset with timestamped plant telemetry and
maintenance records. Define the target carefully: `failure_within_24h = 1` only when
a confirmed failure occurs within 24 hours after the observation timestamp. Prevent
data leakage by splitting chronologically by machine/time for production validation.

## 1. Requirements

- Python 3.10 or newer (Python 3.11 recommended)
- VS Code or another Python editor
- Internet connection for initial package installation
- Docker Desktop (optional, for container deployment)

## 2. Run locally (Windows PowerShell)

Open a terminal in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
streamlit run app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501.

If PowerShell blocks activation, run:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
and activate the environment again.

## 3. Run locally (macOS/Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
streamlit run app.py
```

## 4. Configure alerts

The dashboard displays alerts when predicted probability is at or above the selected
threshold (default 70%). Notification buttons are provided for each high-risk machine.

For a webhook:
1. Copy `.env.example` to `.env`.
2. Set `ALERT_WEBHOOK_URL` to your approved webhook receiver.
3. Restart the app/container.
4. Click the relevant Send webhook button on a high-risk alert.

For email, provide SMTP host, port, username, password, sender, and recipient in `.env`.
Do not commit `.env` or credentials to GitHub. Use a test mailbox or approved SMTP
service. Some providers require an app password or OAuth rather than an account password.

## 5. Docker deployment

Install and start Docker Desktop, then run:

```bash
docker compose up --build -d
```

Open http://localhost:8501.

Check logs:
```bash
docker compose logs -f
```

Stop:
```bash
docker compose down
```

The `data/` and `models/` folders are mounted as volumes so generated history and model
artifacts persist outside the container.

## 6. Project structure

```text
predictive_maintenance_project/
├── app.py
├── alerting.py
├── config.py
├── sensor_simulator.py
├── generate_dataset.py
├── train_model.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── .gitignore
├── README.md
├── data/
└── models/
```

## 7. Model evaluation

Training writes `models/model_metrics.json`, including accuracy, precision, recall,
F1-score, ROC-AUC, confusion matrix, test size, and positive label rate.

For a maintenance use case, recall is important because missed failures can be costly;
precision also matters because too many false alarms waste maintenance resources.
Choose the operating threshold using validation data and the cost of false positives
and false negatives, rather than assuming 0.70 is universally optimal.

## 8. Robustness and production improvements

- Missing data: median imputation is included in the trained pipeline.
- Sensor drift: monitor feature distributions and model performance; alert on drift
  and retrain with reviewed labels. This demo does not implement an industrial drift
  detector.
- High-velocity streams: this assignment version simulates periodic batches. For a
  production stream, place Kafka between sensors and the consumer/inference service,
  use message timestamps and IDs, and add retries, dead-letter handling, and monitoring.
- Reliability: persist data in a time-series database, add authentication, TLS, access
  control, audit logs, model versioning, health checks, and alert deduplication.
- Validation: evaluate on a chronological, machine-separated holdout set and compare
  against a simple baseline before any operational use.

## 9. Suggested demonstration

1. Start the dashboard.
2. Point out the five sensor metrics.
3. Explain that each refresh simulates new sensor readings.
4. Show the Random Forest failure probability for each machine.
5. Explain the configurable 70% alert threshold.
6. Demonstrate a webhook/email only after configuring a test endpoint.
7. Open model evaluation and explain precision, recall, F1, and ROC-AUC.
8. Explain Docker deployment using `docker compose up --build -d`.

## 10. Runbook / deployment checklist

- [ ] Confirm Python or Docker version.
- [ ] Install dependencies or build the Docker image.
- [ ] Generate or load historical labeled data.
- [ ] Train and validate the model.
- [ ] Confirm model artifact exists in `models/`.
- [ ] Configure notification secrets securely, if needed.
- [ ] Start Streamlit and verify the dashboard.
- [ ] Verify new readings appear and history is written.
- [ ] Test alerts against a controlled test webhook/mailbox.
- [ ] Record model version, dataset period, metrics, and threshold.
- [ ] For production, obtain engineering approval and validate on real plant data.

## 11. Viva / explanation

**What is predictive maintenance?**
It uses equipment condition data to estimate the likelihood of future failure so
maintenance can be planned before an unexpected breakdown.

**Why use Random Forest?**
It is an ensemble of decision trees, handles nonlinear relationships, and is a useful
baseline for tabular sensor data.

**Why binary classification?**
The model predicts one of two classes: failure within the next 24 hours or no failure
within that window.

**Why five sensor metrics?**
Temperature, vibration, pressure, rotational speed, and current provide different
signals about machine operating condition.

**What is the alert threshold?**
It is the probability cutoff that decides when a prediction should be flagged. The
default is 0.70 in this demonstration.

**What does Docker do?**
Docker packages the application and its dependencies into a container to make the
environment easier to reproduce and deploy.

**What is a limitation of this project?**
The sample data and labels are simulated. Real deployment requires validated historical
maintenance records, real-time sensor integration, monitoring, and industrial testing.
