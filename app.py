import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from alerting import send_webhook_alert, send_email_alert
from config import MODEL_PATH, METRICS_PATH, HISTORY_PATH, SENSOR_COLUMNS, FAILURE_THRESHOLD
from sensor_simulator import generate_readings

st.set_page_config(page_title="Predictive Maintenance", page_icon="🏭", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,130,150,.08); padding: 14px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}

model = load_model()
if model is None:
    st.error("Model not found. Run `python train_model.py` before starting the dashboard.")
    st.stop()

st.title("🏭 Predictive Maintenance Dashboard")
st.caption("Live simulated equipment telemetry • Binary failure prediction • 24-hour risk horizon")

with st.sidebar:
    st.header("Dashboard controls")
    refresh_seconds = st.slider("Refresh interval (seconds)", 2, 30, 5)
    threshold = st.slider("Alert threshold", 0.50, 0.95, FAILURE_THRESHOLD, 0.05)
    st.info("Demo mode: readings are simulated. Connect validated plant telemetry before operational use.")

st_autorefresh(interval=refresh_seconds * 1000, key="sensor_refresh")
current = generate_readings()
X = current[SENSOR_COLUMNS]
current["failure_probability"] = model.predict_proba(X)[:, 1]
current["status"] = np.where(current["failure_probability"] >= threshold, "HIGH RISK", "Normal")
current["failure_probability_pct"] = current["failure_probability"] * 100

# Append current readings to local history for trend charts.
HISTORY_PATH.parent.mkdir(exist_ok=True)
history_cols = ["timestamp", "machine_id"] + SENSOR_COLUMNS + ["failure_probability"]
if HISTORY_PATH.exists():
    history = pd.read_csv(HISTORY_PATH)
else:
    history = pd.DataFrame(columns=history_cols)
history = pd.concat([history, current[history_cols]], ignore_index=True).tail(1000)
history.to_csv(HISTORY_PATH, index=False)

high_risk = current[current["failure_probability"] >= threshold]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Machines monitored", len(current))
c2.metric("Healthy / normal", int((current["status"] == "Normal").sum()))
c3.metric("High-risk machines", len(high_risk), delta="Requires attention" if len(high_risk) else "No active alerts")
c4.metric("Average failure probability", f"{current['failure_probability'].mean():.1%}")

st.subheader("Live machine status")
display = current[["machine_id"] + SENSOR_COLUMNS + ["failure_probability_pct", "status"]].copy()
display["failure_probability_pct"] = display["failure_probability_pct"].map(lambda x: f"{x:.1f}%")
st.dataframe(display, use_container_width=True, hide_index=True)

left, right = st.columns(2)
with left:
    st.subheader("Failure probability by machine")
    fig = px.bar(
        current, x="machine_id", y="failure_probability_pct",
        color="status", text_auto=".1f",
        labels={"failure_probability_pct": "Failure probability (%)", "machine_id": "Machine"},
        color_discrete_map={"Normal": "#16a34a", "HIGH RISK": "#dc2626"},
    )
    fig.add_hline(y=threshold * 100, line_dash="dash", annotation_text=f"Alert threshold {threshold:.0%}")
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Sensor readings")
    metric = st.selectbox("Choose sensor metric", SENSOR_COLUMNS)
    fig2 = px.bar(current, x="machine_id", y=metric, color="status",
                  color_discrete_map={"Normal": "#2563eb", "HIGH RISK": "#dc2626"})
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("🚨 Real-time alerts")
if high_risk.empty:
    st.success(f"No machines exceed the current {threshold:.0%} alert threshold.")
else:
    for _, row in high_risk.iterrows():
        st.error(f"{row['machine_id']}: predicted failure probability {row['failure_probability']:.1%} within 24 hours.")
        col_a, col_b = st.columns([1, 3])
        with col_a:
            if st.button(f"Send webhook: {row['machine_id']}", key=f"webhook_{row['machine_id']}"):
                values = {name: (None if pd.isna(row[name]) else float(row[name])) for name in SENSOR_COLUMNS}
                ok, message = send_webhook_alert(row["machine_id"], row["failure_probability"], values)
                st.success(message) if ok else st.warning(message)
        with col_b:
            if st.button(f"Send email: {row['machine_id']}", key=f"email_{row['machine_id']}"):
                ok, message = send_email_alert(row["machine_id"], row["failure_probability"])
                st.success(message) if ok else st.warning(message)

st.subheader("Recent sensor trend")
if len(history):
    history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce", utc=True)
    chosen_machine = st.selectbox("Machine trend", sorted(history["machine_id"].dropna().unique()))
    trend_metric = st.selectbox("Trend metric", SENSOR_COLUMNS, key="trend_metric")
    trend = history[history["machine_id"] == chosen_machine].tail(100)
    fig3 = px.line(trend, x="timestamp", y=trend_metric, markers=True,
                   title=f"{chosen_machine} — {trend_metric}")
    st.plotly_chart(fig3, use_container_width=True)

with st.expander("Model evaluation (synthetic training data)"):
    metrics = load_metrics()
    if metrics:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        m2.metric("Precision", f"{metrics['precision']:.3f}")
        m3.metric("Recall", f"{metrics['recall']:.3f}")
        m4.metric("F1 score", f"{metrics['f1_score']:.3f}")
        m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        st.caption(metrics.get("note", ""))
        st.write("Confusion matrix (rows = actual, columns = predicted):")
        st.write(metrics["confusion_matrix"])

st.caption("Decision-support demonstration only. Predictions are not guarantees; inspect equipment and follow site safety procedures.")
