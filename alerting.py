"""Optional webhook/email alerts. Configure secrets using environment variables."""
import os
import requests

def send_webhook_alert(machine_id: str, probability: float, sensor_values: dict):
    url = os.getenv("ALERT_WEBHOOK_URL")
    if not url:
        return False, "Webhook not configured"
    payload = {
        "event": "predictive_maintenance_high_risk",
        "machine_id": machine_id,
        "failure_probability": round(float(probability), 4),
        "threshold": 0.70,
        "sensor_values": sensor_values,
    }
    try:
        response = requests.post(url, json=payload, timeout=8)
        response.raise_for_status()
        return True, "Webhook delivered"
    except requests.RequestException as exc:
        return False, f"Webhook failed: {exc}"

def send_email_alert(machine_id: str, probability: float):
    """Optional SMTP alert; credentials must be supplied as environment variables."""
    import smtplib
    from email.message import EmailMessage

    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))
    username = os.getenv("SMTP_USERNAME")
    password = os.getenv("SMTP_PASSWORD")
    recipient = os.getenv("ALERT_EMAIL_TO")
    sender = os.getenv("ALERT_EMAIL_FROM", username or "")
    if not all([host, username, password, recipient, sender]):
        return False, "SMTP settings incomplete"

    msg = EmailMessage()
    msg["Subject"] = f"Predictive maintenance alert: {machine_id}"
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(
        f"{machine_id} has a predicted failure probability of "
        f"{probability:.1%} within the next 24 hours. Please inspect the machine."
    )
    try:
        with smtplib.SMTP(host, port, timeout=10) as server:
            server.starttls()
            server.login(username, password)
            server.send_message(msg)
        return True, "Email delivered"
    except Exception as exc:
        return False, f"Email failed: {exc}"
