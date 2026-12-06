import os
import sqlite3
import smtplib
import pandas as pd
import numpy as np
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from flask import Flask, render_template, request, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

app = Flask(__name__)

# ================= CONFIG =================
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = "blessydavisha03@gmail.com"
SENDER_PASSWORD ="ncofrhvwnhscromx"
RECEIVER_EMAIL = "jeyablessy03@gmail.com"

RISK_THRESHOLD = 0.7
CSV_FILE = "supplier_defect_dataset.csv"
DB_FILE = "alerts.db"

model = None
supplier_df = None
metrics = {}
feature_importance = {}

# ================= DATABASE =================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            supplier_id TEXT,
            risk_score REAL,
            email_sent INTEGER
        )
    """)
    conn.commit()
    conn.close()

def log_alert(supplier_id, risk_score):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO alerts (supplier_id, risk_score, email_sent) VALUES (?, ?, 1)",
        (supplier_id, float(risk_score))
    )
    conn.commit()
    conn.close()

def get_recent_alerts(limit=20):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        SELECT supplier_id, risk_score, timestamp
        FROM alerts
        ORDER BY timestamp DESC
        LIMIT ?
    """, (limit,))
    rows = c.fetchall()
    conn.close()

    return [
        {
            "supplier_id": r[0],
            "risk_score": float(r[1]),
            "timestamp": r[2]
        }
        for r in rows
    ]

# ================= EMAIL =================
def send_email_alert(supplier_names, risk_scores, new_supplier=False):
    if not supplier_names or not SENDER_PASSWORD:
        return False

    subject = "Supplier Defect Risk Alert"
    body = "Dear Operations Team,\n\n"

    if new_supplier:
        body += "HIGH defect risk detected for a new supplier.\n\n"
    else:
        body += "HIGH defect risk detected for suppliers:\n\n"

    for name, score in zip(supplier_names, risk_scores):
        body += f"Supplier: {name}\nRisk Score: {float(score):.2f}\n\n"

    body += "Take action.\n\nRegards,\nSystem"

    msg = MIMEMultipart()
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()
        print("📧 Email sent")
        return True
    except Exception as e:
        print("Email error:", e)
        return False

# ================= MODEL =================
def generate_sample_data(n=50):
    np.random.seed(42)

    df = pd.DataFrame({
        "Supplier_ID": [f"SUP_{i:03d}" for i in range(n)],
        "Order_Quantity": np.random.randint(300, 1000, n),
        "Delivery_Delay": np.random.randint(0, 10, n),
        "Previous_Defect_Rate": np.random.uniform(0.3, 6.0, n),
    })

    risk_score = (
        df["Previous_Defect_Rate"] * 0.115 +
        df["Delivery_Delay"] * 0.042 +
        df["Order_Quantity"] * 0.00027
    ).clip(0, 0.99)

    df["Defective"] = (risk_score > 0.7).astype(int)

    df.to_csv(CSV_FILE, index=False)
    return df

def load_and_train():
    global model, supplier_df, metrics, feature_importance

    if not os.path.exists(CSV_FILE):
        supplier_df = generate_sample_data()
    else:
        supplier_df = pd.read_csv(CSV_FILE)

    X = supplier_df[[
        "Order_Quantity",
        "Delivery_Delay",
        "Previous_Defect_Rate"
    ]]
    y = supplier_df["Defective"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, max_depth=10)
    model.fit(X_train, y_train)

    supplier_df["Risk_Score"] = model.predict_proba(X)[:, 1]

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "auc": float(roc_auc_score(y_test, y_proba))
    }

    feature_importance = {
        k: float(v) for k, v in zip(X.columns, model.feature_importances_)
    }

# ================= ROUTES =================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/suppliers")
def suppliers():
    df = supplier_df.copy()
    df["Risk_Score"] = df["Risk_Score"].round(4)
    return jsonify(df.to_dict(orient="records"))

@app.route("/api/model_info")
def model_info():
    return jsonify({
        "metrics": metrics,
        "feature_importance": feature_importance
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json

    # ✅ DataFrame → no sklearn warning
    features = pd.DataFrame([{
        "Order_Quantity": float(data["order_quantity"]),
        "Delivery_Delay": float(data["delivery_delay"]),
        "Previous_Defect_Rate": float(data["previous_defect_rate"])
    }])

    risk_score = float(model.predict_proba(features)[0, 1])
    is_high = risk_score > RISK_THRESHOLD

    if is_high:
        send_email_alert(["NEW_SUPPLIER"], [risk_score], True)
        log_alert("NEW_SUPPLIER", risk_score)

    return jsonify({
        "risk_score": round(risk_score, 4),
        "prediction": int(is_high),
        "high_risk": bool(is_high)
    })

@app.route("/api/alerts")
def alerts():
    return jsonify(get_recent_alerts())

@app.route("/api/stats")
def stats():
    total = len(supplier_df)
    high = len(supplier_df[supplier_df["Risk_Score"] > RISK_THRESHOLD])

    return jsonify({
        "total_suppliers": total,
        "high_risk": high,
        "accuracy": metrics.get("accuracy", 0)
    })

# ================= MAIN =================
if __name__ == "__main__":
    print("🚀 Server starting...")
    init_db()
    load_and_train()
    app.run(debug=True, port=5000, use_reloader=False)