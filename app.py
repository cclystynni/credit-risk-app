import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

import risk_engine

BASE_DIR = risk_engine.BASE_DIR
DB_PATH = risk_engine.DEFAULT_DB_PATH
HTML_FILE = "credit-risk-dashboard.html"
APPROVAL_THRESHOLD_PCT = risk_engine.APPROVAL_THRESHOLD_PCT

app = Flask(__name__)
CORS(app)

model_bundle = risk_engine.load_model_bundle()
model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]
GLOBAL_RISK_FACTORS = risk_engine.compute_global_importances(model, feature_columns)


def get_db_path() -> Path:
    """Resolve the active SQLite database path."""
    return Path(app.config.get("DB_PATH", DB_PATH))


def init_db() -> None:
    """Initialize SQLite tables for the configured DB path."""
    risk_engine.init_db(get_db_path())


def preprocess_input(payload: dict):
    """Validate and transform payload using the loaded feature columns."""
    return risk_engine.preprocess_input(payload, feature_columns)


init_db()


@app.get("/")
def index():
    """Serve the Credit Risk Assessment frontend dashboard."""
    return send_from_directory(BASE_DIR, HTML_FILE)


@app.get("/health")
def health():
    """Report server, model, and SQLite database readiness."""
    try:
        with risk_engine.db_session(get_db_path()) as conn:
            conn.execute("SELECT 1").fetchone()
        db_ok = True
    except Exception:
        db_ok = False

    model_ok = model is not None and bool(feature_columns)
    status_code = 200 if (db_ok and model_ok) else 503
    return (
        jsonify(
            {
                "status": "ok" if status_code == 200 else "degraded",
                "model_loaded": model_ok,
                "model_name": model_bundle.get("model_name", type(model).__name__),
                "database": "ok" if db_ok else "error",
            }
        ),
        status_code,
    )


@app.get("/insights")
def insights():
    """Return global model feature importances and policy threshold."""
    return jsonify(
        {
            "model_name": model_bundle.get("model_name", type(model).__name__),
            "threshold_pct": APPROVAL_THRESHOLD_PCT,
            "global_risk_factors": GLOBAL_RISK_FACTORS,
        }
    )


@app.get("/history")
def get_history():
    """Return all saved applicant evaluations ordered newest first."""
    return jsonify({"items": risk_engine.fetch_history(get_db_path())})


@app.delete("/history")
def clear_history():
    """Delete all saved applicant evaluations."""
    risk_engine.clear_evaluations(get_db_path())
    return jsonify({"cleared": True})


@app.delete("/history/<int:eval_id>")
def delete_history_item(eval_id: int):
    """Delete a single saved evaluation by id."""
    if not risk_engine.delete_evaluation(eval_id, get_db_path()):
        return jsonify({"error": "Data evaluasi tidak ditemukan."}), 404
    return jsonify({"deleted": eval_id})


@app.post("/predict")
def predict():
    """Run credit risk prediction on applicant JSON payload and persist result."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body harus berupa JSON object yang valid."}), 400

    try:
        result = risk_engine.evaluate_applicant(payload, model_bundle, get_db_path())
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
