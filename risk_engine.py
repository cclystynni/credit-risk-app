from contextlib import contextmanager
import json
import math
from pathlib import Path
import sqlite3

from catboost import Pool
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
DEFAULT_DB_PATH = BASE_DIR / "credit_risk.db"
APPROVAL_THRESHOLD_PCT = 25.0

LOAN_GRADE_MAP = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
DEFAULT_ON_FILE_MAP = {"NO": 0, "N": 0, "YES": 1, "Y": 1}

HOME_OWNERSHIP_COL_MAP = {
    "RENT": "person_home_ownership_RENT",
    "OWN": "person_home_ownership_OWN",
    "OTHER": "person_home_ownership_OTHER",
    "MORTGAGE": None,
}

LOAN_INTENT_COL_MAP = {
    "EDUCATION": "loan_intent_EDUCATION",
    "HOMEIMPROVEMENT": "loan_intent_HOMEIMPROVEMENT",
    "MEDICAL": "loan_intent_MEDICAL",
    "PERSONAL": "loan_intent_PERSONAL",
    "VENTURE": "loan_intent_VENTURE",
    "DEBTCONSOLIDATION": None,
}

HOME_OWNERSHIP_LABELS = {
    "RENT": "Rent",
    "OWN": "Own",
    "OTHER": "Other",
    "MORTGAGE": "Mortgage",
}

LOAN_INTENT_LABELS = {
    "EDUCATION": "Education",
    "HOMEIMPROVEMENT": "Home Improvement",
    "MEDICAL": "Medical",
    "PERSONAL": "Personal",
    "VENTURE": "Venture",
    "DEBTCONSOLIDATION": "Debt Consolidation",
}

REQUIRED_FIELDS = (
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
    "person_home_ownership",
    "loan_intent",
)

FEATURE_GROUP_LABELS = {
    "person_age": "Age",
    "person_income": "Annual Income",
    "person_emp_length": "Employment Length",
    "loan_grade": "Loan Grade",
    "loan_amnt": "Loan Amount",
    "loan_int_rate": "Interest Rate",
    "loan_percent_income": "Loan-to-Income Ratio",
    "cb_person_default_on_file": "Prior Default",
    "cb_person_cred_hist_length": "Credit History",
    "person_home_ownership_OTHER": "Home Ownership",
    "person_home_ownership_OWN": "Home Ownership",
    "person_home_ownership_RENT": "Home Ownership",
    "loan_intent_EDUCATION": "Loan Intent",
    "loan_intent_HOMEIMPROVEMENT": "Loan Intent",
    "loan_intent_MEDICAL": "Loan Intent",
    "loan_intent_PERSONAL": "Loan Intent",
    "loan_intent_VENTURE": "Loan Intent",
}

DEFAULT_SAMPLE_EVALUATIONS = [
    ("David Chen", "Debt Consolidation", "Own", 18000.0, 67925.0, 13.5, 26.5, "D", 31.2, 0, "High Risk — Declined", None),
    ("Elena Rostova", "Medical", "Mortgage", 6400.0, 67368.0, 8.9, 9.5, "A", 5.9, 1, "Approved — Low Risk", None),
    ("Marcus Vance", "Venture", "Rent", 28500.0, 75000.0, 16.2, 38.0, "E", 41.8, 0, "High Risk — Declined", None),
    ("Sarah Jenkins", "Education", "Rent", 10000.0, 55000.0, 11.0, 18.2, "B", 12.4, 1, "Approved — Low Risk", None),
]


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict:
    """Load the serialized CatBoost model bundle from disk."""
    return joblib.load(model_path)


def aggregate_by_feature_group(feature_columns: list[str], values: list[float]) -> dict[str, float]:
    """Sum per-column values (importances or SHAP) into logical feature groups."""
    grouped: dict[str, float] = {}
    for col, val in zip(feature_columns, values):
        label = FEATURE_GROUP_LABELS.get(col, col)
        grouped[label] = grouped.get(label, 0.0) + float(val)
    return grouped


def compute_global_importances(model, feature_columns: list[str]) -> list[dict]:
    """Compute normalized global CatBoost feature importances grouped by feature."""
    raw = [float(x) for x in model.get_feature_importance()]
    grouped = aggregate_by_feature_group(feature_columns, raw)
    total = sum(grouped.values()) or 1.0
    ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {"feature": name, "importance": round((val / total) * 100, 1)}
        for name, val in ranked
    ]


def compute_shap_factors(model, feature_columns: list[str], df: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """Compute top per-applicant SHAP risk drivers using CatBoost Pool."""
    shap_row = model.get_feature_importance(Pool(df), type="ShapValues")[0]
    col_shap = [float(x) for x in shap_row[:-1]]
    grouped = aggregate_by_feature_group(feature_columns, col_shap)
    total_abs = sum(abs(v) for v in grouped.values()) or 1.0
    ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    return [
        {
            "feature": name,
            "shap_value": round(val, 4),
            "impact_pct": round((val / total_abs) * 100, 1),
            "direction": "increases_risk" if val > 0 else "reduces_risk",
        }
        for name, val in ranked
    ]


@contextmanager
def db_session(db_path: Path | None = None):
    """Open a SQLite connection, commit on success, and always close."""
    conn = sqlite3.connect(Path(db_path or DEFAULT_DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create database tables and seed initial sample applicants once."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                applicant_name TEXT NOT NULL,
                purpose TEXT NOT NULL,
                home TEXT NOT NULL,
                amount REAL NOT NULL,
                income REAL NOT NULL,
                rate REAL NOT NULL,
                lti REAL NOT NULL,
                grade TEXT NOT NULL,
                prob REAL NOT NULL,
                ok INTEGER NOT NULL,
                decision TEXT NOT NULL,
                shap_json TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        seeded = conn.execute("SELECT 1 FROM meta WHERE key = 'seeded'").fetchone()
        if not seeded:
            conn.executemany(
                """
                INSERT INTO evaluations (
                    applicant_name, purpose, home, amount, income, rate,
                    lti, grade, prob, ok, decision, shap_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                DEFAULT_SAMPLE_EVALUATIONS,
            )
            conn.execute("INSERT INTO meta (key, value) VALUES ('seeded', '1')")


def row_to_eval_dict(row: sqlite3.Row) -> dict:
    """Serialize a SQLite evaluation row into the dashboard JSON shape."""
    return {
        "id": row["id"],
        "name": row["applicant_name"],
        "purpose": row["purpose"],
        "home": row["home"],
        "amount": row["amount"],
        "income": row["income"],
        "rate": row["rate"],
        "lti": row["lti"],
        "grade": row["grade"],
        "prob": row["prob"],
        "ok": bool(row["ok"]),
        "decision": row["decision"],
        "shap": json.loads(row["shap_json"]) if row["shap_json"] else None,
        "created_at": row["created_at"],
    }


def fetch_history(db_path: Path | None = None) -> list[dict]:
    """Fetch all saved evaluations ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM evaluations ORDER BY id DESC").fetchall()
    return [row_to_eval_dict(r) for r in rows]


def clear_evaluations(db_path: Path | None = None) -> None:
    """Delete all saved evaluations."""
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM evaluations")


def delete_evaluation(eval_id: int, db_path: Path | None = None) -> bool:
    """Delete a single evaluation by id; returns True if deleted."""
    with db_session(db_path) as conn:
        cur = conn.execute("DELETE FROM evaluations WHERE id = ?", (eval_id,))
    return cur.rowcount > 0


def preprocess_input(payload: dict, feature_columns: list[str]) -> tuple[pd.DataFrame, dict]:
    """Validate and transform a raw applicant JSON payload into model features."""
    missing = [f for f in REQUIRED_FIELDS if payload.get(f) is None or str(payload.get(f)).strip() == ""]
    if missing:
        raise ValueError(f"Field wajib belum diisi: {', '.join(missing)}")

    person_age = int(float(payload["person_age"]))
    person_income = float(payload["person_income"])
    person_emp_length = float(payload["person_emp_length"])
    loan_amnt = float(payload["loan_amnt"])
    loan_int_rate = float(payload["loan_int_rate"])
    cred_hist_length = int(float(payload["cb_person_cred_hist_length"]))

    numeric_vals = (person_income, person_emp_length, loan_amnt, loan_int_rate)
    if not all(math.isfinite(v) for v in numeric_vals):
        raise ValueError("Nilai numerik tidak valid.")
    if person_age < 18 or person_age > 100:
        raise ValueError("person_age harus berada di antara 18 hingga 100 tahun.")
    if person_income <= 0:
        raise ValueError("person_income harus lebih besar dari 0.")
    if loan_amnt <= 0:
        raise ValueError("loan_amnt harus lebih besar dari 0.")
    if person_emp_length < 0 or loan_int_rate < 0 or cred_hist_length < 0:
        raise ValueError("Nilai numerik tidak boleh negatif.")
    if person_emp_length > person_age:
        raise ValueError("person_emp_length tidak boleh melebihi person_age.")
    if cred_hist_length > person_age:
        raise ValueError("cb_person_cred_hist_length tidak boleh melebihi person_age.")
    if loan_int_rate > 100:
        raise ValueError("loan_int_rate tidak boleh melebihi 100%.")

    grade_key = str(payload["loan_grade"]).strip().upper()
    if grade_key not in LOAN_GRADE_MAP:
        raise ValueError(f"loan_grade tidak valid: {payload['loan_grade']}")

    default_key = str(payload["cb_person_default_on_file"]).strip().upper()
    if default_key not in DEFAULT_ON_FILE_MAP:
        raise ValueError(f"cb_person_default_on_file tidak valid: {payload['cb_person_default_on_file']}")

    home_key = str(payload["person_home_ownership"]).strip().upper()
    if home_key not in HOME_OWNERSHIP_COL_MAP:
        raise ValueError(f"person_home_ownership tidak valid: {payload['person_home_ownership']}")

    intent_key = str(payload["loan_intent"]).strip().upper().replace(" ", "").replace("_", "")
    if intent_key not in LOAN_INTENT_COL_MAP:
        raise ValueError(f"loan_intent tidak valid: {payload['loan_intent']}")

    loan_percent_income = round(loan_amnt / person_income, 2)
    lti_ratio_pct = round((loan_amnt / person_income) * 100, 2)

    row = {
        "person_age": person_age,
        "person_income": person_income,
        "person_emp_length": person_emp_length,
        "loan_grade": LOAN_GRADE_MAP[grade_key],
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": DEFAULT_ON_FILE_MAP[default_key],
        "cb_person_cred_hist_length": cred_hist_length,
    }

    for col in HOME_OWNERSHIP_COL_MAP.values():
        if col is not None:
            row[col] = 0
    home_col = HOME_OWNERSHIP_COL_MAP[home_key]
    if home_col is not None:
        row[home_col] = 1

    for col in LOAN_INTENT_COL_MAP.values():
        if col is not None:
            row[col] = 0
    intent_col = LOAN_INTENT_COL_MAP[intent_key]
    if intent_col is not None:
        row[intent_col] = 1

    df = pd.DataFrame([row]).reindex(columns=feature_columns, fill_value=0)
    applicant_name = str(payload.get("applicant_name") or "Applicant").strip() or "Applicant"
    meta = {
        "applicant_name": applicant_name,
        "purpose": LOAN_INTENT_LABELS[intent_key],
        "home": HOME_OWNERSHIP_LABELS[home_key],
        "amount": loan_amnt,
        "income": person_income,
        "rate": loan_int_rate,
        "grade": grade_key,
        "loan_percent_income": loan_percent_income,
        "lti_ratio": lti_ratio_pct,
    }
    return df, meta


def evaluate_applicant(payload: dict, model_bundle: dict, db_path: Path | None = None) -> dict:
    """Preprocess payload, predict risk + SHAP, persist to SQLite, and return result."""
    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]
    default_class_index = list(model.classes_).index(1)

    df, meta = preprocess_input(payload, feature_columns)
    model_prediction = int(model.predict(df)[0])
    probabilities = model.predict_proba(df)[0]
    default_probability = round(float(probabilities[default_class_index]) * 100, 2)
    shap_factors = compute_shap_factors(model, feature_columns, df, top_n=5)

    is_approved = default_probability <= APPROVAL_THRESHOLD_PCT
    prediction = 0 if is_approved else 1
    decision = "Approved — Low Risk" if is_approved else "High Risk — Declined"
    status = "Low Risk" if is_approved else "High Risk"

    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO evaluations (
                applicant_name, purpose, home, amount, income, rate,
                lti, grade, prob, ok, decision, shap_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                meta["applicant_name"],
                meta["purpose"],
                meta["home"],
                meta["amount"],
                meta["income"],
                meta["rate"],
                meta["lti_ratio"],
                meta["grade"],
                default_probability,
                1 if is_approved else 0,
                decision,
                json.dumps(shap_factors),
            ),
        )
        eval_id = cur.lastrowid

    return {
        "id": eval_id,
        "prediction": prediction,
        "model_prediction": model_prediction,
        "decision": decision,
        "status": status,
        "default_probability": default_probability,
        "threshold_pct": APPROVAL_THRESHOLD_PCT,
        "lti_ratio": meta["lti_ratio"],
        "loan_percent_income": meta["loan_percent_income"],
        "grade": meta["grade"],
        "shap_factors": shap_factors,
    }
