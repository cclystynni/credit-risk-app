import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as app_mod


BASE_PAYLOAD = {
    "applicant_name": "Sarah Jenkins",
    "person_age": 28,
    "person_income": 55000,
    "person_emp_length": 4,
    "cb_person_cred_hist_length": 5,
    "person_home_ownership": "RENT",
    "cb_person_default_on_file": "N",
    "loan_intent": "EDUCATION",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 11.0,
}


@pytest.fixture()
def client(tmp_path):
    """Provide a Flask test client backed by an isolated temporary SQLite DB."""
    original_db = app_mod.app.config.get("DB_PATH")
    app_mod.app.config["DB_PATH"] = tmp_path / "test_credit_risk.db"
    app_mod.init_db()
    with app_mod.app.test_client() as test_client:
        yield test_client
    if original_db is None:
        app_mod.app.config.pop("DB_PATH", None)
    else:
        app_mod.app.config["DB_PATH"] = original_db


def test_index_serves_dashboard(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Credit Risk Assessment" in resp.data


def test_health_endpoint(client):
    resp = client.get("/health")
    data = resp.get_json()
    assert resp.status_code == 200
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["database"] == "ok"


def test_insights_endpoint(client):
    resp = client.get("/insights")
    data = resp.get_json()
    assert resp.status_code == 200
    assert data["threshold_pct"] == 25.0
    total = sum(item["importance"] for item in data["global_risk_factors"])
    assert 99.0 <= total <= 101.0


@pytest.mark.parametrize(
    "home,expected_col",
    [
        ("Rent", "person_home_ownership_RENT"),
        ("OWN", "person_home_ownership_OWN"),
        ("Other", "person_home_ownership_OTHER"),
        ("Mortgage", None),
    ],
)
def test_preprocess_home_ownership_variants(home, expected_col):
    payload = {**BASE_PAYLOAD, "person_home_ownership": home}
    df, _ = app_mod.preprocess_input(payload)
    for col in ("person_home_ownership_RENT", "person_home_ownership_OWN", "person_home_ownership_OTHER"):
        assert df[col].iloc[0] == (1 if col == expected_col else 0)


@pytest.mark.parametrize(
    "intent,expected_col",
    [
        ("Education", "loan_intent_EDUCATION"),
        ("Home Improvement", "loan_intent_HOMEIMPROVEMENT"),
        ("HOMEIMPROVEMENT", "loan_intent_HOMEIMPROVEMENT"),
        ("Medical", "loan_intent_MEDICAL"),
        ("Personal", "loan_intent_PERSONAL"),
        ("Venture", "loan_intent_VENTURE"),
        ("Debt Consolidation", None),
        ("DEBTCONSOLIDATION", None),
    ],
)
def test_preprocess_loan_intent_variants(intent, expected_col):
    payload = {**BASE_PAYLOAD, "loan_intent": intent}
    df, _ = app_mod.preprocess_input(payload)
    intent_cols = (
        "loan_intent_EDUCATION",
        "loan_intent_HOMEIMPROVEMENT",
        "loan_intent_MEDICAL",
        "loan_intent_PERSONAL",
        "loan_intent_VENTURE",
    )
    for col in intent_cols:
        assert df[col].iloc[0] == (1 if col == expected_col else 0)


def test_predict_persists_and_returns_shap(client):
    resp = client.post("/predict", json=BASE_PAYLOAD)
    data = resp.get_json()
    assert resp.status_code == 200
    assert data["id"] is not None
    assert data["loan_percent_income"] == 0.18
    assert data["threshold_pct"] == 25.0
    assert len(data["shap_factors"]) == 5

    history = client.get("/history").get_json()["items"]
    assert len(history) == 5
    assert history[0]["id"] == data["id"]
    assert history[0]["name"] == "Sarah Jenkins"
    assert len(history[0]["shap"]) == 5


def test_history_delete_and_clear_do_not_reseed(client):
    created_id = client.post("/predict", json=BASE_PAYLOAD).get_json()["id"]
    assert client.delete(f"/history/{created_id}").status_code == 200
    assert client.delete(f"/history/{created_id}").status_code == 404

    assert client.delete("/history").status_code == 200
    assert client.get("/history").get_json()["items"] == []

    app_mod.init_db()
    assert client.get("/history").get_json()["items"] == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"person_age": 17},
        {"person_age": 101},
        {"person_income": 0},
        {"loan_amnt": 0},
        {"person_emp_length": 30},
        {"cb_person_cred_hist_length": 30},
        {"loan_int_rate": 105},
        {"loan_grade": "Z"},
        {"person_home_ownership": "UNKNOWN"},
        {"loan_intent": "CRYPTO"},
        {"cb_person_default_on_file": "MAYBE"},
    ],
)
def test_predict_rejects_invalid_domain_inputs(client, overrides):
    resp = client.post("/predict", json={**BASE_PAYLOAD, **overrides})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_rejects_non_json_body(client):
    resp = client.post("/predict", data="not json", content_type="text/plain")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_streamlit_app_renders_and_evaluates(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import risk_engine

    monkeypatch.setattr(risk_engine, "DEFAULT_DB_PATH", tmp_path / "st_test.db")
    st_path = Path(__file__).resolve().parent.parent / "streamlit_app.py"
    at = AppTest.from_file(str(st_path), default_timeout=15).run()
    assert not at.exception

    # Submit a new evaluation through the Streamlit UI
    at.text_input[0].set_value("Andi Wijaya").run()
    eval_btn = next(b for b in at.button if b.label == "Evaluate & Add to List")
    eval_btn.click().run()
    assert not at.exception

    items = risk_engine.fetch_history()
    assert len(items) == 5
    assert items[0]["name"] == "Andi Wijaya"
    assert len(items[0]["shap"]) == 5
