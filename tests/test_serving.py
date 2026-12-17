import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.serving import app as serving

# ============================================================
# MOCK MODEL
# ============================================================


class DummyModel:
    """Simple model for testing prediction logic."""

    classes_ = np.array([0, 1])
    n_features_in_ = 2

    def predict_proba(self, features):
        return np.array([[0.70, 0.30]])


# ============================================================
# TEST DATA
# ============================================================


@pytest.fixture
def valid_metadata():
    return {
        "feature_columns": [
            "AMT_INCOME_TOTAL",
            "AMT_CREDIT",
        ],
        "feature_defaults": {
            "AMT_INCOME_TOTAL": 50000.0,
            "AMT_CREDIT": 100000.0,
        },
        "categorical_columns": [],
        "category_vocabularies": {},
    }


@pytest.fixture
def configured_app(monkeypatch):
    """Configure application globals without loading real artifacts."""

    monkeypatch.setattr(
        serving,
        "model",
        DummyModel(),
    )

    monkeypatch.setattr(
        serving,
        "model_info",
        {
            "model_name": "DummyModel",
            "model_version": "1.0.0",
            "roc_auc": 0.85,
            "ks_statistic": 0.40,
            "n_features": 2,
            "model_file": "dummy_model.pkl",
            "metadata_version": "test",
        },
    )

    monkeypatch.setattr(
        serving,
        "feature_columns",
        [
            "AMT_INCOME_TOTAL",
            "AMT_CREDIT",
        ],
    )

    monkeypatch.setattr(
        serving,
        "categorical_columns",
        [],
    )

    monkeypatch.setattr(
        serving,
        "category_vocabularies",
        {},
    )

    monkeypatch.setattr(
        serving,
        "feature_defaults",
        {
            "AMT_INCOME_TOTAL": 50000.0,
            "AMT_CREDIT": 100000.0,
        },
    )

    monkeypatch.setattr(
        serving,
        "model_ready",
        True,
    )

    return serving


@pytest.fixture
def client(configured_app):
    """
    Create a test client without triggering the real
    model-loading lifespan.
    """

    return TestClient(configured_app.app)


# ============================================================
# 1. METADATA VALIDATION TESTS
# ============================================================


def test_valid_metadata(valid_metadata):
    """Valid metadata should pass validation."""

    serving.validate_metadata(valid_metadata)


def test_metadata_missing_feature_columns(valid_metadata):
    """Metadata without feature_columns should fail."""

    valid_metadata.pop("feature_columns")

    with pytest.raises(ValueError):
        serving.validate_metadata(valid_metadata)


def test_metadata_missing_feature_defaults(valid_metadata):
    """Every feature must have a default."""

    valid_metadata["feature_defaults"].pop("AMT_CREDIT")

    with pytest.raises(ValueError):
        serving.validate_metadata(valid_metadata)


def test_metadata_duplicate_features(valid_metadata):
    """Duplicate feature names should be rejected."""

    valid_metadata["feature_columns"].append("AMT_CREDIT")

    with pytest.raises(ValueError):
        serving.validate_metadata(valid_metadata)


def test_metadata_invalid_categorical_column(valid_metadata):
    """Categorical columns must exist in feature_columns."""

    valid_metadata["categorical_columns"] = ["INVALID_COLUMN"]

    with pytest.raises(ValueError):
        serving.validate_metadata(valid_metadata)


# ============================================================
# 2. FEATURE UTILITY TESTS
# ============================================================


def test_safe_divide_valid_values():
    result = serving.safe_divide(100, 10)

    assert result == 10.0


def test_safe_divide_zero_denominator():
    result = serving.safe_divide(100, 0)

    assert np.isnan(result)


def test_safe_divide_non_finite_result():
    result = serving.safe_divide(
        float("inf"),
        10,
    )

    assert np.isnan(result)


# ============================================================
# 3. RISK CLASSIFICATION TESTS
# ============================================================


@pytest.mark.parametrize(
    "probability, expected",
    [
        (0.05, "LOW"),
        (0.15, "MEDIUM"),
        (0.35, "HIGH"),
        (0.75, "VERY_HIGH"),
    ],
)
def test_classify_risk(probability, expected):

    result = serving.classify_risk(probability)

    assert result == expected


@pytest.mark.parametrize(
    "probability",
    [
        -0.1,
        1.1,
    ],
)
def test_classify_risk_invalid_probability(probability):

    with pytest.raises(ValueError):
        serving.classify_risk(probability)


# ============================================================
# 4. MODEL PREDICTION TESTS
# ============================================================


def test_predict_default_probability(configured_app):

    features = pd.DataFrame(
        [
            {
                "AMT_INCOME_TOTAL": 50000,
                "AMT_CREDIT": 100000,
            }
        ]
    )

    probability = serving.predict_default_probability(features)

    assert probability == pytest.approx(0.30)


def test_prediction_returns_positive_class_probability(
    configured_app,
    monkeypatch,
):
    """The API must extract class 1, not class 0."""

    class ReversedClassModel:

        classes_ = np.array([1, 0])

        def predict_proba(self, features):
            return np.array([[0.80, 0.20]])

    monkeypatch.setattr(
        serving,
        "model",
        ReversedClassModel(),
    )

    features = pd.DataFrame([{"AMT_INCOME_TOTAL": 50000}])

    probability = serving.predict_default_probability(features)

    assert probability == pytest.approx(0.80)


def test_prediction_rejects_invalid_probability(
    configured_app,
    monkeypatch,
):

    class InvalidModel:

        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            return np.array([[0.2, np.nan]])

    monkeypatch.setattr(
        serving,
        "model",
        InvalidModel(),
    )

    features = pd.DataFrame([{"AMT_INCOME_TOTAL": 50000}])

    with pytest.raises(ValueError):
        serving.predict_default_probability(features)


# ============================================================
# 5. API HEALTH TESTS
# ============================================================


def test_root_endpoint(client):

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"
    assert data["service"] == "Credit Risk Prediction API"


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_ready_endpoint(client):

    response = client.get("/ready")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ready"
    assert data["model_loaded"] is True


def test_ready_endpoint_when_model_not_loaded(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        serving,
        "model_ready",
        False,
    )

    response = client.get("/ready")

    assert response.status_code == 503


# ============================================================
# 6. MODEL INFORMATION TESTS
# ============================================================


def test_model_info_endpoint(client):

    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "DummyModel"
    assert data["n_features"] == 2


def test_model_info_when_not_ready(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        serving,
        "model_ready",
        False,
    )

    response = client.get("/model/info")

    assert response.status_code == 503


# ============================================================
# 7. PREDICTION API TESTS
# ============================================================


@pytest.fixture
def valid_applicant():
    return {
        "age_years": 30,
        "gender": "M",
        "amt_income_total": 50000,
        "amt_credit": 100000,
        "amt_annuity": 5000,
        "amt_goods_price": 90000,
        "ext_source_1": 0.5,
        "ext_source_2": 0.6,
        "ext_source_3": 0.7,
        "employed_years": 5,
        "cnt_fam_members": 3,
        "cnt_children": 1,
    }


def test_successful_prediction(
    client,
    valid_applicant,
    monkeypatch,
):

    monkeypatch.setattr(
        serving,
        "prepare_features",
        lambda data: pd.DataFrame(
            [
                {
                    "AMT_INCOME_TOTAL": 50000,
                    "AMT_CREDIT": 100000,
                }
            ]
        ),
    )

    monkeypatch.setattr(
        serving,
        "predict_default_probability",
        lambda features: 0.15,
    )

    response = client.post(
        "/predict",
        json=valid_applicant,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["probability_default"] == 0.15
    assert data["probability_repaid"] == 0.85
    assert data["risk_band"] == "MEDIUM"
    assert data["decision"] == "APPROVE"


def test_prediction_rejects_invalid_gender(
    client,
    valid_applicant,
):

    valid_applicant["gender"] = "UNKNOWN"

    response = client.post(
        "/predict",
        json=valid_applicant,
    )

    assert response.status_code == 422


def test_prediction_rejects_negative_income(
    client,
    valid_applicant,
):

    valid_applicant["amt_income_total"] = -1000

    response = client.post(
        "/predict",
        json=valid_applicant,
    )

    assert response.status_code == 422


def test_prediction_rejects_missing_required_field(
    client,
    valid_applicant,
):

    valid_applicant.pop("amt_income_total")

    response = client.post(
        "/predict",
        json=valid_applicant,
    )

    assert response.status_code == 422


def test_prediction_rejects_extra_field(
    client,
    valid_applicant,
):

    valid_applicant["unexpected_field"] = 123

    response = client.post(
        "/predict",
        json=valid_applicant,
    )

    assert response.status_code == 422


def test_prediction_service_not_ready(
    client,
    valid_applicant,
    monkeypatch,
):

    monkeypatch.setattr(
        serving,
        "model_ready",
        False,
    )

    response = client.post(
        "/predict",
        json=valid_applicant,
    )

    assert response.status_code == 503
