"""Regression tests covering bug fixes across serving, features, data, and models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.data.eda import EDAReport
from src.data.load import load_csv
from src.data.validate import DataValidator
from src.features.build_features import FeaturePipeline
from src.features.bureau_features import create_bureau_features
from src.features.other_tables_features import create_other_tables_features
from src.features.previous_loan_features import create_previous_loan_features
from src.models.export_metadata import validate_metadata as validate_export_metadata
from src.serving import app as serving


# ============================================================
# 1. SERVING REGRESSION TESTS
# ============================================================


def test_real_artifacts_lifespan_and_prediction():
    """App should start up with shipped legacy metadata + XGBoost model and serve /predict."""

    with TestClient(serving.app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_data = ready.json()
        assert ready_data["status"] == "ready"
        assert ready_data["model_loaded"] is True
        assert ready_data["model_name"] == "XGBoost"
        assert ready_data["n_features"] == 301

        payload = {
            "age_years": 35,
            "gender": "M",
            "amt_income_total": 75000,
            "amt_credit": 200000,
            "amt_annuity": 10000,
            "amt_goods_price": 200000,
            "ext_source_1": 0.5,
            "ext_source_2": 0.6,
            "ext_source_3": 0.55,
            "employed_years": 8,
            "cnt_fam_members": 3,
            "cnt_children": 1,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert 0.0 <= body["probability_default"] <= 1.0
        assert body["decision"] in {"APPROVE", "REJECT"}
        assert body["risk_band"] in {"LOW", "MEDIUM", "HIGH", "VERY_HIGH"}
        assert body["model_name"] == "XGBoost"


@pytest.mark.parametrize("bad_value", [True, float("nan"), float("inf"), -0.01, 1.01])
def test_classify_risk_rejects_invalid_inputs(bad_value):
    with pytest.raises(ValueError):
        serving.classify_risk(bad_value)


def test_readiness_returns_503_when_model_info_missing(monkeypatch):
    monkeypatch.setattr(serving, "model_ready", True)
    monkeypatch.setattr(serving, "model_info", None)
    client = TestClient(serving.app)
    response = client.get("/ready")
    assert response.status_code == 503


def test_serving_validate_metadata_rejects_bool_n_features_and_dup_cats():
    base = {
        "feature_columns": ["A", "B"],
        "feature_defaults": {"A": 1.0, "B": 2.0},
        "n_features": True,
    }
    with pytest.raises(ValueError):
        serving.validate_metadata(base)

    dup_cat = {
        "feature_columns": ["A", "B"],
        "feature_defaults": {"A": "__MISSING__", "B": 2.0},
        "categorical_columns": ["A", "A"],
        "category_vocabularies": {"A": ["x", "__MISSING__"]},
    }
    with pytest.raises(ValueError):
        serving.validate_metadata(dup_cat)


def test_predict_default_probability_catboost_replaces_na_with_token(monkeypatch):
    captured = {}

    class DummyCatBoost:
        classes_ = np.array([0, 1])

        def predict_proba(self, df):
            captured["val"] = df["CAT_COL"].iloc[0]
            return np.array([[0.8, 0.2]])

    monkeypatch.setattr(serving, "model", DummyCatBoost())
    monkeypatch.setattr(serving, "model_info", {"model_name": "CatBoost"})
    monkeypatch.setattr(serving, "categorical_columns", ["CAT_COL"])
    monkeypatch.setattr(serving, "missing_category_token", "__MISSING__")

    df = pd.DataFrame({"CAT_COL": pd.Categorical([np.nan], categories=["A", "__MISSING__"])})
    prob = serving.predict_default_probability(df)
    assert prob == pytest.approx(0.2)
    assert captured["val"] == "__MISSING__"


def test_predict_features_endpoint(monkeypatch):
    class DummyModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            return np.array([[0.85, 0.15]])

    monkeypatch.setattr(serving, "model", DummyModel())
    monkeypatch.setattr(
        serving,
        "model_info",
        {"model_name": "Dummy", "model_version": "1.0.0"},
    )
    monkeypatch.setattr(serving, "feature_columns", ["AMT_INCOME_TOTAL", "AMT_CREDIT"])
    monkeypatch.setattr(serving, "categorical_columns", [])
    monkeypatch.setattr(serving, "category_vocabularies", {})
    monkeypatch.setattr(serving, "model_ready", True)

    client = TestClient(serving.app)
    resp = client.post(
        "/predict/features",
        json={"features": {"AMT_INCOME_TOTAL": 50000, "AMT_CREDIT": 100000}},
    )
    assert resp.status_code == 200
    assert resp.json()["decision"] == "APPROVE"

    bad = client.post(
        "/predict/features",
        json={"features": {"AMT_INCOME_TOTAL": True, "AMT_CREDIT": 100000}},
    )
    assert bad.status_code == 422


# ============================================================
# 2. FEATURE ENGINEERING REGRESSION TESTS
# ============================================================


def test_bureau_features_handles_missing_categorical_strings():
    bureau = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1],
            "SK_ID_BUREAU": [10, 11],
            "CREDIT_ACTIVE": ["Active", None],
            "CREDIT_TYPE": [None, "Credit card"],
            "CREDIT_DAY_OVERDUE": [0, 5],
            "AMT_CREDIT_SUM": [1000.0, 2000.0],
            "AMT_CREDIT_SUM_DEBT": [500.0, 0.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0, 10.0],
            "DAYS_CREDIT": [-100, -200],
            "DAYS_CREDIT_ENDDATE": [100, -50],
            "DAYS_ENDDATE_FACT": [np.nan, -40],
            "DAYS_CREDIT_UPDATE": [-10, -20],
        }
    )
    bb = pd.DataFrame(
        {
            "SK_ID_BUREAU": [10, 10, 11],
            "MONTHS_BALANCE": [-1, 0, -1],
            "STATUS": ["0", None, "C"],
        }
    )
    out = create_bureau_features(bureau, bb)
    assert len(out) == 1
    assert out["BUREAU_LOAN_COUNT"].iloc[0] == 2


def test_previous_loan_features_handles_missing_categorical_strings():
    prev = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1],
            "SK_ID_PREV": [100, 101],
            "AMT_APPLICATION": [1000.0, 2000.0],
            "AMT_CREDIT": [1000.0, 2500.0],
            "AMT_GOODS_PRICE": [1000.0, 2000.0],
            "AMT_DOWN_PAYMENT": [0.0, 100.0],
            "AMT_ANNUITY": [100.0, 200.0],
            "NAME_CONTRACT_STATUS": ["Approved", None],
            "NAME_CONTRACT_TYPE": [None, "Cash loans"],
            "CODE_REJECT_REASON": [None, "LIMIT"],
            "NAME_PAYMENT_TYPE": [None, "Cash through the bank"],
            "DAYS_DECISION": [-100, -200],
            "RATE_DOWN_PAYMENT": [0.0, 0.1],
            "RATE_INTEREST_PRIMARY": [0.1, np.nan],
        }
    )
    out = create_previous_loan_features(prev)
    assert len(out) == 1
    assert out["PREV_APP_COUNT"].iloc[0] == 2
    assert out["PREV_APPROVED_COUNT"].iloc[0] == 1


def test_other_tables_features_handles_missing_categorical_strings():
    pos = pd.DataFrame(
        {
            "SK_ID_CURR": [1],
            "SK_ID_PREV": [100],
            "SK_DPD": [0],
            "SK_DPD_DEF": [0],
            "NAME_CONTRACT_STATUS": [None],
            "MONTHS_BALANCE": [-1],
            "CNT_INSTALMENT": [12],
            "CNT_INSTALMENT_FUTURE": [6],
        }
    )
    inst = pd.DataFrame(
        {
            "SK_ID_CURR": [1],
            "SK_ID_PREV": [100],
            "AMT_PAYMENT": [100.0],
            "AMT_INSTALMENT": [100.0],
            "DAYS_ENTRY_PAYMENT": [-5],
            "DAYS_INSTALMENT": [-1],
        }
    )
    cc = pd.DataFrame(
        {
            "SK_ID_CURR": [1],
            "SK_ID_PREV": [100],
            "SK_DPD": [0],
            "SK_DPD_DEF": [0],
            "NAME_CONTRACT_STATUS": [None],
            "AMT_BALANCE": [100.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [1000.0],
            "AMT_PAYMENT_CURRENT": [50.0],
            "AMT_INST_MIN_REGULARITY": [25.0],
            "AMT_DRAWINGS_CURRENT": [0.0],
            "MONTHS_BALANCE": [-1],
        }
    )
    out = create_other_tables_features(pos, inst, cc)
    assert len(out) == 1
    assert out["POS_COUNT"].iloc[0] == 1
    assert out["CC_COUNT"].iloc[0] == 1


def test_align_train_test_schema_promotes_numeric_dtypes():
    df_train = pd.DataFrame(
        {
            "SK_ID_CURR": np.array([1, 2], dtype=np.int16),
            "TARGET": np.array([0, 1], dtype=np.int8),
            "COUNT_COL": np.array([1.0, np.nan], dtype=np.float32),
            "WIDTH_COL": np.array([5, 10], dtype=np.int8),
        }
    )
    df_test = pd.DataFrame(
        {
            "SK_ID_CURR": np.array([3, 4], dtype=np.int32),
            "COUNT_COL": np.array([2, 3], dtype=np.int8),
            "WIDTH_COL": np.array([200, 300], dtype=np.int16),
        }
    )
    aligned_train, aligned_test = FeaturePipeline._align_train_test_schema(
        df_train, df_test
    )
    assert aligned_train["SK_ID_CURR"].dtype == aligned_test["SK_ID_CURR"].dtype
    assert aligned_train["COUNT_COL"].dtype == aligned_test["COUNT_COL"].dtype
    assert aligned_train["WIDTH_COL"].dtype == aligned_test["WIDTH_COL"].dtype


# ============================================================
# 3. DATA, EDA, AND MODEL REGRESSION TESTS
# ============================================================


def test_load_csv_with_python_engine(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    df = load_csv(csv_path, optimize=False, engine="python")
    assert df.shape == (2, 2)


def test_validator_rejects_boolean_target_and_detects_nullable_bool():
    df = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2],
            "TARGET": [True, False],
            "FLAG": pd.Series([True, pd.NA], dtype="boolean"),
        }
    )
    validator = DataValidator(df)
    target_res = validator.check_target()
    dtype_res = validator.check_dtypes()
    assert any("Unexpected target values" in err for err in validator.errors)
    assert dtype_res["boolean"] == 2
    assert target_res["target_column"] == "TARGET"


def test_eda_report_handles_edge_cases(tmp_path):
    df = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 0, 0],
            "CAT": pd.Series(["A", "B", "A"], dtype="string"),
        }
    )
    eda = EDAReport(df, reports_dir=str(tmp_path))
    eda.generate_all()
    report_text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "3 rows × 3 columns" in report_text
    assert "0.00%" in report_text


def test_export_metadata_validation():
    with pytest.raises(ValueError):
        validate_export_metadata(
            {
                "feature_columns": ["A"],
                "feature_defaults": {"A": 1.0},
                "n_features": True,
            }
        )


def test_xgb_params_scale_pos_weight_type():
    pytest.importorskip("mlflow")
    pytest.importorskip("catboost")
    from src.models.train import get_xgb_params

    params = get_xgb_params(np.array([0, 0, 0, 1]))
    assert type(params["scale_pos_weight"]) is float
    assert params["scale_pos_weight"] == pytest.approx(3.0)
