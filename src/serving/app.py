"""FastAPI credit risk prediction API — Production optimized"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from contextlib import asynccontextmanager
import joblib
import pandas as pd
import numpy as np
import json
import os
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global state
model = None
model_info = None
feature_columns = None
feature_defaults = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + metadata at startup (fast — no parquet read)"""
    global model, model_info, feature_columns, feature_defaults
    
    try:
        # ─── 1. Load XGBoost model (best performer) ───
        model_path = "models/xgboost_model.pkl"
        if not os.path.exists(model_path):
            model_path = "models/lightgbm_tuned_model.pkl"
        
        model = joblib.load(model_path)
        logger.info(f"✅ Model loaded: {model_path}")
        
        # ─── 2. Load feature metadata (JSON, ~15 KB) ───
        metadata_path = "models/feature_metadata.json"
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"{metadata_path} not found. Run: python export_metadata.py"
            )
        
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        feature_columns = metadata["feature_columns"]
        feature_defaults = metadata["feature_defaults"]
        logger.info(f"✅ {len(feature_columns)} features loaded from metadata")
        
        # ─── 3. Model info ───
        model_info = {
            "model_name": "XGBoost",
            "roc_auc": metadata.get("model_roc_auc", 0.7862),
            "ks": metadata.get("model_ks", 0.4331),
            "n_features": metadata.get("n_features", len(feature_columns)),
        }
        
        logger.info("✅ All components loaded successfully")
    except Exception as e:
        logger.error(f"❌ Loading failed: {e}")
        model = None
    
    yield
    
    logger.info("🛑 Shutting down")


app = FastAPI(
    title="Credit Risk Prediction API",
    description="Predict loan default probability using 301 engineered features (XGBoost, ROC-AUC 0.786)",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Schemas ───
class ApplicantData(BaseModel):
    """Simplified applicant input"""
    model_config = ConfigDict(protected_namespaces=())
    
    # Demographics
    age_years: float = Field(..., ge=18, le=100, description="Age in years")
    gender: str = Field(..., description="M or F")
    
    # Financials
    amt_income_total: float = Field(..., gt=0, description="Annual income")
    amt_credit: float = Field(..., gt=0, description="Requested credit amount")
    amt_annuity: float = Field(..., gt=0, description="Annuity amount")
    amt_goods_price: float = Field(..., gt=0, description="Goods price")
    
    # External bureau scores
    ext_source_1: float = Field(0.5, ge=0, le=1)
    ext_source_2: float = Field(0.5, ge=0, le=1)
    ext_source_3: float = Field(0.5, ge=0, le=1)
    
    # Employment
    employed_years: float = Field(0, ge=0, le=60)
    
    # Family
    cnt_fam_members: float = Field(1, ge=1, le=20)
    cnt_children: float = Field(0, ge=0, le=20)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    probability_default: float
    probability_repaid: float
    decision: str
    risk_band: str
    model_version: str
    timestamp: str


# ─── Endpoints ───
@app.get("/")
def root():
    return {
        "service": "Credit Risk Prediction API",
        "status": "running",
        "version": "1.0.0",
        "model": model_info.get("model_name") if model_info else None,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "model_name": model_info.get("model_name") if model_info else None,
        "roc_auc": model_info.get("roc_auc") if model_info else None,
        "ks": model_info.get("ks") if model_info else None,
    }


@app.get("/model/info")
def get_model_info():
    if model_info is None:
        raise HTTPException(503, "Model info not available")
    return model_info


@app.post("/predict", response_model=PredictionResponse)
def predict(data: ApplicantData):
    """Predict default probability for an applicant"""
    if model is None:
        raise HTTPException(503, "Model not loaded")
    
    try:
        # ─── Start with MEDIAN values from training data ───
        features = pd.DataFrame([feature_defaults])
        
        # ─── Override with actual input values ───
        features["AGE_YEARS"] = data.age_years
        features["AMT_INCOME_TOTAL"] = data.amt_income_total
        features["AMT_CREDIT"] = data.amt_credit
        features["AMT_ANNUITY"] = data.amt_annuity
        features["AMT_GOODS_PRICE"] = data.amt_goods_price
        features["EXT_SOURCE_1"] = data.ext_source_1
        features["EXT_SOURCE_2"] = data.ext_source_2
        features["EXT_SOURCE_3"] = data.ext_source_3
        features["EMPLOYED_YEARS"] = data.employed_years
        features["CNT_FAM_MEMBERS"] = data.cnt_fam_members
        features["CNT_CHILDREN"] = data.cnt_children
        
        # ─── Recompute derived features ───
        features["CREDIT_INCOME_RATIO"] = data.amt_credit / (data.amt_income_total + 1)
        features["ANNUITY_INCOME_RATIO"] = data.amt_annuity / (data.amt_income_total + 1)
        features["CREDIT_TERM"] = data.amt_credit / (data.amt_annuity + 1)
        features["CREDIT_GOODS_RATIO"] = data.amt_credit / (data.amt_goods_price + 1)
        features["INCOME_PER_PERSON"] = data.amt_income_total / (data.cnt_fam_members + 1)
        features["INCOME_PER_CHILD"] = data.amt_income_total / (data.cnt_children + 1)
        features["DOWN_PAYMENT_RATIO"] = (data.amt_goods_price - data.amt_credit) / (data.amt_goods_price + 1)
        
        # EXT_SOURCE derived
        features["EXT_SOURCE_MEAN"] = np.mean([data.ext_source_1, data.ext_source_2, data.ext_source_3])
        features["EXT_SOURCE_STD"] = np.std([data.ext_source_1, data.ext_source_2, data.ext_source_3])
        features["EXT_SOURCE_MIN"] = min([data.ext_source_1, data.ext_source_2, data.ext_source_3])
        features["EXT_SOURCE_MAX"] = max([data.ext_source_1, data.ext_source_2, data.ext_source_3])
        features["EXT_SOURCE_MEDIAN"] = float(np.median([data.ext_source_1, data.ext_source_2, data.ext_source_3]))
        features["EXT_SOURCE_PROD"] = data.ext_source_1 * data.ext_source_2 * data.ext_source_3
        features["EXT_SOURCE_SUM"] = data.ext_source_1 + data.ext_source_2 + data.ext_source_3
        features["EXT_SOURCE_WEIGHTED"] = (
            data.ext_source_1 * 0.2 + data.ext_source_2 * 0.4 + data.ext_source_3 * 0.4
        )
        features["EXT_1_2"] = data.ext_source_1 * data.ext_source_2
        features["EXT_1_3"] = data.ext_source_1 * data.ext_source_3
        features["EXT_2_3"] = data.ext_source_2 * data.ext_source_3
        
        # Age/employment derived
        features["EMPLOYMENT_RATIO"] = data.employed_years / (data.age_years + 1)
        features["START_WORK_AGE"] = data.age_years - data.employed_years
        features["RETIREMENT_AGE_REMAINING"] = 65 - data.age_years
        features["EMPLOYMENT_STABILITY"] = data.employed_years / (data.age_years - 18 + 1)
        
        # ─── Ensure correct column order ───
        features = features[feature_columns]
        
        # ─── Predict ───
        proba = model.predict_proba(features)[0]
        prob_default = float(proba[1])
        prob_repaid = float(proba[0])
        
        # ─── Risk band ───
        if prob_default < 0.10:
            risk_band = "LOW"
        elif prob_default < 0.25:
            risk_band = "MEDIUM"
        elif prob_default < 0.50:
            risk_band = "HIGH"
        else:
            risk_band = "VERY_HIGH"
        
        decision = "APPROVE" if prob_default < 0.25 else "REJECT"
        
        logger.info(
            f"Prediction: age={data.age_years}, income={data.amt_income_total}, "
            f"credit={data.amt_credit} → prob={prob_default:.4f}, decision={decision}"
        )
        
        return PredictionResponse(
            probability_default=round(prob_default, 4),
            probability_repaid=round(prob_repaid, 4),
            decision=decision,
            risk_band=risk_band,
            model_version=model_info.get("model_name", "unknown"),
            timestamp=datetime.now().isoformat(),
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(500, str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)