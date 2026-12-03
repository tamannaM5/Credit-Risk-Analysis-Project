"""Leakage-conscious feature engineering for the supplied Home Credit-style data."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC_FEATURES = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "AGE_YEARS", "EMPLOYMENT_YEARS", "EMPLOYMENT_UNKNOWN",
    "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_GOODS",
    "INCOME_PER_FAMILY_MEMBER", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
    "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
    "SOCIAL_DEF_30_RATE", "SOCIAL_DEF_60_RATE",
]
CATEGORICAL_FEATURES = [
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
RAW_REQUIRED = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
] + CATEGORICAL_FEATURES

class CreditRiskFeatures(BaseEstimator, TransformerMixin):
    """Create a stable feature frame; never uses applicant ID or target."""
    def fit(self, X, y=None):
        missing = sorted(set(RAW_REQUIRED) - set(X.columns))
        if missing:
            raise ValueError(f"Input data is missing required columns: {missing}")
        return self

    def transform(self, X):
        d = X.copy()
        out = pd.DataFrame(index=d.index)
        for c in RAW_REQUIRED:
            if c in d.columns and c not in CATEGORICAL_FEATURES:
                d[c] = pd.to_numeric(d[c], errors="coerce")
        out["AMT_INCOME_TOTAL"] = d["AMT_INCOME_TOTAL"]
        out["AMT_CREDIT"] = d["AMT_CREDIT"]
        out["AMT_ANNUITY"] = d["AMT_ANNUITY"]
        out["AMT_GOODS_PRICE"] = d["AMT_GOODS_PRICE"]
        out["AGE_YEARS"] = (-d["DAYS_BIRTH"] / 365.25).clip(lower=0, upper=100)
        employed_days = d["DAYS_EMPLOYED"].mask(d["DAYS_EMPLOYED"] == 365243)
        out["EMPLOYMENT_UNKNOWN"] = (d["DAYS_EMPLOYED"] == 365243).astype(float)
        out["EMPLOYMENT_YEARS"] = (-employed_days / 365.25).clip(lower=0, upper=100)
        out["CREDIT_TO_INCOME"] = d["AMT_CREDIT"] / d["AMT_INCOME_TOTAL"].replace(0, np.nan)
        out["ANNUITY_TO_INCOME"] = d["AMT_ANNUITY"] / d["AMT_INCOME_TOTAL"].replace(0, np.nan)
        out["CREDIT_TO_GOODS"] = d["AMT_CREDIT"] / d["AMT_GOODS_PRICE"].replace(0, np.nan)
        out["INCOME_PER_FAMILY_MEMBER"] = d["AMT_INCOME_TOTAL"] / d["CNT_FAM_MEMBERS"].replace(0, np.nan)
        ext = d[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
        out["EXT_SOURCE_1"] = d["EXT_SOURCE_1"]
        out["EXT_SOURCE_2"] = d["EXT_SOURCE_2"]
        out["EXT_SOURCE_3"] = d["EXT_SOURCE_3"]
        out["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
        out["EXT_SOURCE_MIN"] = ext.min(axis=1)
        for c in ["CNT_CHILDREN", "CNT_FAM_MEMBERS", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
                  "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
                  "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"]:
            out[c] = d[c]
        out["SOCIAL_DEF_30_RATE"] = d["DEF_30_CNT_SOCIAL_CIRCLE"] / d["OBS_30_CNT_SOCIAL_CIRCLE"].replace(0, np.nan)
        out["SOCIAL_DEF_60_RATE"] = d["DEF_60_CNT_SOCIAL_CIRCLE"] / d["OBS_60_CNT_SOCIAL_CIRCLE"].replace(0, np.nan)
        for c in CATEGORICAL_FEATURES:
            out[c] = d[c].astype("object")
        return out[MODEL_FEATURES]
