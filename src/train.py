"""Reproducible credit-risk experiment with a final untouched test set."""
from __future__ import annotations
import json, os, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score,
                             f1_score, fbeta_score, balanced_accuracy_score, accuracy_score,
                             confusion_matrix, classification_report, brier_score_loss)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
from src.features import CreditRiskFeatures, NUMERIC_FEATURES, CATEGORICAL_FEATURES, MODEL_FEATURES

RANDOM_STATE = 42

def make_pipeline(model, scale_numeric=False):
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(num_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("features", CreditRiskFeatures()), ("preprocess", prep), ("model", model)])

def choose_f2_threshold(y_true, probabilities):
    # Tune only on validation data; deterministic threshold grid.
    thresholds = np.unique(np.r_[np.linspace(0.02, 0.80, 157), 0.5])
    rows = []
    for t in thresholds:
        pred = (probabilities >= t).astype(int)
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred, zero_division=0)
        rows.append((fbeta_score(y_true, pred, beta=2, zero_division=0), t, p, r))
    # Prefer the higher threshold if F2 ties, to avoid unnecessarily many alerts.
    return max(rows, key=lambda x: (x[0], x[1]))

def main(data_path="data/updates_application_dataset.csv", out_dir="results", model_dir="models"):
    os.makedirs(out_dir, exist_ok=True); os.makedirs(model_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    if "TARGET" not in df: raise ValueError("TARGET column is required for supervised training.")
    if df["TARGET"].isna().any() or not set(df["TARGET"].unique()).issubset({0,1}):
        raise ValueError("TARGET must contain only non-null 0/1 labels.")
    if "SK_ID_CURR" in df and df["SK_ID_CURR"].duplicated().any():
        raise ValueError("Duplicate applicant IDs found; investigate before training.")
    y = df["TARGET"].astype(int)
    # Applicant ID and target are explicitly excluded from predictors.
    X = df.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    X = X[[c for c in X.columns if c in set(MODEL_FEATURES) or c in set(CATEGORICAL_FEATURES) or c in set(NUMERIC_FEATURES) or c in set([
        "DAYS_BIRTH", "DAYS_EMPLOYED", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"])]].copy()
    # 60/20/20 train/validation/test split, stratified at every stage.
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)

    candidates = {
        "Dummy (prior baseline)": make_pipeline(DummyClassifier(strategy="prior")),
        "Logistic Regression": make_pipeline(LogisticRegression(max_iter=2500, class_weight="balanced", solver="liblinear"), True),
        "Random Forest": make_pipeline(RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                  class_weight="balanced_subsample", max_features="sqrt", n_jobs=-1,
                                  random_state=RANDOM_STATE)),
        "Extra Trees": make_pipeline(ExtraTreesClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                  class_weight="balanced", max_features="sqrt", n_jobs=-1,
                                  random_state=RANDOM_STATE)),
    }
    validation_rows=[]; fitted={}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        p = pipe.predict_proba(X_val)[:,1]
        validation_rows.append({"Model":name,"Validation_PR_AUC":average_precision_score(y_val,p),
                                "Validation_ROC_AUC":roc_auc_score(y_val,p) if len(np.unique(y_val))==2 else np.nan})
        fitted[name]=pipe
    validation = pd.DataFrame(validation_rows).sort_values("Validation_PR_AUC", ascending=False)
    # Do not select the trivial prior-only baseline as the deployed model.
    selectable = validation[validation.Model != "Dummy (prior baseline)"]
    best_name = selectable.iloc[0].Model
    best = fitted[best_name]
    val_prob = best.predict_proba(X_val)[:,1]
    f2, threshold, val_precision, val_recall = choose_f2_threshold(y_val, val_prob)

    # The test set is evaluated exactly once after model and threshold selection.
    test_prob = best.predict_proba(X_test)[:,1]
    test_pred_05 = (test_prob >= 0.5).astype(int)
    test_pred_tuned = (test_prob >= threshold).astype(int)
    def metrics(y0, p, pred):
        return {"Accuracy":float(accuracy_score(y0,pred)),"Balanced_Accuracy":float(balanced_accuracy_score(y0,pred)),
                "Precision":float(precision_score(y0,pred,zero_division=0)),"Recall":float(recall_score(y0,pred,zero_division=0)),
                "F1":float(f1_score(y0,pred,zero_division=0)),"F2":float(fbeta_score(y0,pred,beta=2,zero_division=0)),
                "ROC_AUC":float(roc_auc_score(y0,p)),"PR_AUC":float(average_precision_score(y0,p)),
                "Brier_Score":float(brier_score_loss(y0,p))}
    test_metrics_05=metrics(y_test,test_prob,test_pred_05)
    test_metrics_tuned=metrics(y_test,test_prob,test_pred_tuned)
    # Baseline prevalence is the PR-AUC reference line for a random ranking.
    prevalence=float(y_test.mean())
    cm05=confusion_matrix(y_test,test_pred_05,labels=[0,1])
    cmt=confusion_matrix(y_test,test_pred_tuned,labels=[0,1])

    validation.to_csv(os.path.join(out_dir,"validation_model_comparison.csv"),index=False)
    pd.DataFrame([{"Threshold":0.5,**test_metrics_05},{"Threshold":float(threshold),**test_metrics_tuned}]).to_csv(os.path.join(out_dir,"test_metrics.csv"),index=False)
    pd.DataFrame(cm05,index=["Actual 0","Actual 1"],columns=["Predicted 0","Predicted 1"]).to_csv(os.path.join(out_dir,"confusion_matrix_threshold_050.csv"))
    pd.DataFrame(cmt,index=["Actual 0","Actual 1"],columns=["Predicted 0","Predicted 1"]).to_csv(os.path.join(out_dir,"confusion_matrix_tuned_threshold.csv"))
    test_out = X_test.copy(); test_out["TARGET_ACTUAL_FOR_AUDIT"] = y_test.values
    test_out["PREDICTED_DEFAULT_PROBABILITY"] = test_prob
    test_out["PREDICTED_FLAG_AT_VALIDATION_THRESHOLD"] = test_pred_tuned
    # Keep test records local; raw test rows are not automatically suitable for public release.
    test_out.to_csv(os.path.join(out_dir,"holdout_scored_records_LOCAL_ONLY.csv"),index=False)
    joblib.dump(best, os.path.join(model_dir,"credit_risk_pipeline.joblib"))
    metadata={"selected_model":best_name,"selection_metric":"Validation PR-AUC","validation_pr_auc":float(selectable.iloc[0].Validation_PR_AUC),
              "validation_roc_auc":float(selectable.iloc[0].Validation_ROC_AUC),"threshold_selected_on_validation":float(threshold),
              "threshold_objective":"F2 score","validation_f2":float(f2),"validation_precision_at_threshold":float(val_precision),
              "validation_recall_at_threshold":float(val_recall),"test_prevalence_baseline_pr_auc":prevalence,
              "test_metrics_at_0_5":test_metrics_05,"test_metrics_at_validation_threshold":test_metrics_tuned,
              "split_sizes":{"train":len(X_train),"validation":len(X_val),"test":len(X_test)},
              "class_counts":{"train":y_train.value_counts().sort_index().to_dict(),"validation":y_val.value_counts().sort_index().to_dict(),"test":y_test.value_counts().sort_index().to_dict()},
              "excluded_features":["SK_ID_CURR","TARGET","CODE_GENDER"],
              "limitations":["Small subset: 8,602 rows, not the full original Home Credit training set.",
                "No independent external validation dataset.","Predicted probabilities have not been calibrated; do not interpret as calibrated PDs.",
                "Previous-application file has zero matching applicant IDs and is not used.",
                "No causal interpretation, fairness certification, regulatory validation, or production approval."]}
    with open(os.path.join(out_dir,"evaluation_summary.json"),"w") as f: json.dump(metadata,f,indent=2)
    print(json.dumps(metadata,indent=2))
    return best, metadata

if __name__ == "__main__": main()
