"""Streamlit demo: scores uploaded applicant rows; not a lending decision system."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "credit_risk_pipeline.joblib"
META_PATH = ROOT / "results" / "evaluation_summary.json"
TEMPLATE_PATH = ROOT / "data" / "applicant_input_template.csv"

st.set_page_config(page_title="Evoastra | Credit Risk Prototype", layout="wide")
st.title("Evoastra — Credit Risk Screening Prototype")
st.warning("Academic/portfolio demonstration only. Scores are uncalibrated model outputs, not verified probabilities or lending decisions.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    return json.loads(META_PATH.read_text(encoding="utf-8"))

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error("Model/evaluation files are missing. Run `python -m src.train` from the project root first.")
    st.stop()
model = load_model()
meta = load_metadata()
threshold = float(meta["threshold_selected_on_validation"])

st.subheader("Model evaluation — untouched test set")
metrics = meta["test_metrics_at_validation_threshold"]
cols = st.columns(5)
cols[0].metric("PR-AUC", f"{metrics['PR_AUC']:.3f}")
cols[1].metric("ROC-AUC", f"{metrics['ROC_AUC']:.3f}")
cols[2].metric("Recall", f"{metrics['Recall']:.1%}")
cols[3].metric("Precision", f"{metrics['Precision']:.1%}")
cols[4].metric("Review threshold", f"{threshold:.2f}")
st.caption(f"Selected model: {meta['selected_model']} · Test-set default prevalence baseline PR-AUC: {meta['test_prevalence_baseline_pr_auc']:.3f}")
st.caption("At this threshold, recall is prioritised: false positives are substantial. A flagged applicant requires human review; do not auto-reject anyone.")

st.divider()
st.subheader("Score applicant records")
st.write("Upload a CSV containing the same raw input columns used during training. Do not include names, account numbers, addresses, or other direct identifiers. The sample template shows the required schema.")
with open(TEMPLATE_PATH, "rb") as f:
    st.download_button("Download input template", f, file_name="applicant_input_template.csv", mime="text/csv")
upload = st.file_uploader("Upload applicant CSV", type=["csv"])
if upload is not None:
    try:
        applicants = pd.read_csv(upload)
        scores = model.predict_proba(applicants)[:, 1]
        results = pd.DataFrame({"Row_Number": range(1, len(applicants)+1),
                                "Model_Score_Uncalibrated": scores,
                                "Flag_For_Human_Review": scores >= threshold})
        st.dataframe(results, use_container_width=True)
        st.download_button("Download scored output", results.to_csv(index=False), "credit_risk_scores.csv", "text/csv")
        st.caption("No ground-truth outcome is inferred. This tool only returns model scores and a validation-selected review flag.")
    except Exception as exc:
        st.error(f"Could not score this file: {exc}")
else:
    st.info("Upload the template or a properly prepared applicant file to run the demonstration.")

with st.expander("Methodology and limitations"):
    st.write(f"Model chosen using validation PR-AUC: **{meta['selected_model']}**. The final test set was held out from model selection and threshold selection.")
    st.write("The review threshold was selected on validation data by maximising F2. This does not make the output calibrated or suitable for credit approval.")
    for item in meta["limitations"]:
        st.write(f"- {item}")
