# Credit Risk Analysis — Academic Internship Project

## Project scope

This is an **academic internship / portfolio prototype** exploring whether applicant attributes in the available dataset subset contain a signal associated with payment difficulty (`TARGET = 1`). It is not a production credit-scoring system and must not be used to approve, reject, price, or limit real credit.

During the internship, the project team did not have access to the complete company dataset for retention. The work therefore uses only the limited dataset subset available to the project. Findings apply to that subset only; they must not be presented as findings about the company's complete customer or loan portfolio. The exact sampling process and redistribution permission should be confirmed before any data or derived artifact is shared publicly.

## What is included

- `src/features.py` — reusable feature engineering, including correct handling of the `DAYS_EMPLOYED = 365243` sentinel.
- `src/train.py` — reproducible train/validation/test experiment and model comparison.
- `notebooks/credit_risk_experiment.ipynb` — readable notebook entry point that calls the canonical training code.
- `app.py` — Streamlit demonstration interface for human-review flags only.
- `results/` — aggregate evaluation metrics, model comparison, and confusion matrices from the current run.
- `reports/TECHNICAL_AUDIT.md` — data and methodology audit, results, limitations, and remediation log.
- `presentation/` — academic project presentation.
- `data/applicant_input_template.csv` — one clearly synthetic example row for demonstrating the input schema; no customer ID or target label.

The restricted raw dataset and fitted model artifact are deliberately **not included** in this shareable source package. The `.gitignore` also excludes raw CSVs, model binaries, and local holdout-scored records. Keep restricted data local and only retain/use it if the company has permitted that.

## Data limitation

The available application subset contains 8,602 rows and 122 columns, with 526 positive target cases (6.11%). A separate previous-application file has 71 rows and zero matching applicant IDs, so it is not merged and no previous-loan-history features are claimed. Full company data was not available to the team for retention; this is a project-scope limitation, not something to hide or work around by fabricating records.

## Reproduce the experiment (only with permitted data)

Use Python 3.10+ and create a virtual environment. Place the permitted application CSV at:

`data/updates_application_dataset.csv`

Then run:

```bash
python -m pip install -r requirements.txt
python -m src.train
```

The script creates the fitted pipeline in `models/` and refreshes the evaluation outputs in `results/`. It uses a stratified 60% train / 20% validation / 20% test split with random seed 42. Candidate selection is based on validation PR-AUC; the decision threshold is selected on validation data by maximising F2. The final test set is held out from model and threshold selection.

After training, run the dashboard:

```bash
streamlit run app.py
```

Then run the smoke tests:

```bash
python -m unittest discover -s tests -v
```

## Current results on the available subset

The current reproducible run selected Random Forest by validation PR-AUC. On the held-out test set:

- PR-AUC: **0.166** (test-set prevalence baseline: **0.061**)
- ROC-AUC: **0.746**
- At threshold 0.50: recall **27.6%**, precision **19.9%**
- At validation-selected F2 threshold 0.26: recall **75.2%**, precision **11.2%**

The threshold trade-off is important: at 0.26, 79 actual positive cases were identified, 26 were missed, and 625 negative cases were incorrectly flagged. This illustrates a high-recall / high-false-positive trade-off. It is suitable for academic discussion, not automatic lending decisions.

## Limitations and honest interpretation

1. The dataset is a limited subset; the sampling process and representativeness of the complete company portfolio are unknown.
2. There is no independent external or time-separated validation dataset.
3. Model scores are uncalibrated; do not describe them as validated probabilities of default.
4. Previous-application data is not used because applicant IDs do not overlap.
5. The experiment does not establish causation, fairness, regulatory compliance, or production readiness.
6. Any public sharing of company data, model artifacts, or derived results requires permission under the company's data policy.

**Recommended project description:** “An academic internship project exploring credit-risk screening using a limited applicant-data subset, with EDA, feature engineering, imbalanced classification, model comparison, validation-based threshold selection, and a Streamlit demonstration. Results are limited to the available subset and are not a production lending model.”
