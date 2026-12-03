# Technical audit and remediation log

## Executive verdict

**Status: credible as a transparent academic/portfolio prototype after remediation; not credible as a production credit decision system.** The current run is reproducible from the supplied 8,602-row file, but the data's provenance, representativeness, and redistribution rights remain unverified. Performance shows ranking signal above the prevalence baseline, but the high-recall operating point creates a large false-positive burden.

## Source package findings

| Finding | Evidence | Remediation |
|---|---|---|
| Original notebook had a syntax error in a print statement | `Major_Project_Improved.ipynb` cell 2 did not compile | Replaced with a valid notebook that calls the canonical training module |
| Employment sentinel mishandled | `DAYS_EMPLOYED=365243` was converted to a very large duration and clipped | Treat sentinel as missing and add `EMPLOYMENT_UNKNOWN` indicator |
| Notebook/model/dashboard could drift | Notebook did not save its own model; separate artifact and dashboard carried independently maintained feature lists | One pipeline owns feature engineering and preprocessing; training script saves the pipeline consumed by dashboard |
| Previous application data not joinable | 71 previous rows; zero applicant-ID overlap | Explicitly do not merge; report this limitation |
| Thresholds were arbitrary | Prior risk bands 20/50/75% had no validation basis | Removed arbitrary risk bands; selected review threshold on validation data using F2 |
| Model selection/test protocol insufficiently clear | Prior metrics were presented without a clean documented three-way split | Stratified 60/20/20 train/validation/test split; validation selects model and threshold; test used once afterward |
| Gender feature was included in prior feature list | `CODE_GENDER` appeared among selected predictors | Excluded from predictive feature set; this alone does not certify fairness |
| Dashboard framed scores as default probabilities/risk bands | Existing app used uncalibrated scores as probability and risk band | Dashboard labels scores uncalibrated and output as human-review flag only |
| Raw data could be committed accidentally | Source ZIP contains raw CSV files | `.gitignore` excludes raw CSVs and local scored holdout records |

## Data audit

- Application file: 8,602 rows × 122 columns.
- Target: 526 positive cases (6.11%), 8,076 negative cases (93.89%).
- Duplicate applicant IDs: none detected.
- Previous-application file: 71 rows; zero matching applicant IDs.
- Engineered application file: 8,602 rows × 132 columns; IDs align with the application file. It is not used as an independent source because the canonical feature transformer regenerates features from raw columns.
- The available application file is substantially smaller than the 307,511-row full Home Credit application training dataset commonly cited in public project materials. Its subset selection/provenance is unknown and must be documented by the project owner.

## Reproducible experiment

- Random seed: 42.
- Split: stratified 60% train (5,161), 20% validation (1,720), 20% test (1,721).
- Positive cases: train 316; validation 105; test 105.
- Candidate models: prior-only dummy baseline, class-weighted Logistic Regression, balanced Random Forest, balanced Extra Trees.
- Selection: highest validation PR-AUC among non-dummy models.
- Threshold: selected on validation data by maximising F2; selected threshold = 0.26.
- Test set was not used to select the model or threshold.

### Held-out test performance

| Operating threshold | Accuracy | Balanced accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 88.8% | 60.2% | 19.9% | 27.6% | 23.1% | 25.6% | 0.746 | 0.166 |
| 0.26 (selected on validation) | 62.2% | 68.3% | 11.2% | 75.2% | 19.5% | 35.1% | 0.746 | 0.166 |

Test prevalence baseline PR-AUC = 0.061. The model PR-AUC of 0.166 is above this baseline, but remains modest. At threshold 0.26, the confusion matrix is TN=991, FP=625, FN=26, TP=79. Thus 625 of 704 flagged applicants are false positives. This operating point is suitable only to illustrate a high-recall manual-review trade-off, not automatic rejection or approval.

## Remaining blockers before stronger credibility claims

1. Confirm dataset origin, sampling process, licence/consent, and whether public or company-derived rows may be used.
2. Obtain an independent, time-separated or external validation set.
3. Calibrate scores and report calibration plots/metrics before calling them probabilities of default.
4. Define business costs and review capacity before selecting an operating threshold.
5. Conduct fairness and proxy analysis across legally relevant groups; removing gender from predictors is not a fairness audit.
6. Add model stability/drift analysis, documentation, access controls, and independent review.
7. Validate the application interface and model against real schema examples, with no direct identifiers.

## Honest project description

A credit-risk screening prototype built on a restricted 8,602-record applicant subset. It includes leakage-conscious preprocessing, domain-based feature engineering, class-imbalance-aware model comparison, validation-based threshold selection, a held-out evaluation, and a Streamlit scoring demo. Results indicate modest ranking signal but a high false-positive rate at the high-recall threshold. It is not production-ready and does not establish a bank-approved credit model.
