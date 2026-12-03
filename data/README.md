# Data folder

Place the authorised application-level training CSV here as `updates_application_dataset.csv` to reproduce the experiment. The previous-application file is optional and is not joined in this version because its applicant IDs did not overlap.

`applicant_input_template.csv` contains the required input schema and one **synthetic example row** solely to demonstrate the dashboard format. It is not a real applicant record and must not be used for model training or presented as observed company data.

Raw data files are excluded from Git by default. Never commit company-confidential, personally identifiable, or otherwise restricted records.
