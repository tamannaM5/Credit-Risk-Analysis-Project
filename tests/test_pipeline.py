import unittest
from pathlib import Path

import pandas as pd
import joblib

from src.features import CreditRiskFeatures, MODEL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "credit_risk_pipeline.joblib"
TEMPLATE_PATH = ROOT / "data" / "applicant_input_template.csv"


class PipelineSmokeTest(unittest.TestCase):
    def test_template_has_one_synthetic_row_and_required_schema(self):
        sample = pd.read_csv(TEMPLATE_PATH)
        self.assertEqual(len(sample), 1)
        transformed = CreditRiskFeatures().fit_transform(sample)
        self.assertEqual(list(transformed.columns), MODEL_FEATURES)

    @unittest.skipUnless(MODEL_PATH.exists(), "Run python -m src.train with permitted local data first")
    def test_model_loads_and_scores_template(self):
        model = joblib.load(MODEL_PATH)
        sample = pd.read_csv(TEMPLATE_PATH)
        scores = model.predict_proba(sample)[:, 1]
        self.assertEqual(len(scores), 1)
        self.assertTrue(0 <= scores[0] <= 1)


if __name__ == "__main__":
    unittest.main()
