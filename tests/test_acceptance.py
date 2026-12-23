"""Executable acceptance test suite for Smart Health Risk Profiler.

Validates PRD acceptance criteria (AC-01 through AC-05):
- AC-01: Taiwan HPA BMI cutoffs (18.5 / 24.0 / 27.0)
- AC-02: Feature schema contracts (21 classification features, 11 clustering features, no target leakage)
- AC-03: Model risk discrimination (high-risk profile >= 0.40 > low-risk profile)
- AC-04: End-to-end Streamlit UI flow (Step 0 -> Step 4 -> Principles page & 3 tabs)
- AC-05: Presence and loadability of all 5 serialized model artifacts
"""

import os
import sys
import unittest

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from feature_config import (  # noqa: E402
    FEATURE_COLUMNS,
    HW3_CLUSTER_FEATURES,
    classify_taiwan_bmi,
)


class TestSmartHealthRiskProfilerAcceptance(unittest.TestCase):
    """Acceptance criteria suite aligned with docs/PRD_需求規格書.md."""

    def test_ac01_taiwan_bmi_cutoffs(self):
        """AC-01: Verify Taiwan Health Promotion Administration BMI boundaries."""
        cases = [
            (18.4, "體重過輕", "info"),
            (18.5, "健康體位（正常）", "success"),
            (23.9, "健康體位（正常）", "success"),
            (24.0, "體位過重（國健署 ≥24 標準）", "warning"),
            (26.9, "體位過重（國健署 ≥24 標準）", "warning"),
            (27.0, "肥胖（國健署 ≥27 標準）", "error"),
        ]
        for bmi, expected_label, expected_level in cases:
            label, level = classify_taiwan_bmi(bmi)
            self.assertEqual(label, expected_label, f"BMI={bmi} label mismatch")
            self.assertEqual(level, expected_level, f"BMI={bmi} level mismatch")

    def test_ac02_feature_contracts_and_no_leakage(self):
        """AC-02: Verify feature counts and ensure clustering excludes target label."""
        self.assertEqual(len(FEATURE_COLUMNS), 21)
        self.assertEqual(len(HW3_CLUSTER_FEATURES), 11)
        self.assertNotIn("Diabetes_binary", FEATURE_COLUMNS)
        self.assertNotIn("Diabetes_binary", HW3_CLUSTER_FEATURES)

    def test_ac05_and_ac03_artifacts_and_risk_discrimination(self):
        """AC-05 & AC-03: Verify all 5 model artifacts load and discriminate risk."""
        models_dir = os.path.join(PROJECT_ROOT, "models")
        expected_files = [
            "hw1_rf_model.joblib",
            "hw3_scaler.joblib",
            "hw3_kmeans.joblib",
            "cluster_profiles.joblib",
            "insights_bundle.joblib",
        ]
        for fname in expected_files:
            fpath = os.path.join(models_dir, fname)
            self.assertTrue(os.path.exists(fpath), f"Missing artifact: {fname}")

        rf_model = joblib.load(os.path.join(models_dir, "hw1_rf_model.joblib"))
        hw3_scaler = joblib.load(os.path.join(models_dir, "hw3_scaler.joblib"))
        hw3_kmeans = joblib.load(os.path.join(models_dir, "hw3_kmeans.joblib"))

        low_risk_user = {
            "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 21.5,
            "Smoker": 0, "Stroke": 0, "HeartDiseaseorAttack": 0,
            "PhysActivity": 1, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
            "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 1,
            "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0,
            "Sex": 0, "Age": 3, "Education": 6, "Income": 7,
        }
        high_risk_user = {
            "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 33.5,
            "Smoker": 1, "Stroke": 0, "HeartDiseaseorAttack": 1,
            "PhysActivity": 0, "Fruits": 0, "Veggies": 0, "HvyAlcoholConsump": 0,
            "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 5,
            "MentHlth": 15, "PhysHlth": 20, "DiffWalk": 1,
            "Sex": 1, "Age": 11, "Education": 3, "Income": 2,
        }

        probs = rf_model.predict_proba(pd.DataFrame([low_risk_user, high_risk_user])[FEATURE_COLUMNS])[:, 1]
        self.assertLess(probs[0], 0.40, f"Low-risk profile unexpectedly >= 0.40: {probs[0]}")
        self.assertGreaterEqual(probs[1], 0.40, f"High-risk profile below 0.40 threshold: {probs[1]}")
        self.assertGreater(probs[1], probs[0])

        # Verify clustering inference returns valid cluster IDs 0..3
        X_c = pd.DataFrame([low_risk_user, high_risk_user])[HW3_CLUSTER_FEATURES]
        clusters = hw3_kmeans.predict(hw3_scaler.transform(X_c))
        for cid in clusters:
            self.assertIn(int(cid), {0, 1, 2, 3})

    def test_ac04_streamlit_end_to_end_flow(self):
        """AC-04: Verify full guided flow Step 0 -> Step 4 and Principles page."""
        at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, f"Step 0 exception: {at.exception}")

        [b for b in at.button if "開始填寫" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Step 1 exception: {at.exception}")

        [b for b in at.button if "下一步" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Step 2 exception: {at.exception}")

        [b for b in at.button if "下一步" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Step 3 exception: {at.exception}")

        [b for b in at.button if "產生專屬評估報告" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Step 4 exception: {at.exception}")

        [b for b in at.button if "查看系統分析原理" in b.label][0].click().run()
        self.assertFalse(at.exception, f"Principles page exception: {at.exception}")
        self.assertEqual(len(at.tabs), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
