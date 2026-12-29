"""Unit tests for the Diabetes Risk Prediction API."""

import unittest
from pydantic import ValidationError

from api import (
    PatientFeatures,
    get_metrics,
    health_check,
    load_model_artifact,
    predict,
)


class TestDiabetesAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_model_artifact()

    def test_health_check(self) -> None:
        res = health_check()
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["loaded"])
        self.assertIsNotNone(res["model_name"])

    def test_metrics_endpoint(self) -> None:
        res = get_metrics()
        self.assertIn("best_model", res)
        self.assertEqual(len(res["models"]), 3)
        self.assertGreater(len(res["feature_importances"]), 0)

    def test_predict_valid_patient(self) -> None:
        patient = PatientFeatures(
            Pregnancies=2,
            Glucose=120,
            BloodPressure=72,
            SkinThickness=23,
            Insulin=94,
            BMI=28.4,
            DiabetesPedigreeFunction=0.372,
            Age=33,
        )
        res = predict(patient)
        self.assertIn(res.prediction, (0, 1))
        self.assertIn(res.label, ("Lower Risk", "Elevated Risk"))
        self.assertGreaterEqual(res.probability, 0.0)
        self.assertLessEqual(res.probability, 100.0)
        self.assertIn(res.risk_tier, ("Low", "Moderate", "High"))
        self.assertEqual(len(res.top_factors), 3)

    def test_zero_in_lab_fields_imputed(self) -> None:
        patient = PatientFeatures(
            Pregnancies=1,
            Glucose=0,
            BloodPressure=0,
            SkinThickness=0,
            Insulin=0,
            BMI=0,
            DiabetesPedigreeFunction=0.25,
            Age=28,
        )
        res = predict(patient)
        self.assertIn(res.prediction, (0, 1))

    def test_invalid_patient_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            PatientFeatures(
                Pregnancies=-1,
                Glucose=120,
                BloodPressure=72,
                SkinThickness=23,
                Insulin=94,
                BMI=28.4,
                DiabetesPedigreeFunction=0.372,
                Age=0,
            )


if __name__ == "__main__":
    unittest.main()
