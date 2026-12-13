import os
import tempfile
import unittest
import app as flask_app_module
from data_ingestion import generate_sample_data


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.data_dir = os.path.join(cls.tmp_dir.name, "data")
        cls.model_dir = os.path.join(cls.tmp_dir.name, "models")
        cls.log_dir = os.path.join(cls.tmp_dir.name, "logs")
        generate_sample_data(cls.data_dir, n_days=200, seed=99)

        flask_app_module.DATA_DIR = cls.data_dir
        flask_app_module.MODEL_DIR = cls.model_dir
        flask_app_module.LOG_DIR = cls.log_dir
        flask_app_module.app.testing = True
        cls.client = flask_app_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_01_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

    def test_02_train_endpoint(self):
        resp = self.client.post("/train", json={"test": True})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "trained")
        self.assertIn("all", data["models"])

    def test_03_predict_all_and_specific_country(self):
        resp_all = self.client.post(
            "/predict",
            json={"country": "all", "year": "2018", "month": "04", "day": "15", "test": True},
        )
        self.assertEqual(resp_all.status_code, 200)
        self.assertIn("y_pred", resp_all.get_json())

        resp_uk = self.client.post(
            "/predict",
            json={
                "country": "United Kingdom",
                "year": "2018",
                "month": "04",
                "day": "15",
                "test": True,
            },
        )
        self.assertEqual(resp_uk.status_code, 200)
        self.assertIn("y_pred", resp_uk.get_json())

    def test_04_predict_missing_params_returns_400(self):
        resp = self.client.post("/predict", json={"country": "all"})
        self.assertEqual(resp.status_code, 400)

    def test_05_logs_endpoint(self):
        resp = self.client.get("/logs/predict-test.log")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"united_kingdom", resp.data)


if __name__ == "__main__":
    unittest.main()
