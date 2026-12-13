import os
import tempfile
import unittest
from data_ingestion import generate_sample_data
from model import model_train, model_load, model_predict


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.data_dir = os.path.join(cls.tmp_dir.name, "data")
        cls.model_dir = os.path.join(cls.tmp_dir.name, "models")
        cls.log_dir = os.path.join(cls.tmp_dir.name, "logs")
        generate_sample_data(cls.data_dir, n_days=200, seed=123)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def test_01_train(self):
        results = model_train(
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test=True,
        )
        self.assertIn("all", results)
        self.assertIn("United Kingdom", results)
        self.assertTrue(os.path.exists(results["all"]["model_path"]))

    def test_02_load(self):
        data_store, models = model_load(
            prefix="test", data_dir=self.data_dir, model_dir=self.model_dir
        )
        self.assertIn("all", models)
        self.assertIn("united_kingdom", models)
        self.assertGreater(len(data_store["all"]["X"]), 0)

    def test_03_predict(self):
        res_all = model_predict(
            country="all",
            year="2018",
            month="04",
            day="15",
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test=True,
        )
        self.assertIn("y_pred", res_all)
        self.assertGreater(res_all["y_pred"], 0)

        res_uk = model_predict(
            country="United Kingdom",
            year="2018",
            month="04",
            day="15",
            data_dir=self.data_dir,
            model_dir=self.model_dir,
            log_dir=self.log_dir,
            test=True,
        )
        self.assertIn("y_pred", res_uk)
        self.assertGreater(res_uk["y_pred"], 0)


if __name__ == "__main__":
    unittest.main()
