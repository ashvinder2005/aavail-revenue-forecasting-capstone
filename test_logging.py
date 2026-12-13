import os
import tempfile
import unittest
import pandas as pd
from logger import update_train_log, update_predict_log


class TestLogging(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.log_dir = self.tmp_dir.name

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_01_train_log_isolated_from_prod(self):
        log_path = update_train_log(
            tag="all",
            date_range=("2018-01-01", "2018-12-31"),
            eval_metrics={"rmse": 120.5},
            runtime="0.45s",
            model_version=0.1,
            model_version_note="unit test",
            log_dir=self.log_dir,
            test=True,
        )
        self.assertTrue(os.path.exists(log_path))
        self.assertTrue(log_path.endswith("train-test.log"))
        df = pd.read_csv(log_path)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "tag"], "all")

    def test_02_predict_log_isolated_from_prod(self):
        log_path = update_predict_log(
            country="united_kingdom",
            y_pred=4500.75,
            y_proba=None,
            target_date="2018-06-15",
            runtime="0.01s",
            model_version=0.1,
            log_dir=self.log_dir,
            test=True,
        )
        self.assertTrue(os.path.exists(log_path))
        self.assertTrue(log_path.endswith("predict-test.log"))
        df = pd.read_csv(log_path)
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(float(df.loc[0, "y_pred"]), 4500.75, places=2)


if __name__ == "__main__":
    unittest.main()
