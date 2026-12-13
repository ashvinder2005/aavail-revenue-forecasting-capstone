# AAVAIL Revenue Forecasting & AI Enterprise Workflow Capstone

End-to-end production machine learning pipeline and containerized Flask microservice for predicting 30-day projected revenue across all markets combined (`all`) and individual countries (`United Kingdom`, `United States`, `Singapore`, etc.).

## Peer Review Checklist & Architecture Mapping

| Evaluation Question | Implementation File / Command |
| :--- | :--- |
| **1. Unit tests for the API?** | `tests/test_api.py` (tests `/health`, `/train`, `/predict` for single & all countries, `/logs`, and 400 error handling) |
| **2. Unit tests for the model?** | `tests/test_model.py` (tests `model_train`, `model_load`, and `model_predict`) |
| **3. Unit tests for the logging?** | `tests/test_logging.py` (verifies CSV schema & test/prod log separation) |
| **4. Single script runs all tests & passes?** | `python run_tests.py` |
| **5. Mechanism to monitor performance?** | `monitoring.py` & `/monitor` endpoint using **Wasserstein distance** to detect prediction/concept drift |
| **6. Read/write unit tests isolated from prod?** | All unit tests use `tempfile.TemporaryDirectory()` and `test=True` (`test-*.joblib`, `*-test.log`) |
| **7. API works for specific & all countries?** | `POST /predict` accepts `"country": "all"` or `"country": "United Kingdom"` |
| **8. Automated data ingestion script/function?** | `data_ingestion.py` (`fetch_data`, `convert_to_ts`, `engineer_features`) |
| **9. Multiple models compared?** | `model.py` compares **Ridge Regression (Baseline)**, **Random Forest**, and **Gradient Boosting** via RMSE/MAE |
| **10. EDA investigation used visualizations?** | `eda_and_model_comparison.py` generates `reports/eda_visualizations.png` |
| **11. Containerized in working Docker image?** | `Dockerfile` (`docker build -t aavail-capstone . && docker run -p 8080:8080 aavail-capstone`) |
| **12. Visualization comparing model to baseline?** | `eda_and_model_comparison.py` generates `reports/model_vs_baseline_comparison.png` |
