import os
import glob
from flask import Flask, jsonify, request, send_from_directory
from data_ingestion import generate_sample_data
from model import model_train, model_load, model_predict
from monitoring import evaluate_performance_drift

app = Flask(__name__)

DATA_DIR = os.environ.get("DATA_DIR", "data/cs-train")
MODEL_DIR = os.environ.get("MODEL_DIR", "models")
LOG_DIR = os.environ.get("LOG_DIR", "logs")


def bootstrap_artifacts():
    if not glob.glob(os.path.join(DATA_DIR, "*.json")):
        generate_sample_data(DATA_DIR)
    if not glob.glob(os.path.join(MODEL_DIR, "sl-*.joblib")):
        model_train(data_dir=DATA_DIR, model_dir=MODEL_DIR, log_dir=LOG_DIR, test=False)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/train", methods=["POST", "GET"])
def train():
    payload = request.get_json(silent=True) or {}
    test_mode = bool(payload.get("test", False))
    results = model_train(
        data_dir=DATA_DIR, model_dir=MODEL_DIR, log_dir=LOG_DIR, test=test_mode
    )
    return jsonify({"status": "trained", "models": list(results.keys())}), 200


@app.route("/predict", methods=["POST", "GET"])
def predict():
    payload = request.get_json(silent=True) or {}
    country = payload.get("country") or request.args.get("country") or "all"
    year = payload.get("year") or request.args.get("year")
    month = payload.get("month") or request.args.get("month")
    day = payload.get("day") or request.args.get("day")
    test_mode = bool(payload.get("test", False))

    if not all([year, month, day]):
        return jsonify({"error": "Parameters 'year', 'month', and 'day' are required."}), 400

    try:
        result = model_predict(
            country=country,
            year=str(year),
            month=str(month),
            day=str(day),
            data_dir=DATA_DIR,
            model_dir=MODEL_DIR,
            log_dir=LOG_DIR,
            test=test_mode,
        )
        return jsonify(result), 200
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/logs/<path:filename>", methods=["GET"])
def get_logs(filename):
    if not os.path.exists(os.path.join(LOG_DIR, filename)):
        return jsonify({"error": f"Log file '{filename}' not found."}), 404
    return send_from_directory(LOG_DIR, filename, as_attachment=True)


@app.route("/monitor", methods=["GET"])
def monitor():
    country = request.args.get("country", "all")
    all_data, _ = model_load(prefix="sl", data_dir=DATA_DIR, model_dir=MODEL_DIR)
    key = country.lower().replace(" ", "_")
    if key not in all_data:
        return jsonify({"error": f"No baseline data for country '{country}'"}), 400
    report = evaluate_performance_drift(
        baseline_X=all_data[key]["X"],
        baseline_y=all_data[key]["y"],
        log_dir=LOG_DIR,
        country=key,
    )
    return jsonify(report), 200


if __name__ == "__main__":
    bootstrap_artifacts()
    app.run(host="0.0.0.0", port=8080, debug=False)
