import csv
import time
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CSV_PATH = Path(
    "results/backup/prediction_audit/experiment_xgboost_predictions.csv"
)
PORT = 9108

METRICS = {
    "actual": 0.0,
    "xgboost": 0.0,
    "persistence": 0.0,
    "xgboost_error": 0.0,
    "persistence_error": 0.0,
    "row_index": 0.0,
    "total_rows": 0.0,
}
lock = threading.Lock()


def load_rows():
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No rows found in {CSV_PATH}")

    parsed = []
    for row in rows:
        parsed.append({
            "timestamp": datetime.fromisoformat(row["Timestamp"]),
            "actual": float(row["Actual_CPU_m"]),
            "xgboost": float(row["Predicted_CPU_m"]),
            "persistence": float(row["Persistence_Predicted_CPU_m"]),
            "xgboost_error": float(row["Absolute_Error_m"]),
            "persistence_error": float(row["Persistence_Absolute_Error_m"]),
        })
    return parsed


def replay(rows):
    with lock:
        METRICS["total_rows"] = len(rows)

    for i, row in enumerate(rows):
        with lock:
            for key in (
                "actual", "xgboost", "persistence",
                "xgboost_error", "persistence_error"
            ):
                METRICS[key] = row[key]
            METRICS["row_index"] = i + 1

        print(
            f"[{i + 1}/{len(rows)}] "
            f"Actual={row['actual']:.2f} mCPU, "
            f"XGBoost={row['xgboost']:.2f} mCPU, "
            f"Persistence={row['persistence']:.2f} mCPU",
            flush=True,
        )

        if i + 1 < len(rows):
            seconds = (
                rows[i + 1]["timestamp"] - row["timestamp"]
            ).total_seconds()
            time.sleep(max(0.1, min(seconds, 60.0)))

    print("CSV replay complete. Last values remain available.", flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = b"prediction exporter is running\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path != "/metrics":
            self.send_error(404)
            return

        with lock:
            values = dict(METRICS)

        body = f"""# HELP greencloudops_actual_cpu_mcpu Actual CPU usage from offline prediction evaluation.
# TYPE greencloudops_actual_cpu_mcpu gauge
greencloudops_actual_cpu_mcpu {values['actual']}
# HELP greencloudops_xgboost_predicted_cpu_mcpu XGBoost predicted CPU usage.
# TYPE greencloudops_xgboost_predicted_cpu_mcpu gauge
greencloudops_xgboost_predicted_cpu_mcpu {values['xgboost']}
# HELP greencloudops_persistence_predicted_cpu_mcpu Persistence baseline predicted CPU usage.
# TYPE greencloudops_persistence_predicted_cpu_mcpu gauge
greencloudops_persistence_predicted_cpu_mcpu {values['persistence']}
# HELP greencloudops_xgboost_absolute_error_mcpu Absolute XGBoost prediction error.
# TYPE greencloudops_xgboost_absolute_error_mcpu gauge
greencloudops_xgboost_absolute_error_mcpu {values['xgboost_error']}
# HELP greencloudops_persistence_absolute_error_mcpu Absolute persistence prediction error.
# TYPE greencloudops_persistence_absolute_error_mcpu gauge
greencloudops_persistence_absolute_error_mcpu {values['persistence_error']}
# HELP greencloudops_replay_row Current row number in the offline CSV replay.
# TYPE greencloudops_replay_row gauge
greencloudops_replay_row {values['row_index']}
# HELP greencloudops_replay_total_rows Total rows in the offline CSV.
# TYPE greencloudops_replay_total_rows gauge
greencloudops_replay_total_rows {values['total_rows']}
"""
        encoded = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    rows = load_rows()
    print(f"Loaded {len(rows)} rows from {CSV_PATH}", flush=True)

    threading.Thread(target=replay, args=(rows,), daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"Metrics: http://localhost:{PORT}/metrics", flush=True)
    print(f"Health:  http://localhost:{PORT}/health", flush=True)
    server.serve_forever()
