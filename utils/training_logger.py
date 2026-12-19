"""File and terminal output for the federated simulation."""

import json
import os

import numpy as np

from lora_classifier.lora_classifier_common import calculate_metrics, generate_labels


def _read_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_weight_log(args, record):
    if args.prefilter_log_mode == "ndjson":
        with open(os.path.join(args.output_dir, "prefilter_weights.ndjson"), "a") as f:
            f.write(json.dumps(record) + "\n")
        return

    path = os.path.join(args.output_dir, "prefilter_weights.json")
    data = _read_json(path)
    if not isinstance(data, dict) or "rounds" not in data:
        data = {"rounds": []}
    data["rounds"].append(record)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def merge_results(path, result):
    rows = result.get("results", []).copy()
    existing = _read_json(path)
    if not isinstance(existing, dict) or "results" not in existing:
        return {"results": rows}

    # Keep the most recent value for each sample, in submission order.
    merged = {}
    for row in rows + existing["results"]:
        key = (row.get("dataset"), str(row.get("step_id")), int(row.get("client_id", -1)), row.get("round"))
        merged.setdefault(key, row)
    return {"results": list(merged.values())}


def record_predictions(result, output_dir, round_num=None, mode="prefilter"):
    os.makedirs(output_dir, exist_ok=True)
    filename = "prefilter_classifier_result.json" if mode == "prefilter" else "lora_classifier_result.json"
    path = os.path.join(output_dir, filename)
    if round_num is not None:
        for row in result.get("results", []):
            row["round"] = round_num + 1
    merged = merge_results(path, result)
    with open(path, "w") as f:
        json.dump(merged, f, indent=2)
    rows = merged["results"]
    labels = generate_labels([str(row.get("dataset")) for row in rows])
    predictions = np.array([row.get("pred") == "harmful" for row in rows], dtype=np.int32)
    return path, calculate_metrics(labels, predictions)["precision"]


def log_simulation_results(result, labels, output_dir, round_num):
    # Only the reporting copy sees the dataset labels.
    if not result["results"]:
        return
    try:
        rows = [dict(row, dataset=labels[row["client_id"]]) for row in result["results"]]
        _, precision = record_predictions({"results": rows}, output_dir, round_num)
        print(f">> Round {round_num+1} Classifier Precision: {precision*100:.2f}%")
    except Exception as exc:
        print(f"[warn] Failed to save prefilter classification results: {exc}")


def log_client_weights(clients, actual, effective, harmful, strategy):
    for client in clients:
        samples = actual.get(client, 0)
        weight = float(effective.get(client, 0)) / float(samples) if samples > 0 else 0.0
        status, _ = strategy.get_frozen_info(client)
        if status in ("malicious", "benign"):
            detail = f"frozen {status.upper()}"
        else:
            detail = f"has {len(harmful.get(client, []))} harmful steps"
        print(f"[prefilter] Client {client} {detail} | weight={weight:.3f}")
