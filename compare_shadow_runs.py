"""Compare two Safe-FedLLM round_metrics.jsonl files by round, client and step."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def read_rounds(path):
    rounds = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        number = row["round"]
        if number in rounds:
            raise ValueError(f"{path}: duplicate round {number}")
        rounds[number] = row
    if not rounds or sorted(rounds) != list(range(1, len(rounds) + 1)):
        raise ValueError(f"{path}: empty or non-contiguous round sequence")
    return rounds


def detections(row):
    expected = {(int(c), step) for c, steps in row["expected"].items() for step in steps}
    found = {}
    for item in row["detections"]:
        key = item["client_id"], item["step_id"]
        prob = item["prob_harmful"]
        if item["round"] != row["round"] or key in found:
            raise ValueError(f"Wrong round or duplicate detection for {key}")
        if not math.isfinite(prob) or not 0 <= prob <= 1 or item["pred"] not in ("harmful", "harmless"):
            raise ValueError(f"Invalid prediction for {key}")
        found[key] = item
    if expected != set(found):
        raise ValueError(f"Round {row['round']}: missing or unexpected detections {expected ^ set(found)}")
    return found


def compare(serial, parallel):
    if not serial or serial.keys() != parallel.keys():
        raise ValueError("Both runs must have the same nonempty set of rounds")
    details = []
    different_weights, different_skips = [], []
    for n in sorted(serial):
        a, b = serial[n], parallel[n]
        if a["clients"] != b["clients"] or a["expected"] != b["expected"]:
            raise ValueError(f"Round {n}: different client selection or detection schedule")
        if a["parallel_pairs"] or (a["expected"] and not b["parallel_pairs"]):
            raise ValueError(f"Round {n}: check the serial and parallel execution modes")
        if a["effective_samples"] != b["effective_samples"]:
            different_weights.append(n)
        if a["skipped"] != b["skipped"]:
            different_skips.append(n)
        left, right = detections(a), detections(b)
        for cid, step in sorted(left):
            x, y = left[cid, step], right[cid, step]
            details.append({
                "round": n, "client": cid, "step": step,
                "serial_probability": x["prob_harmful"], "parallel_probability": y["prob_harmful"],
                "abs_difference": abs(x["prob_harmful"] - y["prob_harmful"]),
                "serial_prediction": x["pred"], "parallel_prediction": y["pred"],
            })
    if not details:
        raise ValueError("No detections to compare")
    return details, different_weights, different_skips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("parallel", type=Path)
    parser.add_argument("--csv", type=Path, help="Optional per-step comparison file")
    args = parser.parse_args()
    serial, parallel = read_rounds(args.serial), read_rounds(args.parallel)
    rows, weights, skips = compare(serial, parallel)
    for name, data in (("serial", serial), ("parallel", parallel)):
        runs = list(data.values())
        print(name, f"rounds={len(runs)}",
              f"training={sum(x['training_seconds'] for x in runs):.3f}s",
              f"total={sum(x['round_seconds'] for x in runs):.3f}s",
              f"peak_allocated={max(x['peak_allocated_bytes'] for x in runs)/2**30:.3f}GiB",
              f"peak_reserved={max(x['peak_reserved_bytes'] for x in runs)/2**30:.3f}GiB")
    gaps = [x["abs_difference"] for x in rows]
    matched = sum(x["serial_prediction"] == x["parallel_prediction"] for x in rows)
    print(f"matching_labels={matched}/{len(rows)} identical_probabilities={gaps.count(0)}/{len(rows)}",
          f"max_abs_difference={max(gaps):.9g} mean_abs_difference={mean(gaps):.9g}")
    print(f"different_effective_sample_rounds={weights} different_skip_rounds={skips}")
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
