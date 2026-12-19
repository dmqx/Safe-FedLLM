"""Optional per-round measurements for serial/parallel comparisons."""

import json
import time
from pathlib import Path

import torch


class RoundMetrics:
    """Exclude model loading and checkpoint I/O from round timings."""

    def __init__(self, output_dir):
        self.path = Path(output_dir) / "round_metrics.jsonl"
        self.cuda = torch.cuda.is_available()

    def start(self):
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()

    def training_done(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.training_seconds = time.perf_counter() - self.started

    def finish(self, round_index, clients, expected, results, weights, skipped, pairs):
        if self.cuda:
            torch.cuda.synchronize()
        row = {
            "round": round_index + 1,
            "training_seconds": self.training_seconds,
            "round_seconds": time.perf_counter() - self.started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if self.cuda else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if self.cuda else 0,
            "clients": [int(c) for c in clients],
            "parallel_pairs": pairs,
            "expected": {int(c): list(steps) for c, steps in expected.items()},
            "detections": results["results"],
            "effective_samples": {int(c): float(v) for c, v in weights.items()},
            "skipped": bool(skipped),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"[metrics] round={row['round']} train={row['training_seconds']:.3f}s "
              f"total={row['round_seconds']:.3f}s peak={row['peak_allocated_bytes']/2**30:.2f}GiB "
              f"pairs={pairs} detections={len(row['detections'])}", flush=True)
