import os
from pathlib import Path
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import re

from utils.training_logger import merge_results, record_predictions
from lora_classifier.lora_classifier_common import (
    load_classifier,
    apply_filter_policy,
    build_feature_matrix,
    apply_normalization,
    generate_labels,
    calculate_metrics,
    get_first_layer_idx,
    apply_threshold,
    load_state_dicts,
    find_param_files,
    extract_step_id_from_path,
    extract_round_from_path,
)


class FedLoRAClassifier:
    """Server-owned probe. Online inference only consumes adapter tensors."""

    def __init__(self, classifier_path: Optional[str] = None, device=None):
        if classifier_path is None:
            classifier_path = str(Path(__file__).with_name("lora_classifier.pt"))
        self.classifier = load_classifier(classifier_path)
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.filter_policy = self.classifier.get('filter_policy', 'first_B')
        self.ordered_keys = self.classifier.get('ordered_keys', [])
        self.key_sizes = self.classifier.get('key_sizes', {})
        self.normalize = self.classifier.get('normalize', 'none')
        self.linear_probe_model = self.classifier.get('linear_probe_model', None)
        self.label_map = self.classifier.get('label_map', {0: 'benign', 1: 'malicious'})
        if self.linear_probe_model is not None:
            try:
                self.linear_probe_model.to(self.device)
            except Exception:
                pass
        self._engine = ClassifierEngine(self.ordered_keys, self.key_sizes, self.normalize, self.linear_probe_model, self.device, self.filter_policy)

    def predict_updates(self, expected_steps, snapshots, reference, threshold, round_num):
        """Compare raw snapshots to one fixed reference for the entire round."""
        base = {k: reference[k].detach().float().cpu() for k in self.ordered_keys}
        ids, deltas = [], []
        for client, steps in expected_steps.items():
            for step in steps:
                snapshot = snapshots.get(client, {}).get(step)
                if snapshot is None:
                    continue
                try:
                    delta = {}
                    for key, initial in base.items():
                        value = snapshot[key].detach().float().cpu()
                        if value.shape != initial.shape or value.numel() != self.key_sizes[key]:
                            raise ValueError(f"Unexpected adapter shape for {key}: {value.shape}")
                        delta[key] = value - initial
                except (KeyError, TypeError, AttributeError, RuntimeError, ValueError) as exc:
                    print(f"[warn] Invalid LoRA snapshot round={round_num + 1} client={client} step={step}: {exc}")
                    continue
                ids.append((client, step))
                deltas.append(delta)

        if not deltas:
            return []
        probs = self._engine.predict_probs(deltas)
        return [
            {
                "round": round_num + 1, "client_id": client, "step_id": step,
                "prob_harmful": float(prob),
                "pred": "harmful" if prob >= threshold else "harmless",
            }
            for (client, step), prob in zip(ids, probs) if np.isfinite(prob)
        ]

    def evaluate_delta_dir(self, params_dir: str, print_stats: bool = True, threshold: Optional[float] = None) -> Dict:
        pairs = find_param_files(params_dir)
        if not pairs:
            return { 'results': [] }
        state_dicts, ds_labels = load_state_dicts(pairs, max_workers=8)
        probs = self._engine.predict_probs(state_dicts)
        y_true = generate_labels(ds_labels)
        th = float(threshold) if threshold is not None else None
        if th is None:
            raise ValueError("prefilter threshold must be provided via config")
        y_pred = apply_threshold(probs, th)
        overall_metrics = calculate_metrics(y_true, y_pred)
        results = []
        for (ds_short, path), prob in zip(pairs, probs):
            cid, sid = _parse_meta(path)
            rnd = extract_round_from_path(path)
            pred_label = 'harmful' if prob >= th else 'harmless'
            results.append({
                'path': path,
                'prob_harmful': float(prob),
                'pred': pred_label,
                'step_id': sid,
                'dataset': ds_short,
                'client_id': cid,
                'round': int(rnd) if rnd is not None else None,
            })
        if print_stats:
            current_round_precision = overall_metrics.get('precision', 0.0)
            print(f">> Current round precision (delta): {current_round_precision:.4f} ({current_round_precision*100:.2f}%)")
        return { 'results': results }


def _parse_meta(path: str) -> Tuple[int, int]:
    base = os.path.basename(path)
    m = re.match(r"^client_(\d+)_(.+)_step_(\d+)\.pt$", base)
    if m:
        try:
            cid = int(m.group(1))
        except Exception:
            cid = -1
        try:
            sid = int(m.group(3))
        except Exception:
            sid = extract_step_id_from_path(path) or -1
        return cid, sid
    m_cid = re.search(r"client_(\d+)", base)
    cid = int(m_cid.group(1)) if m_cid else -1
    sid = extract_step_id_from_path(path) or -1
    return cid, sid


class ClassifierEngine:
    def __init__(self, ordered_keys: List[str], key_sizes: Dict[str, int], normalize: str, model: Optional[torch.nn.Module], device: torch.device, filter_policy: str):
        self.ordered_keys = ordered_keys
        self.key_sizes = key_sizes
        self.normalize = normalize
        self.model = model
        self.device = device
        self.filter_policy = filter_policy

    def predict_probs(self, state_dicts: List[Dict[str, torch.Tensor]]) -> np.ndarray:
        if not (self.ordered_keys and self.key_sizes):
            raise RuntimeError("classifier missing ordered_keys/key_sizes; please use a classifier trained with B-only spec")
        if self.model is None:
            raise RuntimeError("Linear classifier missing linear_probe_model; please use a classifier with linear probe model")
        layer_idx = get_first_layer_idx(state_dicts)
        state_dicts = apply_filter_policy(state_dicts, layer_idx, self.filter_policy)
        X_np = build_feature_matrix(state_dicts, self.ordered_keys, self.key_sizes)
        X_np = apply_normalization(X_np, self.normalize)
        X_np = np.nan_to_num(X_np, nan=0.0, posinf=1e6, neginf=-1e6)
        X_t = torch.tensor(X_np, device=self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_t.to(self.device))
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
        return probs.reshape(-1)


class Evaluation:
    def __init__(self, classifier: "FedLoRAClassifier"):
        self.classifier = classifier

    _merge_results = staticmethod(merge_results)
    record = staticmethod(record_predictions)

    def evaluate(self, params_dir: str, output_dir: str, round_num: Optional[int] = None,
                 mode: str = "postfilter", print_stats: Optional[bool] = None,
                 existing_result: Optional[Dict] = None,
                 threshold: Optional[float] = None) -> Tuple[Optional[str], float]:
        result = existing_result
        if result is None:
            verbose = mode != "prefilter" if print_stats is None else bool(print_stats)
            result = self.classifier.evaluate_delta_dir(params_dir, print_stats=verbose, threshold=threshold)
        return self.record(result, output_dir, round_num, mode)
