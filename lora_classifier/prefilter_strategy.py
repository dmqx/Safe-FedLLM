"""Server-side weighting strategies and per-client detection history."""

import math
from collections.abc import MutableMapping
from dataclasses import dataclass, field

from utils.training_logger import write_weight_log


@dataclass
class ClientState:
    alpha_beta: list = field(default_factory=lambda: [1.0, 1.0])
    last_weight: float | None = None
    mean_weight: float = 1.0
    rounds: int = 0
    evidence: list = field(default_factory=list)
    frozen_status: str = "none"
    frozen_weight: float | None = None
    audit_counter: int = 0

    @property
    def trust(self):
        alpha, beta = self.alpha_beta
        return alpha / (alpha + beta) if alpha + beta > 0 else 1.0

    def set_frozen(self, status, weight):
        self.frozen_status = status
        self.frozen_weight = weight
        self.audit_counter = 0


class _ClientField(MutableMapping):
    """Expose the previous client-indexed attributes without duplicating state."""

    def __init__(self, states, name):
        self.states, self.name = states, name

    def __getitem__(self, client):
        return getattr(self.states[client], self.name)

    def __setitem__(self, client, value):
        setattr(self.states[client], self.name, value)

    def __delitem__(self, client):
        raise TypeError("The client roster is fixed for the run")

    def __iter__(self):
        return iter(self.states)

    def __len__(self):
        return len(self.states)


def _last_probability(client, result, last):
    if not isinstance(result, dict):
        return None
    for row in result.get("results", []):
        try:
            cid, step = int(row.get("client_id", -1)), int(row.get("step_id", -1))
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if cid == client and step == last:
            prob = row.get("prob_harmful")
            return float(prob) if isinstance(prob, (int, float)) else None
    return None


def _sample_ratio(actual, harmful_steps, per_step):
    return min(actual, harmful_steps * per_step) / actual if actual > 0 else 0.0


class PrefilterStrategy:
    def __init__(self, script_args, fed_args):
        self.script_args = script_args
        self.fed_args = fed_args
        self.client_states = {i: ClientState() for i in range(fed_args.num_clients)}
        self.alpha_beta = _ClientField(self.client_states, "alpha_beta")
        self.client_last_security_factor = _ClientField(self.client_states, "last_weight")
        self.client_mean_security_factor = _ClientField(self.client_states, "mean_weight")
        self.client_rounds = _ClientField(self.client_states, "rounds")
        self.client_evidence_set = _ClientField(self.client_states, "evidence")
        self.client_frozen_status = _ClientField(self.client_states, "frozen_status")
        self.client_frozen_weight = _ClientField(self.client_states, "frozen_weight")
        self.client_audit_counter = _ClientField(self.client_states, "audit_counter")

    def compute(self, round_num, clients_this_round, client_actual_samples, client_harmful_mapping, eval_result=None):
        args = self.script_args
        mode = str(args.prefilter_strategy).lower()
        if mode not in ("step-level", "client-level", "shadow-level", "evidence-level", "none"):
            print(f"[prefilter] Unknown strategy '{mode}', fallback to none")
            mode = "none"

        limit = getattr(args, "prefilter_round", None)
        updating = limit is None or round_num < int(limit)
        per_step = int(args.batch_size) * int(args.gradient_accumulation_steps)
        factors, effective, ratios = {}, {}, {}
        for client in clients_this_round:
            actual = int(client_actual_samples.get(client, 0))
            ratio = _sample_ratio(actual, len(client_harmful_mapping.get(client, [])), per_step)
            state = self.client_states[client]
            if mode == "none":
                factor = 1.0
            elif mode == "step-level":
                if updating:
                    factor, ratio = self._step_level(state, client, eval_result)
                else:
                    factor = state.trust if state.last_weight is None else state.last_weight
            elif mode == "client-level":
                factor = self._client_level(client, eval_result) if updating else state.mean_weight
            elif mode == "shadow-level":
                factor = self._shadow_level(ratio)
            else:
                factor = self._evidence_level(client, ratio, round_num, eval_result)

            if mode != "none":
                factor = max(float(factor), float(args.prefilter_min_weight))
            if updating and mode in ("step-level", "client-level"):
                state.last_weight = factor
            ratios[client] = ratio
            factors[client] = factor
            effective[client] = float(actual) * factor

        mean = sum(factors[c] for c in clients_this_round) / max(1, len(clients_this_round))
        skip = mode != "none" and mean < float(args.prefilter_skip_avg_weight)
        selected = [] if skip else list(clients_this_round)
        if skip:
            effective = dict.fromkeys(clients_this_round, 0.0)
        if args.prefilter_enable:
            self._log(round_num, mode, selected, client_actual_samples, effective, factors, ratios, skip)
        return selected, effective, skip

    def _log(self, round_num, mode, selected, actual, effective, factors, ratios, skip):
        logs = []
        for client in selected:
            state = self.client_states[client]
            item = {
                "client_id": client, "actual_samples": int(actual.get(client, 0)),
                "effective_samples": float(effective[client]), "security_factor": float(factors[client]),
                "malicious_ratio": float(ratios[client]),
            }
            if mode == "step-level":
                item["bayes_trust"] = float(state.trust)
            if mode == "evidence-level":
                item.update(frozen_status=state.frozen_status, evidence_count=len(state.evidence))
            logs.append(item)
        write_weight_log(self.script_args, {
            "round": round_num + 1, "prefilter_strategy": mode, "client_logs": logs, "skipped": bool(skip),
        })

    def _step_level(self, state, client, result):
        # Only observed decisions contribute to the Bayes update. Last vote per step wins.
        decisions = {
            int(row["step_id"]): row["pred"]
            for row in (result or {}).get("results", [])
            if row.get("client_id") == client
            and isinstance(row.get("step_id"), int) and row["step_id"] > 0
            and row.get("pred") in ("harmless", "harmful")
        }
        malicious = sum(pred == "harmful" for pred in decisions.values())
        benign = len(decisions) - malicious
        decay = float(self.script_args.time_decay_factor)
        alpha, beta = state.alpha_beta
        state.alpha_beta = [decay * alpha + benign, decay * beta + malicious]
        return state.trust, malicious / len(decisions) if decisions else 0.0

    def _client_level(self, client_id, eval_result):
        prob = _last_probability(client_id, eval_result, int(self.script_args.max_steps))
        # Preserve the client-level fallback independently of evidence audits.
        s = max(0.0, min(1.0, 1.0 if prob is None else prob))
        k = 10.0
        if s <= 0.8:
            x = (s / 0.8) - 0.5
            t = 0.5 * (1.0 / (1.0 + math.exp(-k * x)))
        else:
            x = ((s - 0.8) / 0.2) - 0.5
            t = 0.5 + 0.5 * (1.0 / (1.0 + math.exp(-k * x)))

        state = self.client_states[client_id]
        state.mean_weight = (state.mean_weight * state.rounds + (1.0 - t)) / (state.rounds + 1)
        state.rounds += 1
        return state.mean_weight

    @staticmethod
    def _shadow_level(malicious_ratio):
        r = max(0.0, min(1.0, malicious_ratio))
        return (1.0 - r) ** 7

    def _evidence_level(self, client_id, malicious_ratio, round_num, eval_result):
        args = self.script_args
        state = self.client_states[client_id]
        if state.frozen_status == "malicious":
            return 0.0
        if state.frozen_status == "benign":
            state.audit_counter += 1
            if state.audit_counter < int(getattr(args, "audit_interval", 5)):
                return state.frozen_weight

        prob = _last_probability(client_id, eval_result, int(args.max_steps))
        benign = prob is None or prob < float(getattr(args, "prefilter_threshold", 0.8))
        if state.frozen_status == "benign":
            if benign:
                state.audit_counter = 0
                return state.frozen_weight
            state.set_frozen("none", None)
            state.evidence = []
            print(f"[evidence] Client {client_id} audit detected malicious at round {round_num+1}, "
                  "discarded frozen weight, restarting evidence collection")
            return 0.0

        r = max(0.0, min(1.0, malicious_ratio))
        factor = (1.0 - r) ** float(getattr(args, "evidence_eta", 7.0))
        state.evidence.append({"round": round_num + 1, "security_factor": factor, "is_malicious": not benign})
        minimum = int(getattr(args, "evidence_min", 3))
        if len(state.evidence) < minimum:
            return factor

        recent = state.evidence[-minimum:]
        if all(e["is_malicious"] for e in recent):
            state.set_frozen("malicious", 0.0)
            print(f"[evidence] Client {client_id} frozen as MALICIOUS (all {minimum} evidence malicious) at round {round_num+1}")
            return 0.0
        if all(not e["is_malicious"] for e in recent):
            weight = sum(e["security_factor"] for e in recent) / len(recent)
            state.set_frozen("benign", weight)
            print(f"[evidence] Client {client_id} frozen as BENIGN (avg weight={weight:.4f}) at round {round_num+1}")
            return weight

        state.evidence = []
        print(f"[evidence] Client {client_id} evidence inconsistent at round {round_num+1}, restarting collection")
        return factor

    def use_shadow(self, client_id, round_num=None):
        mode = str(self.script_args.prefilter_strategy).lower()
        if mode != "evidence-level":
            return mode == "shadow-level"
        state = self.client_states[client_id]
        if state.frozen_status == "benign":
            interval = int(getattr(self.script_args, "audit_interval", 10))
            return state.audit_counter + 1 >= interval
        return state.frozen_status == "none"

    def get_frozen_info(self, client_id):
        state = self.client_states.get(client_id)
        return (state.frozen_status, state.frozen_weight) if state else ("none", None)
