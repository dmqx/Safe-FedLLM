"""Detection scheduling and inference in the federated server's round loop."""

from .fed_lora_classifier import FedLoRAClassifier
from .prefilter_strategy import PrefilterStrategy


class ServerPrefilter:
    def __init__(self, script_args, fed_args):
        self.args = script_args
        self.strategy = PrefilterStrategy(script_args, fed_args)
        self.mode = script_args.prefilter_strategy.lower()
        self.shadow = self.mode in ("shadow-level", "evidence-level")
        self.classifier = None
        self.snapshot_keys = ()
        if not script_args.prefilter_enable or self.mode == "none":
            return
        try:
            self.classifier = FedLoRAClassifier(script_args.prefilter_classifier_path)
            # Only parameter names and step numbers go to the collector.
            self.snapshot_keys = tuple(self.classifier.ordered_keys)
            script_args.normalization_method = self.classifier.normalize
            print(f"[server] LoRA probe enabled for {self.mode}, threshold={script_args.prefilter_threshold}")
        except Exception as exc:
            print(f"[warn] Server LoRA probe unavailable: {exc}")

    def expected_steps(self, round_num, clients):
        """Use the same schedule for collection and missing-result warnings."""
        if not self.args.prefilter_enable:
            return {}
        last = self.args.max_steps
        if self.shadow:
            return {
                client: range(1, last + 1) for client in clients
                if self.strategy.use_shadow(client, round_num)
            }
        limit = self.args.prefilter_round
        if limit is not None and round_num >= limit:
            return {}
        if self.mode == "client-level":
            return {client: (last,) for client in clients}
        if self.mode == "step-level":
            return {client: range(1, last + 1) for client in clients}
        return {}

    def classify_round(self, round_num, expected, snapshots, reference):
        results = []
        if expected and self.classifier is not None:
            try:
                results = self.classifier.predict_updates(
                    expected, snapshots, reference, self.args.prefilter_threshold, round_num
                )
            except Exception as exc:
                print(f"[warn] Server inference failed in round {round_num + 1}: {exc}")

        harmful = {}
        observed = set()
        for row in results:
            client, step = row["client_id"], row["step_id"]
            observed.add((client, step))
            if row["pred"] == "harmful":
                harmful.setdefault(client, []).append(f"step_{step}")

        # Report gaps only. Leave all fallback, freeze and weighting decisions
        # to PrefilterStrategy, including when no results were returned.
        for client, steps in expected.items():
            missing = [step for step in steps if (client, step) not in observed]
            if missing:
                print(f"[warn] Missing detection results: round={round_num + 1} client={client} "
                      f"strategy={self.mode} missing_steps={missing}")
        return harmful, {"results": results}
