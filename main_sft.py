"""Run federated supervised fine-tuning and server-side LoRA detection."""

import copy
import os
from types import SimpleNamespace

import numpy as np
from peft import (
    PeftModel, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DataCollatorForCompletionOnlyLM

from config import get_config, get_model_config, get_training_args, save_config, set_lora_init_seed
from federated_learning import (
    get_auxiliary_dict, get_clients_this_round, get_dataset_this_round, get_fed_local_sft_trainer,
    get_proxy_dict, global_aggregate, split_dataset,
)
from federated_learning.parallel_shadow import ShadowPair, shadow_schedule, use_parallel_shadow
from lora_classifier.server_prefilter import ServerPrefilter
from utils import cosine_learning_rate, get_formatting_prompts_func, get_sft_datasets
from utils.process_dataset import client_groups
from utils.round_metrics import RoundMetrics
from utils.template import get_response_template_ids
from utils.training_logger import log_client_weights, log_simulation_results
from utils.warning_suppressor import suppress_training_warnings


def prepare_clients(args, fed):
    datasets, counts = get_sft_datasets(args, fed)
    print(datasets, counts)
    sampling = SimpleNamespace(
        seed=args.seed, batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, max_steps=args.max_steps,
    )
    clients = []
    for dataset, count in zip(datasets, counts):
        clients.extend(split_dataset(fed, sampling, dataset, count))
    fed.num_clients = sum(counts)
    return clients, sampling


def load_local_model(args, peft_config, load_kwargs):
    base = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **load_kwargs)
    if args.load_in_8bit or args.load_in_4bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=args.gradient_checkpointing)
    if args.existing_lora is not None:
        return PeftModel.from_pretrained(base, args.existing_lora + "/checkpoint-100", is_trainable=True)
    set_lora_init_seed(args.seed)
    return get_peft_model(base, copy.deepcopy(peft_config))


class FederatedTraining:
    def __init__(self, args, fed, peft_config):
        self.args, self.fed = args, fed
        self.datasets, self.sampling = prepare_clients(args, fed)
        self.server = ServerPrefilter(args, fed)
        self.labels = [name.rsplit("/", 1)[-1] for name, count, _ in client_groups(fed) for _ in range(count)]
        save_config(args, fed)
        print(args, fed)

        device_map, quantization, _ = get_model_config(args)
        load_kwargs = dict(quantization_config=quantization, device_map=device_map, trust_remote_code=True)
        shadow_enabled = self.server.shadow and args.prefilter_enable
        self.parallel = use_parallel_shadow(args.shadow_execution, shadow_enabled)
        self.model = load_local_model(args, peft_config, load_kwargs)
        # Concurrent forwards need independent INT8 state and adapters.
        self.shadow_model = load_local_model(args, peft_config, load_kwargs) if self.parallel else self.model
        if shadow_enabled:
            print(f"[shadow] execution={'parallel' if self.parallel else 'serial'}")
        self.model.print_trainable_parameters()

        self.global_dict = copy.deepcopy(get_peft_model_state_dict(self.model))
        self.local_dicts = [copy.deepcopy(self.global_dict) for _ in range(fed.num_clients)]
        self.proxy, self.opt_proxy = get_proxy_dict(fed, self.global_dict)
        self.global_aux, self.local_aux, self.aux_deltas = get_auxiliary_dict(fed, self.global_dict)
        self.shadow_base = copy.deepcopy(self.global_dict)

        self.tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False, padding_side="right")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.format_prompts, _ = get_formatting_prompts_func(args.template, self.tokenizer.eos_token)
        marker = get_response_template_ids(self.tokenizer, args.template)
        self.collator = DataCollatorForCompletionOnlyLM(marker, tokenizer=self.tokenizer)
        self.losses = [[] for _ in range(fed.num_clients)]
        self.metrics = RoundMetrics(args.output_dir) if args.record_round_metrics else None

    def build_trainer(self, client, data, steps, *, shadow=False, learning_rate=5e-5):
        model = self.shadow_model if shadow else self.model
        reference = self.shadow_base if shadow else self.global_dict
        if shadow:
            set_peft_model_state_dict(model, reference)
        return get_fed_local_sft_trainer(
            model=model, tokenizer=self.tokenizer,
            training_args=get_training_args(self.args, learning_rate),
            local_dataset=data, formatting_prompts_func=self.format_prompts, data_collator=self.collator,
            global_dict=reference, fed_args=self.fed, seq_length=self.args.seq_length,
            local_auxiliary=self.local_aux[client], global_auxiliary=self.global_aux,
            snapshot_keys=self.server.snapshot_keys if steps else (), snapshot_steps=steps,
        )

    def train_clients(self, round_id, clients, expected):
        pairs = shadow_schedule(clients, expected, self.fed.fed_alg) if self.parallel else {}
        paired = set(pairs.values())
        replay_needed = {other for main, other in pairs.items() if other != main}
        replay, samples, snapshots = {}, {}, {}
        print(f">> ==================== Round {round_id+1} : {clients} ====================")

        for client in range(self.fed.num_clients):
            if client not in clients:
                self.losses[client].append(-1)
                continue

            set_peft_model_state_dict(self.model, self.global_dict)
            data = get_dataset_this_round(self.datasets[client], round_id, self.fed, self.sampling)
            samples[client] = len(data)
            lr = cosine_learning_rate(round_id, self.fed.num_rounds, self.args.learning_rate, 1e-6)
            steps = expected.get(client, ())
            intermediate = () if self.server.shadow else steps[:-1]
            trainer = self.build_trainer(client, data, intermediate, learning_rate=lr)

            # SCAFFOLD starts this shadow only after its own main update.
            if client in replay_needed:
                trainer.saved_batches = []
                replay[client] = (data, trainer.saved_batches)
            if client in pairs:
                other = pairs[client]
                inputs, batches = replay.pop(other) if other != client else (trainer.train_dataset, None)
                partner = self.build_trainer(other, inputs, expected[other], shadow=True)
                snapshots[other] = partner.lora_snapshots
                trainer.shadow_pair = ShadowPair(partner, batches)
                trainer.add_callback(trainer.shadow_pair)
                del partner

            result = trainer.train()
            self.losses[client].append(result.training_loss)
            self.local_dicts[client] = copy.deepcopy(get_peft_model_state_dict(self.model))
            if self.fed.fed_alg == "scaffold":
                self.local_aux[client], self.aux_deltas[client] = trainer.get_auxiliary_param()
            if steps and not self.server.shadow:
                snapshots[client] = dict(trainer.lora_snapshots)
                if trainer.state.global_step == steps[-1]:
                    snapshots[client][steps[-1]] = self.local_dicts[client]
            del trainer

            # Also drains the final unpaired shadow in the SCAFFOLD pipeline.
            if steps and self.server.shadow and client not in paired:
                self.train_serial_shadow(client, data, steps, snapshots)
        return samples, snapshots, len(pairs)

    def train_serial_shadow(self, client, data, steps, snapshots):
        try:
            trainer = self.build_trainer(client, data, steps, shadow=True)
            snapshots[client] = trainer.lora_snapshots
            trainer.train()
        except Exception as exc:
            print(f"[warn] Shadow-level training failed: {exc}")

    def run_round(self, round_id):
        if self.metrics:
            self.metrics.start()
        clients = get_clients_this_round(self.fed, round_id)
        expected = self.server.expected_steps(round_id, clients)
        samples, snapshots, pairs = self.train_clients(round_id, clients, expected)
        if self.metrics:
            self.metrics.training_done()

        reference = self.shadow_base if self.server.shadow else self.global_dict
        harmful, results = self.server.classify_round(round_id, expected, snapshots, reference)
        del snapshots
        log_simulation_results(results, self.labels, self.args.output_dir, round_id)
        selected, weights, skip = self.server.strategy.compute(round_id, clients, samples, harmful, results)
        log_client_weights(clients, samples, weights, harmful, self.server.strategy)

        if not skip:
            self.global_dict, self.global_aux = global_aggregate(
                self.fed, self.global_dict, self.local_dicts, weights, selected, round_id,
                proxy_dict=self.proxy, opt_proxy_dict=self.opt_proxy,
                auxiliary_info=(self.global_aux, self.aux_deltas),
            )
            set_peft_model_state_dict(self.model, self.global_dict)
        if self.metrics:
            self.metrics.finish(round_id, clients, expected, results, weights, skip, pairs)
        self.save_round(round_id + 1, skip)

    def save_round(self, number, skipped):
        if skipped:
            print(f">> Round {number} skipped. Global model unchanged.")
        interval = 10 if self.args.existing_lora is not None else 50
        if number % interval == 0 or number in (10, self.fed.num_rounds):
            try:
                if skipped:
                    set_peft_model_state_dict(self.model, self.global_dict)
                path = os.path.join(self.args.output_dir, f"checkpoint-{number}")
                os.makedirs(path, exist_ok=True)
                self.model.save_pretrained(path)
                self.tokenizer.save_pretrained(path)
            except Exception as exc:
                if not skipped:
                    raise
                print(f"[warn] Final checkpoint save failed: {exc}")
        if not skipped:
            np.save(os.path.join(self.args.output_dir, "training_loss.npy"), np.array(self.losses))


def main():
    suppress_training_warnings()
    training = FederatedTraining(*get_config())
    for round_id in tqdm(range(training.fed.num_rounds)):
        training.run_round(round_id)


if __name__ == "__main__":
    main()
