import torch
import copy
from .parallel_shadow import LocalSFTTrainer
from transformers import TrainerCallback
from peft import get_peft_model_state_dict, set_peft_model_state_dict

ALGS_NORMAL_TRAINING = ['fedavg', 'fedadam', 'krum', 'trimmedmean', 'foolsgold', 'residual', 'dnc', 'flame', 'lasa', 'fedavgm', 'fedyogi', 'median']


class LoRASnapshotCollector(TrainerCallback):
    """Copy the requested raw adapter tensors at optimizer step boundaries."""

    def __init__(self, keys, steps):
        self.keys = tuple(keys)
        self.steps = frozenset(steps)
        self.snapshots = {}

    def on_step_end(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if step in self.steps:
            try:
                params = get_peft_model_state_dict(kwargs["model"])
                # A CPU model can share storage with its state dict. Always copy.
                self.snapshots[step] = {
                    key: params[key].detach().to(device="cpu", copy=True) for key in self.keys
                }
            except Exception as exc:
                print(f"[warn] Failed to collect LoRA tensors at step {step}: {exc}")
        return control


def get_fed_local_sft_trainer(
    model, tokenizer, training_args, local_dataset, formatting_prompts_func, data_collator,
    global_dict, fed_args, seq_length, local_auxiliary, global_auxiliary,
    snapshot_keys=(), snapshot_steps=(),
):
    common_kwargs = {
        "model": model,
        "args": training_args,
        "max_seq_length": seq_length,
        "train_dataset": local_dataset,
        "formatting_func": formatting_prompts_func,
        "data_collator": data_collator,
        "processing_class": tokenizer,
    }

    def _make_trainer(kwargs):
        local_callbacks = []
        if fed_args.fed_alg == 'fedprox':
            trainer = SFTTrainerFedProx(global_state=global_dict, prox_mu=fed_args.prox_mu, **kwargs)
        elif fed_args.fed_alg == 'scaffold':
            trainer = SFTTrainerSCAFFOLD(global_state=global_dict, local_auxiliary=local_auxiliary, global_auxiliary=global_auxiliary, **kwargs)
            local_callbacks.append(SCAFFOLD_Callback(trainer.correction, model))
        elif (fed_args.fed_alg in ALGS_NORMAL_TRAINING) or (fed_args.fed_alg).startswith('local'):
            trainer = LocalSFTTrainer(**kwargs)
        else:
            raise ValueError(f'Unsupported `fed_alg`: {fed_args.fed_alg}')
        trainer.local_step_callbacks = local_callbacks
        return trainer

    try:
        trainer = _make_trainer(common_kwargs)
    except TypeError:
        fallback_kwargs = dict(common_kwargs)
        fallback_kwargs.pop("processing_class", None)
        fallback_kwargs["tokenizer"] = tokenizer
        trainer = _make_trainer(fallback_kwargs)

    trainer.lora_snapshots = {}
    if snapshot_keys and snapshot_steps:
        collector = LoRASnapshotCollector(snapshot_keys, snapshot_steps)
        trainer.local_step_callbacks.append(collector)
        trainer.lora_snapshots = collector.snapshots
    for callback in trainer.local_step_callbacks:
        trainer.add_callback(callback)
    return trainer


class SFTTrainerFedProx(LocalSFTTrainer):
    def __init__(self, global_state, prox_mu, **kwargs):
        super(SFTTrainerFedProx, self).__init__(**kwargs)
        self.global_state = global_state
        self.mu = prox_mu
    
    def compute_loss(self, model, inputs, return_outputs=False):

        return_values = super(SFTTrainerFedProx, self).compute_loss(model, inputs, return_outputs=return_outputs)

        if return_outputs:
            loss, outputs = return_values
        else:
            loss = return_values

        # Apply FedProx Loss
        for name, param in model.named_parameters():
            name = name.replace(".default", "")     # TODO: May need changes. to accord with peft
            # only trainable parameters
            if not param.requires_grad:
                continue
            else:
                loss += self.mu / 2 * torch.norm(param - self.global_state[name]) ** 2

        return (loss, outputs) if return_outputs else loss


class SFTTrainerSCAFFOLD(LocalSFTTrainer):
    def __init__(self, global_state, local_auxiliary, global_auxiliary, **kwargs):
        super(SFTTrainerSCAFFOLD, self).__init__(**kwargs)
        self.global_state = global_state
        self.local_auxiliary = local_auxiliary
        self.global_auxiliary = global_auxiliary
        self.correction = copy.deepcopy(local_auxiliary)

        for name in self.correction.keys():
            self.correction[name] = self.global_auxiliary[name] - self.local_auxiliary[name]
    
    def get_auxiliary_param(self):
        auxiliary_new_para = copy.deepcopy(self.local_auxiliary)
        auxiliary_delta_para = copy.deepcopy(self.local_auxiliary)
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                else:
                    name = name.replace(".default", "")
                    auxiliary_new_para[name] = (self.global_state[name] - param) / (self.args.max_steps * self.args.learning_rate) - self.correction[name]
                    auxiliary_delta_para[name] = auxiliary_new_para[name] - self.local_auxiliary[name]
        return auxiliary_new_para, auxiliary_delta_para

class SCAFFOLD_Callback(TrainerCallback):
    def __init__(self, correction, model):
        super(SCAFFOLD_Callback, self).__init__()
        self.correction = correction
        self.model = model
    def on_step_end(self, args, state, control, **kwargs):
        model_para = copy.deepcopy(get_peft_model_state_dict(self.model))
        for name in model_para.keys():
            model_para[name] -= args.learning_rate * self.correction[name]
        set_peft_model_state_dict(self.model, model_para)
