"""One CUDA device, two independent adapters, one synchronized optimizer boundary."""

from contextlib import contextmanager

import torch
from transformers import TrainerCallback
from trl import SFTTrainer


def use_parallel_shadow(mode, enabled):
    if not enabled or mode == "serial":
        return False
    if mode not in ("auto", "parallel"):
        raise ValueError(f"Unknown shadow execution mode: {mode}")
    if not torch.cuda.is_available():
        if mode == "parallel":
            raise RuntimeError("Parallel shadow training requires a CUDA device")
        return False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES for parallel shadow training")
    return True


def shadow_schedule(clients, expected, algorithm):
    """Map main client IDs to shadow IDs in the simulator's client order."""
    ordered = sorted(clients)
    if algorithm == "scaffold":
        # Each shadow needs its own main branch's freshly updated auxiliary.
        return {nxt: prev for prev, nxt in zip(ordered, ordered[1:]) if expected.get(prev)}
    return {client: client for client in ordered if expected.get(client)}


class LocalSFTTrainer(SFTTrainer):
    """Keep Trainer in charge of sampling, accumulation and the main optimizer."""

    shadow_pair = None
    saved_batches = None

    def training_step(self, model, inputs, *args, **kwargs):
        if self.saved_batches is not None:
            # SCAFFOLD replays this client's own batches after its main update.
            self.saved_batches.append((dict(inputs), torch.cuda.get_rng_state()))
        if self.shadow_pair is None or self.shadow_pair.failed:
            return super().training_step(model, inputs, *args, **kwargs)
        return self.shadow_pair.training_step(self, model, inputs)


@contextmanager
def _shadow_rng(state):
    # PyTorch's CUDA generator is shared by all streams on the device.
    # Restore the main line of random draws after submitting the shadow forward.
    main_state = torch.cuda.get_rng_state()
    try:
        torch.cuda.set_rng_state(state)
        yield
    finally:
        torch.cuda.set_rng_state(main_state)


class ShadowPair(TrainerCallback):
    """Submit forward/backward on two streams and update shadow after main."""

    def __init__(self, shadow, replay=None):
        self.shadow = shadow
        self.replay = iter(replay) if replay is not None else None
        self.failed = False
        self.streams = (torch.cuda.Stream(), torch.cuda.Stream())
        shadow.model.train()
        shadow.model.zero_grad()
        if shadow.args.gradient_checkpointing:
            shadow.model.gradient_checkpointing_enable()
        shadow.create_optimizer_and_scheduler(num_training_steps=shadow.args.max_steps)

    def _fail(self, exc):
        # A device error can invalidate both branches. Do not aggregate after it.
        if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA error" in str(exc):
            raise exc
        self.failed = True
        print(f"[warn] Shadow training failed: {exc}")

    def training_step(self, main, model, inputs):
        model.train()
        batch = main._prepare_inputs(inputs)
        default = torch.cuda.current_stream()
        first, second = self.streams
        for stream in self.streams:
            stream.wait_stream(default)
        seed = torch.cuda.get_rng_state()
        other = self.shadow
        try:
            with torch.cuda.stream(first), main.compute_loss_context_manager():
                loss = main.compute_loss(model, dict(batch))
            try:
                shadow_batch = batch
                if self.replay is not None:
                    shadow_batch, seed = next(self.replay)
                with torch.cuda.stream(second), _shadow_rng(seed), other.compute_loss_context_manager():
                    shadow_loss = other.compute_loss(other.model, dict(shadow_batch))
            except Exception as exc:
                self._fail(exc)
            with torch.cuda.stream(first):
                main.accelerator.backward(loss)
            if not self.failed:
                try:
                    with torch.cuda.stream(second):
                        other.accelerator.backward(shadow_loss)
                except Exception as exc:
                    self._fail(exc)
        finally:
            for stream in self.streams:
                default.wait_stream(stream)
        # Gradients allocated on either worker stream are consumed on default.
        # Keep their storage alive through clipping, both updates and zero_grad.
        for branch in (model, other.model):
            for param in branch.parameters():
                if param.requires_grad and param.grad is not None:
                    param.grad.record_stream(default)
        loss.record_stream(default)
        return loss.detach() / main.args.gradient_accumulation_steps

    def on_step_end(self, args, state, control, **kwargs):
        # This callback runs once per optimizer step, never per microbatch.
        if self.failed:
            return control
        trainer = self.shadow
        try:
            if trainer.args.max_grad_norm and trainer.args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), trainer.args.max_grad_norm)
            trainer.optimizer.step()
            trainer.lr_scheduler.step()
            trainer.model.zero_grad()
            trainer.state.global_step = state.global_step
            for callback in trainer.local_step_callbacks:
                callback.on_step_end(trainer.args, trainer.state, trainer.control, model=trainer.model)
        except Exception as exc:
            self._fail(exc)
        return control
