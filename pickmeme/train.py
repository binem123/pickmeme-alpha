"""Training: AMP, grad accumulation, warmup+cosine, atomic checkpoints, resume."""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .data import PackedSFT, batches


@dataclass
class TrainingConfig:
    batch_size: int = 1
    grad_accum: int = 8
    max_seq_len: int = 512
    max_steps: int = 100
    eval_every: int = 25
    save_every: int = 25
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.02
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    amp: str = "auto"
    seed: int = 0
    patience: int = 3
    out_dir: str = "runs/smoke"
    streaming: bool = False
    stream_dir: str = "runs/streamed"


def lr_at(step: int, total: int, peak: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return peak * (min_ratio + (1.0 - min_ratio) * cosine)


def peak_ram_gb() -> float | None:
    """Peak resident memory of this process, read from the OS that is running."""
    try:
        import psutil
        import os
        return round(psutil.Process(os.getpid()).memory_info().rss / 1e9, 2)
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                        ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                        ("quota_peak_nonpaged", ctypes.c_size_t),
                        ("quota_nonpaged", ctypes.c_size_t), ("pagefile", ctypes.c_size_t),
                        ("peak_pagefile", ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters),
                                    counters.cb)
        return round(counters.peak_working_set / 1e9, 2)
    except Exception:
        return None



def available_ram_gb() -> float | None:
    """Free physical memory right now, so a run can be refused before it starts."""
    try:
        import psutil
        return round(psutil.virtual_memory().available / 1e9, 2)
    except Exception:
        return None


def memory_estimate(parameters: int) -> dict:
    weights = parameters * 4
    gradients = parameters * 4
    moments = parameters * 8
    activations = 512 * 1024 * 1024
    total = weights + gradients + moments + activations
    return {"parameters": parameters, "weights_gb": round(weights / 1e9, 2),
            "gradients_gb": round(gradients / 1e9, 2), "adam_gb": round(moments / 1e9, 2),
            "activations_gb": round(activations / 1e9, 2), "total_gb": round(total / 1e9, 2)}


def rng_state() -> dict:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: str | Path, model, optimizer, step: int, tokens_seen: int,
                    metrics: dict, extra: dict | None = None) -> dict:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    payload = {"format": "pickmeme-checkpoint-v1", "config": model.cfg.to_dict(),
               "model": model.state_dict(),
               "optimizer": optimizer.state_dict() if optimizer else None,
               "step": step, "tokens_seen": tokens_seen, "metrics": metrics,
               "rng": rng_state(), "extra": extra or {},
               "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(temporary, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return {"path": str(target), "megabytes": round(target.stat().st_size / 1048576, 1)}


def load_checkpoint(path: str | Path) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != "pickmeme-checkpoint-v1":
        raise ValueError("not a PickMeme checkpoint")
    return payload


class Trainer:
    def __init__(self, model, train, dev, config: TrainingConfig,
                 device: str = "cpu") -> None:
        self.train = train
        self.dev = dev
        self.cfg = config
        self.device = torch.device(device)
        self.streamed = None
        self.stream_config = None
        self.model_config = None
        self._stream_model = None
        if config.streaming:
            from .model import PickMemeConfig
            from .streaming import StreamConfig, StreamedTrainer

            if isinstance(model, PickMemeConfig):
                self.model_config = model
                self.model = None
            elif model is not None and hasattr(model, "cfg"):
                self.model = model.to(self.device)
                self._stream_model = self.model
                self.model_config = model.cfg
            else:
                raise TypeError("streaming Trainer requires PickMemeConfig or a model with cfg")
            if self.model_config.max_seq_len != config.max_seq_len:
                raise ValueError("streaming model and TrainingConfig sequence lengths differ")
            self.stream_config = StreamConfig(
                root=config.stream_dir, compute="fp32", storage="bf16",
                grad_storage="bf16", threads=2, seed=config.seed,
                learning_rate=config.learning_rate, weight_decay=config.weight_decay)
            self.optimizer = None
            self.amp_kind = "off"
        else:
            self.model = model
            self.model.to(self.device)
            self.optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=config.learning_rate, betas=(0.9, 0.95),
                eps=1e-8, weight_decay=config.weight_decay)
            self.amp_kind = config.amp if config.amp != "auto" else (
                "bf16" if self.device.type in ("cpu", "cuda") else "off")
        self.step_number = 0
        self.tokens_seen = 0
        self.epoch = 0
        self.best_dev = float("inf")
        self.history: list[dict] = []
        self.out_dir = Path(config.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def _ensure_streamed(self):
        if not self.cfg.streaming:
            return None
        if self.streamed is None:
            from .streaming import StreamedTrainer

            torch.set_num_threads(self.stream_config.threads)
            self.streamed = StreamedTrainer(self.model_config, self.stream_config)
            if self._stream_model is not None:
                self.streamed.initialize_from_model(self._stream_model)
        return self.streamed

    def describe(self) -> dict:
        if self.cfg.streaming:
            parameters = self.model_config.estimated_parameters()["total_tied"]
            return {"parameters": parameters, "memory": None, "device": "cpu-streamed",
                    "amp": "off", "optimizer": "BlockStreamingAdamW",
                    "train_samples": len(self.train),
                    "dev_samples": len(self.dev) if self.dev else 0,
                    "sequence_length": self.cfg.max_seq_len,
                    "uses_torch_optim": False}
        parameters = sum(p.numel() for p in self.model.parameters())
        return {"parameters": parameters, "memory": memory_estimate(parameters),
                "device": str(self.device), "amp": self.amp_kind,
                "train_samples": len(self.train),
                "dev_samples": len(self.dev) if self.dev else 0}

    def log(self, record: dict) -> None:
        record = {"when": time.strftime("%H:%M:%S"), **record}
        self.history.append(record)
        with (self.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def train_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.cfg.streaming:
            streamed = self._ensure_streamed()
            result = streamed.train_step(batch)
            self.streamed_result = result
            self.step_number = streamed.step_number
            return torch.tensor(result["loss"])
        batch = {key: value.to(self.device) for key, value in batch.items()}
        if self.amp_kind != "off":
            dtype = torch.bfloat16 if self.amp_kind == "bf16" else torch.float16
            with torch.autocast(device_type=self.device.type, dtype=dtype):
                _, loss = self.model(batch["input_ids"], batch["labels"], batch["attention_mask"])
            loss = loss.float()
        else:
            _, loss = self.model(batch["input_ids"], batch["labels"], batch["attention_mask"])
        if loss is None or not bool(torch.isfinite(loss.detach())):
            raise RuntimeError(f"loss is not finite at step {self.step_number}")
        return loss

    @torch.no_grad()
    def evaluate(self) -> dict:
        if not self.dev or len(self.dev) == 0:
            return {"dev_loss": None, "dev_batches": 0}
        self.model.eval()
        total, count = 0.0, 0
        for batch in batches(self.dev, self.cfg.batch_size, shuffle=False):
            batch = {key: value.to(self.device) for key, value in batch.items()}
            _, loss = self.model(batch["input_ids"], batch["labels"], batch["attention_mask"])
            total += float(loss)
            count += 1
        self.model.train()
        return {"dev_loss": round(total / max(1, count), 4), "dev_batches": count}

    def save(self, filename: str, record: dict) -> dict:
        if self.cfg.streaming:
            streamed = self._ensure_streamed()
            if not hasattr(self.train, "state_dict") or not getattr(self.train, "dataset_identity", None):
                raise TypeError("portable streamed checkpoints require a Phase22ShardDataLoader")
            saved = streamed.save_checkpoint(
                self.out_dir / filename, data_loader_state=self.train.state_dict(),
                training_state={"tokens_seen": self.tokens_seen, "epoch": self.epoch,
                                "training_config": asdict(self.cfg),
                                "extra": {"best_dev": self.best_dev if math.isfinite(self.best_dev) else None,
                                          "history": self.history, "record": record}}, 
                dataset_identity=self.train.dataset_identity)
            self.log({"event": "checkpoint", "name": filename, **saved})
            return saved
        saved = save_checkpoint(self.out_dir / filename, self.model, self.optimizer, self.step_number,
                               self.tokens_seen, record,
                               extra={"epoch": self.epoch, "best_dev": self.best_dev})
        self.log({"event": "checkpoint", "name": filename, **saved})
        return saved

    def resume(self, path: str | Path) -> dict:
        if self.cfg.streaming:
            from .streaming import StreamedTrainer

            if not hasattr(self.train, "load_state_dict") or not getattr(self.train, "dataset_identity", None):
                raise TypeError("portable streamed resume requires a Phase22ShardDataLoader")
            target_root = Path(self.stream_config.root)
            if target_root.exists():
                target_root = target_root.with_name(target_root.name + ".restored")
            self.streamed, restored = StreamedTrainer.from_full_checkpoint(
                path, root=target_root, expected_identity=self.train.dataset_identity)
            self.stream_config = self.streamed.config
            self.train.load_state_dict(restored["data_loader_state"])
            training = restored["training_state"]
            self.step_number = int(training["global_step"])
            self.tokens_seen = int(training.get("tokens_seen", 0))
            self.epoch = int(training.get("epoch", 0))
            extra = training.get("extra") or {}
            best_dev = extra.get("best_dev")
            self.best_dev = float(best_dev) if best_dev is not None else float("inf")
            self.history = list(extra.get("history", []))
            self.streamed.history = list(self.history)
            self.streamed.tokens_seen = self.tokens_seen
            self.log({"event": "resume", "step": self.step_number,
                      "tokens_seen": self.tokens_seen,
                      "data_position": self.train.state_dict()})
            return {"step": self.step_number, "tokens_seen": self.tokens_seen,
                    "data_position": self.train.state_dict()}
        payload = load_checkpoint(path)
        self.model.load_state_dict(payload["model"], strict=True)
        if payload.get("optimizer"):
            self.optimizer.load_state_dict(payload["optimizer"])
        self.step_number = int(payload.get("step") or 0)
        self.tokens_seen = int(payload.get("tokens_seen") or 0)
        self.epoch = int((payload.get("extra") or {}).get("epoch") or 0)
        self.best_dev = float((payload.get("extra") or {}).get("best_dev") or float("inf"))
        restore_rng(payload["rng"])
        self.log({"event": "resume", "step": self.step_number,
                  "tokens_seen": self.tokens_seen})
        return {"step": self.step_number, "tokens_seen": self.tokens_seen}

    def run(self) -> dict:
        if self.cfg.streaming:
            return self.run_streamed()
        started = time.perf_counter()
        peak_rss = 0.0
        stalls = 0
        self.model.train()
        iterator = self.epoch_batches()
        while self.step_number < self.cfg.max_steps:
            self.optimizer.zero_grad(set_to_none=True)
            step_losses: list[float] = []
            tokens_in_step = 0
            for _ in range(self.cfg.grad_accum):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = self.epoch_batches()
                    batch = next(iterator)
                loss = self.train_step(batch)
                (loss / self.cfg.grad_accum).backward()
                step_losses.append(float(loss.detach()))
                tokens_in_step += int(batch["attention_mask"].sum())
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.grad is not None],
                self.cfg.max_grad_norm)
            warmup = max(1, int(self.cfg.max_steps * self.cfg.warmup_ratio))
            lr = lr_at(self.step_number, self.cfg.max_steps, self.cfg.learning_rate,
                       warmup, self.cfg.min_lr_ratio)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()
            self.step_number += 1
            self.tokens_seen += tokens_in_step
            measured_ram = peak_ram_gb()
            peak_rss = max(peak_rss, measured_ram or peak_rss)
            elapsed = time.perf_counter() - started
            record = {"step": self.step_number, "epoch": self.epoch,
                      "loss": round(sum(step_losses) / len(step_losses), 4),
                      "grad_norm": round(float(grad_norm), 4), "lr": round(lr, 8),
                      "tokens": tokens_in_step, "tokens_seen": self.tokens_seen,
                      "tokens_per_s": round(self.tokens_seen / max(elapsed, 1e-6), 1),
                      "peak_ram_gb": round(peak_rss, 2)}
            if self.step_number % self.cfg.eval_every == 0:
                evaluation = self.evaluate()
                record.update(evaluation)
                dev_loss = evaluation.get("dev_loss")
                if dev_loss is not None:
                    if dev_loss < self.best_dev - 1e-4:
                        self.best_dev = dev_loss
                        stalls = 0
                        self.save("best.pt", record)
                    else:
                        stalls += 1
            self.log(record)
            if self.step_number % self.cfg.save_every == 0 or self.step_number == self.cfg.max_steps:
                self.save("last.pt", record)
            if stalls >= self.cfg.patience:
                self.log({"event": "early_stop", "step": self.step_number,
                          "best_dev": self.best_dev})
                break
        self.save("last.pt", {"event": "end", "step": self.step_number})
        return {"steps": self.step_number, "tokens_seen": self.tokens_seen,
                "best_dev": self.best_dev, "seconds": round(time.perf_counter() - started, 1),
                "history": self.history}

    def run_streamed(self) -> dict:
        started = time.perf_counter()
        streamed = self._ensure_streamed()
        iterator = self.epoch_batches()
        saved_step = None
        while self.step_number < self.cfg.max_steps:
            try:
                batch = next(iterator)
            except StopIteration:
                if hasattr(self.train, "begin_next_epoch"):
                    self.train.begin_next_epoch()
                iterator = self.epoch_batches()
                try:
                    batch = next(iterator)
                except StopIteration as exc:
                    raise RuntimeError("streamed training data has no next batch") from exc
            warmup = max(1, int(self.cfg.max_steps * self.cfg.warmup_ratio))
            streamed.config.learning_rate = lr_at(self.step_number, self.cfg.max_steps,
                                                  self.cfg.learning_rate, warmup,
                                                  self.cfg.min_lr_ratio)
            result = self.train_step(batch)
            self.step_number = streamed.step_number
            token_count = int(batch["attention_mask"].sum())
            self.tokens_seen += token_count
            record = {"step": self.step_number, "loss": float(result.detach()),
                      "tokens": token_count, "tokens_seen": self.tokens_seen,
                      "optimizer_step": streamed.model.optimizer_step(),
                      "seconds": self.streamed_result.get("seconds")}
            self.log(record)
            if self.step_number % self.cfg.save_every == 0:
                self.save(f"checkpoint_step_{self.step_number}", record)
                saved_step = self.step_number
        if saved_step != self.step_number:
            saved = self.save(f"checkpoint_step_{self.step_number}",
                              {"event": "end", "step": self.step_number})
        else:
            saved = {"path": str(self.out_dir / f"checkpoint_step_{self.step_number}"),
                     "global_step": self.step_number, "already_saved": True}
        return {"steps": self.step_number, "tokens_seen": self.tokens_seen,
                "seconds": round(time.perf_counter() - started, 1),
                "checkpoint": saved, "history": self.history}

    def epoch_batches(self):
        if self.cfg.streaming and hasattr(self.train, "iter_epoch"):
            self.epoch = int(self.train.epoch)
            yield from self.train.iter_epoch()
        else:
            self.epoch += 1
            yield from batches(self.train, self.cfg.batch_size, shuffle=True,
                               seed=self.cfg.seed + self.epoch)
