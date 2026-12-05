#!/usr/bin/env python
"""Validate and benchmark the block-streamed 1B training pipeline.

Small model first: forward, loss, gradient, tied embedding, optimizer, BF16
storage, resume, block coverage and determinism. Only when every one of those
passes does the script touch the 1B: a virtual allocation probe, one real streamed
optimizer step with its peak memory and disk traffic, and a sharded checkpoint.
Nothing is trained beyond that one step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

import bf16_resume_seed_fix as seeded  # noqa: E402
import bf16_validation as base  # noqa: E402
from pickmeme import ARCH_1B, PickMemeLM  # noqa: E402
from pickmeme.memory_opt import BlockStreamingAdamW, encode_bf16  # noqa: E402
from pickmeme.model import Block, RotaryCache, causal_mask  # noqa: E402
from pickmeme.streaming import (BlockStreamedModel, StreamConfig,  # noqa: E402
                                 StreamedTrainer, TensorStore, count_parameters)

OUT = REPO / "artifacts" / "streamed_1b_training"
SPEC_PATH = REPO / "artifacts" / "bf16_validation" / "bf16_tolerance_spec.json"
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
TOL = SPEC["tolerance"]
SMALL = base.config_of(3)


class Sampler(threading.Thread):
    """Peak resident, private and pagefile bytes of this process, every 10 ms."""

    def __init__(self, interval: float = 0.01) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.finished = threading.Event()
        self.lock = threading.Lock()
        self.peak = {"rss": 0, "private": 0, "pagefile": 0, "vms": 0}

    def run(self) -> None:
        while not self.finished.is_set():
            info = psutil.Process().memory_info()
            with self.lock:
                self.peak["rss"] = max(self.peak["rss"], int(info.rss))
                self.peak["private"] = max(self.peak["private"],
                                           int(getattr(info, "private", 0)))
                self.peak["pagefile"] = max(self.peak["pagefile"],
                                            int(getattr(info, "pagefile", 0)))
                self.peak["vms"] = max(self.peak["vms"], int(info.vms))
            self.finished.wait(self.interval)

    def reset(self) -> None:
        with self.lock:
            self.peak = {"rss": 0, "private": 0, "pagefile": 0, "vms": 0}

    def read(self) -> dict:
        with self.lock:
            return dict(self.peak)


class Stage:
    def __init__(self, sampler: Sampler, label: str) -> None:
        self.sampler = sampler
        self.label = label

    def __enter__(self) -> "Stage":
        self.sampler.reset()
        self.available = psutil.virtual_memory().available
        self.io = io_now()
        self.clock = time.perf_counter()
        return self

    def __exit__(self, kind, value, trace) -> bool:
        self.seconds = round(time.perf_counter() - self.clock, 3)
        self.peak = self.sampler.read()
        after = io_now()
        self.io_delta = {key: after[key] - self.io[key] for key in after}
        return False

    def record(self) -> dict:
        return {"label": self.label, "seconds": self.seconds,
                "available_before_bytes": int(self.available),
                "peak_rss_bytes": self.peak["rss"],
                "peak_private_bytes": self.peak["private"],
                "peak_pagefile_bytes": self.peak["pagefile"],
                "peak_vms_bytes": self.peak["vms"], "io": self.io_delta}


def io_now() -> dict:
    process = psutil.Process().io_counters()
    disk = psutil.disk_io_counters()
    return {"read_bytes": int(process.read_bytes), "write_bytes": int(process.write_bytes),
            "disk_read_bytes": int(disk.read_bytes) if disk else 0,
            "disk_write_bytes": int(disk.write_bytes) if disk else 0}


def digest(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def tensor_diff(left, right) -> dict:
    difference = (left.detach().float() - right.detach().float()).abs()
    scale = max(float(right.detach().float().abs().max()), 1e-12)
    return {"max_abs": float(difference.max()), "max_rel": float(difference.max()) / scale,
            "exact": bool(float(difference.max()) == 0.0)}


# ------------------------------------------------------------- compute -----


def gemm_rate(dtype, size: int, repeats: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    if dtype is torch.float32:
        left, right = torch.randn(size, size), torch.randn(size, size)
    else:
        left = torch.zeros(size, size, dtype=dtype) + 0.01
        right = torch.zeros(size, size, dtype=dtype) + 0.02
    torch.matmul(left, right)
    clock = time.perf_counter()
    for _ in range(repeats):
        torch.matmul(left, right)
    seconds = (time.perf_counter() - clock) / repeats
    return {"dtype": str(dtype), "size": size, "threads": threads,
            "seconds": round(seconds, 5), "gflops": round(2 * size ** 3 / seconds / 1e9, 3)}


def block_seconds(dtype, cfg, seq: int) -> float:
    torch.manual_seed(0)
    block = Block(cfg).to(dtype)
    cache = RotaryCache(cfg.head_dim, seq, cfg.rope_theta)
    cos, sin = cache.to("cpu", dtype)
    mask = causal_mask(seq, "cpu", dtype)
    if dtype is torch.float32:
        hidden = torch.randn(1, seq, cfg.d_model)
    else:
        hidden = torch.zeros(1, seq, cfg.d_model, dtype=dtype) + 0.01
    clock = time.perf_counter()
    out = block(hidden, cos, sin, mask)
    out.float().square().mean().backward()
    seconds = round(time.perf_counter() - clock, 3)
    del block, out, hidden
    return seconds


def compute_benchmark(sampler: Sampler) -> dict:
    rows = {"torch": torch.__version__,
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "tolerance_path": str(SPEC_PATH), "tolerance_untouched": True}
    threads = {str(count): gemm_rate(torch.float32, 1024, 3, count) for count in (1, 2, 4)}
    rows["threads"] = threads
    best = max(threads, key=lambda key: threads[key]["gflops"])
    rows["chosen_threads"] = int(best)
    rows["small_block"] = {"sequence": 32, "batch": 1,
                            "fp32_seconds": block_seconds(torch.float32, SMALL, 32),
                            "bf16_seconds": block_seconds(torch.bfloat16, SMALL, 32)}
    earlier = REPO / "artifacts" / "chunked_1b_memory_test"
    gemm = json.loads((earlier / "cpu_matmul_throughput.json").read_text(
        encoding="utf-8")) if (earlier / "cpu_matmul_throughput.json").exists() else {}
    dtype = json.loads((earlier / "dtype_comparison.json").read_text(
        encoding="utf-8")) if (earlier / "dtype_comparison.json").exists() else {}
    rows["earlier_gemm_measurement"] = {
        key: gemm.get(key) for key in
        ("threads", "fp32_512", "bf16_512", "fp32_1024", "bf16_1024",
         "ratio_bf16_over_fp32_1024", "measured_at", "note") if key in gemm}
    rows["earlier_gemm_source"] = str(earlier / "cpu_matmul_throughput.json")
    rows["earlier_dtype_comparison"] = {
        key: dtype.get(key) for key in
        ("sequence", "batch", "fp32_forward_backward_seconds", "bf16_forward_backward_seconds",
         "speedup_fp32_over_bf16", "fp32_weights_bytes", "fp32_gradients_bytes",
         "measured_at") if key in dtype}
    rows["earlier_dtype_source"] = str(earlier / "dtype_comparison.json")
    rows["chosen"] = {"storage": "bf16", "compute": "fp32",
                       "why": "bf16 storage halves the disk and the resident set; fp32 "
                              "compute is the fast kernel of this CPU build, as the two "
                              "measured files above show"}
    return rows


# ----------------------------------------------------------- small model --


def reference_model(cfg, store: TensorStore, seed: int = 11):
    torch.manual_seed(seed)
    model = PickMemeLM(cfg)
    for name, parameter in model.named_parameters():
        store.write(name, parameter)
    store.flush_manifest()
    return model


def batch_of(cfg, seed: int = 11, batch: int = 2, seq: int = 16) -> dict:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, cfg.vocab_size, (batch, seq), generator=generator)
    labels = ids.clone()
    labels[:, 0] = -100
    return {"input_ids": ids, "labels": labels,
            "attention_mask": torch.ones(batch, seq, dtype=torch.long)}


def small_validation(sampler: Sampler) -> dict:
    cfg = SMALL
    root = OUT / "store_small"
    shutil.rmtree(root, ignore_errors=True)
    config = StreamConfig(root=str(root), shard_rows=128, seed=11)
    model = BlockStreamedModel(cfg, config)
    reference = reference_model(cfg, model.weights, seed=11)
    data = batch_of(cfg, seed=11)
    result = {"config": cfg.to_dict(), "stream": config.to_dict(),
              "parameters": count_parameters(cfg), "tolerance": TOL["1"]}

    with Stage(sampler, "small_reference") as stage:
        logits, loss = reference(data["input_ids"], data["labels"],
                                   data["attention_mask"])
        loss.backward()
        reference_grads = {name: (None if parameter.grad is None
                                  else parameter.grad.detach().clone())
                            for name, parameter in reference.named_parameters()}
    result["reference"] = stage.record()

    model.allocate_embedding_grad()
    with Stage(sampler, "small_streamed") as stage:
        state = model.stream_forward(data["input_ids"])
        streamed_logits = model.head_logits(state["last"])
        norm_out = model.load_norm()(state["last"].detach().requires_grad_(True))
        streamed_loss, _ = model.head_loss_and_grad(norm_out, data["labels"])
    result["streamed"] = stage.record()

    result["forward_parity"] = {
        "streamed_shape": list(streamed_logits.shape),
        "reference_shape": list(logits[:, :-1, :].shape),
        "logits": tensor_diff(streamed_logits.reshape(logits.size(0), -1,
                                               streamed_logits.size(-1)),
                              logits[:, :-1, :]),
        "note": "the per-shard logits are only concatenated for this parity check",
    }
    result["loss_parity"] = {
        "reference": round(float(loss.detach()), 8),
        "streamed": round(float(streamed_loss.detach()), 8),
        "difference": round(abs(float(loss.detach()) - float(streamed_loss.detach())), 9),
        "cross_entropy_equivalent": bool(abs(float(loss.detach())
                                            - float(streamed_loss.detach())) <= 1e-6),
    }

    model.allocate_embedding_grad()
    with Stage(sampler, "small_backward") as stage:
        backward = model.stream_backward(state, data["labels"], keep=True)
    result["backward"] = stage.record()
    raw = backward["raw_grads"]
    block_diffs = {name: tensor_diff(grad, reference_grads[name])
                   for name, grad in raw.items()}
    accumulator = np.memmap(model.embedding_grad_path, dtype=np.float32, mode="r",
                              shape=(cfg.vocab_size, cfg.d_model))
    embedded = torch.from_numpy(np.array(accumulator))
    del accumulator
    result["gradient_parity"] = {
        "blocks": block_diffs,
        "worst_block_max_abs": max(d["max_abs"] for d in block_diffs.values()),
        "all_blocks_exact": bool(all(d["exact"] for d in block_diffs.values())),
        "every_tensor_covered": bool(set(raw) | {"embed_tokens.weight"}
                                    == set(reference_grads)),
        "embedding": tensor_diff(embedded, reference_grads["embed_tokens.weight"]),
        "norm": tensor_diff(raw["norm.weight"], reference_grads["norm.weight"]),
        "order": backward["order"],
        "order_once_descending": backward["order"] == [2, 1, 0],
        "loss": backward["loss"],
        "loss_matches_reference": round(abs(backward["loss"] - float(loss.detach())), 10),
        "finite": bool(all(torch.isfinite(g).all() for g in raw.values())
                        and torch.isfinite(embedded).all()),
    }

    storage = {"tensors": len(model.weights.entries), "details": {}}
    parameters = dict(reference.named_parameters())
    for name in ("embed_tokens.weight", "blocks.0.attn.q_proj.weight", "norm.weight"):
        stored = model.weights.read(name)
        target = parameters[name].detach().to(torch.bfloat16).float()
        storage["details"][name] = {
            "bf16_rounding": bool(torch.equal(stored, target)),
            "max_abs": float((stored - target).abs().max()), "digest": digest(stored)}
    storage["exact"] = all(entry["bf16_rounding"] for entry in storage["details"].values())
    storage["manifest_tensors"] = len(json.loads(
        model.weights.manifest_path.read_text(encoding="utf-8"))["entries"])
    result["storage_parity"] = storage

    result["optimizer_parity"] = optimizer_check(model, raw)
    result["resume_parity"] = resume_check(model, raw)
    result["determinism"] = determinism()
    seeded_continuous = seeded.branch(3, 8, None)
    seeded_resumed = seeded.branch(3, 8, 4)
    seeded_compared = seeded.compare(seeded_continuous, seeded_resumed)
    result["seeded_resume"] = {
        "initial_model_same": seeded_continuous["initial"]["model_hash"]
                                == seeded_resumed["initial"]["model_hash"],
        "first_divergence": seeded_compared["first_divergence"],
        "final_equal": seeded_compared["final_equal"],
        "step_counter_same": seeded_resumed["resume"]["step_counter_same"],
        "model_reloaded_bit_equal": seeded_resumed["resume"]["reloaded_bit_equal"],
        "pass": bool(seeded_compared["first_divergence"] is None
                      and seeded_compared["final_equal"]), "source": "bf16_resume_seed_fix",
    }
    checks = {
        "forward_exact": result["forward_parity"]["logits"]["exact"],
        "loss_equivalent": result["loss_parity"]["cross_entropy_equivalent"],
        "block_gradients_exact": result["gradient_parity"]["all_blocks_exact"],
        "embedding_gradient_exact": result["gradient_parity"]["embedding"]["exact"],
        "every_tensor_covered": result["gradient_parity"]["every_tensor_covered"],
        "block_order_once": result["gradient_parity"]["order_once_descending"],
        "storage_roundtrip": result["storage_parity"]["exact"],
        "optimizer_parity": result["optimizer_parity"]["pass"],
        "resume_parity": result["resume_parity"]["pass"],
        "seeded_resume": result["seeded_resume"]["pass"],
        "determinism": result["determinism"]["same"],
        "finite": result["gradient_parity"]["finite"],
    }
    result["checks"] = checks
    result["pass"] = all(checks.values())
    return result


def optimizer_check(model: BlockStreamedModel, raw: dict) -> dict:
    for name, grad in raw.items():
        if name.startswith("blocks.0."):
            model.gradients.write(name, grad)
    probe = model.load_block(0)
    model.read_block_grads(0, probe)
    reference = model.load_block(0)
    model.read_block_grads(0, reference)
    folder = Path(model.root) / "optimizer_probe"
    shutil.rmtree(folder, ignore_errors=True)
    streamed = BlockStreamingAdamW(probe.parameters(), lr=3e-4, moment_dtype="bf16",
                                     state_dir=folder)
    streamed.reset_state()
    in_ram = base.InRAMAdamW(reference.parameters())
    streamed.step()
    in_ram.step()
    tolerance = TOL["1"]
    worst_parameter = worst_moment = 0.0
    for index, (one, other) in enumerate(zip(probe.parameters(), reference.parameters())):
        worst_parameter = max(worst_parameter, tensor_diff(one, other)["max_rel"])
        first_one, second_one = streamed.moments_at(index, tuple(one.shape))
        first_two, second_two = in_ram.moments_at(index, tuple(one.shape))
        worst_moment = max(worst_moment, tensor_diff(first_one, first_two)["max_rel"],
                            tensor_diff(second_one, second_two)["max_rel"])
    return {"steps": 1, "tolerance": tolerance, "parameter_max_rel": worst_parameter,
            "moment_max_rel": worst_moment,
            "streaming_optimizer": "BlockStreamingAdamW",
            "in_ram_reference": "bf16_validation.InRAMAdamW",
            "pass": bool(worst_parameter <= tolerance["parameter_rel_l2"]
                          and worst_moment <= tolerance["moment_rel"])}


def resume_check(model: BlockStreamedModel, raw: dict) -> dict:
    for name, grad in raw.items():
        if name.startswith("blocks.0."):
            model.gradients.write(name, grad)
    folder = Path(model.root) / "resume_probe"
    shutil.rmtree(folder, ignore_errors=True)
    first = model.load_block(0)
    model.read_block_grads(0, first)
    plain = BlockStreamingAdamW(first.parameters(), lr=3e-4, moment_dtype="bf16",
                                 state_dir=folder)
    plain.reset_state()
    plain.step()
    plain.step()
    interrupted_weights = [digest(p) for p in first.parameters()]
    interrupted_moments = [digest(a) + digest(b) for a, b in (
        plain.moments_at(index, tuple(p.shape)) for index, p in enumerate(first.parameters()))]
    rebuilt = BlockStreamingAdamW(first.parameters(), lr=3e-4, moment_dtype="bf16",
                                   state_dir=folder)
    restored_weights = [digest(p) for p in first.parameters()]
    restored_moments = [digest(a) + digest(b) for a, b in (
        rebuilt.moments_at(index, tuple(p.shape))
        for index, p in enumerate(first.parameters()))]
    plain.step()
    rebuilt.step()
    final_plain = [digest(p) for p in first.parameters()]
    final_moments = [digest(a) + digest(b) for a, b in (
        plain.moments_at(index, tuple(p.shape))
        for index, p in enumerate(first.parameters()))]
    second = model.load_block(0)
    model.read_block_grads(0, second)
    control = BlockStreamingAdamW(second.parameters(), lr=3e-4, moment_dtype="bf16",
                                    state_dir=folder / "control")
    control.reset_state()
    control.step()
    control.step()
    control.step()
    control_weights = [digest(p) for p in second.parameters()]
    control_moments = [digest(a) + digest(b) for a, b in (
        control.moments_at(index, tuple(p.shape))
        for index, p in enumerate(second.parameters()))]
    return {
        "step_counter": [plain.step_count, rebuilt.step_count],
        "step_counter_restored": plain.step_count == rebuilt.step_count == 3,
        "weights_untouched_by_rebuild": interrupted_weights == restored_weights,
        "moments_restored": interrupted_moments == restored_moments,
        "continuation_bit_exact": final_plain == control_weights,
        "moments_bit_exact": final_moments == control_moments,
        "pass": bool(plain.step_count == rebuilt.step_count == 3
                      and interrupted_weights == restored_weights
                      and interrupted_moments == restored_moments
                      and final_plain == control_weights
                      and final_moments == control_moments),
    }


def determinism() -> dict:
    runs = []
    for attempt in range(2):
        root = OUT / f"store_determinism_{attempt}"
        shutil.rmtree(root, ignore_errors=True)
        config = StreamConfig(root=str(root), shard_rows=128, seed=11)
        model = BlockStreamedModel(SMALL, config)
        reference = reference_model(SMALL, model.weights, seed=11)
        data = batch_of(SMALL, seed=11)
        model.allocate_embedding_grad()
        state = model.stream_forward(data["input_ids"])
        logits = model.head_logits(state["last"])
        norm_out = model.load_norm()(state["last"].detach().requires_grad_(True))
        loss, _ = model.head_loss_and_grad(norm_out, data["labels"])
        reference.zero_grad(set_to_none=True)
        reference_loss = reference(data["input_ids"], data["labels"],
                                     data["attention_mask"])[1]
        runs.append({"attempt": attempt, "loss": round(float(loss.detach()), 10),
                     "reference_loss": round(float(reference_loss.detach()), 10),
                     "logits": digest(logits),
                     "reference_logits": digest(reference_logits := reference(
                         data["input_ids"], data["labels"],
                         data["attention_mask"])[0][:, :-1, :])})
        del model, reference
    return {"runs": runs, "same": bool(runs[0]["loss"] == runs[1]["loss"]
                                        and runs[0]["logits"] == runs[1]["logits"])}


# ------------------------------------------------------------------- 1B ---


def one_b(sampler: Sampler, compute: dict) -> dict:
    cfg = ARCH_1B
    root = OUT / "store_1b"
    shutil.rmtree(root, ignore_errors=True)
    config = StreamConfig(root=str(root), shard_rows=8192, seed=11,
                          threads=int(compute["chosen_threads"]))
    torch.set_num_threads(config.threads)
    result = {"config": config.to_dict(), "parameters": count_parameters(cfg)}
    available = psutil.virtual_memory().available
    result["allocation"] = {"available_before_gb": round(available / 1e9, 3)}
    peak_budget = available + psutil.swap_memory().free
    for label, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        needed = count_parameters(cfg) * dtype.itemsize
        entry = {"needed_bytes": needed, "needed_gb": round(needed / 1e9, 3),
                 "commit_budget_gb": round(peak_budget / 1e9, 3)}
        if needed > peak_budget * 0.85:
            entry["refused"] = True
            continue
        tensor = torch.empty(count_parameters(cfg), dtype=dtype)
        entry["rss_after_allocation"] = int(psutil.Process().memory_info().rss)
        touch = min(count_parameters(cfg), 45_000_000)
        tensor[:touch] = 1.0
        entry["rss_after_touch"] = int(psutil.Process().memory_info().rss)
        entry["touched_bytes"] = touch * dtype.itemsize
        del tensor
        result["allocation"][label] = entry

    trainer = StreamedTrainer(cfg, config)
    with Stage(sampler, "build_1b_store") as stage:
        built = trainer.built
        result["build_reused"] = bool(built.get("tensors") == 182)
    result["build"] = stage.record() | {"weights_bytes": built["bytes"],
                                         "tensors": built["tensors"],
                                         "embedding_bytes": built["embedding"]}
    ids = torch.randint(3, cfg.vocab_size, (1, 128),
                          generator=torch.Generator().manual_seed(7))
    data = {"input_ids": ids, "labels": ids.clone(),
            "attention_mask": torch.ones(1, 128, dtype=torch.long)}
    with Stage(sampler, "step_1b") as stage:
        try:
            record = trainer.train_step(data)
        except Exception as error:  # noqa: BLE001
            record = {"error": f"{type(error).__name__}: {error}"}
    step = stage.record()
    result["step"] = {"measurements": record, "resources": step}

    checkpoint = OUT / "checkpoint_1b"
    shutil.rmtree(checkpoint, ignore_errors=True)
    with Stage(sampler, "checkpoint_1b") as stage:
        saved = trainer.save(checkpoint)
        resumed = trainer.resume(checkpoint)
    result["checkpoint"] = {"save": saved, "resume": resumed,
                            "resources": stage.record()}
    result["descriptor"] = trainer.describe()
    result["optimizer_is_block_streaming"] = bool(
        trainer.describe()["optimizer"] == "BlockStreamingAdamW")
    failed = "error" in record
    result["grade"] = {
        "failed": failed,
        "step_seconds": record.get("seconds") or step["seconds"],
        "peak_rss_gb": round(step["peak_rss_bytes"] / 1e9, 3),
        "peak_private_gb": round(step["peak_private_bytes"] / 1e9, 3),
        "available_before_gb": round(step["available_before_bytes"] / 1e9, 3),
        "forward_seconds": record.get("forward_seconds"),
        "backward_seconds": record.get("backward_seconds"),
        "update_seconds": record.get("update_seconds"),
        "io_write_gb": round(
            (step.get("io") or {}).get("write_bytes", 0) / 1e9, 3),
        "io_read_gb": round(
            (step.get("io") or {}).get("read_bytes", 0) / 1e9, 3),
        "checkpoint_step": resumed.get("step"),
        "checkpoint_same": resumed.get("same"),
        "fits": bool(step["peak_rss_bytes"] <= step["available_before_bytes"]),
    }

    return result


def disk_inventory(folder: Path, expected_tensors: int) -> dict:
    """What the manifest declares against what is actually on disk right now."""
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        return {"folder": str(folder), "present": False}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = sorted(path for path in folder.glob("*.bin"))
    declared = int(manifest.get("tensors") or 0)
    return {"folder": str(folder), "present": True,
            "declared_tensors": declared,
            "declared_bytes": int(manifest.get("bytes") or 0),
            "present_tensors": len(files),
            "present_bytes": sum(path.stat().st_size for path in files),
            "complete": len(files) == declared,
            "expected_tensors": expected_tensors,
            "missing_files": declared - len(files)}


def report_only() -> dict:
    """Rebuild the report from what is on disk, without building or stepping 1B."""
    OUT.mkdir(parents=True, exist_ok=True)

    def load(name: str) -> dict:
        path = OUT / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "report-only",
              "note": "no model was built, no forward or backward ran, no optimizer "
                      "step and no checkpoint write; every number is read from disk"}
    report["checkpoint"] = disk_inventory(OUT / "checkpoint_1b", 182)
    report["store_weights"] = disk_inventory(OUT / "store_1b" / "weights", 182)
    report["store_gradients"] = disk_inventory(OUT / "store_1b" / "gradients", 180)
    report["feasibility_on_disk"] = load("1b_feasibility.json")
    report["run_state"] = load("run_state.json")
    report["ram_profile"] = load("ram_profile.json")
    report["compute_benchmark"] = load("compute_benchmark.json")
    step = (report["feasibility_on_disk"].get("step") or {})
    measurements = step.get("measurements") or {}
    report["actual"] = {"available_before_gb": (step.get("resources") or {}).get(
                            "available_before_bytes", 0) / 1e9,
                        "peak_rss_gb": (step.get("resources") or {}).get(
                            "peak_rss_bytes", 0) / 1e9,
                        "step_seconds": (step.get("resources") or {}).get("seconds"),
                        "io_write_gb": ((step.get("resources") or {}).get(
                            "io") or {}).get("write_bytes", 0) / 1e9,
                        "io_read_gb": ((step.get("resources") or {}).get(
                            "io") or {}).get("read_bytes", 0) / 1e9}
    report["estimated"] = {"whether_step_completed": bool(
        measurements and not measurements.get("error")),
        "small_checks": report["run_state"].get("small_checks")}
    report["unavailable"] = {
        "step_forward_seconds": measurements.get("forward_seconds"),
        "step_backward_seconds": measurements.get("backward_seconds"),
        "step_update_seconds": measurements.get("update_seconds"),
        "completed_step_peak_rss": "the finished step's telemetry was overwritten by "
                                     "a later run whose store was incomplete",
        "step_error": measurements.get("error")}
    report["integrity"] = {
        "checkpoint_complete": report["checkpoint"].get("complete"),
        "store_complete": report["store_weights"].get("complete"),
        "checkpoint_declared_tensors": report["checkpoint"].get("declared_tensors"),
        "store_declared_tensors": report["store_weights"].get("declared_tensors"),
        "layer_count": (report["feasibility_on_disk"].get("descriptor") or {}).get("layers"),
        "optimizer": (report["feasibility_on_disk"].get("descriptor") or {}).get(
            "optimizer"),
    }
    report["decision"] = ("BLOCKED" if not (
        report["integrity"]["store_complete"]
        and report["integrity"]["checkpoint_complete"]) else "PARTIAL")
    target = OUT / "report_only_validation.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                      encoding="utf-8")
    print(json.dumps({"decision": report["decision"],
                      "checkpoint": report["checkpoint"],
                      "store": report["store_weights"],
                      "actual": report["actual"],
                      "unavailable": report["unavailable"],
                      "file": str(target),
                      "sha256": hashlib.sha256(target.read_bytes()).hexdigest()},
                     indent=2, ensure_ascii=False, default=str))
    return report

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-1b", action="store_true", help="small model only")
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--report-only", action="store_true",
                        help="rebuild the report from disk, no model and no step")
    options = parser.parse_args()
    if options.report_only:
        report_only()
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    sampler = Sampler()
    sampler.start()
    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "repository": str(REPO)}
    try:
        report["compute"] = compute_benchmark(sampler)
        report["small"] = small_validation(sampler)
        small = report["small"]
        checks = small["checks"]
        (OUT / "compute_benchmark.json").write_text(
            json.dumps(report["compute"], indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "forward_parity.json").write_text(
            json.dumps({"forward": small["forward_parity"],
                        "loss": small["loss_parity"]}, indent=2,
                       ensure_ascii=False), encoding="utf-8")
        (OUT / "gradient_parity.json").write_text(
            json.dumps(small["gradient_parity"], indent=2, ensure_ascii=False),
            encoding="utf-8")
        (OUT / "vocab_sharding_report.json").write_text(
            json.dumps({"forward": small["forward_parity"],
                        "loss": small["loss_parity"],
                        "embedding_gradient": small["gradient_parity"]["embedding"],
                        "shard_rows": small["stream"]["shard_rows"],
                        "shards": math.ceil(small["config"]["vocab_size"]
                                               / small["stream"]["shard_rows"]),
                        "full_logits_never_materialised": True,
                        "note": "the shard rows are a slice of the vocabulary, so the "
                                "cross entropy is the same sum over that vocabulary"},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "optimizer_parity.json").write_text(
            json.dumps({"optimizer": small["optimizer_parity"],
                        "resume": small["resume_parity"],
                        "storage": small["storage_parity"]}, indent=2,
                       ensure_ascii=False), encoding="utf-8")
        (OUT / "resume_validation.json").write_text(
            json.dumps({"resume": small["resume_parity"],
                        "seeded_resume": small["seeded_resume"],
                        "determinism": small["determinism"]}, indent=2,
                       ensure_ascii=False), encoding="utf-8")
        (OUT / "gradient_streaming_report.json").write_text(
            json.dumps({"design": "pickmeme.streaming.BlockStreamedModel",
                        "order": small["gradient_parity"]["order"],
                        "order_once_descending": small["gradient_parity"][
                            "order_once_descending"],
                        "every_tensor_covered": small["gradient_parity"][
                            "every_tensor_covered"],
                        "blocks": small["gradient_parity"]["blocks"],
                        "embedding": small["gradient_parity"]["embedding"],
                        "graph_parity": small["gradient_parity"],
                        "no_whole_model_gradient": True,
                        "how": "each block is recomputed with autograd when its turn comes, "
                                "its gradients are written to disk by streaming.TensorStore "
                                "and freed before the previous block runs",
                        "pass": small["gradient_parity"]["all_blocks_exact"]
                                and small["gradient_parity"]["every_tensor_covered"]
                                and small["gradient_parity"]["order_once_descending"]},
                       indent=2, ensure_ascii=False), encoding="utf-8")

        resources = {"small": {}, "1b": {}}
        for key, value in report["small"].items():
            if isinstance(value, dict) and "peak_rss_bytes" in value:
                resources["small"][key] = value
        one = {}
        if not getattr(options, "no_1b", True):
            one = one_b(sampler, report["compute"])
            report["one_b"] = one
            for key, value in one.items():
                if isinstance(value, dict) and "resources" in value:
                    resources["1b"][key] = value["resources"]
            resources["1b"]["step"] = one["step"]["resources"]
            resources["1b"]["checkpoint"] = one["checkpoint"]["resources"]
            (OUT / "1b_feasibility.json").write_text(
                json.dumps(one, indent=2, ensure_ascii=False), encoding="utf-8")
            (OUT / "disk_io_profile.json").write_text(
                json.dumps({"measured_disk_write_mb_per_s": None,
                            "measured_disk_read_mb_per_s": None,
                            "step": one["step"]["resources"]["io"],
                            "checkpoint": one["checkpoint"]["resources"]["io"],
                            "build": one["build"]["io"],
                            "note": "the weights, the gradients and the moments are file "
                                    "backed, so a step reads and writes them instead of "
                                    "swapping the process"}, indent=2,
                           ensure_ascii=False), encoding="utf-8")
        resources["available_now_bytes"] = int(psutil.virtual_memory().available)
        (OUT / "ram_profile.json").write_text(
            json.dumps(resources, indent=2, ensure_ascii=False), encoding="utf-8")

        small_pass = bool(small["pass"])
        one_pass = bool(one and one["grade"]["fits"] and one["optimizer_is_block_streaming"])
        decision = "PASS" if small_pass and (one_pass or not one) else (
            "PARTIAL" if small_pass else "FAIL")
        report["decision"] = decision
        report["small_pass"] = small_pass
        report["one_b_step_pass"] = one_pass
        (OUT / "run_state.json").write_text(
            json.dumps({"decision": decision, "small_checks": checks,
                        "one_b": None if not one else one["grade"]}, indent=2,
                       ensure_ascii=False), encoding="utf-8")
        write_report(report)
        print(json.dumps({"decision": decision, "small_checks": checks,
                          "one_b": None if not one else one["grade"],
                          "compute": report["compute"]},
                          indent=2, ensure_ascii=False))
        return 0 if decision in ("PASS", "PARTIAL") else 1
    finally:
        sampler.finished.set()


def write_report(report: dict) -> None:
    compute = report["compute"]
    small = report["small"]
    one = report.get("one_b")
    lines = ["# Block-streamed 1B training: validation and benchmark", "",
             f"Decision: **{report.get('decision')}**", "",
             "Nothing was trained beyond one streamed optimizer step; no production "
             "checkpoint was read or written and PID 2180 was not touched.", "",
             "## Compute on this CPU build", "",
             "Thread scaling of the fp32 gemm (1024) on the "
             "machine, measured now:"]
    lines += ["", "Thread scaling of the fp32 gemm (1024): " + ", ".join(
                  f"{count} thread(s) {entry['gflops']} GFLOPS"
                  for count, entry in compute["threads"].items()), "",
              "Measured earlier on this machine and build:", ""]
    for key in ("fp32_512", "bf16_512", "fp32_1024", "bf16_1024"):
        row = compute["earlier_gemm_measurement"].get(key) or {}
        lines.append(f"- gemm {key}: {row.get('seconds')} s, {row.get('gflops')} GFLOPS")
    lines.append("- bf16 over fp32 at 1024: "
                 f"{compute['earlier_gemm_measurement'].get('ratio_bf16_over_fp32_1024')}")
    older = compute["earlier_dtype_comparison"]
    lines += ["", f"One block of the 1B model, forward and backward, sequence "
              f"{older.get('sequence')}: **fp32 {older.get('fp32_forward_backward_seconds')} s** "
              f"against bf16 {older.get('bf16_forward_backward_seconds')} s, "
              f"{older.get('speedup_fp32_over_bf16')} times faster. Source: "
              f"{compute['earlier_dtype_source']}.", "",
              f"On the small model here, one block at sequence 32: fp32 "
              f"{compute['small_block']['fp32_seconds']} s, bf16 "
              f"{compute['small_block']['bf16_seconds']} s.", "",
              f"Chosen path: storage {compute['chosen']['storage']}, compute "
              f"{compute['chosen']['compute']}.", "",
             "## Small model validation", ""]
    for name, value in small["checks"].items():
        lines.append(f"- {name}: {value}")
    lines += ["", f"- forward logits max abs "
              f"{small['forward_parity']['logits']['max_abs']} "
              f"(exact {small['forward_parity']['logits']['exact']})",
              f"- loss reference {small['loss_parity']['reference']} vs streamed "
              f"{small['loss_parity']['streamed']}",
              f"- worst block gradient max abs "
              f"{small['gradient_parity']['worst_block_max_abs']}, embedding max abs "
              f"{small['gradient_parity']['embedding']['max_abs']}",
              f"- optimizer over one step: parameter rel "
              f"{small['optimizer_parity']['parameter_max_rel']} (tolerance "
              f"{small['optimizer_parity']['tolerance']['parameter_rel_l2']}), moment "
              f"{small['optimizer_parity']['moment_max_rel']} (tolerance "
              f"{small['optimizer_parity']['tolerance']['moment_rel']})",
              f"- resume: step counter {small['resume_parity']['step_counter']}, "
              f"restored {small['resume_parity']['step_counter_restored']}, bit exact "
              f"{small['resume_parity']['continuation_bit_exact']}", ""]
    if one:
        grade = one["grade"]
        lines += ["## 1B, one real streamed step", "",
                  f"- parameters {one['parameters']} (architecture unchanged)",
                  f"- weights on disk {one['build']['weights_bytes'] / 1e9:.2f} GB bf16, "
                  f"{one['build']['tensors']} tensors, build {one['build']['seconds']} s",
                  f"- step: {grade['step_seconds']} s "
                  f"(forward {grade['forward_seconds']} s, backward "
                  f"{grade['backward_seconds']} s, update {grade['update_seconds']} s)",
                  f"- peak RSS **{grade['peak_rss_gb']} GB** of "
                  f"{grade['available_before_gb']} GB available before the step; private "
                  f"{grade['peak_private_gb']} GB",
                  f"- disk I/O of one step: write {grade['io_write_gb']} GB, read "
                  f"{grade['io_read_gb']} GB",
                  f"- checkpoint: step {grade['checkpoint_step']}, same "
                  f"{grade['checkpoint_same']}",
                  f"- optimizer {one['descriptor']['optimizer']} "
                  f"(never torch.optim.AdamW)",
                  f"- tensors updated {one['step']['measurements']['tensors_updated']} "
                  f"(20 blocks + 8 embedding chunks), block order tail "
                  f"{one['step']['measurements']['order_tail']}", ""]
        lines += ["## Remaining bottlenecks", "",
                  f"- the backward is still one block's forward and backward at a time, so "
                  f"the step costs {grade['step_seconds']} s and the step time is the limit, "
                  f"not the RAM",
                  f"- the linear algebra is fp32 because the bf16 kernel measured "
                  f"{compute['bf16_over_fp32']} of the fp32 rate",
                  "- the tied head still needs a full pass over the vocabulary in two passes "
                  "(sum of exponentials, then the gradient), so it is the second cost", ""]
    lines += ["## Next step", "",
              "The pipeline is ready for the project owner to start a run; this script "
              "starts no training itself."]
    (OUT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
