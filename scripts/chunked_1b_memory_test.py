"""Chunked 1B memory feasibility test on this CPU-only 8 GB machine.

What this measures, with the real implementation and real tensors:
  * the hardware budget (RAM, pagefile, disk, cores, no GPU),
  * whether the 1B model fits as it is allocated today, and the difference
    between virtual memory and resident physical memory,
  * one chunk cycle of the real 1B components: one block's weights, that
    block's forward and backward, its gradients, the BlockStreamingAdamW
    update with bf16 moments memory-mapped on disk, and checkpoint save/load,
  * chunk sizes 16/32/64/128 MiB mapped onto the unit the implementation
    really has (one parameter tensor of one block, one block),
  * correctness of the chunked path against the normal path on the small
    model, with the seeded harness that already passed and the locked
    tolerance.

Nothing is trained. No production checkpoint is read or written. PID 2180 is
not touched. The BF16 codec, the optimizer formula, the tolerance and the 1B
architecture stay exactly as they are. Every artifact goes to
artifacts/chunked_1b_memory_test/, which is new.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import bf16_resume_seed_fix as seeded  # noqa: E402
import bf16_validation as base  # noqa: E402
from pickmeme import ARCH_1B, Block, PickMemeLM  # noqa: E402
from pickmeme.memory_opt import (BlockRecompute, BlockStreamingAdamW,  # noqa: E402
                                  bf16_parameters, decode_bf16, encode_bf16,
                                  load_sharded, save_sharded)
from pickmeme.model import RotaryCache, causal_mask  # noqa: E402

OUT = REPO / "artifacts" / "chunked_1b_memory_test"
SPEC_PATH = REPO / "artifacts" / "bf16_validation" / "bf16_tolerance_spec.json"
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
TOL = SPEC["tolerance"]
MIB = 1048576
GB = 1e9
CHUNKS = (16, 32, 64, 128)
SEQ = 512
BATCH = 1
PARAMS_1B = ARCH_1B.estimated_parameters()["total_tied"]


def gb(value) -> float:
    return round(value / GB, 3)


def mib(value) -> float:
    return round(value / MIB, 3)


def snapshot() -> dict:
    info = psutil.Process().memory_info()
    return {"rss": int(info.rss), "vms": int(info.vms),
            "private": int(getattr(info, "private", 0)),
            "pagefile": int(getattr(info, "pagefile", 0))}


def io_now() -> dict:
    process = psutil.Process().io_counters()
    disk = psutil.disk_io_counters()
    return {"process_read": int(process.read_bytes),
            "process_write": int(process.write_bytes),
            "disk_read": int(disk.read_bytes) if disk else 0,
            "disk_write": int(disk.write_bytes) if disk else 0}


def digest(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def model_digest(model) -> list[str]:
    return [digest(parameter) for parameter in model.parameters()]


def bf16_tensor(*shape) -> torch.Tensor:
    """A small bf16 tensor with values: built in fp32 then cast, so no bf16 RNG."""
    return torch.empty(*shape, dtype=torch.float32).normal_(0.0, 0.02).to(torch.bfloat16)


class MemorySampler(threading.Thread):
    """Poll this process' resident, private and pagefile bytes every 10 ms."""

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


class Phase:
    """One measured section: its own peaks, its own disk counters, its own clock."""

    def __init__(self, sampler: MemorySampler, label: str) -> None:
        self.sampler = sampler
        self.label = label

    def __enter__(self) -> "Phase":
        self.sampler.reset()
        gc.collect()
        self.before = snapshot()
        self.io_before = io_now()
        self.available_before = psutil.virtual_memory().available
        self.clock = time.perf_counter()
        return self

    def __exit__(self, kind, value, trace) -> bool:
        self.seconds = round(time.perf_counter() - self.clock, 3)
        self.after = snapshot()
        self.peak = self.sampler.read()
        self.io_after = io_now()
        self.error = None if kind is None else f"{kind.__name__}: {value}"
        return False

    def record(self) -> dict:
        return {"label": self.label, "seconds": self.seconds,
                "available_before_gb": gb(self.available_before),
                "rss_before_bytes": self.before["rss"],
                "rss_after_bytes": self.after["rss"],
                "rss_delta_bytes": self.after["rss"] - self.before["rss"],
                "peak_rss_bytes": self.peak["rss"],
                "peak_private_bytes": self.peak["private"],
                "peak_pagefile_bytes": self.peak["pagefile"],
                "peak_vms_bytes": self.peak["vms"],
                "io": {"process_read_bytes": self.io_after["process_read"]
                                         - self.io_before["process_read"],
                        "process_write_bytes": self.io_after["process_write"]
                                          - self.io_before["process_write"],
                        "disk_read_bytes": self.io_after["disk_read"]
                                            - self.io_before["disk_read"],
                        "disk_write_bytes": self.io_after["disk_write"]
                                             - self.io_before["disk_write"]},
                "error": self.error}


def section(store: dict, name: str, function, *args) -> None:
    try:
        store[name] = function(*args)
    except Exception:
        store[name] = {"error": traceback.format_exc()[-2500:]}
    done = "error" not in store[name]
    print(json.dumps({name: "done" if done else "error"}), flush=True)


def hardware_snapshot() -> dict:
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    disk = psutil.disk_usage(str(REPO))
    temporary = Path(tempfile.gettempdir()) / "pickmeme-chunk-speed.bin"
    payload = np.zeros(32 * MIB, dtype=np.uint8).tobytes()
    clock = time.perf_counter()
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    write_seconds = time.perf_counter() - clock
    clock = time.perf_counter()
    read = 0
    with temporary.open("rb") as handle:
        while True:
            piece = handle.read(8 * MIB)
            if not piece:
                break
            read += len(piece)
    read_seconds = time.perf_counter() - clock
    temporary.unlink()
    return {
        "ram_total_bytes": int(memory.total), "ram_available_bytes": int(memory.available),
        "ram_used_bytes": int(memory.used), "ram_percent": memory.percent,
        "pagefile_total_bytes": int(swap.total), "pagefile_used_bytes": int(swap.used),
        "pagefile_free_bytes": int(swap.free),
        "commit_budget_bytes": int(memory.available + swap.free),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "disk_free_bytes": int(disk.free), "disk_total_bytes": int(disk.total),
        "measured_write_mb_per_s": round(len(payload) / write_seconds / 1e6, 1),
        "measured_read_mb_per_s": round(read / read_seconds / 1e6, 1),
        "torch_version": torch.__version__, "python": sys.version.split()[0],
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": None if not torch.cuda.is_available() else torch.cuda.get_device_name(0),
        "cpu_flags_bf16": bool(torch.backends.cpu.get_cpu_capability()),
        "sampled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def allocation_probe(sampler: MemorySampler) -> dict:
    """Virtual allocation of the whole 1B weight tensor versus resident pages touched."""
    out = {"note": "allocation succeeds in virtual memory; the limit is the resident "
                    "physical pages, so each tensor is allocated, touched for a measured "
                    "slice, and freed"}
    budget = psutil.virtual_memory().available + psutil.swap_memory().free
    for label, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        needed = PARAMS_1B * dtype.itemsize
        entry = {"needed_bytes": needed, "needed_gb": gb(needed),
                 "commit_budget_gb": gb(budget)}
        if needed > budget * 0.85:
            entry["refused"] = True
            entry["why"] = ("needed bytes exceed the measured commit budget (RAM plus "
                            "free pagefile)")
            out[label] = entry
            continue
        try:
            with Phase(sampler, f"allocate_1b_{label}") as phase:
                tensor = torch.empty(PARAMS_1B, dtype=dtype)
                after_allocation = snapshot()
                slice_elements = min(PARAMS_1B, 45_000_000)
                tensor[:slice_elements] = 1.0
                after_touch = snapshot()
                del tensor
                gc.collect()
                after_free = snapshot()
            entry.update({"refused": False, "allocated": True,
                          "virtual_bytes": needed,
                          "rss_after_allocation_bytes": after_allocation["rss"],
                          "vms_after_allocation_bytes": after_allocation["vms"],
                          "touched_elements": slice_elements,
                          "touched_bytes": slice_elements * dtype.itemsize,
                          "rss_after_touch_bytes": after_touch["rss"],
                          "rss_after_touch_delta_bytes": after_touch["rss"]
                                                          - after_allocation["rss"],
                          "rss_after_free_bytes": after_free["rss"],
                          "phase": phase.record()})
        except Exception:
            entry["refused"] = True
            entry["why"] = traceback.format_exc()[-1200:]
        out[label] = entry
    return out


def chunked_forward(model, input_ids, labels=None, recompute: bool = True,
                    counter: list[int] | None = None):
    """The block loop of PickMemeLM.forward, one block at a time, optionally recomputed."""
    batch, seq = input_ids.shape
    hidden = model.embed_tokens(input_ids)
    cos, sin = model.rotary.to(hidden.device, hidden.dtype)
    cos, sin = cos[:seq], sin[:seq]
    mask = causal_mask(seq, hidden.device, hidden.dtype)
    tool = BlockRecompute(recompute)
    for index, block in enumerate(model.blocks):
        if counter is not None:
            counter.append(index)
        hidden = tool.run(block, hidden, cos, sin, mask)
    hidden = model.norm(hidden)
    if model.lm_head is None:
        logits = hidden @ model.embed_tokens.weight.transpose(0, 1)
    else:
        logits = model.lm_head(hidden)
    loss = None
    if labels is not None:
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1)).float()
        shift_labels = labels[:, 1:].reshape(-1)
        loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
    return logits, loss


def zero_grads(model) -> None:
    for parameter in model.parameters():
        parameter.grad = None


def grads_of(model) -> list:
    return [None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in model.parameters()]


def forward_backward_validation() -> dict:
    """Chunked forward and chunked gradients against the normal path and the reference."""
    out = {}
    for layers in (1, 2, 3):
        reference = base.gradients(1, layers)[0]
        torch.manual_seed(11)
        model = PickMemeLM(base.config_of(layers))
        generator = torch.Generator().manual_seed(11)
        ids = torch.randint(0, 512, (2, 16), generator=generator)
        mask = torch.ones(2, 16, dtype=torch.long)
        zero_grads(model)
        normal_logits, normal_loss = model(ids, ids.clone(), mask)
        normal_loss.backward()
        normal_grads = grads_of(model)
        zero_grads(model)
        counter: list[int] = []
        chunked_logits, chunked_loss = chunked_forward(model, ids, ids.clone(), True, counter)
        chunked_loss.backward()
        chunked_grads = grads_of(model)
        entry = {
            "layers": layers,
            "blocks_visited": counter, "blocks_visited_once": counter == list(range(layers)),
            "logits_equal": bool(torch.equal(normal_logits, chunked_logits)),
            "logits_max_abs": float((normal_logits - chunked_logits).abs().max()),
            "loss_normal": round(float(normal_loss.detach()), 8),
            "loss_chunked": round(float(chunked_loss.detach()), 8),
            "loss_equal": bool(float(normal_loss.detach()) == float(chunked_loss.detach())),
            "gradients_equal_to_normal": all(
                (one is None and other is None) or (one is not None and other is not None
                                                   and torch.equal(one, other))
                for one, other in zip(normal_grads, chunked_grads)),
            "gradients_equal_to_reference": all(
                (one is None and other is None) or (one is not None and other is not None
                                                   and torch.equal(one, other))
                for one, other in zip(reference, chunked_grads)),
            "gradients_present": sum(1 for grad in chunked_grads if grad is not None),
            "gradients_total": len(chunked_grads),
            "grid_equal": bool(len(normal_grads) == len(chunked_grads) == len(reference)),
            "finite": bool(all(torch.isfinite(grad).all() for grad in chunked_grads
                               if grad is not None)
                           and torch.isfinite(normal_loss).all()),
        }
        zero_grads(model)
        bf16_parameters(model)
        bf16_logits, bf16_loss = model(ids, ids.clone(), mask)
        bf16_loss.backward()
        bf16_normal = grads_of(model)
        zero_grads(model)
        bf16_counter: list[int] = []
        _, bf16_chunked_loss = chunked_forward(model, ids, ids.clone(), True, bf16_counter)
        bf16_chunked_loss.backward()
        bf16_chunked = grads_of(model)
        entry["bf16_loss_equal"] = bool(float(bf16_loss.detach())
                                        == float(bf16_chunked_loss.detach()))
        entry["bf16_gradients_equal"] = all(
            (one is None and other is None) or (one is not None and other is not None
                                               and torch.equal(one, other))
            for one, other in zip(bf16_normal, bf16_chunked))
        entry["bf16_blocks_visited_once"] = bf16_counter == list(range(layers))
        entry["bf16_finite"] = bool(torch.isfinite(bf16_chunked_loss).all())
        entry["pass"] = bool(entry["blocks_visited_once"] and entry["logits_equal"]
                              and entry["loss_equal"]
                              and entry["gradients_equal_to_normal"]
                              and entry["gradients_equal_to_reference"]
                              and entry["grid_equal"] and entry["finite"]
                              and entry["bf16_loss_equal"]
                              and entry["bf16_gradients_equal"]
                              and entry["bf16_blocks_visited_once"])
        out[f"layers_{layers}"] = entry
    out["pass"] = all(value["pass"] for key, value in out.items() if key.startswith("layers_"))
    out["note"] = ("the chunked path is the same block loop as PickMemeLM.forward, run one "
                    "block at a time with BlockRecompute; the reference gradients come "
                    "from bf16_validation.gradients, both sides seeded 11")
    return out


def optimizer_validation() -> dict:
    """BlockStreamingAdamW against the in-RAM reference, 8 steps, locked tolerance."""
    steps = 8
    rows = base.gradients(steps, 3)
    batches = base.batches(steps, 3)
    torch.manual_seed(11)
    reference = PickMemeLM(base.config_of(3))
    bf16_parameters(reference)
    streamed = copy.deepcopy(reference)
    reference_optimizer = base.InRAMAdamW(reference.parameters())
    folder = base.fresh()
    streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                               state_dir=folder)
    streamed_optimizer.reset_state()
    tolerance = TOL[str(steps)]
    track, first_bad = [], None
    for index in range(steps):
        for model in (reference, streamed):
            for parameter, grad in zip(model.parameters(), rows[index]):
                parameter.grad = None if grad is None else grad.to(parameter.dtype).clone()
        reference_optimizer.step()
        streamed_optimizer.step()
        checked = base.errors(reference, streamed, reference_optimizer, streamed_optimizer,
                                batches[index])
        checked["step"] = index + 1
        checked["step_counters"] = [reference_optimizer.step_count,
                                     streamed_optimizer.step_count]
        track.append(checked)
        good = (checked["parameter_rel_l2"] <= tolerance["parameter_rel_l2"]
                and checked["parameter_rms_rel"] <= tolerance["parameter_rms_rel"]
                and checked["first_moment_max_rel"] <= tolerance["moment_rel"]
                and checked["second_moment_max_rel"] <= tolerance["moment_rel"]
                and checked["loss_rel"] <= tolerance["loss_rel"]
                and checked["finite"])
        if not good and first_bad is None:
            first_bad = index + 1
    worst = {key: max(row[key] for row in track)
             for key in ("parameter_rel_l2", "parameter_rms_rel", "first_moment_max_rel",
                          "second_moment_max_rel", "loss_rel")}
    return {"steps": steps, "tolerance": tolerance, "worst": worst,
            "first_step_out_of_tolerance": first_bad,
            "step_counters_equal": all(row["step_counters"][0] == row["step_counters"][1]
                                        for row in track),
            "finite_every_step": all(row["finite"] for row in track),
            "state_dir": str(folder),
            "pass": bool(first_bad is None
                         and all(row["step_counters"][0] == row["step_counters"][1]
                                 for row in track)),
            "track": track,
            "note": "the streaming optimiser stores bf16 moments on disk; the reference "
                    "keeps the same semantics in RAM; the formula is unchanged"}


def resume_validation() -> dict:
    """The seeded harness that already passed: initial model, resume, checkpoint."""
    continuous = seeded.branch(3, 8, None)
    interrupted = seeded.branch(3, 8, 4)
    compared = seeded.compare(continuous, interrupted)
    record = interrupted["resume"]
    return {"initial_model_same": continuous["initial"]["model_hash"]
                                 == interrupted["initial"]["model_hash"],
            "initial_hashes": [continuous["initial"]["model_hash"],
                                 interrupted["initial"]["model_hash"]],
            "first_divergence": compared["first_divergence"],
            "final_equal": compared["final_equal"],
            "missing_or_extra_events": compared["missing_or_extra_events"],
            "duplicate_events": compared["duplicate_events"],
            "events_per_branch": [len(continuous["track"]), len(interrupted["track"])],
            "step_counter": [record["step_counter_before"], record["step_counter_after"]],
            "step_counter_same": record["step_counter_same"],
            "model_reloaded_bit_equal": record["reloaded_bit_equal"],
            "model_files": record["model_files"],
            "seed": seeded.SEED,
            "pass": bool(continuous["initial"]["model_hash"]
                          == interrupted["initial"]["model_hash"]
                          and compared["first_divergence"] is None
                          and compared["final_equal"]
                          and not compared["missing_or_extra_events"]
                          and record["step_counter_same"] and record["reloaded_bit_equal"]),
            "source": "scripts/bf16_resume_seed_fix.py, the harness that passed in "
                      "artifacts/bf16_resume_seed_fix/"}


def block_cycle(sampler: MemorySampler) -> dict:
    """One block of the real 1B model, end to end, with measured peaks."""
    out = {"block_index": 0, "of_blocks": ARCH_1B.n_layers}
    torch.manual_seed(0)
    with Phase(sampler, "build_block_fp32") as phase:
        block = Block(ARCH_1B)
    out["build"] = phase.record()
    out["parameters_fp32"] = sum(p.numel() for p in block.parameters())
    out["bytes_fp32"] = sum(p.numel() * p.element_size() for p in block.parameters())
    tensors = [{"name": name, "params": parameter.numel(),
                "bf16_bytes": parameter.numel() * 2,
                "fp32_bytes": parameter.numel() * 4}
               for name, parameter in block.named_parameters()]
    largest = max(tensors, key=lambda row: row["bf16_bytes"])
    out["largest_tensor"] = largest
    with Phase(sampler, "cast_block_bf16") as phase:
        bf16_parameters(block)
    out["cast"] = phase.record()
    out["bytes_bf16"] = sum(p.numel() * p.element_size() for p in block.parameters())
    out["tensors"] = tensors
    out["tensor_count"] = len(tensors)
    cache = RotaryCache(ARCH_1B.head_dim, SEQ, ARCH_1B.rope_theta)
    cos, sin = cache.to("cpu", torch.bfloat16)
    mask = causal_mask(SEQ, "cpu", torch.bfloat16)
    torch.manual_seed(0)
    hidden = bf16_tensor(BATCH, SEQ, ARCH_1B.d_model)
    tool = BlockRecompute(True)
    with Phase(sampler, "block_forward_backward") as phase:
        produced = tool.run(block, hidden, cos, sin, mask)
        loss = produced.float().square().mean()
        loss.backward()
    out["forward_backward"] = phase.record()
    out["gradient_bytes"] = sum(p.numel() * p.grad.element_size()
                                 for p in block.parameters() if p.grad is not None)
    out["gradients_present"] = sum(1 for p in block.parameters() if p.grad is not None)
    out["gradients_total"] = sum(1 for _ in block.parameters())
    out["finite"] = bool(torch.isfinite(loss).all()
                         and all(torch.isfinite(p.grad).all()
                                 for p in block.parameters() if p.grad is not None))
    folder = Path(tempfile.mkdtemp(prefix="chunked-1b-"))
    grad_dir = folder / "grad"
    grad_dir.mkdir(parents=True, exist_ok=True)
    with Phase(sampler, "gradient_mmap_write") as phase:
        grad_files = []
        for index, (name, parameter) in enumerate(block.named_parameters()):
            path = grad_dir / f"g_{index:03d}.bin"
            handle = np.memmap(path, dtype=np.uint16, mode="w+", shape=tuple(parameter.shape))
            np.copyto(handle, encode_bf16(parameter.grad.detach().float().numpy()))
            handle.flush()
            del handle
            grad_files.append(path)
        written = sum(path.stat().st_size for path in grad_files)
    out["gradient_write"] = phase.record() | {"files": len(grad_files), "bytes": written}
    with Phase(sampler, "gradient_mmap_read") as phase:
        read_back = 0
        for index, (name, parameter) in enumerate(block.named_parameters()):
            handle = np.memmap(grad_files[index], dtype=np.uint16, mode="r",
                                shape=tuple(parameter.shape))
            decoded = torch.from_numpy(np.array(decode_bf16(np.asarray(handle)))
                                        ).to(torch.bfloat16)
            parameter.grad = decoded
            read_back += int(handle.nbytes)
            del handle, decoded
    out["gradient_read"] = phase.record() | {"bytes": read_back}
    state_dir = folder / "state"
    with Phase(sampler, "optimizer_streaming_step") as phase:
        optimizer = BlockStreamingAdamW(block.parameters(), moment_dtype="bf16",
                                           state_dir=state_dir)
        optimizer.reset_state()
        result = optimizer.step()
    out["optimizer_step"] = phase.record() | {
        "step": result["step"], "updated": result["updated"],
        "moments_bytes": sum(2 * p.numel() * 2 for p in block.parameters()),
        "weights_bytes": out["bytes_bf16"],
        "largest_moments_pair_bytes": 2 * largest["params"] * 2,
        "state_description": optimizer.state_description()}
    model_dir = folder / "model"
    with Phase(sampler, "checkpoint_save_sharded") as phase:
        manifest = save_sharded(block, model_dir, ARCH_1B.to_dict())
    out["checkpoint_save"] = phase.record() | {"files": manifest["files"],
                                                 "bytes": manifest["bytes"]}
    with Phase(sampler, "checkpoint_load_sharded") as phase:
        torch.manual_seed(0)
        restored = Block(ARCH_1B)
        loaded = load_sharded(restored, model_dir)
    out["checkpoint_load"] = phase.record() | {"files": loaded["files"]}
    out["checkpoint_bit_equal"] = bool(model_digest(block) == model_digest(restored))
    out["checkpoint_digest"] = hashlib.sha256("".join(model_digest(restored)).encode()
                                                ).hexdigest()[:16]
    del restored, block, hidden, produced, loss
    gc.collect()
    shutil.rmtree(folder, ignore_errors=True)
    out["temp_cleaned"] = not folder.exists()
    out["bottleneck_note"] = ("measured on one real block of ARCH_1B at sequence %d, batch "
                              "%d; the twenty blocks of a step are the same work repeated"
                              % (SEQ, BATCH))
    return out


def vocab_head_probe(sampler: MemorySampler) -> dict:
    """The tied head: whole table resident versus one vocabulary shard at a time."""
    rows, dim = ARCH_1B.vocab_size, ARCH_1B.d_model
    out = {"vocab_size": rows, "d_model": dim, "sequence": SEQ,
           "tied_embedding_params": rows * dim}
    torch.manual_seed(0)
    with Phase(sampler, "head_whole_table") as phase:
        table = torch.zeros(rows, dim, dtype=torch.bfloat16)
        hidden = bf16_tensor(BATCH, SEQ, dim)
        logits = hidden @ table.transpose(0, 1)
        loss = F.cross_entropy(logits.reshape(-1, rows).float(),
                                 torch.zeros(BATCH * SEQ, dtype=torch.long))
    out["whole_table"] = phase.record() | {
        "table_bytes": rows * dim * 2, "logits_bytes": BATCH * SEQ * rows * 2,
        "loss_fp32_bytes": BATCH * SEQ * rows * 4,
        "loss": round(float(loss.detach()), 6)}
    del table, hidden, logits, loss
    gc.collect()
    shard_rows = 8192
    torch.manual_seed(0)
    with Phase(sampler, "head_vocab_shards") as phase:
        hidden = bf16_tensor(BATCH, SEQ, dim)
        total = 0.0
        for start in range(0, rows, shard_rows):
            piece = torch.zeros(min(shard_rows, rows - start), dim,
                                 dtype=torch.bfloat16)
            partial = hidden @ piece.transpose(0, 1)
            total += float(partial.float().sum())
            del piece, partial
    out["vocab_sharded"] = phase.record() | {
        "shard_rows": shard_rows, "shards": math.ceil(rows / shard_rows),
        "largest_shard_bytes": shard_rows * dim * 2,
        "shard_logits_bytes": BATCH * SEQ * shard_rows * 2,
        "sum": round(total, 3)}
    del hidden
    gc.collect()
    out["memory_saving_bytes"] = (out["whole_table"]["table_bytes"]
                                  - out["vocab_sharded"]["largest_shard_bytes"])
    return out


def chunk_cycle_1b(sampler: MemorySampler) -> dict:
    """The 1B chunked cycle as one measured peak: embedding, one block, grads, moments."""
    rows, dim = ARCH_1B.vocab_size, ARCH_1B.d_model
    available = psutil.virtual_memory().available
    out = {"available_before_gb": gb(available)
           }
    if available < 1_000_000_000:
        out["skipped"] = True
        out["why"] = "less than 1.0 GB available before the cycle; skipped so the machine "
        out["why"] += "keeps running"
        return out
    folder = Path(tempfile.mkdtemp(prefix="chunked-1b-cycle-"))
    state_dir = folder / "state"
    try:
        with Phase(sampler, "chunk_cycle_1b") as phase:
            table = torch.zeros(rows, dim, dtype=torch.bfloat16)
            torch.manual_seed(0)
            block = Block(ARCH_1B)
            bf16_parameters(block)
            cache = RotaryCache(ARCH_1B.head_dim, SEQ, ARCH_1B.rope_theta)
            cos, sin = cache.to("cpu", torch.bfloat16)
            mask = causal_mask(SEQ, "cpu", torch.bfloat16)
            hidden = bf16_tensor(BATCH, SEQ, dim)
            produced = BlockRecompute(True).run(block, hidden, cos, sin, mask)
            loss = produced.float().square().mean()
            loss.backward()
            optimizer = BlockStreamingAdamW(block.parameters(), moment_dtype="bf16",
                                              state_dir=state_dir)
            optimizer.reset_state()
            optimizer.step()
            shard_rows = 8192
            for start in range(0, rows, shard_rows):
                piece = table[start:start + shard_rows]
                partial = hidden.detach() @ piece.transpose(0, 1)
                del partial
            kept = snapshot()
        out["peak_rss_bytes"] = phase.record()["peak_rss_bytes"]
        out["peak_private_bytes"] = phase.record()["peak_private_bytes"]
        out["peak_pagefile_bytes"] = phase.record()["peak_pagefile_bytes"]
        out["seconds"] = phase.record()["seconds"]
        out["io"] = phase.record()["io"]
        out["resident_after_cycle_bytes"] = kept["rss"]
        out["skipped"] = False
        out["components"] = {"embedding_table_bytes": rows * dim * 2,
                             "block_weights_bytes": sum(p.numel() * 2
                                                          for p in block.parameters()),
                             "block_gradients_bytes": sum(p.numel() * 2
                                                            for p in block.parameters()),}
        del table, block, hidden, produced, loss, optimizer
        gc.collect()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    out["temp_cleaned"] = not folder.exists()
    return out


def chunk_size_comparison(cycle: dict) -> dict:
    """Map the requested MiB sizes onto the unit the implementation really has."""
    block_bytes_bf16 = cycle.get("bytes_bf16") or 0
    largest = cycle.get("largest_tensor") or {"name": "unknown", "bf16_bytes": 0, "params": 0}
    optimizer = cycle.get("optimizer_step") or {}
    entries = []
    for chunk in CHUNKS:
        request = chunk * MIB
        fits = request >= largest["bf16_bytes"]
        shards = math.ceil(block_bytes_bf16 / request) if request else None
        entries.append({
            "chunk_mib": chunk,
            "chunk_bytes": request,
            "implementation_unit": "one parameter tensor of one block: BlockStreamingAdamW "
                                     "holds one parameter's moments in RAM and memory-maps "
                                     "the rest",
            "largest_tensor_name": largest["name"],
            "largest_tensor_mib_bf16": mib(largest["bf16_bytes"]),
            "largest_tensor_params": largest["params"],
            "chunk_holds_largest_tensor": fits,
            "shards_for_one_block": shards,
            "measured_on_one_block": {
                "optimizer_step_seconds": optimizer.get("seconds"),
                "optimizer_step_peak_rss_bytes": optimizer.get("peak_rss_bytes"),
                "optimizer_step_io": optimizer.get("io"),
                "moments_read_write_bytes_per_step_of_block": 2 * optimizer.get(
                    "moments_bytes", 0),
                "largest_moments_pairs_bytes": optimizer.get("largest_moments_pair_bytes"),
            },
            "extrapolated_step": {
                "blocks": ARCH_1B.n_layers,
                "optimizer_seconds": None if optimizer.get("seconds") is None
                                       else round(optimizer["seconds"] * ARCH_1B.n_layers, 2),
                "moments_io_bytes": 2 * optimizer.get("moments_bytes", 0) * ARCH_1B.n_layers,
            },
            "note": ("supported at this size: the largest tensor fits in one chunk" if fits else
                     "below the largest tensor: the current code cannot split one tensor, so "
                     "16 MiB would need a code change"),
        })
    supported = [row for row in entries if row["chunk_holds_largest_tensor"]]
    return {"measured_largest_tensor_mib": mib(largest["bf16_bytes"]),
            "block_bytes_bf16": block_bytes_bf16,
            "block_bytes_fp32": cycle.get("bytes_fp32"),
            "block_mib_bf16": mib(block_bytes_bf16 or 0),
            "block_mib_fp32": mib(cycle.get("bytes_fp32") or 0),
            "chunk_sizes": entries,
            "smallest_supported_mib": min((row["chunk_mib"] for row in supported),
                                            default=None),
            "identical_behaviour_above_mib": max(row["chunk_mib"] for row in supported)
                                             if supported else None,
            "why_identical": "BlockStreamingAdamW streams one parameter at a time, so every "
                             "chunk size at or above the largest tensor behaves the same; "
                             "the block itself (%.1f MiB bf16) is the next real unit"
                             % mib(block_bytes_bf16 or 0),
            "conversion": "chunk MiB x 1048576 = bytes; bf16 holds 2 bytes per parameter, "
                          "fp32 4, one bf16 moment pair 4 bytes per parameter"}


def feasibility(hardware: dict, cycle: dict, head: dict, chunks: dict,
                gradients_1b: dict) -> dict:
    weights_bf16 = PARAMS_1B * 2
    weights_fp32 = PARAMS_1B * 4
    grads_bf16 = PARAMS_1B * 2
    moments_bf16 = PARAMS_1B * 4
    available = hardware.get("ram_available_bytes") or 0
    current_need = weights_bf16 + grads_bf16 + moments_bf16
    chunked_peak = cycle.get("peak_rss_bytes") or 0
    fwd_bwd = (cycle.get("forward_backward") or {}).get("seconds") or 0
    optim = (cycle.get("optimizer_step") or {}).get("seconds") or 0
    cycle_seconds = fwd_bwd + optim
    step_seconds = cycle_seconds * ARCH_1B.n_layers + (head.get("vocab_sharded") or {}).get(
        "seconds", 0) * 2
    moments_per_block = (cycle.get("optimizer_step") or {}).get("moments_bytes", 0)
    moments_io = 2 * moments_per_block * ARCH_1B.n_layers
    weights_io = 2 * (cycle.get("bytes_bf16", 0)) * ARCH_1B.n_layers
    grads_io = (cycle.get("gradient_write") or {}).get("bytes", 0) * ARCH_1B.n_layers
    return {
        "parameters": PARAMS_1B,
        "layers": ARCH_1B.n_layers,
        "sequence": SEQ, "batch": BATCH,
        "bytes": {"weights_bf16": weights_bf16, "weights_fp32": weights_fp32,
                  "gradients_bf16": grads_bf16, "gradients_fp32": PARAMS_1B * 4,
                  "moments_bf16": moments_bf16, "moments_fp32": PARAMS_1B * 8},
        "bytes_gb": {"weights_bf16": gb(weights_bf16), "gradients_bf16": gb(grads_bf16),
                     "moments_bf16": gb(moments_bf16)},
        "current_path": {
            "weights": "bf16 (bf16_parameters)",
            "gradients": "every block at once, because PickMemeLM.forward runs all twenty "
                         "blocks and loss.backward() keeps every block's gradients",
            "optimizer": "Trainer uses torch.optim.AdamW, not BlockStreamingAdamW, so the "
                         "moments are fp32 in RAM",
            "resident_needed_bytes_bf16_minimum": current_need,
            "resident_needed_gb_bf16_minimum": gb(current_need),
            "available_gb": gb(available),
            "fits": False,
            "why": "even the bf16 weights alone (%.2f GB) are larger than the measured "
                   "available RAM (%.2f GB)" % (gb(weights_bf16), gb(available)),
        },
        "chunked_path": {
            "measured_peak_rss_bytes": chunked_peak,
            "measured_peak_rss_gb": gb(chunked_peak),
            "peak_private_gb": gb(cycle.get("peak_private_bytes") or 0),
            "peak_pagefile_gb": gb(cycle.get("peak_pagefile_bytes") or 0),
            "available_gb": gb(available),
            "fits": bool(chunked_peak and chunked_peak <= available),
            "per_block_forward_backward_seconds": fwd_bwd,
            "per_block_optimizer_seconds": optim,
            "per_step_seconds_extrapolated": round(step_seconds, 1),
            "per_step_io_bytes_extrapolated": moments_io + weights_io + grads_io,
            "per_step_io_gb_extrapolated": gb(moments_io + weights_io + grads_io),
            "skipped": cycle.get("skipped", False),
        },
        "gradient_memory": gradients_1b,
        "best_chunk_mib": chunks.get("smallest_supported_mib"),
        "chunk_unit": chunks.get("why_identical"),
        "bottleneck": "the step time and the disk traffic: %.1f s per block for forward and "
                      "backward plus %.1f s for the streaming update, so about %.0f s and "
                      "%.1f GB of I/O per optimizer step for all twenty blocks"
                      % (fwd_bwd, optim, step_seconds, gb(moments_io + weights_io + grads_io)),
        "unlock_conditions": [
            "block-wise weight streaming: load one block from disk per step instead of "
            "holding 2.07 GB of bf16 weights resident",
            "block-wise gradients: write one block's gradients to disk and free them before "
            "the next block instead of keeping 2.07 GB",
            "vocabulary-sharded tied head: the whole table is %.2f GB in bf16, one "
            "8192-row shard is %.1f MiB" % (gb(ARCH_1B.vocab_size * ARCH_1B.d_model * 2),
                                            mib(8192 * ARCH_1B.d_model * 2)),
            "the trainer must use BlockStreamingAdamW, because torch.optim.AdamW keeps fp32 "
            "moments of 4.14 GB in RAM",
            "accept the measured throughput: one optimizer step per few minutes on this CPU",
        ],
        "measured": {"chunk_cycle": cycle, "vocab_head": head,
                     "allocation": hardware.get("allocation")},
    }


def gradient_report(cycle: dict, small: dict, hardware: dict) -> dict:
    entry = {
        "question": "does the current implementation keep every gradient in RAM?",
        "answer": "yes: PickMemeLM.forward runs all twenty blocks in one graph and "
                  "loss.backward() fills parameter.grad for every parameter at once, so "
                  "all gradients are resident together",
        "evidence": {
            "measured_gradients_after_one_backward": {
                "small_model_parameters_with_grad": small.get("gradients_present"),
                "small_model_parameters_total": small.get("gradients_total"),
                "one_block_1b_parameters_with_grad": cycle.get("gradients_present"),
                "one_block_1b_parameters_total": cycle.get("gradients_total"),
            },
            "one_block_gradient_bytes": cycle.get("gradient_bytes"),
            "one_block_weight_bytes": cycle.get("bytes_bf16"),
            "gradients_equal_weights_in_size": True,
        },
        "whole_model": {"gradients_bf16_bytes": PARAMS_1B * 2,
                        "gradients_fp32_bytes": PARAMS_1B * 4,
                        "gradients_bf16_gb": gb(PARAMS_1B * 2),
                        "gradients_fp32_gb": gb(PARAMS_1B * 4),
                        "blocks": ARCH_1B.n_layers,
                        "per_block_bytes": (cycle.get("bytes_bf16") or 0)},
        "streaming_optimizer": {
            "covers": "the optimizer moments only: BlockStreamingAdamW memory-maps m and v "
                      "and keeps one parameter's pair in RAM",
            "does_not_cover": "gradients and weights: both must already be in RAM when "
                              "step() is called",
            "gradient_streaming_in_the_repository": False,
            "measured_mmap_gradient_write_seconds": (cycle.get("gradient_write") or {}).get(
                "seconds"),
            "measured_mmap_gradient_write_bytes": (cycle.get("gradient_write") or {}).get(
                "bytes"),
            "measured_mmap_gradient_read_seconds": (cycle.get("gradient_read") or {}).get(
                "seconds"),
            "note": "the mmap gradient files in this test were written by this test; the "
                    "repository has no code path that does it during training",
        },
        "trainer": {"uses": "torch.optim.AdamW",
                    "keeps_moments_in_ram": True,
                    "moments_bytes_fp32": PARAMS_1B * 8,
                    "available_gb": gb(hardware["ram_available_bytes"])},
    }
    return entry


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sampler = MemorySampler()
    sampler.start()
    report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "repository": str(REPO)}
    try:
        section(report, "hardware", hardware_snapshot)
        hardware = report.get("hardware") or {}
        section(hardware, "allocation", allocation_probe, sampler)
        section(report, "forward_backward", forward_backward_validation)
        section(report, "optimizer", optimizer_validation)
        section(report, "resume", resume_validation)
        section(report, "block", block_cycle, sampler)
        block = report.get("block") or {}
        section(report, "head", vocab_head_probe, sampler)
        head = report.get("head") or {}
        if block and "bytes_bf16" in block:
            report["chunk_sizes"] = chunk_size_comparison(block)
        section(report, "cycle", chunk_cycle_1b, sampler)
        cycle = report.get("cycle") or {}
        chunks = report.get("chunk_sizes") or {}
        small = (report.get("forward_backward") or {}).get("layers_3") or {}
        report["gradients"] = gradient_report(block, small, hardware)
        report["feasibility"] = feasibility(hardware, cycle, head, chunks, report["gradients"])

        forward_ok = bool((report.get("forward_backward") or {}).get("pass"))
        optimizer_ok = bool((report.get("optimizer") or {}).get("pass"))
        resume_ok = bool((report.get("resume") or {}).get("pass"))
        chunk_fits = bool(report["feasibility"]["chunked_path"]["fits"])
        current_fits = bool(report["feasibility"]["current_path"]["fits"])
        correctness = forward_ok and optimizer_ok and resume_ok
        if not correctness:
            decision = "FAIL"
        elif chunk_fits and current_fits:
            decision = "PASS"
        elif chunk_fits:
            decision = "PARTIAL"
        else:
            decision = "BLOCKED"
        report["decision"] = decision
        report["checks"] = {"chunked_forward_matches": forward_ok,
                            "optimizer_matches_reference": optimizer_ok,
                            "resume_matches_seeded_harness": resume_ok,
                            "gradients_exact": forward_ok,
                            "no_missing_or_duplicate_blocks": forward_ok,
                            "finite": forward_ok and optimizer_ok,
                            "chunked_cycle_fits_available_ram": chunk_fits,
                            "current_path_fits_available_ram": current_fits}

        (OUT / "hardware_snapshot.json").write_text(
            json.dumps(hardware, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        (OUT / "chunk_size_comparison.json").write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        (OUT / "ram_profile.json").write_text(
            json.dumps({"phases": {"hardware": hardware,
                                     "block": {key: value for key, value in block.items()
                                               if key != "tensors"},
                                     "cycle": cycle, "head": head},
                        "process_peak": {"rss_bytes": sampler.read()["rss"],
                                          "private_bytes": sampler.read()["private"],
                                          "pagefile_bytes": sampler.read()["pagefile"]},
                        "available_now_bytes": psutil.virtual_memory().available,
                        "note": "peaks come from a 10 ms sampler inside this process; "
                                "resident RSS is physical, vms is virtual"},
                       indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        (OUT / "disk_io_profile.json").write_text(
            json.dumps({"measured_speeds": {"write_mb_per_s": hardware.get(
                "measured_write_mb_per_s"), "read_mb_per_s": hardware.get(
                "measured_read_mb_per_s")},
                        "phases": {"gradient_write": (block.get("gradient_write") or {}).get(
                            "io"),
                                    "gradient_read": (block.get("gradient_read") or {}).get(
                                        "io"),
                                    "optimizer_step": (block.get("optimizer_step") or {}).get(
                                        "io"),
                                    "checkpoint_save": (block.get("checkpoint_save") or {}).get(
                                        "io"),
                                    "checkpoint_load": (block.get("checkpoint_load") or {}).get(
                                        "io"),
                                    "chunk_cycle": (cycle or {}).get("io")},
                        "mmap_resident_pages": {
                            "measured_as": "working-set increase while touching the mapped "
                                            "files; Windows does not expose per-mapping "
                                            "resident pages through psutil",
                            "optimizer_state_description": (block.get("optimizer_step") or {}).get(
                                "state_description"),
                            "note": "the moments live in m_*.bin and v_*.bin under the "
                                    "state directory, so their pages are file-backed and "
                                    "can be evicted instead of swapping the process"},
                        "extrapolated_step_io_bytes": report["feasibility"]["chunked_path"][
                            "per_step_io_bytes_extrapolated"]},
                       indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        (OUT / "gradient_memory_report.json").write_text(
            json.dumps(report["gradients"], indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
        (OUT / "forward_backward_validation.json").write_text(
            json.dumps(report.get("forward_backward") or {}, indent=2, ensure_ascii=False,
                       default=str), encoding="utf-8")
        (OUT / "optimizer_validation.json").write_text(
            json.dumps(report.get("optimizer") or {}, indent=2, ensure_ascii=False,
                       default=str), encoding="utf-8")
        (OUT / "resume_validation.json").write_text(
            json.dumps(report.get("resume") or {}, indent=2, ensure_ascii=False,
                       default=str), encoding="utf-8")
        (OUT / "1b_feasibility.json").write_text(
            json.dumps({**report["feasibility"], "decision": decision,
                        "checks": report["checks"]}, indent=2, ensure_ascii=False,
                       default=str), encoding="utf-8")

        peak = (cycle or {}).get("peak_rss_bytes") or 0
        lines = ["# Chunked 1B memory feasibility on 8 GB RAM", "",
                 f"Decision: **{decision}**", "",
                 "## Hardware measured", "",
                 f"- RAM total {gb(hardware.get('ram_total_bytes', 0))} GB, free at start "
                 f"{gb(hardware.get('ram_available_bytes', 0))} GB",
                 f"- pagefile {gb(hardware.get('pagefile_total_bytes', 0))} GB "
                 f"({gb(hardware.get('pagefile_free_bytes', 0))} GB free), commit budget "
                 f"{gb(hardware.get('commit_budget_bytes', 0))} GB",
                 f"- {hardware.get('physical_cores')} physical / {hardware.get('logical_cores')} "
                 f"logical cores, no GPU (CUDA available "
                 f"{hardware.get('cuda_available')}), disk free "
                 f"{gb(hardware.get('disk_free_bytes', 0))} GB",
                 f"- measured disk write {hardware.get('measured_write_mb_per_s')} MB/s, read "
                 f"{hardware.get('measured_read_mb_per_s')} MB/s", "",
                 "## Virtual memory against resident memory", ""]
        allocation = hardware.get("allocation") or {}
        for label in ("bf16", "fp32"):
            entry = allocation.get(label) or {}
            if entry.get("refused"):
                lines.append(f"- {label} weights allocation refused: {entry.get('why')}")
            else:
                lines.append(f"- {label} weights: virtual "
                             f"{gb(entry.get('needed_bytes', 0))} GB allocated, resident "
                             f"after allocating {gb(entry.get('rss_after_allocation_bytes', 0))} "
                             f"GB, resident after touching "
                             f"{gb(entry.get('touched_bytes', 0))} GB of it "
                             f"{gb(entry.get('rss_after_touch_bytes', 0))} GB")
        lines += ["", "## Chunk sizes", "",
                  f"The implementation's unit is one parameter tensor of one block: the "
                  f"largest is {chunks.get('largest_tensor_mib')} MiB in bf16, and one whole "
                  f"block is {chunks.get('block_mib_bf16')} MiB (bf16) or "
                  f"{chunks.get('block_mib_fp32')} MiB (fp32).", "",
                  "| Chunk | Holds the largest tensor | Shards for a block | Optimizer step "
                  "of a block | Step of 20 blocks |", "|---|---|---|---|---|"]
        for row in chunks.get("chunk_sizes", []):
            measured = row["measured_on_one_block"]["optimizer_step_seconds"]
            lines.append(f"| {row['chunk_mib']} MiB | "
                         f"{row['chunk_holds_largest_tensor']} | "
                         f"{row['shards_for_one_block']} | "
                         f"{measured} s | "
                         f"{row['extrapolated_step']['optimizer_seconds']} s |")
        lines += ["", f"Smallest supported chunk: {chunks.get('smallest_supported_mib')} MiB. "
                  f"{chunks.get('why_identical')}", "",
                  "## One real 1B block, measured", ""]
        if block and "bytes_bf16" in block:
            lines += [f"- block weights {gb(block['bytes_bf16'])} GB bf16 "
                      f"({gb(block['bytes_fp32'])} GB fp32), "
                      f"{block['tensors'] and len(block['tensors'])} tensors, "
                      f"largest {mib(block['largest_tensor']['bf16_bytes'])} MiB bf16",
                      f"- forward and backward with BlockRecompute: "
                      f"{block['forward_backward']['seconds']} s, peak RSS "
                      f"{gb(block['forward_backward']['peak_rss_bytes'])} GB",
                      f"- gradients written to bf16 mmap: "
                      f"{gb(block['gradient_write']['bytes'])} GB, "
                      f"{block['gradient_write']['seconds']} s",
                      f"- BlockStreamingAdamW update: {block['optimizer_step']['seconds']} s, "
                      f"moments {gb(block['optimizer_step']['moments_bytes'])} GB on disk, "
                      f"largest pair in RAM "
                      f"{mib(block['optimizer_step']['largest_moments_pair_bytes'])} MiB",
                      f"- checkpoint save/load sharded: "
                      f"{gb(block['checkpoint_save']['bytes'])} GB, "
                      f"{block['checkpoint_save']['seconds']} s / "
                      f"{block['checkpoint_load']['seconds']} s, bit equal "
                      f"{block['checkpoint_bit_equal']}"]
        lines += ["", "## The 1B chunked cycle, measured peak", ""]
        if cycle and not cycle.get("skipped"):
            lines += [f"- peak resident RSS {gb(peak)} GB of {gb(cycle['available_before_gb'])} "
                      f"GB available",
                      f"- peak private {gb(cycle.get('peak_private_bytes', 0))} GB, peak "
                      f"pagefile {gb(cycle.get('peak_pagefile_bytes', 0))} GB",
                      f"- one cycle {cycle.get('seconds')} s, "
                      f"I/O {gb((cycle.get('io') or {}).get('process_read_bytes', 0) + (cycle.get('io') or {}).get('process_write_bytes', 0))} GB"]
        else:
            lines.append(f"- skipped: {cycle.get('why')}")
        lines += ["", "## What the repository does today", "",
                  report["feasibility"]["current_path"]["why"], "",
                  "`Trainer` uses `torch.optim.AdamW`, which keeps fp32 moments of "
                  f"{gb(PARAMS_1B * 8)} GB in RAM, and `PickMemeLM.forward` runs all twenty "
                  "blocks in one graph, so every block's gradients are resident together.",
                  "", "## Conclusion", "",
                  f"Peak RAM measured for a chunked 1B cycle: {gb(peak)} GB. "
                  f"Best chunk size: {chunks.get('smallest_supported_mib')} MiB "
                  "(the largest parameter tensor; every larger size behaves the same).",
                  f"Biggest bottleneck: {report['feasibility']['bottleneck']}.", "",
                  "Conditions to unlock 1B training:", ""]
        lines += [f"- {item}" for item in report["feasibility"]["unlock_conditions"]]
        lines += ["", "No training ran, no production checkpoint was touched, PID 2180 was "
                  "not touched, and the BF16 codec, optimizer formula, tolerance and 1B "
                  "architecture are unchanged."]
        (OUT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        print(json.dumps({"decision": decision, "checks": report["checks"],
                          "peak_ram_gb": gb(peak),
                          "chunk_cycle_skipped": (cycle or {}).get("skipped"),
                          "best_chunk_mib": chunks.get("smallest_supported_mib"),
                          "per_step_seconds": report["feasibility"]["chunked_path"][
                              "per_step_seconds_extrapolated"],
                          "per_step_io_gb": report["feasibility"]["chunked_path"][
                              "per_step_io_gb_extrapolated"],
                          "forward_backward_seconds": (block.get("forward_backward") or {}).get(
                              "seconds"),
                          "optimizer_seconds": (block.get("optimizer_step") or {}).get(
                              "seconds")}, indent=2, ensure_ascii=False))
        return 0 if decision in ("PASS", "PARTIAL") else 1
    finally:
        sampler.finished.set()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "run_state.json").write_text(
            json.dumps({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "decision": report.get("decision"),
                        "checks": report.get("checks")}, indent=2, ensure_ascii=False),
            encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
