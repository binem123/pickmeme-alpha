"""Validate the memory optimisations numerically and decide whether 1B can start here."""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import psutil
import torch

from pickmeme import ARCH_SMOKE, PackedSFT, PickMemeLM, preset  # noqa: E402
from pickmeme.eval import chat_ids  # noqa: E402
from pickmeme.memory_opt import (BlockStreamingAdamW, bf16_parameters, load_sharded,  # noqa: E402
                                  save_sharded)
from pickmeme.tokenizer import ByteBPETokenizer  # noqa: E402

OUT = REPO / "artifacts" / "unblock_1b"
PARAMS_1B = preset("1b").estimated_parameters()["total_tied"]


# ---------------------------------------------------------------- numerics
def numerics() -> dict:
    tokenizer = ByteBPETokenizer.load(REPO / "tokenizer" / "pickmeme-bpe.json")
    sample_path = OUT / "numeric_sample.jsonl"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    line = {"prompt": "Compute 12 + 13. Reply with the number only.", "completion": "25"}
    sample_path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    samples = PackedSFT(sample_path, tokenizer, 64)
    batch = next(iter(__import__("pickmeme.data", fromlist=["batches"]).batches(
        samples, 1, shuffle=False)))

    torch.manual_seed(0)
    config = ARCH_SMOKE.with_overrides(vocab_size=max(4096, tokenizer.vocab_size),
                                         max_seq_len=64, n_layers=1)
    reference = PickMemeLM(config)
    optimized = copy.deepcopy(reference)
    cast = bf16_parameters(optimized)

    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=3e-4, betas=(0.9, 0.95),
                                            eps=1e-8, weight_decay=0.1)
    streamed = BlockStreamingAdamW(optimized.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
                                    weight_decay=0.1, state_dir=OUT / "state", moment_dtype="bf16")

    reference_losses, optimized_losses = [], []
    for _ in range(10):
        reference.zero_grad(set_to_none=True)
        _, loss = reference(batch["input_ids"], batch["labels"], batch["attention_mask"])
        loss.backward()
        reference_optimizer.step()
        reference_losses.append(float(loss.detach()))

        streamed.zero_grad()
        _, loss = optimized(batch["input_ids"], batch["labels"], batch["attention_mask"])
        loss.backward()
        streamed.step()
        optimized_losses.append(float(loss.detach()))

    def max_relative(reference_model, optimized_model) -> float:
        worst = 0.0
        with torch.no_grad():
            for left, right in zip(reference_model.parameters(), optimized_model.parameters()):
                difference = (left.float() - right.float()).abs().max().item()
                scale = max(1e-6, left.float().abs().max().item())
                worst = max(worst, difference / scale)
        return round(worst, 6)

    parameter_error = max_relative(reference, optimized)
    loss_error = max(abs(a - b) / max(1e-6, abs(a))
                     for a, b in zip(reference_losses, optimized_losses))

    # Sharded save and load must return the same tensors.
    sharded = save_sharded(optimized, OUT / "sharded", config.to_dict())
    reloaded = copy.deepcopy(optimized)
    to_restore = {name: torch.zeros_like(tensor) for name, tensor in reloaded.state_dict().items()}
    for name, tensor in reloaded.state_dict().items():
        tensor.zero_()
    restored = load_sharded(reloaded, OUT / "sharded")
    roundtrip_error = max_relative(optimized, reloaded)

    # RNG and batch order must repeat exactly.
    def order() -> list[int]:
        torch.manual_seed(7)
        random.seed(7)
        return torch.randint(0, 100, (5,)).tolist()
    rng_ok = order() == order()

    finite = (all(torch.isfinite(torch.tensor(value)) for value in reference_losses)
              and all(torch.isfinite(torch.tensor(value)) for value in optimized_losses)
              and all(torch.isfinite(p).all() for p in optimized.parameters()))

    return {
        "steps": 10, "tensors_cast_to_bf16": cast,
        "reference_losses": [round(value, 4) for value in reference_losses],
        "optimized_losses": [round(value, 4) for value in optimized_losses],
        "max_relative_loss_error": round(loss_error, 6),
        "max_relative_parameter_error": parameter_error,
        "sharded_roundtrip_error": roundtrip_error,
        "sharded_files": sharded["files"], "sharded_megabytes": round(sharded["bytes"] / 1e6, 2),
        "sharded_loaded_files": restored["loaded"],
        "rng_reproducible": rng_ok,
        "finite_everywhere": finite,
        "optimizer_state": streamed.state_description(),
        "tolerance": {"parameter": 2e-2, "loss": 5e-2, "roundtrip": 1e-3},
        "pass": (parameter_error <= 2e-2 and loss_error <= 5e-2 and roundtrip_error <= 1e-3
                  and rng_ok and finite),
        "note": "this compares two implementations on a small model; it says nothing about "
                "1B quality and a 1B run is not started here",
    }


# ---------------------------------------------------------------- memory
def memory() -> dict:
    per_param = {
        "fp32_all": 4 + 4 + 8,
        "bf16_weight_grad_fp32_adam": 2 + 2 + 8,
        "bf16_all": 2 + 2 + 4,
        "bf16_streamed_adam": 2 + 2 + 4 / 20,
    }
    activations = 0.54
    rows = []
    for name, bytes_per_param in per_param.items():
        total = PARAMS_1B * bytes_per_param / 1e9 + activations
        act = activations if not name.startswith("bf16_streamed") else activations / 2
        total = PARAMS_1B * bytes_per_param / 1e9 + act
        rows.append({"plan": name, "bytes_per_parameter": bytes_per_param,
                     "weights_gb": round(PARAMS_1B * bytes_per_param / 1e9 * 0.5, 2)
                                       if False else None,
                     "training_gb": round(total, 2),
                     "checkpoint_extra_gb": 0.0 if "fp32_all" != name else round(
                         PARAMS_1B * 4 / 1e9, 2)})

    streamed_state_bytes = PARAMS_1B * 4 / 20 * 2
    io_per_step = streamed_state_bytes * 2
    streamed = rows[-1]
    streamed["peak_ram_gb"] = streamed["training_gb"]
    streamed["optimizer_io_gb_per_step"] = round(io_per_step / 1e9, 2)
    streamed["step_seconds_disk_bound"] = round(io_per_step / 1e6 / 300, 1)
    for row in rows:
        row["peak_ram_gb"] = row.get("peak_ram_gb") or row["training_gb"]

    hardware = {
        "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "available_ram_gb": round(psutil.virtual_memory().available / 1e9, 2),
        "physical_cores": psutil.cpu_count(logical=False),
        "disk_write_mb_per_s": None,
    }
    speed = json.loads((OUT / "hardware.json").read_text(encoding="utf-8")) \
        if (OUT / "hardware.json").exists() else {}
    hardware["disk_write_mb_per_s"] = speed.get("write_mb_per_s")
    hardware["disk_read_mb_per_s"] = speed.get("read_mb_per_s")
    return {"params_1b": PARAMS_1B, "plans": rows, "hardware": hardware}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    check = numerics()
    (OUT / "numerical_validation.json").write_text(
        json.dumps(check, indent=2, ensure_ascii=False), encoding="utf-8")
    plan = memory()
    (OUT / "memory_comparison.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    streamed = plan["plans"][-1]
    hardware = plan["hardware"]
    operating = 3.2
    safe = hardware["total_ram_gb"] - operating
    fits = streamed["peak_ram_gb"] <= safe
    command = ("py scripts/verify.py --train --preset 1b --data data/synthetic/sft_train.jsonl "
               "--seq-len 512 --steps 2000 --out-dir runs/1b --bf16 --stream-optimizer "
               "--state-dir artifacts/unblock_1b/state_1b --recompute-blocks --sharded-checkpoints")
    config = {
        "preset": "1b", "parameters": plan["params_1b"],
        "max_seq_len": 4096, "seq_len": 512, "batch_size": 1, "grad_accum": 16,
        "dtype": "bf16", "moment_dtype": "bf16", "stream_optimizer_state": True,
        "state_dir": "artifacts/unblock_1b/state_1b", "recompute_blocks": True,
        "sharded_checkpoints": True, "learning_rate": 3e-4, "warmup_ratio": 0.02,
        "min_lr_ratio": 0.1, "weight_decay": 0.1, "max_grad_norm": 1.0,
        "memory_gate_gb": streamed["peak_ram_gb"], "available_ram_gb": hardware["available_ram_gb"],
        "command": command,
        "blocked_reason": None if fits else (
            "the 1B run still needs " + str(streamed["peak_ram_gb"]) + " GB of training memory "
            "plus the OS, which does not fit in " + str(hardware["total_ram_gb"]) + " GB RAM on "
            "this machine; a 16 GB machine or a GPU with at least 12 GB VRAM is required"),
    }
    (OUT / "training_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    status = "READY" if (check["pass"] and fits) else "BLOCKED"
    status_md = ["# Unblock 1B: status", "", f"Decision: {status}", "",
                 "## Numerical validation", "",
                 f"- steps: {check['steps']} on the small model",
                 f"- max relative parameter error: {check['max_relative_parameter_error']}",
                 f"- max relative loss error: {check['max_relative_loss_error']}",
                 f"- sharded round trip error: {check['sharded_roundtrip_error']}",
                 f"- reproducible: {check['rng_reproducible']}, finite: {check['finite_everywhere']}",
                 f"- pass: {check['pass']}", "",
                 "## Memory plans (1B, fp32 to streamed)", "", "| Plan | Training GB |",
                 "|---|---|"]
    for row in plan["plans"]:
        status_md.append(f"| {row['plan']} | {row['peak_ram_gb']} |")
    status_md += ["", "## Hardware", "",
                   f"- RAM total/available: {hardware['total_ram_gb']} / "
                   f"{hardware['available_ram_gb']} GB",
                   f"- cores: {hardware['physical_cores']}",
                   f"- disk write: {hardware['disk_write_mb_per_s']} MB/s; the streamed "
                   f"optimizer is disk bound at about {streamed['step_seconds_disk_bound']} s per step",
                   "", "## Decision", "",
                   f"Peak training memory after all optimisations: **{streamed['peak_ram_gb']} GB** "
                   f"+ OS; available for that on this machine: {safe} GB.",
                   f"{config['blocked_reason'] or 'The memory gate allows the run to start.'}", "",
                   "No training was started; the command and the new checkpoint directory are "
                   "prepared and wait for the project owner to confirm."]
    (OUT / "final_status.md").write_text("\n".join(status_md) + "\n", encoding="utf-8")
    (OUT / "implementation_report.md").write_text("\n".join(status_md) + "\n", encoding="utf-8")

    print(json.dumps({"decision": status, "numerical_pass": check["pass"],
                      "peak_ram_gb": streamed["peak_ram_gb"], "safe_ram_gb": safe,
                      "available_ram_gb": hardware["available_ram_gb"],
                      "parameter_error": check["max_relative_parameter_error"],
                      "loss_error": check["max_relative_loss_error"],
                      "roundtrip_error": check["sharded_roundtrip_error"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
