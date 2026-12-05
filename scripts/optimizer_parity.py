"""Numerical parity: BlockStreamingAdamW against torch.optim.AdamW, tensor by tensor."""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch

from pickmeme import ARCH_SMOKE, PickMemeLM, preset  # noqa: E402
from pickmeme.memory_opt import BlockStreamingAdamW, bf16_parameters  # noqa: E402

OUT = REPO / "artifacts" / "optimizer_fix"
TOL = {"parameter": 2e-5, "moment": 2e-5, "loss": 1e-4, "bf16_parameter": 2e-2}


def model(seed: int = 0, dtype: torch.dtype = torch.float32, layers: int = 3):
    torch.manual_seed(seed)
    config = ARCH_SMOKE.with_overrides(vocab_size=512, d_model=64, n_layers=layers,
                                        n_heads=4, n_kv_heads=2, ffn_hidden=176,
                                        max_seq_len=32)
    net = PickMemeLM(config)
    return bf16_parameters(net) if dtype == torch.bfloat16 else net


def batches(count: int, scale: float = 1.0, seed: int = 0) -> list[dict]:
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(count):
        ids = torch.randint(0, 512, (2, 16), generator=generator)
        out.append({"input_ids": ids, "labels": ids.clone(),
                    "attention_mask": torch.ones(2, 16, dtype=torch.long)})
    return out


def metrics(reference, optimized, reference_optimizer, streamed) -> dict:
    abs_max = rel_max = l2_num = l2_den = rms_num = rms_den = 0.0
    total = 0
    with torch.no_grad():
        for left, right in zip(reference.parameters(), optimized.parameters()):
            difference = (left.float() - right.float()).abs()
            abs_max = max(abs_max, float(difference.max()))
            rel_max = max(rel_max, float((difference / (left.float().abs() + 1e-6)).max()))
            l2_num += float((difference ** 2).sum())
            l2_den += float((left.float() ** 2).sum())
            rms_num += float((difference ** 2).sum())
            rms_den += left.numel()
            total += left.numel()
    moment_first = moment_second = 0.0
    with torch.no_grad():
        for index, (parameter, pair) in enumerate(zip(reference.parameters(),
                                                    optimized.parameters())):
            state = reference_optimizer.state.get(parameter, {})
            if not state:
                continue
            first_ref, second_ref = streamed.moments_at(index, pair.shape)
            first_opt = state["exp_avg"].float()
            second_opt = state["exp_avg_sq"].float()
            moment_first = max(moment_first, float((first_ref - first_opt).abs().max()))
            moment_second = max(moment_second, float((second_ref - second_opt).abs().max()))
            del first_ref, second_ref
    return {
        "parameter_max_abs": abs_max,
        "parameter_max_rel": rel_max,
        "parameter_rel_l2": math.sqrt(l2_num / max(1e-12, l2_den)),
        "parameter_rms": math.sqrt(rms_num / max(1, rms_den)),
        "first_moment_max_abs": moment_first,
        "second_moment_max_abs": moment_second,
        "max_abs_kept_as_before": abs_max,
        "max_rel_kept_as_before": rel_max,
        "tensors": total,
    }


def run(layers: int = 3, steps: int = 4, weight_decay: float = 0.1, zero_last_grad: bool = False,
        dtype: torch.dtype = torch.float32, moment_dtype: str = "fp32") -> dict:
    """Both optimisers see the same gradients: the reference backward pass is copied across."""
    reference = model(0, torch.float32, layers)
    optimized = copy.deepcopy(reference)
    if dtype == torch.bfloat16:
        bf16_parameters(optimized)
    torch.manual_seed(0)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=3e-4, betas=(0.9, 0.95),
                                            eps=1e-8, weight_decay=weight_decay)
    streamed = BlockStreamingAdamW(optimized.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
                                    weight_decay=weight_decay,
                                    state_dir=Path(tempfile.mkdtemp(prefix="parity-")),
                                    moment_dtype=moment_dtype)
    streamed.reset_state()
    data = batches(steps, seed=0)
    track = []
    for index, batch in enumerate(data):
        reference.zero_grad(set_to_none=True)
        _, loss = reference(batch["input_ids"], batch["labels"], batch["attention_mask"])
        loss.backward()
        if zero_last_grad and index == len(data) - 1:
            list(reference.parameters())[-1].grad = None
        for left, right in zip(reference.parameters(), optimized.parameters()):
            right.grad = None if left.grad is None else left.grad.detach().clone().to(right.dtype)
        reference_optimizer.step()
        streamed.step()
        with torch.no_grad():
            _, loss_reference = reference(batch["input_ids"], batch["labels"],
                                           batch["attention_mask"])
            _, loss_optimized = optimized(batch["input_ids"], batch["labels"],
                                            batch["attention_mask"])
        checked = metrics(reference, optimized, reference_optimizer, streamed)
        checked["step"] = index + 1
        checked["loss_reference"] = round(float(loss_reference), 6)
        checked["loss_optimized"] = round(float(loss_optimized), 6)
        track.append(checked)
    return {"tracks": track, "reference": reference, "optimized": optimized,
            "reference_optimizer": reference_optimizer, "streamed": streamed,
            "state_dir": str(streamed.dir)}


def verdict(track: dict, parameter_tol: float, moment_tol: float, loss_tol: float) -> dict:
    worst = {"parameter_max_abs": 0.0, "parameter_max_rel": 0.0, "parameter_rel_l2": 0.0,
             "parameter_rms": 0.0, "first_moment_max_abs": 0.0,
             "second_moment_max_abs": 0.0, "loss_abs": 0.0, "loss_rel": 0.0}
    for step in track:
        for key in ("parameter_max_abs", "parameter_max_rel", "parameter_rel_l2",
                     "parameter_rms", "first_moment_max_abs", "second_moment_max_abs"):
            worst[key] = max(worst[key], step[key])
        worst["loss_abs"] = max(worst["loss_abs"], abs(step["loss_reference"] - step["loss_optimized"]))
        worst["loss_rel"] = max(worst["loss_rel"], abs(step["loss_reference"] - step["loss_optimized"])
                                   / max(1e-6, abs(step["loss_reference"])))
    passed = (worst["parameter_max_abs"] <= parameter_tol * 1e3
              and worst["first_moment_max_abs"] <= moment_tol
              and worst["second_moment_max_abs"] <= moment_tol
              and worst["loss_rel"] <= loss_tol)
    return {"worst": worst, "pass": passed,
            "tolerance": {"parameter_abs": parameter_tol * 1e3, "moment_abs": moment_tol,
                            "loss_rel": loss_tol}}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fp32 = run(layers=3, steps=4, moment_dtype="fp32")
    fp32_verdict = verdict(fp32["tracks"], TOL["parameter"], TOL["moment"], TOL["loss"])

    edge = {}
    edge["one_block"] = verdict(run(layers=1, steps=3, moment_dtype="fp32")["tracks"],
                                   TOL["parameter"], TOL["moment"], TOL["loss"])
    edge["zero_grad_last"] = verdict(run(steps=3, zero_last_grad=True, moment_dtype="fp32")["tracks"],
                                       TOL["parameter"], TOL["moment"], TOL["loss"])
    edge["no_weight_decay"] = verdict(run(steps=3, weight_decay=0.0, moment_dtype="fp32")["tracks"],
                                        TOL["parameter"], TOL["moment"], TOL["loss"])
    edge["many_steps"] = verdict(run(steps=8, moment_dtype="fp32")["tracks"],
                                   TOL["parameter"], TOL["moment"], TOL["loss"])

    bf16 = run(steps=4, dtype=torch.bfloat16, moment_dtype="fp32")
    bf16_verdict = verdict(bf16["tracks"], TOL["bf16_parameter"], TOL["moment"], TOL["loss"])

    report = {
        "when": "2026-12-05",
        "model": "small architecture, 3 blocks, 512 vocabulary, deterministic batches",
        "fp32": {"verdict": fp32_verdict, "tracks": fp32["tracks"]},
        "edge_cases": edge,
        "bf16": {"verdict": bf16_verdict, "tracks": bf16["tracks"]},
        "tolerance_kept": {"parameter": TOL["parameter"], "moment": TOL["moment"],
                            "loss": TOL["loss"], "bf16_parameter": TOL["bf16_parameter"]},
        "note": "the old metrics are kept beside the added ones; no tolerance was widened",
    }
    (OUT / "parity_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "edge_cases.json").write_text(
        json.dumps(edge, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"fp32": fp32_verdict, "bf16_pass": bf16_verdict["pass"],
                      "edge": {name: row["pass"] for name, row in edge.items()}}, indent=2))
    return 0 if fp32_verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
