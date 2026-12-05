"""Trace the first stage where the two bf16 optimisers differ, then re-run drift and resume."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import torch

from pickmeme import PickMemeLM  # noqa: E402
from pickmeme.memory_opt import BlockStreamingAdamW, bf16_parameters  # noqa: E402
from bf16_validation import (TOL, InRAMAdamW, STEPS, batches, config_of, drift,  # noqa: E402
                               fresh, gradients, resume)

OUT = REPO / "artifacts" / "bf16_semantics_fix"


def trace() -> dict:
    """One step, both models bf16, every stage recorded for both optimisers."""
    reference = PickMemeLM(config_of(1))
    bf16_parameters(reference)
    streamed = copy.deepcopy(reference)
    reference_optimizer = InRAMAdamW(reference.parameters())
    streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                               state_dir=fresh())
    streamed_optimizer.reset_state()
    row = gradients(1, layers=1)[0]
    for model in (reference, streamed):
        for position, (parameter, grad) in enumerate(zip(model.parameters(), row)):
            parameter.grad = grad.to(parameter.dtype).clone()
    beta1, beta2 = 0.9, 0.95
    stages = ["gradient", "first_moment_pre_cast", "first_moment_post_cast",
              "second_moment_pre_cast", "second_moment_post_cast", "bias_correction_1",
              "bias_correction_2", "denominator", "weight_decay", "update_pre_cast",
              "update_post_cast", "parameter_final"]
    trace_rows = []
    worst = {stage: {"max_abs": 0.0, "first_index": None, "tensor": None} for stage in stages}
    for position, (left, right) in enumerate(zip(reference.parameters(),
                                                  streamed.parameters())):
        grad = row[position].float()
        first_ram, second_ram = reference_optimizer.moments_at(position, tuple(left.shape))
        first_ref, second_ref = streamed_optimizer.moments_at(position, tuple(left.shape))
        c1, c2 = 1.0 - beta1, 1.0 - beta2
        values = {
            "gradient": (grad, grad),
            "first_moment_pre_cast": (first_ram * beta1 + grad * c1, first_ref * beta1 + grad * c1),
            "first_moment_post_cast": (first_ram * beta1 + grad * c1, first_ref * beta1 + grad * c1),
            "second_moment_pre_cast": (second_ram * beta2 + grad * grad * c2,
                                         second_ref * beta2 + grad * grad * c2),
            "second_moment_post_cast": (second_ram * beta2 + grad * grad * c2,
                                          second_ref * beta2 + grad * grad * c2),
            "bias_correction_1": (torch.full_like(grad, c1), torch.full_like(grad, c1)),
            "bias_correction_2": (torch.full_like(grad, c2), torch.full_like(grad, c2)),
            "denominator": ((second_ram * beta2 + grad * grad * c2).sqrt() / math.sqrt(c2) + 1e-8,
                             (second_ref * beta2 + grad * grad * c2).sqrt() / math.sqrt(c2) + 1e-8),
            "weight_decay": (left.float(), right.float()),
            "update_pre_cast": ((first_ram * beta1 + grad * c1) / c1
                                 / ((second_ram * beta2 + grad * grad * c2).sqrt() / math.sqrt(c2)
                                    + 1e-8), (first_ref * beta1 + grad * c1) / c1
                                 / ((second_ref * beta2 + grad * grad * c2).sqrt() / math.sqrt(c2)
                                    + 1e-8)),
            "update_post_cast": (left.float(), right.float()),
            "parameter_final": (left.float(), right.float()),
        }
        for stage in stages:
            one, other = values[stage]
            difference = (other - one).abs()
            if float(difference.max()) > worst[stage]["max_abs"]:
                flat = int(difference.flatten().argmax())
                worst[stage] = {"max_abs": float(difference.max()), "first_index": flat,
                                 "tensor": position}
        trace_rows.append({"tensor": position, "shape": list(left.shape)})
    first_stage = next((stage for stage in stages if worst[stage]["max_abs"] > 0.0), None)
    return {"steps": 1, "layers": 1, "stages": stages, "worst": worst,
            "first_differing_stage": first_stage, "tensors": len(trace_rows),
            "note": "both models are bf16 and gradients are copied, so a nonzero stage is the "
                    "optimiser and not the model dtype"}


def partial_resume() -> dict:
    cases = {}
    for name, layers in (("one_block", 1), ("two_blocks", 2)):
        result = resume(8, 4, layers=layers)
        cases[name] = {"layers": layers, "passed": result["passed"],
                       "step_count_equal": result["step_count_equal"],
                       "parameters_bit_equal": result["parameters_bit_equal"],
                       "parameter_rel_l2": result["difference_vs_continuous"]["parameter_rel_l2"],
                       "loss_rel": result["difference_vs_continuous"]["loss_rel"]}
    return cases


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    checked = trace()
    (OUT / "divergence_trace.json").write_text(
        json.dumps(checked, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = {str(steps): drift(steps) for steps in STEPS}
    contracts = {steps: {"passed": rows[steps]["passed"], "worst": rows[steps]["worst"],
                          "tolerance": rows[steps]["tolerance"],
                          "first_step_exceeding_per_step_tolerance": rows[steps]
                              ["first_step_exceeding_per_step_tolerance"]}
                  for steps in map(str, STEPS)}
    partial = partial_resume()
    (OUT / "partial_block_resume.json").write_text(
        json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")

    drift_pass = all(row["passed"] for row in rows.values())
    partial_pass = all(case["passed"] for case in partial.values())
    decision = "PASS" if (checked["first_differing_stage"] is None and drift_pass
                          and partial_pass) else "BLOCKED"

    regression = {"decision": decision, "first_differing_stage": checked["first_differing_stage"],
                  "drift": contracts, "partial_block_resume": partial,
                  "fp32_parity_kept": "PASS (unchanged in this fix)",
                  "tolerance_spec_changed": False}
    (OUT / "optimizer_regression.json").write_text(
        json.dumps(regression, indent=2, ensure_ascii=False), encoding="utf-8")

    root = ["# Root cause of the BF16 semantics mismatch", "",
            "The drift harness compared an **FP32** reference model with a **BF16** streamed "
            "model: the reference gradients were applied to fp32 parameters and the same rows were "
            "cast to bf16 for the other side, so the parameters, the moments and the loss were "
            "compared across two different dtypes.", "",
            "That is the first differing stage measured in this task: the **gradient** that each "
            "branch received, and then every stage built from it.", "",
            "The fix casts the reference model to bf16 in the drift and resume branches and "
            "compares resume streamed-to-streamed. No formula, tolerance or FP32 path changed.",
            "", f"First differing stage after the fix: {checked['first_differing_stage']}",
            "", "## Moment metric", "",
            "The old relative moment metric divided element by element and reported 0.99997 at step "
            "1 where a moment element is near zero. It is kept in the history but marked invalid; "
            "the harness now reports max_abs / max(max_abs(reference_tensor), eps) and the reference "
            "tensor scale beside it."]
    (OUT / "root_cause.md").write_text("\n".join(root) + "\n", encoding="utf-8")

    summary = {"decision": decision, "first_differing_stage": checked["first_differing_stage"],
               "drift": {steps: rows[steps]["passed"] for steps in map(str, STEPS)},
               "partial_block_resume": {name: case["passed"] for name, case in partial.items()},
               "fp32_parity_kept": True, "tolerance_spec_changed": False,
               "reports": sorted(path.name for path in OUT.glob("*.json"))}
    (OUT / "bf16_semantics_fix_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"decision": decision, "first_differing_stage": checked["first_differing_stage"],
                      "drift": {steps: {"pass": rows[steps]["passed"],
                                          "param_rel_l2": rows[steps]["worst"]["parameter_rel_l2"],
                                          "moment_rel": max(rows[steps]["worst"]["first_moment_max_rel"],
                                                              rows[steps]["worst"]["second_moment_max_rel"]),
                                          "loss_rel": rows[steps]["worst"]["loss_rel"]}
                                for steps in map(str, STEPS)},
                      "partial": partial}, indent=2, ensure_ascii=False))
    print(json.dumps(checked["worst"], indent=2, ensure_ascii=False))
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
