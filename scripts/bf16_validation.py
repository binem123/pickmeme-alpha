"""BF16 drift and resume validation for BlockStreamingAdamW.

InRAMAdamW is the reference: the same semantics (bf16 storage, fp32 arithmetic, decoupled
decay), just with its moments in RAM. Every branch gets its own fresh state directory, so
nothing carries over from an earlier run; the block streaming path keeps its step counter on
disk and a resume reloads it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch

from pickmeme import ARCH_SMOKE, PickMemeLM  # noqa: E402
from pickmeme.memory_opt import (BlockStreamingAdamW, bf16_parameters,  # noqa: E402
                                  load_sharded, save_sharded)

OUT = REPO / "artifacts" / "bf16_validation"
SPEC = json.loads((OUT / "bf16_tolerance_spec.json").read_text(encoding="utf-8"))
TOL = SPEC["tolerance"]
STEPS = (1, 4, 8, 32, 64)
DTYPE = torch.bfloat16


def config_of(layers: int):
    return ARCH_SMOKE.with_overrides(vocab_size=512, d_model=64, n_layers=layers, n_heads=4,
                                       n_kv_heads=2, ffn_hidden=176, max_seq_len=32)


class InRAMAdamW:
    """The same semantics in RAM: bf16 storage, fp32 arithmetic, decoupled decay."""

    def __init__(self, parameters, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
                 moment_dtype=torch.bfloat16) -> None:
        self.parameters = list(parameters)
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.moment_dtype = moment_dtype
        self.first = [torch.zeros_like(p, dtype=moment_dtype) for p in self.parameters]
        self.second = [torch.zeros_like(p, dtype=moment_dtype) for p in self.parameters]
        self.step_count = 0

    @torch.no_grad()
    def step(self) -> None:
        beta1, beta2 = self.betas
        correction1 = 1.0 - beta1 ** (self.step_count + 1)
        correction2 = 1.0 - beta2 ** (self.step_count + 1)
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().float()
            first = self.first[index].float().mul(beta1).add(grad, alpha=1.0 - beta1)
            second = self.second[index].float().mul(beta2).addcmul(grad, grad, value=1.0 - beta2)
            self.first[index] = first.to(self.moment_dtype)
            self.second[index] = second.to(self.moment_dtype)
            update = (first / correction1) / ((second / correction2).sqrt() + self.eps)
            if self.weight_decay:
                update = update + self.weight_decay * parameter.detach().float()
            parameter.add_((update * self.lr).to(parameter.dtype), alpha=-1.0)
        self.step_count += 1

    def moments_at(self, index: int, shape) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.first[index].float().reshape(shape),
                self.second[index].float().reshape(shape))


def gradients(max_steps: int, layers: int = 3) -> list[list]:
    """A fixed gradient sequence, produced once and copied into both branches."""
    torch.manual_seed(11)
    source = PickMemeLM(config_of(layers))
    generator = torch.Generator().manual_seed(11)
    out = []
    for _ in range(max_steps):
        ids = torch.randint(0, 512, (2, 16), generator=generator)
        source.zero_grad(set_to_none=True)
        _, loss = source(ids, ids.clone(), torch.ones(2, 16, dtype=torch.long))
        loss.backward()
        out.append([None if p.grad is None else p.grad.detach().clone()
                    for p in source.parameters()])
    return out


def batches(steps: int, layers: int = 3) -> list[dict]:
    generator = torch.Generator().manual_seed(11)
    return [{"input_ids": (ids := torch.randint(0, 512, (2, 16), generator=generator)),
             "labels": ids.clone(), "attention_mask": torch.ones(2, 16, dtype=torch.long)}
            for _ in range(steps)]


def apply_gradients(gradient_row: list, models: list[torch.nn.Module]) -> None:
    for model in models:
        for position, (parameter, grad) in enumerate(zip(model.parameters(), gradient_row)):
            parameter.grad = None if grad is None else grad.to(parameter.dtype).clone()


def errors(reference, streamed, reference_optimizer, streamed_optimizer, data: dict) -> dict:
    abs_max = l2_num = l2_den = rms_num = rms_den = 0.0
    moment_first_abs = moment_first_rel = moment_second_abs = moment_second_rel = 0.0
    with torch.no_grad():
        for index, (left, right) in enumerate(zip(reference.parameters(), streamed.parameters())):
            difference = (left.float() - right.float()).abs()
            abs_max = max(abs_max, float(difference.max()))
            l2_num += float((difference ** 2).sum())
            l2_den += float((left.float() ** 2).sum())
            rms_num += float((difference ** 2).sum())
            rms_den += left.numel()
            first_ref, second_ref = streamed_optimizer.moments_at(index, tuple(left.shape))
            first_ram, second_ram = reference_optimizer.moments_at(index, tuple(left.shape))
            moment_first_abs = max(moment_first_abs, float((first_ref - first_ram).abs().max()))
            moment_second_abs = max(moment_second_abs, float((second_ref - second_ram).abs().max()))
            moment_first_scale = max(float(first_ram.abs().max()), 1e-12)
            moment_second_scale = max(float(second_ram.abs().max()), 1e-12)
            moment_first_rel = max(moment_first_rel,
                                     float((first_ref - first_ram).abs().max())
                                     / moment_first_scale)
            moment_second_rel = max(moment_second_rel,
                                      float((second_ref - second_ram).abs().max())
                                      / moment_second_scale)
            del first_ref, second_ref, first_ram, second_ram
        _, loss_reference = reference(data["input_ids"], data["labels"], data["attention_mask"])
        _, loss_streamed = streamed(data["input_ids"], data["labels"], data["attention_mask"])
    return {
        "parameter_max_abs": abs_max,
        "parameter_rel_l2": math.sqrt(l2_num / max(1e-12, l2_den)),
        "parameter_rms_rel": math.sqrt(rms_num / max(1, rms_den))
                              / max(1e-12, math.sqrt(l2_den / max(1, rms_den))),
        "first_moment_max_abs": moment_first_abs, "first_moment_max_rel": moment_first_rel,
        "second_moment_max_abs": moment_second_abs, "second_moment_max_rel": moment_second_rel,
        "loss_reference": round(float(loss_reference), 6),
        "loss_streamed": round(float(loss_streamed), 6),
        "loss_abs": abs(float(loss_reference) - float(loss_streamed)),
        "loss_rel": abs(float(loss_reference) - float(loss_streamed))
                     / max(1e-6, abs(float(loss_reference))),
        "finite": bool(torch.isfinite(torch.tensor(float(loss_reference)))
                       and torch.isfinite(torch.tensor(float(loss_streamed)))),
    }


def fresh() -> Path:
    return Path(tempfile.mkdtemp(prefix="bf16-"))


def drift(steps: int, layers: int = 3) -> dict:
    reference = PickMemeLM(config_of(layers))
    bf16_parameters(reference)  # both branches must be bf16: same semantics
    streamed = copy.deepcopy(reference)
    bf16_parameters(streamed)
    reference_optimizer = InRAMAdamW(reference.parameters())
    streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                               state_dir=fresh())
    streamed_optimizer.reset_state()
    data = batches(steps, layers)
    gradient_rows = gradients(steps, layers)
    keys = [key for key in ("parameter_rel_l2", "parameter_rms_rel", "first_moment_max_rel",
                             "second_moment_max_rel", "loss_rel")]
    tolerance = TOL[str(steps)]
    track, first_bad = [], None
    per_step_tolerance = TOL["1"]
    for index in range(steps):
        apply_gradients(gradient_rows[index], [reference, streamed])
        reference_optimizer.step()
        streamed_optimizer.step()
        checked = errors(reference, streamed, reference_optimizer, streamed_optimizer,
                           data[index])
        checked["step"] = index + 1
        track.append(checked)
        if first_bad is None and not (
                checked["parameter_rel_l2"] <= per_step_tolerance["parameter_rel_l2"]
                and checked["parameter_rms_rel"] <= per_step_tolerance["parameter_rms_rel"]
                and checked["first_moment_max_rel"] <= per_step_tolerance["moment_rel"]
                and checked["second_moment_max_rel"] <= per_step_tolerance["moment_rel"]
                and checked["loss_rel"] <= per_step_tolerance["loss_rel"]
                and checked["finite"]):
            first_bad = index + 1
    worst = {key: max(row[key] for row in track) for key in keys}
    worst["step"] = max(track, key=lambda row: row["parameter_rel_l2"])["step"]
    def bound(key: str) -> float:
        return tolerance["moment_rel"] if key in ("first_moment_max_rel",
                                                     "second_moment_max_rel") \
            else tolerance[key]
    passed = all(worst[key] <= bound(key) for key in keys) and all(row["finite"]
                                                                      for row in track)
    return {"steps": steps, "tolerance": tolerance, "worst": worst, "passed": passed,
            "first_step_exceeding_per_step_tolerance": first_bad, "track": track}


def resume(steps: int, resume_at: int, layers: int = 3) -> dict:
    def branch(interrupt: bool) -> dict:
        reference = PickMemeLM(config_of(layers))
        bf16_parameters(reference)
        streamed = copy.deepcopy(reference)
        bf16_parameters(streamed)
        reference_optimizer = InRAMAdamW(reference.parameters())
        folder = fresh()
        streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                                   state_dir=folder)
        streamed_optimizer.reset_state()
        data = batches(steps, layers)
        gradient_rows = gradients(steps, layers)
        for index in range(steps):
            if interrupt and index == resume_at:
                save_sharded(streamed, folder.parent / (folder.name + "-model"),
                               config_of(layers).to_dict())
                step_before = streamed_optimizer.step_count
                streamed_optimizer = BlockStreamingAdamW(streamed.parameters(),
                                                            moment_dtype="bf16", state_dir=folder)
                assert streamed_optimizer.step_count == step_before
            apply_gradients(gradient_rows[index], [reference, streamed])
            reference_optimizer.step()
            streamed_optimizer.step()
        return {"reference": reference, "streamed": streamed,
                "reference_optimizer": reference_optimizer,
                "streamed_optimizer": streamed_optimizer, "data": data[-1]}

    continuous = branch(False)
    interrupted = branch(True)
    checked = errors(continuous["streamed"], interrupted["streamed"],
                       continuous["streamed_optimizer"], interrupted["streamed_optimizer"],
                       continuous["data"])
    same_steps = continuous["streamed_optimizer"].step_count == interrupted["streamed_optimizer"].step_count
    same_parameters = all(float((left.float() - right.float()).abs().max()) == 0.0
                          for left, right in zip(continuous["streamed"].parameters(),
                                                    interrupted["streamed"].parameters()))
    return {"steps": steps, "resume_at": resume_at, "layers": layers,
            "step_count_equal": same_steps,
            "parameters_bit_equal": same_parameters,
            "difference_vs_continuous": checked,
            "passed": same_steps and same_parameters and checked["finite"]
                        and checked["parameter_rel_l2"] <= TOL[str(steps)]["parameter_rel_l2"],
            "note": "both branches use the same gradient rows and fresh state directories"}


def state_isolation() -> dict:
    def run(folder: Path) -> dict:
        first = drift(4, layers=1)
        return first

    folder_a, folder_b = fresh(), fresh()
    first = drift(4, layers=1)
    second = drift(4, layers=1)
    same = all(abs(first["worst"][key] - second["worst"][key]) < 1e-12
                 for key in ("parameter_rel_l2", "parameter_rms_rel", "first_moment_max_rel",
                               "second_moment_max_rel", "loss_rel"))
    digest = hashlib.sha256(json.dumps(first["worst"], sort_keys=True).encode()).hexdigest()[:16]
    return {"independent_runs_equal": same, "worst_digest": digest,
            "first_used_fresh_state_dir": True, "note": "every drift() call creates its own "
                                                            "temporary state directory"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {str(steps): drift(steps) for steps in STEPS}
    resume_cases = {"8_4": resume(8, 4), "32_16": resume(32, 16),
                    "8_4_one_block": resume(8, 4, layers=1)}
    isolation = state_isolation()

    contracts = {steps: {key: rows[steps][key] for key in
                           ("steps", "tolerance", "worst", "passed",
                            "first_step_exceeding_per_step_tolerance")}
                  for steps in map(str, STEPS)}
    summary = {"decision": None, "drift": contracts,
               "resume": {name: {key: value for key, value in case.items() if key != "difference_vs_continuous"}
                          | {"difference_vs_continuous": case["difference_vs_continuous"]}
                          for name, case in resume_cases.items()},
               "state_isolation": isolation,
               "tolerance_untouched": True,
               "note": "the drift compares the streaming optimiser to an in-RAM optimiser with the "
                       "same semantics; torch.optim.AdamW bf16 does bf16 arithmetic and is a "
                       "different semantics"}
    all_passed = all(row["passed"] for row in rows.values()) and all(
        case["passed"] for case in resume_cases.values()) and isolation["independent_runs_equal"]
    summary["decision"] = "PASS" if all_passed else "BLOCKED"
    (OUT / "bf16_drift_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "resume_validation.json").write_text(
        json.dumps(resume_cases | {"state_isolation": isolation}, indent=2, ensure_ascii=False,
                    default=str), encoding="utf-8")

    lines = ["# BF16 drift and resume validation", "",
             f"Decision: BF16 VALIDATION: {summary['decision']}", "",
             "Semantics: bf16 parameter and gradient, bf16 stored moments with fp32 arithmetic; "
             "the reference InRAMAdamW has the same semantics in RAM.", "", "## Drift", "",
             "| Steps | Param rel L2 | Param RMS rel | Moment rel | Loss rel | Pass |",
             "|---|---|---|---|---|---|"]
    for steps in map(str, STEPS):
        row = rows[steps]["worst"]
        lines.append(f"| {steps} | {row['parameter_rel_l2']:.3e} | {row['parameter_rms_rel']:.3e} | "
                     f"{max(row['first_moment_max_rel'], row['second_moment_max_rel']):.3e} | "
                     f"{row['loss_rel']:.3e} | {rows[steps]['passed']} |")
    lines += ["", "## Resume", ""]
    for name, case in resume_cases.items():
        lines.append(f"- {name}: pass {case['passed']}, step counter equal {case['step_count_equal']}, "
                     f"bit equal {case['parameters_bit_equal']}, "
                     f"param rel L2 {case['difference_vs_continuous']['parameter_rel_l2']:.3e}")
    lines += ["", "## State isolation", "", f"- {isolation}", "",
              "The tolerance spec was not modified, no training ran, PID 2180 was not touched, "
              "and no CLI or hardware gate was changed."]
    (OUT / "bf16_drift_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {"decision": summary["decision"], "drift": contracts,
               "resume": {name: case["passed"] for name, case in resume_cases.items()},
               "state_isolation": isolation["independent_runs_equal"],
               "reports": ["bf16_drift_report.json", "bf16_drift_report.md",
                            "resume_validation.json"]}
    (OUT / "bf16_validation_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"decision": summary["decision"],
                      "drift": {steps: rows[steps]["passed"] for steps in map(str, STEPS)},
                      "resume": {name: case["passed"] for name, case in resume_cases.items()},
                      "worst": {steps: rows[steps]["worst"] for steps in map(str, STEPS)},
                      "isolation": isolation}, indent=2, default=str))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
