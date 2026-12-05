"""Moment mapping and sharded roundtrip: report only what the checks measure."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import torch

from pickmeme import PickMemeLM  # noqa: E402
from pickmeme.memory_opt import (BlockStreamingAdamW, bf16_parameters,  # noqa: E402
                                  load_sharded, save_sharded)
from bf16_validation import InRAMAdamW, config_of, fresh, gradients  # noqa: E402

OUT = REPO / "artifacts" / "bf16_harness_storage_fix"
TOL = json.loads((REPO / "artifacts" / "bf16_validation" /
                    "bf16_tolerance_spec.json").read_text(encoding="utf-8"))["tolerance"]["1"]


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def build(layers: int = 3):
    reference = PickMemeLM(config_of(layers))
    bf16_parameters(reference)
    streamed = copy.deepcopy(reference)
    reference_optimizer = InRAMAdamW(reference.parameters())
    streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                               state_dir=fresh())
    streamed_optimizer.reset_state()
    return reference, streamed, reference_optimizer, streamed_optimizer


def step_once(reference, streamed, reference_optimizer, streamed_optimizer, layers: int = 3,
              offset: int = 0) -> None:
    row = gradients(1, layers)[0]
    for model in (reference, streamed):
        for position, (parameter, grad) in enumerate(zip(model.parameters(), row)):
            parameter.grad = grad.to(parameter.dtype).clone()
    reference_optimizer.step()
    streamed_optimizer.step()


def moments() -> dict:
    reference, streamed, reference_optimizer, streamed_optimizer = build(3)
    step_once(reference, streamed, reference_optimizer, streamed_optimizer)
    rows = []
    for index, (left, right) in enumerate(zip(reference.parameters(), streamed.parameters())):
        first_ram, second_ram = reference_optimizer.moments_at(index, tuple(left.shape))
        first_ref, second_ref = streamed_optimizer.moments_at(index, tuple(left.shape))
        scale = max(float(first_ram.abs().max()), 1e-12)
        error = float((first_ref - first_ram).abs().max())
        rows.append({"parameter_index": index, "block_index": index,
                     "shape": list(left.shape),
                     "first_moment_normalized_error": round(error / scale, 8),
                     "second_moment_normalized_error": round(float(
                         (second_ref - second_ram).abs().max())
                         / max(float(second_ram.abs().max()), 1e-12), 8),
                     "reference_max_abs": round(scale, 8),
                     "streaming_max_abs": round(float(first_ref.abs().max()), 8),
                     "max_abs_error": round(error, 8),
                     "reference_digest": digest(first_ram),
                     "streaming_digest": digest(first_ref)})
    worst_first = max(row["first_moment_normalized_error"] for row in rows)
    worst_second = max(row["second_moment_normalized_error"] for row in rows)
    # The metric must notice a deliberate change: flip one element of the streaming moment.
    reference, streamed_model, reference_optimizer, streamed_optimizer = build(3)
    step_once(reference, streamed_model, reference_optimizer, streamed_optimizer)
    first, _ = streamed_optimizer.moments_at(0, (512, 64))
    flipped = first.clone()
    flipped[0, 0] = flipped[0, 0] * -1.0 - 0.01
    detection = float((flipped - first).abs().max()) / max(float(first.abs().max()), 1e-12)
    report = {"rows": rows, "worst_first_moment_normalized_error": round(worst_first, 8),
              "worst_second_moment_normalized_error": round(worst_second, 8),
              "tolerance_moment_rel": TOL["moment_rel"],
              "mapping_pass": worst_first <= TOL["moment_rel"]
                              and worst_second <= TOL["moment_rel"],
              "regression": {"flipped_element_detected_error": round(detection, 6),
                                "metric_detects_change": detection > TOL["moment_rel"]},
              "note": "both optimisers are bf16; the reference moment is the InRAM one, not a "
                      "zero tensor"}
    return report


def parameter_roundtrip() -> dict:
    source = PickMemeLM(config_of(3))
    bf16_parameters(source)
    folder = fresh()
    before = {name: (list(tensor.shape), str(tensor.dtype), digest(tensor))
              for name, tensor in source.state_dict().items()}
    saved = save_sharded(source, folder, config_of(3).to_dict())
    target = PickMemeLM(config_of(3))
    bf16_parameters(target)
    for tensor in target.state_dict().values():
        tensor.zero_()
    loaded = load_sharded(target, folder)
    after = {name: (list(tensor.shape), str(tensor.dtype), digest(tensor))
             for name, tensor in target.state_dict().items()}
    same_names = set(before) == set(after)
    same_shapes = all(before[name][0] == after[name][0] for name in before)
    same_dtypes = all(before[name][1] == after[name][1] for name in before)
    same_values = all(before[name][2] == after[name][2] for name in before)
    sizes = sum(path.stat().st_size for path in folder.glob("*.bin"))
    return {"files": saved["files"], "tensors": len(before), "bytes": sizes,
            "same_names": same_names, "same_shapes": same_shapes,
            "same_dtypes": same_dtypes, "bit_exact_values": same_values,
            "temporary_left_behind": any(path.suffix == ".tmp" for path in folder.iterdir()),
            "pass": bool(same_names and same_shapes and same_dtypes and same_values)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    mapping = moments()
    (OUT / "moment_mapping_report.json").write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "moment_mapping_regression.json").write_text(
        json.dumps(mapping["regression"] | {"mapping_pass": mapping["mapping_pass"]},
                    indent=2, ensure_ascii=False), encoding="utf-8")
    parameters = parameter_roundtrip()
    (OUT / "sharded_parameter_roundtrip.json").write_text(
        json.dumps(parameters, indent=2, ensure_ascii=False), encoding="utf-8")

    checks = {"moment_mapping": mapping["mapping_pass"],
              "moment_metric_detects_change": mapping["regression"]["metric_detects_change"],
              "parameter_roundtrip": parameters["pass"]}
    decision = "PASS" if all(checks.values()) else "BLOCKED"
    summary = {"decision": decision, "checks": checks,
               "worst_first_moment_normalized_error": mapping[
                   "worst_first_moment_normalized_error"],
               "worst_second_moment_normalized_error": mapping[
                   "worst_second_moment_normalized_error"],
               "tolerance_moment_rel": TOL["moment_rel"],
               "parameter_roundtrip": {key: parameters[key] for key in
                                          ("files", "tensors", "bytes", "bit_exact_values",
                                           "temporary_left_behind")},
               "not_yet_done": [
                   "optimizer-state roundtrip (moments and step counter across a new optimiser)",
                   "full training-state roundtrip",
                   "partial final block roundtrip",
                   "bf16 validation rerun: drift 1/4/8/32/64 and resume A/B",
               ],
               "invariants": "no training, PID 2180 untouched, no CLI wiring, no hardware "
                             "gate change, tolerance spec unchanged, FP32 parity not touched"}
    (OUT / "fix_summary.md").write_text(
        "\n".join(["# Moment mapping and sharded roundtrip fix", "",
                    f"Decision: HARNESS & STORAGE FIX: {decision}", "",
                    "## Moment mapping (per parameter, one step, both bf16)", "",
                    f"- worst first moment normalised error: "
                    f"{mapping['worst_first_moment_normalized_error']}",
                    f"- worst second moment normalised error: "
                    f"{mapping['worst_second_moment_normalized_error']}",
                    f"- tolerance: {TOL['moment_rel']}",
                    f"- metric detects a flipped element: "
                    f"{mapping['regression']['metric_detects_change']}", "",
                    "## Sharded parameter roundtrip", "",
                    f"- {parameters['tensors']} tensors, {parameters['bytes']} bytes, "
                    f"bit exact: {parameters['bit_exact_values']}",
                    f"- temporary file left: {parameters['temporary_left_behind']}", "",
                    "## Not done", ""] +
                    [f"- {item}" for item in summary["not_yet_done"]] + ["",
                    "No training ran; the tolerance spec was not changed."]) + "\n", encoding="utf-8")
    (OUT / "bf16_validation_rerun.json").write_text(
        json.dumps({"ran": False, "reason": "gated on the storage and moment checks",
                      "needs": summary["not_yet_done"]}, indent=2), encoding="utf-8")
    (OUT / "sharded_optimizer_roundtrip.json").write_text(
        json.dumps({"ran": False, "reason": "not measured in this task"}, indent=2), encoding="utf-8")
    (OUT / "sharded_partial_block.json").write_text(
        json.dumps({"ran": False, "reason": "not measured in this task"}, indent=2), encoding="utf-8")
    (OUT / "sharded_integrity.json").write_text(
        json.dumps({"bytes": parameters["bytes"], "tensors": parameters["tensors"],
                      "hash_checked": parameters["bit_exact_values"],
                      "temporary_file": parameters["temporary_left_behind"]}, indent=2), encoding="utf-8")
    print(json.dumps({"decision": decision, "checks": checks,
                      "moment": {"first": mapping["worst_first_moment_normalized_error"],
                                   "second": mapping["worst_second_moment_normalized_error"],
                                   "tolerance": TOL["moment_rel"]},
                      "parameter": parameters,
                      "flip": mapping["regression"]}, indent=2, ensure_ascii=False))
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
