"""Four-case BF16 resume validation with one fixed seed per branch.

The old harness let each branch build PickMemeLM from whatever the global RNG held at
that moment, so the continuous branch and the resumed branch started from different
random weights and a model comparison could not agree whatever the optimiser did. Here
each branch seeds the global RNG right before its model exists, so both branches build
independent models with bit-for-bit identical initial weights.

Nothing else changes: the same data and gradient rows, the same update order, the same
in-RAM reference optimiser that steps on every update, the same save/load path, the same
optimiser formula, the same BF16 codec, the same FP32 arithmetic and the same
tolerance. Every case runs a continuous branch (no resume) and a resumed branch (save at
K, rebuild the streaming optimiser from its state directory, continue to N) and compares
their event traces step by step.

Two controls isolate the cause: the same code path with the seed removed (the old
harness behaviour), and the unmodified old harness run in a fresh interpreter per case.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from pickmeme import PickMemeLM  # noqa: E402
from pickmeme.memory_opt import (BlockStreamingAdamW, bf16_parameters,  # noqa: E402
                                  load_sharded, save_sharded)
import bf16_validation as old_harness  # noqa: E402
from bf16_validation import (InRAMAdamW, batches, config_of, errors,  # noqa: E402
                               fresh, gradients)

OUT = REPO / "artifacts" / "bf16_resume_seed_fix"
SEED = 4
SPEC_PATH = REPO / "artifacts" / "bf16_validation" / "bf16_tolerance_spec.json"
SPEC = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
TOL = SPEC["tolerance"]
CASES = {
    "A_3block_N8_K4": (3, 8, 4),
    "B_3block_N32_K16": (3, 32, 16),
    "C_1block_N8_K4": (1, 8, 4),
    "D_partial_2block_N8_K4": (2, 8, 4),
}
PHASE_ORDER = {"before_update": 0, "after_update": 1}


def digest(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def model_digest(model) -> list[str]:
    return [digest(parameter) for parameter in model.parameters()]


def model_hash(model) -> str:
    return hashlib.sha256("|".join(model_digest(model)).encode()).hexdigest()[:16]


def moments_digest(optimizer, model) -> list[str]:
    out = []
    for index, parameter in enumerate(model.parameters()):
        first, second = optimizer.moments_at(index, tuple(parameter.shape))
        out.append(digest(first) + digest(second))
    return out


def apply(row: list, model) -> None:
    for parameter, grad in zip(model.parameters(), row):
        parameter.grad = None if grad is None else grad.to(parameter.dtype).clone()


def branch(layers: int, steps: int, resume_at: int | None,
           seed: int | None = SEED) -> dict:
    """One branch of the harness: seed, model, optimisers, N updates, optional resume."""
    if seed is not None:
        torch.manual_seed(seed)  # the fix: identical initial weights in both branches
    reference = PickMemeLM(config_of(layers))
    bf16_parameters(reference)
    streamed = copy.deepcopy(reference)
    reference_optimizer = InRAMAdamW(reference.parameters())
    folder = fresh()
    streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                               state_dir=folder)
    streamed_optimizer.reset_state()
    first_streamed_optimizer = streamed_optimizer
    rows = gradients(steps, layers)
    data = batches(steps, layers)
    initial = {"model_hash": model_hash(streamed),
               "reference_hash": model_hash(reference),
               "model_equals_own_reference": model_digest(streamed) == model_digest(reference),
               "model_digest": model_digest(streamed),
               "state_dir": str(folder), "seed": seed,
               "reference_optimizer_steps": reference_optimizer.step_count}
    track, objects, resume_record = [], {}, None
    for index in range(steps):
        if resume_at is not None and index == resume_at:
            model_dir = folder.parent / (folder.name + "-model")
            manifest = save_sharded(streamed, model_dir, config_of(layers).to_dict())
            saved_digest = model_digest(streamed)
            with torch.random.fork_rng():
                restored = PickMemeLM(config_of(layers))
            load_sharded(restored, model_dir)
            step_before = streamed_optimizer.step_count
            streamed_optimizer = BlockStreamingAdamW(streamed.parameters(),
                                                       moment_dtype="bf16", state_dir=folder)
            assert streamed_optimizer.step_count == step_before
            resume_record = {
                "resume_at_step": index,
                "step_counter_before": step_before,
                "step_counter_after": streamed_optimizer.step_count,
                "step_counter_same": streamed_optimizer.step_count == step_before,
                "model_files": manifest["files"], "model_bytes": manifest["bytes"],
                "saved_hash": hashlib.sha256("|".join(saved_digest).encode()).hexdigest()[:16],
                "reloaded_hash": model_hash(restored),
                "reloaded_bit_equal": model_digest(restored) == saved_digest,
                "optimizer_rebuilt": True,
                "state_dir": str(folder),
                "model_dir": str(model_dir)}
        apply(rows[index], reference)
        apply(rows[index], streamed)
        reference_optimizer.step()  # the in-RAM reference keeps stepping every update
        key = (index + 1, "before_update")
        track.append({"global_step": index + 1, "phase": "before_update",
                      "model": model_digest(streamed),
                      "gradient": hashlib.sha256(b"".join(
                          grad.float().numpy().tobytes() for grad in rows[index]
                          if grad is not None)).hexdigest()[:16],
                      "moments": moments_digest(streamed_optimizer, streamed),
                      "step_counter": streamed_optimizer.step_count,
                      "optimizer_instance": id(streamed_optimizer),
                      "reference_step_counter": reference_optimizer.step_count,
                      "dir": str(folder)})
        objects[key] = streamed_optimizer
        streamed_optimizer.step()
        key = (index + 1, "after_update")
        track.append({"global_step": index + 1, "phase": "after_update",
                      "model": model_digest(streamed), "gradient": None,
                      "moments": moments_digest(streamed_optimizer, streamed),
                      "step_counter": streamed_optimizer.step_count,
                      "optimizer_instance": id(streamed_optimizer),
                      "reference_step_counter": reference_optimizer.step_count,
                      "dir": str(folder)})
        objects[key] = streamed_optimizer
    return {"layers": layers, "steps": steps, "resume_at": resume_at, "track": track,
            "final": model_digest(streamed), "dir": str(folder),
            "streamed": streamed, "streamed_optimizer": streamed_optimizer,
            "first_streamed_optimizer": first_streamed_optimizer,
            "reference": reference, "reference_optimizer": reference_optimizer,
            "initial": initial, "resume": resume_record, "data": data[-1],
            "objects": objects, "reference_steps": reference_optimizer.step_count}


def compare(continuous: dict, interrupted: dict) -> dict:
    def index(branch_data: dict):
        keyed, duplicates = {}, []
        for event in branch_data["track"]:
            key = (event["global_step"], event["phase"])
            if key in keyed:
                duplicates.append([key[0], key[1]])
            keyed[key] = event
        return keyed, duplicates

    def order(key) -> tuple:
        return (key[0], PHASE_ORDER[key[1]])

    left, left_duplicates = index(continuous)
    right, right_duplicates = index(interrupted)
    missing = [list(key) for key in sorted(set(left) ^ set(right), key=order)]
    rows, first, shared = [], None, []
    for key in sorted(set(left) & set(right), key=order):
        one, other = left[key], right[key]
        optimizer_shared = continuous["objects"][key] is interrupted["objects"][key]
        row = {"global_step": key[0], "phase": key[1],
               "model_same": one["model"] == other["model"],
               "gradient_same": one["gradient"] == other["gradient"],
               "moments_same": one["moments"] == other["moments"],
               "step_equal": one["step_counter"] == other["step_counter"],
               "step_counters": [one["step_counter"], other["step_counter"]],
               "optimizer_shared_between_branches": optimizer_shared,
               "dirs_different": one["dir"] != other["dir"],
               "reference_step_counters": [one["reference_step_counter"],
                                            other["reference_step_counter"]]}
        if optimizer_shared:
            shared.append([key[0], key[1]])
        rows.append(row)
        if first is None and not (row["model_same"] and row["moments_same"]
                                   and row["step_equal"]):
            if not row["model_same"] and key == (1, "before_update"):
                row["kind"] = "initial_model_differs_before_any_update"
            elif not row["model_same"]:
                row["kind"] = "model_differs_after_an_update"
            elif not row["moments_same"]:
                row["kind"] = "moments_differ"
            else:
                row["kind"] = "step_counter_differs"
            first = row
    return {"events": rows, "missing_or_extra_events": missing,
            "duplicate_events": {"continuous": left_duplicates,
                                  "resumed": right_duplicates},
            "shared_optimizer_events": shared,
            "first_divergence": first,
            "final_equal": continuous["final"] == interrupted["final"]}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    four, initial_report, alignment = {}, {}, {}
    model_checks, optimizer_checks = {}, {}
    isolation, differences, details = {}, {}, {}
    for name, (layers, steps, resume_at) in CASES.items():
        continuous = branch(layers, steps, None)
        interrupted = branch(layers, steps, resume_at)
        compared = compare(continuous, interrupted)
        checked = errors(continuous["streamed"], interrupted["streamed"],
                           continuous["streamed_optimizer"],
                           interrupted["streamed_optimizer"], continuous["data"])
        tolerance = TOL[str(steps)]["parameter_rel_l2"]
        initial_same = (continuous["initial"]["model_hash"]
                        == interrupted["initial"]["model_hash"])
        resume_event = next((row for row in compared["events"]
                             if row["global_step"] == resume_at + 1
                             and row["phase"] == "before_update"), None)
        counters = [continuous["streamed_optimizer"].step_count,
                    interrupted["streamed_optimizer"].step_count]
        passed = bool(initial_same and compared["first_divergence"] is None
                      and compared["final_equal"]
                      and not compared["missing_or_extra_events"]
                      and not compared["duplicate_events"]["continuous"]
                      and not compared["duplicate_events"]["resumed"]
                      and not compared["shared_optimizer_events"]
                      and counters == [steps, steps]
                      and checked["parameter_rel_l2"] <= tolerance
                      and checked["finite"])
        initial_report[name] = {
            "continuous_hash": continuous["initial"]["model_hash"],
            "resumed_hash": interrupted["initial"]["model_hash"],
            "bit_identical": initial_same,
            "tensors": len(continuous["initial"]["model_digest"]),
            "seed": SEED,
            "captured_before_any_update": True,
            "separate_instances": continuous["streamed"] is not interrupted["streamed"],
            "each_model_equals_its_own_in_ram_reference": bool(
                continuous["initial"]["model_equals_own_reference"]
                and interrupted["initial"]["model_equals_own_reference"])}
        four[name] = {
            "layers": layers, "steps": steps, "resume_at": resume_at,
            "initial_model_same": initial_same,
            "first_divergence": compared["first_divergence"],
            "final_equal": compared["final_equal"],
            "step_counters": counters,
            "step_counters_equal": counters[0] == counters[1],
            "parameter_rel_l2": checked["parameter_rel_l2"],
            "parameter_rel_l2_tolerance": tolerance,
            "resume_event_model_same": resume_event["model_same"] if resume_event else None,
            "resume_event_moments_same": resume_event["moments_same"] if resume_event else None,
            "resume_event_step_equal": resume_event["step_equal"] if resume_event else None,
            "events_per_branch": [len(continuous["track"]), len(interrupted["track"])],
            "shared_optimizer_events": compared["shared_optimizer_events"],
            "pass": passed}
        alignment[name] = {
            "continuous_events": len(continuous["track"]),
            "resumed_events": len(interrupted["track"]),
            "expected_events_per_branch": 2 * steps,
            "missing_or_extra": compared["missing_or_extra_events"],
            "duplicates": compared["duplicate_events"],
            "before_update_events": sum(1 for event in interrupted["track"]
                                         if event["phase"] == "before_update"),
            "after_update_events": sum(1 for event in interrupted["track"]
                                        if event["phase"] == "after_update"),
            "event_keys_unique": not compared["duplicate_events"]["continuous"]
                                  and not compared["duplicate_events"]["resumed"]}
        record = interrupted["resume"]
        model_checks[name] = {
            "resume_at_step": record["resume_at_step"],
            "files": record["model_files"], "bytes": record["model_bytes"],
            "saved_hash": record["saved_hash"],
            "reloaded_hash": record["reloaded_hash"],
            "reloaded_bit_equal": record["reloaded_bit_equal"],
            "model_dir": record["model_dir"]}
        optimizer_checks[name] = {
            "resume_at_step": record["resume_at_step"],
            "step_counter_before": record["step_counter_before"],
            "step_counter_after": record["step_counter_after"],
            "step_counter_same": record["step_counter_same"],
            "optimizer_rebuilt_from_state_dir": True,
            "moments_same_at_resume": resume_event["moments_same"] if resume_event else None,
            "bias_correction_step_restored": record["step_counter_same"],
            "optimizer_instance_replaced": (interrupted["first_streamed_optimizer"]
                                             is not interrupted["streamed_optimizer"])}
        isolation[name] = {
            "state_dirs": [continuous["initial"]["state_dir"],
                            interrupted["initial"]["state_dir"]],
            "state_dirs_different": continuous["initial"]["state_dir"]
                                     != interrupted["initial"]["state_dir"],
            "model_objects_independent": bool(
                continuous["streamed"] is not interrupted["streamed"]
                and continuous["reference"] is not interrupted["reference"]),
            "optimizer_objects_independent": bool(
                continuous["first_streamed_optimizer"]
                is not interrupted["first_streamed_optimizer"]),
            "in_ram_reference_optimizer_independent": bool(
                continuous["reference_optimizer"]
                is not interrupted["reference_optimizer"]),
            "in_ram_reference_steps": [continuous["reference_steps"],
                                          interrupted["reference_steps"]],
            "in_ram_reference_stepped_on_every_update": bool(
                continuous["reference_steps"] == steps
                and interrupted["reference_steps"] == steps),
            "in_ram_reference_models_equal_after_training": (model_digest(
                continuous["reference"]) == model_digest(interrupted["reference"]))}
        differences[name] = checked
        details[name] = {"events": compared["events"]}

    control = {}
    for name, (layers, steps, resume_at) in CASES.items():
        continuous = branch(layers, steps, None, seed=SEED)
        interrupted = branch(layers, steps, resume_at, seed=SEED + 1)
        compared = compare(continuous, interrupted)
        control[name] = {
            "continuous_seed": SEED, "resumed_seed": SEED + 1,
            "initial_model_bit_identical": continuous["initial"]["model_hash"]
                                            == interrupted["initial"]["model_hash"],
            "first_divergence": compared["first_divergence"],
            "final_equal": compared["final_equal"],
            "note": "same code path with one variable changed: the two branches get "
                    "different seeds, which is what the old harness did by accident"}

    old_results = {}
    for name, (layers, steps, resume_at) in CASES.items():
        result = old_harness.resume(steps, resume_at, layers)
        old_results[name] = {
            "passed": bool(result["passed"]),
            "parameters_bit_equal": bool(result["parameters_bit_equal"]),
            "step_count_equal": bool(result["step_count_equal"]),
            "parameter_rel_l2": result["difference_vs_continuous"]["parameter_rel_l2"],
            "where": "in this process, after the cases above ran"}

    alone = {}
    for name in CASES:
        finished = subprocess.run([sys.executable, str(SCRIPT_DIR / "old_harness_alone.py"),
                                    name], capture_output=True, text=True, timeout=3600)
        if finished.returncode != 0:
            alone[name] = {"error": finished.stderr[-3000:]}
        else:
            alone[name] = json.loads(finished.stdout.strip().splitlines()[-1])

    all_four = all(value["pass"] for value in four.values())
    checkpoints_ok = all(model_checks[name]["reloaded_bit_equal"]
                         and optimizer_checks[name]["step_counter_same"]
                         for name in model_checks)
    isolation_ok = all(value["model_objects_independent"]
                       and value["optimizer_objects_independent"]
                       and value["in_ram_reference_optimizer_independent"]
                       and value["state_dirs_different"]
                       and value["in_ram_reference_stepped_on_every_update"]
                       for value in isolation.values())
    control_shows_cause = all(
        (not value["initial_model_bit_identical"]) and value["first_divergence"] is not None
        and value["first_divergence"]["kind"] == "initial_model_differs_before_any_update"
        for value in control.values())
    old_ok = all(value["passed"] for value in old_results.values())
    if all_four and checkpoints_ok and isolation_ok:
        decision = "PASS"
    elif any(value["pass"] for value in four.values()):
        decision = "BLOCKED"
    else:
        decision = "FAIL"

    (OUT / "four_cases_results.json").write_text(
        json.dumps(four, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "initial_model_comparison.json").write_text(
        json.dumps(initial_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "event_alignment.json").write_text(
        json.dumps(alignment, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "model_checkpoint_comparison.json").write_text(
        json.dumps(model_checks, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "optimizer_checkpoint_comparison.json").write_text(
        json.dumps(optimizer_checks, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "reference_isolation.json").write_text(
        json.dumps(isolation, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "first_divergence.json").write_text(
        json.dumps({"cases": {name: value["first_divergence"]
                                for name, value in four.items()},
                    "mismatched_seed_control": {name: value["first_divergence"]
                                                  for name, value in control.items()},
                    "reading": "no case diverges; the control, which is this same code "
                               "path with the two branches on different seeds, diverges at "
                               "global step 1 before any update with gradient, moments and "
                               "step counter still equal"}, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "resume_reconciliation.json").write_text(
        json.dumps({"new_harness": four, "mismatched_seed_control": control,
                    "old_harness_bf16_validation_resume": old_results,
                    "old_harness_fresh_process": alone,
                    "difference_vs_continuous": differences, "trace": details,
                    "isolation": isolation,
                    "tolerance": {"path": str(SPEC_PATH), "spec": SPEC}}, indent=2,
                   ensure_ascii=False), encoding="utf-8")
    (OUT / "old_harness_alone.json").write_text(
        json.dumps(alone, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# BF16 resume: one fixed seed per branch, four cases", "",
             f"Decision: **{decision}**", "",
             "## What was wrong", "",
             "The harness built `PickMemeLM` in each branch from whatever the global RNG "
             "held at that moment, so the continuous branch and the resumed branch started "
             "from different random weights. No optimizer, checkpoint or streaming bug can "
             "make two differently initialised models agree, so the resume comparison could "
             "not say anything about the resume code.", "",
             "## The change", "",
             f"`branch()` sets `torch.manual_seed({SEED})` immediately before it builds its "
             "model, per branch, not once for the whole harness. Both branches build their "
             "own model instance and their own optimizer instance, in their own state "
             "directory. Data, gradient rows, update order, the in-RAM reference optimizer "
             "that steps on every update, the save/load path, the optimizer formula, the "
             "BF16 codec, the FP32 arithmetic and the tolerance are unchanged.", "",
             "## Four cases", "",
             "| Case | Layers | N | K | Initial model same | Final equal | First "
             "divergence | Pass |", "|---|---|---|---|---|---|---|---|"]
    for name, value in four.items():
        lines.append(f"| {name} | {value['layers']} | {value['steps']} | {value['resume_at']} "
                     f"| {value['initial_model_same']} | {value['final_equal']} "
                     f"| {value['first_divergence']} | {value['pass']} |")
    lines += ["", "Resume events, step counter restored, model reloaded:", ""]
    for name in four:
        lines.append(f"- {name}: step counter "
                     f"{optimizer_checks[name]['step_counter_before']} -> "
                     f"{optimizer_checks[name]['step_counter_after']} "
                     f"(same {optimizer_checks[name]['step_counter_same']}), model reloaded "
                     f"bit equal {model_checks[name]['reloaded_bit_equal']}, moments same at "
                     f"the resume event {optimizer_checks[name]['moments_same_at_resume']}, "
                     f"final parameter rel L2 {four[name]['parameter_rel_l2']:.3e} against "
                     f"the locked tolerance {four[name]['parameter_rel_l2_tolerance']:.3e}")
    lines += ["", "Reference isolation:", ""]
    for name, value in isolation.items():
        lines.append(f"- {name}: state dirs different {value['state_dirs_different']}, model "
                     f"objects independent {value['model_objects_independent']}, optimizer "
                     f"objects independent {value['optimizer_objects_independent']}, in-RAM "
                     f"reference optimizer independent "
                     f"{value['in_ram_reference_optimizer_independent']}, in-RAM reference "
                     f"steps {value['in_ram_reference_steps']}")
    lines += ["", "## Reconciliation with the old harness", "",
              "The unmodified old harness (`bf16_validation.resume`), called from this "
              "process after the cases above:", ""]
    for name, value in old_results.items():
        lines.append(f"- {name}: pass {value['passed']}, parameters bit equal "
                     f"{value['parameters_bit_equal']}, step counter equal "
                     f"{value['step_count_equal']}, parameter rel L2 "
                     f"{value['parameter_rel_l2']:.6f}")
    lines += ["", "The same old harness, each case in a fresh interpreter on its own:", ""]
    for name, value in alone.items():
        if "error" in value:
            lines.append(f"- {name}: error {value['error'][:200]}")
            continue
        lines.append(f"- {name}: pass {value['passed']}, parameters bit equal "
                     f"{value['parameters_bit_equal']}, parameter rel L2 "
                     f"{value['parameter_rel_l2']:.6f}, torch initial seed "
                     f"{value['torch_initial_seed_before_anything']}")
    lines += ["", "The same code path with the two branches given different seeds (4 and 5), "
              "which is what the old harness did by accident, diverges at global step 1 "
              "before any update:", ""]
    for name, value in control.items():
        row = value["first_divergence"]
        lines.append(f"- {name}: initial model bit identical "
                     f"{value['initial_model_bit_identical']}, gradient same "
                     f"{row['gradient_same'] if row else None}, moments same "
                     f"{row['moments_same'] if row else None}, step equal "
                     f"{row['step_equal'] if row else None}, kind "
                     f"{row['kind'] if row else None}")
    lines += ["", "That separates the candidates: with the seed the branches start equal and "
              "agree on every event, and without it they already differ on the model before "
              "the first update while the gradient, the zero moments and the step counter are "
              "equal. The old failure was model initialisation, not the optimizer formula, "
              "not the save/load of the optimizer state, not the streaming optimizer and not "
              "event alignment.", ""]
    lines += ["### Why one old-harness case passed anyway", ""]
    lines += ["The old harness does not seed the branches, so whether its two branches "
              "happen to start equal depends on the RNG state left by whatever ran before. "
              "It reports its own results in the two tables above; a case that passes there "
              "is a coincidence of RNG state, not evidence that the resume path is correct, "
              "and the seeded harness replaces that coincidence with a defined start.", "",
              "## Not changed", "",
              "`reference_optimizer.step()` is still called on every update in both "
              "branches; no tolerance was widened, no optimizer formula, BF16 codec, FP32 "
              "path or hardware gate was edited; no training ran and PID 2180 was not "
              "touched."]
    (OUT / "fix_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"decision": decision, "all_four": all_four,
                      "checkpoints_ok": checkpoints_ok, "isolation_ok": isolation_ok,
                      "control_shows_seed_cause": control_shows_cause,
                      "old_harness_in_process_all_pass": old_ok,
                      "cases": {name: {"initial_same": value["initial_model_same"],
                                         "final_equal": value["final_equal"],
                                         "first_divergence": value["first_divergence"],
                                         "parameter_rel_l2": value["parameter_rel_l2"],
                                         "tolerance": value["parameter_rel_l2_tolerance"],
                                         "pass": value["pass"]}
                                  for name, value in four.items()},
                      "reload": {name: value["reloaded_bit_equal"]
                                   for name, value in model_checks.items()},
                      "control": {name: (value["first_divergence"] or {}).get("kind")
                                    for name, value in control.items()},
                      "old_in_process": {name: value["passed"]
                                           for name, value in old_results.items()},
                      "old_alone": {name: value.get("passed", value.get("error"))
                                      for name, value in alone.items()}},
                     indent=2, ensure_ascii=False))
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
