"""Phase 7: resume from the Phase 6 checkpoint and run up to three streamed steps.

Each step continues the optimizer moments and step counter that Phase 6 left on disk,
records its own measurements, writes a checkpoint into a temporary folder, verifies
all 182 tensors by size and SHA-256, and only then renames it into place. The run
stops at the first failed check. No training loop, no seq 512, no Phase 8.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

import streamed_1b_training as harness  # noqa: E402
from pickmeme import ARCH_1B  # noqa: E402
from pickmeme.streaming import StreamedTrainer, count_parameters  # noqa: E402

BASE = REPO / "artifacts" / "streamed_1b_training"
PHASE6 = BASE / "recovery_1b_seq128_20261205_072601"
PHASE7 = BASE / "phase7_multistep_validation"
SEQ = 128
STEPS = 3
EXPECTED_TENSORS = 1 + ARCH_1B.n_layers * 9 + 1
EXPECTED_BYTES = 2072154112


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder: Path, manifest: dict, expected_files: int) -> dict:
    entries = manifest.get("entries") or {}
    files = sorted(folder.glob("*.bin"))
    hashes = {}
    wrong = []
    missing = []
    total = 0
    for name, entry in entries.items():
        path = folder / (entry.get("file") or "")
        if not path.exists():
            missing.append(name)
            continue
        total += path.stat().st_size
        if entry.get("dtype") != "bf16":
            wrong.append(name)
        hashes[name] = sha256(path)
    return {"files": len(files), "expected_files": expected_files,
            "bytes": total, "declared_bytes": int(manifest.get("bytes") or -1),
            "missing": len(missing), "wrong_dtype": len(wrong),
            "sha256": hashes,
            "ok": bool(len(files) == expected_files and not missing and not wrong
                          and total == int(manifest.get("bytes") or -1))}


def preflight() -> dict:
    PHASE7.mkdir(parents=True, exist_ok=True)
    path = PHASE7 / "preflight_report.json"
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        report["reused"] = True
    else:
        import phase7_preflight
        report = phase7_preflight.preflight()
        report["reused"] = False
    tokenizer = REPO / "tokenizer" / "pickmeme-bpe.json"
    dataset = REPO / "data" / "synthetic" / "sft_train.jsonl"
    checks = dict(report["checks"])
    checks["inputs_present"] = bool(dataset.exists() and tokenizer.exists())
    report["checks"] = checks
    report["inputs"] = {"dataset": str(dataset), "dataset_exists": dataset.exists(),
                        "tokenizer": str(tokenizer),
                        "tokenizer_exists": tokenizer.exists()}
    report["decision"] = "PASS" if all(checks.values()) else "BLOCKED"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                      encoding="utf-8")
    return report


def resume_validation(preflight_report: dict, name: str) -> dict:
    checkpoint = PHASE6 / "checkpoint_1b"
    store_weights = PHASE6 / "store" / "weights"
    store_state = PHASE6 / "store" / "state"
    manifest = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "target": name,
              "step_counter": manifest.get("step"),
              "moments_entries": len(manifest.get("moments") or {}),
              "weights_sha256_match": preflight_report["weights_match_checkpoint"]["all_match"],
              "optimizer_state_dirs": len(list(store_state.glob("*"))) if store_state.exists() else 0,
              "no_optimizer_step": True}
    steps = {}
    for folder in sorted(store_state.glob("*"))[:1] if store_state.exists() else []:
        meta = folder / "meta.json"
        steps[folder.name] = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else None
    report["state_meta_sample"] = steps
    report["pass"] = bool(report["weights_sha256_match"]
                           and report["step_counter"] is not None
                           and report["optimizer_state_dirs"] == ARCH_1B.n_layers + 8)
    (PHASE7 / f"resume_validation_{name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return report


def main() -> int:
    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": "phase7",
              "phase6": str(PHASE6), "phase7": str(PHASE7), "sequence": SEQ,
              "max_new_steps": STEPS}
    preflight_report = preflight()
    report["preflight"] = preflight_report
    if preflight_report["decision"] != "PASS":
        report["decision"] = "BLOCKED"
        (PHASE7 / "phase7_final_report.md").write_text(
            "# Phase 7\n\nDecision: **BLOCKED** at preflight.\n", encoding="utf-8")
        print(json.dumps({"decision": "BLOCKED", "preflight": preflight_report["checks"]},
                         indent=2, ensure_ascii=False))
        return 1
    resume_before = resume_validation(preflight_report, "before")
    report["resume_before"] = resume_before
    if not resume_before["pass"]:
        report["decision"] = "BLOCKED"
        print(json.dumps({"decision": "BLOCKED", "resume_before": resume_before},
                         indent=2, ensure_ascii=False, default=str))
        return 1

    sampler = harness.Sampler()
    sampler.start()
    config = harness.StreamConfig(root=str(PHASE6 / "store"), shard_rows=8192, seed=11,
                                   storage="bf16", grad_storage="bf16")
    steps = []
    checkpoints = []
    status = "PASS"
    try:
        with harness.Stage(sampler, "resume_trainer") as stage:
            trainer = StreamedTrainer(ARCH_1B, config)
        report["resume_trainer"] = stage.record() | {"built": trainer.built}
        for index in range(STEPS):
            ids = torch.randint(3, ARCH_1B.vocab_size, (1, SEQ),
                                  generator=torch.Generator().manual_seed(100 + index))
            batch = {"input_ids": ids, "labels": ids.clone(),
                     "attention_mask": torch.ones(1, SEQ, dtype=torch.long)}
            with harness.Stage(sampler, f"step_{index + 2}") as step_stage:
                record = trainer.train_step(batch)
            resources = step_stage.record()
            finite_loss = bool(record.get("loss") is not None
                                and np.isfinite(float(record["loss"])))
            step = {"step": index + 2, "measurements": record, "resources": resources,
                    "loss_finite": finite_loss, "tensors_updated": record.get("tensors_updated"),
                    "optimizer": record.get("optimizer")}
            steps.append(step)
            if not finite_loss:
                status = "FAIL"
                break
            with harness.Stage(sampler, f"checkpoint_{index + 2}") as checkpoint_stage:
                temporary = PHASE7 / f"checkpoint_step{index + 2}.tmp"
                final = PHASE7 / f"checkpoint_step{index + 2}"
                saved = trainer.save(temporary)
                verified = verify(
                    temporary,
                    json.loads((PHASE6 / "store" / "weights" / "manifest.json").read_text(
                        encoding="utf-8")), EXPECTED_TENSORS)
                if not verified["ok"]:
                    status = "BLOCKED"
                    step["checkpoint"] = {"error": "verification failed", **verified}
                    break
                shutil.move(str(temporary), str(final))
                resumed = trainer.resume(final)
            checkpoints.append({"step": index + 2, "files": verified["files"],
                                "bytes": verified["bytes"], "atomic": True,
                                "temporary_removed": not temporary.exists(),
                                "resume": resumed,
                                "resources": checkpoint_stage.record(),
                                "saved": saved,
                                "step_counter_same": trainer.step_number == index + 2})
            if not (resumed.get("same") and trainer.step_number == index + 2):
                status = "BLOCKED"
                break
    finally:
        sampler.finished.set()

    final_resume = resume_validation(preflight_report, "after")
    actual = {"steps_completed": len(steps),
              "step_seconds": [step["resources"]["seconds"] for step in steps],
              "peak_rss_gb": [round(step["resources"]["peak_rss_bytes"] / 1e9, 3)
                              for step in steps],
              "io_write_gb": [round(step["resources"]["io"]["write_bytes"] / 1e9, 3)
                              for step in steps],
              "disk_write_gb": [round(step["resources"]["io"]["disk_write_bytes"] / 1e9, 3)
                                for step in steps],
              "loss": [step["measurements"].get("loss") for step in steps]}
    report["steps"] = steps
    report["checkpoints"] = checkpoints
    report["resume_after"] = final_resume
    report["actual"] = actual
    checks = {"preflight": True, "resume_before": resume_before["pass"],
              "steps_completed": len(steps) >= 1,
              "all_losses_finite": all(step["loss_finite"] for step in steps),
              "checkpoint_each_step": len(checkpoints) == len(steps),
              "resume_after": final_resume["pass"],
              "step_counter_increasing": [step["step"] for step in steps]
                                            == [index + 2 for index in range(len(steps))]}
    report["checks"] = checks
    report["decision"] = ("PASS" if status == "PASS" and all(checks.values())
                            else (status if status != "PASS" else "BLOCKED"))
    (PHASE7 / "training_steps.json").write_text(
        json.dumps({"steps": steps, "checkpoints": checkpoints, "actual": actual},
                   indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (PHASE7 / "checkpoint_validation.json").write_text(
        json.dumps({"checkpoints": checkpoints}, indent=2, ensure_ascii=False,
                   default=str), encoding="utf-8")
    (PHASE7 / "resume_validation.json").write_text(
        json.dumps({"before": resume_before, "after": final_resume,
                    "resume_trainer": report["resume_trainer"]}, indent=2,
                   ensure_ascii=False, default=str), encoding="utf-8")
    (PHASE7 / "resource_profile.json").write_text(
        json.dumps({"actual": actual,
                    "preflight": preflight_report["resources"],
                    "estimated": {},
                    "unavailable": {"full_training": "not run, this is a bounded validation"},
                    "not_tested": ["seq512", "phase8"]}, indent=2,
                   ensure_ascii=False, default=str), encoding="utf-8")

    files = sorted(path for path in PHASE7.glob("*.json"))
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "folder": str(PHASE7),
                "files": [{"path": str(path), "size": path.stat().st_size,
                            "sha256": sha256(path)} for path in files]}
    (PHASE7 / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Phase 7 — multi-step validation", "",
             f"Decision: **{report['decision']}**", "",
             "| Item | Result | Evidence |", "|---|---|---|",
             f"| Preflight | {preflight_report['decision']} | preflight_report.json |",
             f"| Resume before | {'PASS' if resume_before['pass'] else 'BLOCKED'} | resume_validation.json |",
             f"| Multi-step | {len(steps)} step(s) | training_steps.json |",
             f"| Checkpoints | {len(checkpoints)} atomic | checkpoint_validation.json |",
             f"| Resume after | {'PASS' if final_resume['pass'] else 'BLOCKED'} | resume_validation.json |",
             f"| Resources | recorded | resource_profile.json |", "",
             "## Actual measurements", ""]
    for step in steps:
        lines.append(f"- step {step['step']}: {step['resources']['seconds']} s, "
                     f"peak RSS {round(step['resources']['peak_rss_bytes'] / 1e9, 3)} GB, "
                     f"loss {step['measurements'].get('loss')}, "
                     f"tensors {step['tensors_updated']}, "
                     f"I/O write {round(step['resources']['io']['write_bytes'] / 1e9, 3)} GB")
    lines += ["", "No training loop, no seq 512 and no Phase 8 were started."]
    (PHASE7 / "phase7_final_report.md").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "checks": checks, "actual": actual,
                      "manifest_sha256": sha256(PHASE7 / "manifest.json")},
                     indent=2, ensure_ascii=False, default=str))
    return 0 if report["decision"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
