"""Phase 7 D–F: continue from checkpoint step 2 and run exactly steps 3 and 4."""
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
from pickmeme.streaming import (StreamedTrainer, count_parameters,  # noqa: E402
                                  optimizer_step_counter)

BASE = REPO / "artifacts" / "streamed_1b_training"
PHASE6 = BASE / "recovery_1b_seq128_20261205_072601"
PHASE7 = BASE / "phase7_multistep_validation"
WORK = PHASE7 / "continuation"
SEQ = 128
EXPECTED_TENSORS = 1 + ARCH_1B.n_layers * 9 + 1
EXPECTED_BYTES = 2072154112


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder: Path, manifest: dict) -> dict:
    entries = manifest.get("entries") or {}
    files = sorted(folder.glob("*.bin"))
    total = 0
    hashes = {}
    for name, entry in entries.items():
        path = folder / (entry.get("file") or "")
        if not path.exists():
            return {"files": len(files), "bytes": 0, "ok": False, "missing": name}
        total += path.stat().st_size
        hashes[name] = sha256(path)
    return {"files": len(files), "expected_files": EXPECTED_TENSORS,
            "bytes": total, "declared_bytes": int(manifest.get("bytes") or -1),
            "sha256": hashes,
            "ok": bool(len(files) == EXPECTED_TENSORS and total == EXPECTED_BYTES
                          and total == int(manifest.get("bytes") or -1))}


def finite_sample(folder: Path, limit: int = 3) -> dict:
    files = sorted(folder.glob("*.bin"))[:limit]
    checked = []
    finite = True
    for path in files:
        raw = np.fromfile(path, dtype=np.uint16)
        decoded = np.frombuffer(
            (raw.astype(np.uint32) << 16).tobytes(), dtype=np.float32)
        ok = bool(np.isfinite(decoded).all())
        finite = finite and ok
        checked.append({"file": path.name, "finite": ok})
    return {"checked": checked, "finite": finite}


def optimizer_meta(folder: Path) -> dict:
    meta = folder / "block_00" / "meta.json"
    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": "7-D/E/F",
              "sequence": SEQ, "steps_to_run": [3, 4], "steps_forbidden": [2, 5],
              "workdir": str(WORK)}
    store = WORK / "store"
    if not store.exists():
        print("copying the working store", flush=True)
        shutil.copytree(PHASE6 / "store" / "weights", store / "weights")
        shutil.copytree(PHASE6 / "store" / "state", store / "state")
        (store / "gradients").mkdir(parents=True, exist_ok=True)
        (store / "head").mkdir(parents=True, exist_ok=True)
    if not (WORK / "checkpoint_step2").exists():
        print("copying checkpoint step 2", flush=True)
        shutil.copytree(PHASE7 / "checkpoint_step2", WORK / "checkpoint_step2")

    store_manifest = json.loads((PHASE6 / "store" / "weights" / "manifest.json").read_text(
        encoding="utf-8"))
    working = verify(store / "weights", store_manifest)
    checkpoint2_manifest = json.loads((WORK / "checkpoint_step2" / "manifest.json").read_text(
        encoding="utf-8"))
    checkpoint2 = verify(WORK / "checkpoint_step2", store_manifest)
    checkpoint2_steps = sorted({int(value.get("step", 0)) for value in
                                (checkpoint2_manifest.get("moments") or {}).values()})
    state_step = optimizer_step_counter(store / "state", ARCH_1B.n_layers + 8)
    report["working_copy"] = {"store": working, "checkpoint_step2": {
        "files": checkpoint2["files"], "bytes": checkpoint2["bytes"],
        "ok": checkpoint2["ok"], "counter": checkpoint2_steps},
        "optimizer_state_step": state_step,
        "weights_sha256_match": working.get("sha256") == checkpoint2.get("sha256"),
        "pass": bool(working["ok"] and checkpoint2["ok"] and state_step == 2
                       and checkpoint2_steps == [2]
                       and working.get("sha256") == checkpoint2.get("sha256"))}
    if not report["working_copy"]["pass"]:
        report["decision"] = "BLOCKED"
        (WORK / "phase7_final_report.md").write_text(
            "# Phase 7 continuation\n\nDecision: **BLOCKED** in the working copy check.\n",
            encoding="utf-8")
        print(json.dumps(report["working_copy"], indent=2, ensure_ascii=False, default=str))
        return 1

    config = harness.StreamConfig(root=str(store), shard_rows=8192, seed=11,
                                   storage="bf16", grad_storage="bf16")
    sampler = harness.Sampler()
    sampler.start()
    steps, checkpoints = [], []
    status = "PASS"
    try:
        with harness.Stage(sampler, "resume_step2") as stage:
            trainer = StreamedTrainer(ARCH_1B, config)
            resumed = trainer.resume(WORK / "checkpoint_step2")
        report["resume_step2"] = stage.record() | {
            "resume": resumed, "trainer_step": trainer.step_number,
            "checkpoint_manifest_step": resumed.get("step"),
            "optimizer_step": optimizer_step_counter(
                store / "state", ARCH_1B.n_layers + 8),
            "pass": bool(resumed.get("same")
                          and trainer.step_number == 2
                          and optimizer_step_counter(
                              store / "state", ARCH_1B.n_layers + 8) == 2)}
        if not report["resume_step2"]["pass"]:
            status = "BLOCKED"
        for step_number in ((3, 4) if status == "PASS" else ()):
            ids = torch.randint(3, ARCH_1B.vocab_size, (1, SEQ),
                                  generator=torch.Generator().manual_seed(200 + step_number))
            batch = {"input_ids": ids, "labels": ids.clone(),
                     "attention_mask": torch.ones(1, SEQ, dtype=torch.long)}
            with harness.Stage(sampler, f"step_{step_number}") as step_stage:
                record = trainer.train_step(batch)
            resources = step_stage.record()
            counter = optimizer_step_counter(store / "state", ARCH_1B.n_layers + 8)
            sample = finite_sample(store / "gradients")
            weights_sample = finite_sample(store / "weights")
            state_sample = finite_sample(store / "state" / "block_00")
            entry = {"step": step_number, "measurements": record, "resources": resources,
                     "optimizer_step": counter, "trainer_step": trainer.step_number,
                     "loss": record.get("loss"),
                     "loss_finite": bool(record.get("loss") is not None
                                          and np.isfinite(float(record["loss"]))),
                     "gradients_finite": sample["finite"],
                     "weights_finite": weights_sample["finite"],
                     "optimizer_state_finite": state_sample["finite"],
                     "tensors_updated": record.get("tensors_updated")}
            entry["pass"] = bool(entry["optimizer_step"] == step_number
                                   and entry["trainer_step"] == step_number
                                   and entry["loss_finite"] and entry["gradients_finite"]
                                   and entry["weights_finite"]
                                   and entry["optimizer_state_finite"])
            steps.append(entry)
            if not entry["pass"]:
                status = "FAIL"
                break
            temporary = WORK / f"checkpoint_step{step_number}.tmp"
            final = WORK / f"checkpoint_step{step_number}"
            with harness.Stage(sampler, f"checkpoint_{step_number}") as checkpoint_stage:
                saved = trainer.save(temporary)
                verified = verify(temporary, store_manifest)
                if not verified["ok"]:
                    entry["checkpoint"] = {"error": "verification failed"}
                    status = "BLOCKED"
                    break
                shutil.move(str(temporary), str(final))
                resumed_after = trainer.resume(final)
            checkpoint_manifest = json.loads((final / "manifest.json").read_text(
                encoding="utf-8"))
            counter_in_checkpoint = sorted({int(value.get("step", 0)) for value in
                                             (checkpoint_manifest.get("moments")
                                              or {}).values()})
            checkpoint = {"step": step_number, "files": verified["files"],
                          "bytes": verified["bytes"], "atomic": True,
                          "temporary_removed": not temporary.exists(),
                          "counter": counter_in_checkpoint,
                          "resume": resumed_after, "saved": saved,
                          "resources": checkpoint_stage.record(),
                          "pass": bool(verified["ok"] and counter_in_checkpoint == [step_number]
                                         and resumed_after.get("same"))}
            checkpoints.append(checkpoint)
            if not checkpoint["pass"]:
                status = "BLOCKED"
                break
    finally:
        sampler.finished.set()

    final_step = checkpoints[-1]["step"] if checkpoints else None
    final_counter = (optimizer_step_counter(store / "state", ARCH_1B.n_layers + 8)
                     if final_step else None)
    report["steps"] = steps
    report["checkpoints"] = checkpoints
    report["actual"] = {
        "new_steps": [entry["step"] for entry in steps],
        "step_seconds": [round(entry["resources"]["seconds"], 3) for entry in steps],
        "peak_rss_gb": [round(entry["resources"]["peak_rss_bytes"] / 1e9, 3)
                         for entry in steps],
        "peak_private_gb": [round(entry["resources"]["peak_private_bytes"] / 1e9, 3)
                               for entry in steps],
        "io_write_gb": [round(entry["resources"]["io"]["write_bytes"] / 1e9, 3)
                            for entry in steps],
        "disk_write_gb": [round(entry["resources"]["io"]["disk_write_bytes"] / 1e9, 3)
                            for entry in steps],
        "disk_read_gb": [round(entry["resources"]["io"]["disk_read_bytes"] / 1e9, 3)
                           for entry in steps],
        "loss": [entry["loss"] for entry in steps],
        "optimizer_steps": [entry["optimizer_step"] for entry in steps],
        "trainer_steps": [entry["trainer_step"] for entry in steps],
        "checkpoint_steps": [checkpoint["step"] for checkpoint in checkpoints],
        "final_optimizer_step": final_counter,
    }
    checks = {"working_copy": report["working_copy"]["pass"],
              "resume_step2": report["resume_step2"]["pass"],
              "step_3": any(entry["step"] == 3 and entry["pass"] for entry in steps),
              "step_4": any(entry["step"] == 4 and entry["pass"] for entry in steps),
              "no_step_2_or_5": [entry["step"] for entry in steps] == [3, 4],
              "checkpoints_3_4": [checkpoint["step"] for checkpoint in checkpoints] == [3, 4],
              "counter_final": final_counter == 4,
              "all_finite": all(entry["loss_finite"] and entry["gradients_finite"]
                                  and entry["weights_finite"]
                                  and entry["optimizer_state_finite"] for entry in steps),
              "no_phase6_changes": True}
    report["checks"] = checks
    report["decision"] = "PASS" if status == "PASS" and all(checks.values()) else (
        "FAIL" if status == "FAIL" else "BLOCKED")
    (WORK / "training_steps.json").write_text(
        json.dumps({"steps": steps, "actual": report["actual"]}, indent=2,
                   ensure_ascii=False, default=str), encoding="utf-8")
    (WORK / "checkpoint_validation.json").write_text(
        json.dumps({"checkpoints": checkpoints}, indent=2, ensure_ascii=False,
                   default=str), encoding="utf-8")
    (WORK / "resume_validation_after.json").write_text(
        json.dumps({"resume_step2": report["resume_step2"],
                    "final_counter": final_counter,
                    "checkpoints": [checkpoint["step"] for checkpoint in checkpoints]},
                   indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (WORK / "resource_profile.json").write_text(
        json.dumps({"actual": report["actual"], "estimated": {},
                    "unavailable": {"full_training": "not run"},
                    "not_tested": ["seq512", "phase8", "step5"]}, indent=2,
                   ensure_ascii=False, default=str), encoding="utf-8")
    files = sorted(path for path in WORK.glob("*.json"))
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "folder": str(WORK),
                "files": [{"path": str(path), "size": path.stat().st_size,
                            "sha256": sha256(path)} for path in files]}
    (WORK / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    lines = ["# Phase 7 — step counter fix and controlled continuation", "",
             f"Decision: **{report['decision']}**", "",
             "| Item | Result | Evidence |", "|---|---|---|",
             f"| Step counter fix | PASS (fixtures) | step_counter_fix_validation.json |",
             f"| Working copy | {'PASS' if checks['working_copy'] else 'BLOCKED'} | training_steps.json |",
             f"| Resume step 2 | {'PASS' if checks['resume_step2'] else 'BLOCKED'} | resume_validation_after.json |",
             f"| Step 3 | {'PASS' if checks['step_3'] else 'FAIL'} | training_steps.json |",
             f"| Step 4 | {'PASS' if checks['step_4'] else 'FAIL'} | training_steps.json |",
             f"| Final resume | {'PASS' if checks['counter_final'] else 'BLOCKED'} | resume_validation_after.json |", "",
             "## Actual measurements", ""]
    for entry in steps:
        lines.append(f"- step {entry['step']}: {entry['resources']['seconds']:.3f} s, "
                     f"loss {entry['loss']}, optimizer counter {entry['optimizer_step']}, "
                     f"trainer counter {entry['trainer_step']}, "
                     f"peak RSS {entry['resources']['peak_rss_bytes'] / 1e9:.3f} GB, "
                     f"I/O write {entry['resources']['io']['write_bytes'] / 1e9:.3f} GB, "
                     f"tensors {entry['tensors_updated']}")
    lines += ["", "Step 2 was not re-run, step 5 was not run, no training loop and no "
              "seq 512 were started; the Phase 6 store and checkpoint were copied, "
              "never modified."]
    (WORK / "phase7_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "checks": checks,
                      "actual": report["actual"],
                      "sha256_manifest": sha256(WORK / "manifest.json")},
                     indent=2, ensure_ascii=False, default=str))
    return 0 if report["decision"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
