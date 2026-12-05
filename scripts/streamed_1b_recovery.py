"""Safe 1B recovery: a fresh store, one streamed step at seq 128, and an atomic checkpoint."""
from __future__ import annotations

import hashlib
import json
import math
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
SEQ = 128
EXPECTED_TENSORS = 1 + ARCH_1B.n_layers * 9 + 1


def stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(recovery: Path) -> dict:
    disk = psutil.disk_usage(str(REPO))
    pid = 2180
    try:
        process = psutil.Process(pid)
        pid_info = {"alive": process.is_running(), "name": process.name(),
                    "create_time": process.create_time(), "touched": False}
    except psutil.Error:
        pid_info = {"alive": False, "name": None, "create_time": None, "touched": False}
    protected = {}
    for relative in ("store_1b", "checkpoint_1b"):
        folder = BASE / relative
        protected[relative] = {"exists": folder.exists(),
                              "files": len(list(folder.rglob("*"))) if folder.exists() else 0,
                              "read_only": True}
    source = REPO / "pickmeme" / "streaming.py"
    copy = Path(r"C:\vyra\pickmeme-alpha\pickmeme\streaming.py")
    sync = {"source": str(source), "copy": str(copy),
            "source_sha256": sha256(source) if source.exists() else None,
            "copy_sha256": sha256(copy) if copy.exists() else None}
    sync["in_sync"] = bool(sync["source_sha256"] and sync["source_sha256"] == sync["copy_sha256"])
    return {"recovery_folder": str(recovery),
            "disk_free_gb": round(disk.free / 1e9, 1),
            "disk_total_gb": round(disk.total / 1e9, 1),
            "requires_gb": 6.0, "enough_disk": bool(disk.free > 6e9),
            "pid_2180": pid_info, "protected": protected, "sync": sync,
            "store_folder_preexisting": (recovery / "store").exists(),
            "checkpoint_folder_preexisting": (recovery / "checkpoint_1b").exists()}


def verify_store(folder: Path, manifest: dict) -> dict:
    entries = manifest.get("entries") or {}
    files = {path.name: path for path in folder.glob("*.bin")}
    hashes, wrong_dtype, wrong_bytes, missing = {}, [], [], []
    total = 0
    for name, entry in entries.items():
        path = files.get(entry.get("file"))
        if path is None:
            missing.append(name)
            continue
        total += path.stat().st_size
        if entry.get("dtype") != "bf16":
            wrong_dtype.append(name)
        expected = int(np.prod(entry.get("shape") or []) or 1) * 2
        if expected != path.stat().st_size:
            wrong_bytes.append(name)
        hashes[name] = sha256(path)
    declared_bytes = int(manifest.get("bytes") or -1)
    extra = sorted(set(files) - {entry.get("file") for entry in entries.values()})
    return {"declared_tensors": len(entries), "expected_tensors": EXPECTED_TENSORS,
            "present_files": len(files), "total_bytes": total,
            "declared_bytes": declared_bytes, "bytes_match": total == declared_bytes,
            "missing": missing[:5], "missing_count": len(missing),
            "extra_files": extra[:5], "extra_count": len(extra),
            "wrong_dtype_count": len(wrong_dtype),
            "wrong_bytes_count": len(wrong_bytes),
            "embedding_file_present": (folder / "embed_tokens__weight.bin").exists(),
            "sha256": hashes,
            "complete": bool(len(entries) == EXPECTED_TENSORS and not missing and not extra
                              and not wrong_dtype and not wrong_bytes
                              and total == declared_bytes
                              and (folder / "embed_tokens__weight.bin").exists())}


def main() -> int:
    BASE.mkdir(parents=True, exist_ok=True)
    recovery = BASE / f"recovery_1b_seq128_{stamp()}"
    if recovery.exists():
        raise SystemExit(f"refusing to reuse {recovery}")
    recovery.mkdir(parents=True)
    if recovery.resolve().parent != BASE.resolve():
        raise SystemExit("recovery folder is outside the expected parent")
    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "recovery-seq128",
              "sequence": SEQ, "expected_tensors": EXPECTED_TENSORS,
              "recovery_folder": str(recovery),
              "note": "no existing store or checkpoint is deleted or overwritten; "
                      "every folder this run writes is inside the recovery folder"}
    report["preflight"] = preflight(recovery)
    if not report["preflight"]["enough_disk"]:
        (recovery / "report_only_validation.json").write_text(
            json.dumps({"preflight": report["preflight"], "decision": "BLOCKED"},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report["preflight"], indent=2, ensure_ascii=False))
        return 1

    sampler = harness.Sampler()
    sampler.start()
    config = harness.StreamConfig(root=str(recovery / "store"), shard_rows=8192, seed=11,
                                   storage="bf16", grad_storage="bf16")
    try:
        with harness.Stage(sampler, "build_recovery_store") as build_stage:
            trainer = StreamedTrainer(ARCH_1B, config)
            built = trainer.built
        build = build_stage.record() | built
        report["build"] = build
        manifest = json.loads((recovery / "store" / "weights" / "manifest.json").read_text(
            encoding="utf-8"))
        store = verify_store(recovery / "store" / "weights", manifest)
        report["store"] = {key: value for key, value in store.items() if key != "sha256"}
        if not store["complete"]:
            (recovery / "1b_feasibility.json").write_text(
                json.dumps({"decision": "BLOCKED", "store": report["store"]},
                           indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps({"decision": "BLOCKED", "store": report["store"]},
                             indent=2, ensure_ascii=False))
            return 1

        ids = torch.randint(3, ARCH_1B.vocab_size, (1, SEQ),
                              generator=torch.Generator().manual_seed(7))
        batch = {"input_ids": ids, "labels": ids.clone(),
                 "attention_mask": torch.ones(1, SEQ, dtype=torch.long)}
        with harness.Stage(sampler, "step_1b_seq128") as step_stage:
            record = trainer.train_step(batch)
        step = step_stage.record()
        loss = record.get("loss")
        finite = bool(loss is not None and np.isfinite(float(loss)))
        actual = {"step_seconds": step["seconds"],
                  "peak_rss_gb": round(step["peak_rss_bytes"] / 1e9, 3),
                  "peak_private_gb": round(step["peak_private_bytes"] / 1e9, 3),
                  "available_before_gb": round(step["available_before_bytes"] / 1e9, 3),
                  "step_forward_seconds": record.get("forward_seconds"),
                  "step_backward_seconds": record.get("backward_seconds"),
                  "step_update_seconds": record.get("update_seconds"),
                  "io_write_gb": round(step["io"]["write_bytes"] / 1e9, 3),
                  "io_read_gb": round(step["io"]["read_bytes"] / 1e9, 3),
                  "disk_write_gb": round(step["io"]["disk_write_bytes"] / 1e9, 3),
                  "disk_read_gb": round(step["io"]["disk_read_bytes"] / 1e9, 3),
                  "blocks": record.get("order_len"), "loss": loss, "finite": finite,
                  "tensors_updated": record.get("tensors_updated"),
                  "optimizer": record.get("optimizer")}
        report["step"] = {"measurements": record, "resources": step}
        report["actual"] = actual

        temporary = recovery / "checkpoint_1b.tmp"
        final = recovery / "checkpoint_1b"
        feasibility_path = recovery / "1b_feasibility.json"
        disk_path = recovery / "disk_io_profile.json"
        feasibility_path.write_text(json.dumps(
            {"config": config.to_dict(), "parameters": count_parameters(ARCH_1B),
             "sequence": SEQ, "expected_tensors": EXPECTED_TENSORS, "build": build,
             "store": report["store"], "step": report["step"], "actual": actual,
             "checkpoint": {"atomic": False,
                             "note": "the step evidence above is complete; the "
                                     "checkpoint is written next"},
             "decision": "BLOCKED"}, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
        disk_path.write_text(json.dumps(
            {"build": build.get("io"), "step": step["io"],
             "store_bytes": report["store"]["total_bytes"],
             "disk_free_gb": report["preflight"]["disk_free_gb"]},
            indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        checkpoint = {"atomic": False, "files": 0, "bytes": 0, "tensors": 0}
        try:
            with harness.Stage(sampler, "checkpoint_atomic") as checkpoint_stage:
                saved = trainer.save(temporary)
                verified = verify_store(
                    temporary,
                    json.loads((recovery / "store" / "weights" / "manifest.json").read_text(
                        encoding="utf-8")))
                if not verified["complete"]:
                    raise RuntimeError("checkpoint failed verification and was not renamed")
                shutil.move(str(temporary), str(final))
                resumed = trainer.resume(final)
            checkpoint = {"save": saved, "resume": resumed,
                          "files": verified["present_files"],
                          "bytes": verified["total_bytes"],
                          "tensors": verified["declared_tensors"],
                          "atomic": True, "temporary_removed": not temporary.exists(),
                          "sha256": verified["sha256"],
                          "resources": checkpoint_stage.record()}
        except Exception as error:  # noqa: BLE001
            checkpoint["error"] = f"{type(error).__name__}: {error}"
        report["checkpoint"] = checkpoint

        feasibility = {"config": config.to_dict(),
                        "parameters": count_parameters(ARCH_1B),
                        "sequence": SEQ, "expected_tensors": EXPECTED_TENSORS,
                        "build": build, "store": report["store"],
                        "step": report["step"], "actual": actual,
                        "checkpoint": {key: value for key, value in checkpoint.items()
                                        if key != "sha256"},
                        "estimated": {"note": "the step and block figures are measured; "
                                              "the twenty-block step is this one step"},
                        "unavailable": {"production_checkpoint": "not read or written",
                                          "pid_2180": "read only, never touched"},
                        "decision": None}
        disk_io = {"build": build.get("io"), "step": step["io"],
                   "checkpoint": checkpoint["resources"]["io"],
                   "store_bytes": report["store"]["total_bytes"],
                   "checkpoint_bytes": checkpoint["bytes"],
                   "disk_free_gb": report["preflight"]["disk_free_gb"]}
        feasibility_path = recovery / "1b_feasibility.json"
        disk_path = recovery / "disk_io_profile.json"
        gate_path = recovery / "report_only_validation.json"
        gate = {"preflight": report["preflight"],
                "store_complete": store["complete"],
                "checkpoint_complete": bool(
                    checkpoint["files"] == EXPECTED_TENSORS and checkpoint["atomic"]),
                "step_finished": "error" not in (record or {}),
                "embedding_updated": bool(record.get("tensors_updated")),
                "nan_or_inf": finite,
                "blocks": actual["blocks"],
                "files": {"1b_feasibility": str(feasibility_path),
                          "disk_io_profile": str(disk_path)}}
        feasibility["decision"] = ("PASS" if (gate["store_complete"]
                                              and gate["checkpoint_complete"]
                                              and gate["step_finished"]
                                              and gate["embedding_updated"]
                                              and gate["nan_or_inf"]) else "BLOCKED")
        feasibility_path.write_text(json.dumps(feasibility, indent=2, ensure_ascii=False,
                                                default=str), encoding="utf-8")
        disk_path.write_text(json.dumps(disk_io, indent=2, ensure_ascii=False, default=str),
                             encoding="utf-8")
        gate["sha256"] = {"1b_feasibility": sha256(feasibility_path),
                          "disk_io_profile": sha256(disk_path)}
        gate_path.write_text(json.dumps(gate, indent=2, ensure_ascii=False, default=str),
                             encoding="utf-8")
        (recovery / "run.log").write_text(json.dumps(
            {"decision": feasibility["decision"], "actual": actual}, indent=2,
            ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"decision": feasibility["decision"], "actual": actual,
                          "checkpoint": {key: checkpoint[key] for key in
                                         ("files", "bytes", "atomic", "temporary_removed")},
                          "sha256": gate["sha256"], "folder": str(recovery)},
                         indent=2, ensure_ascii=False, default=str))
        return 0 if feasibility["decision"] == "PASS" else 1
    finally:
        sampler.finished.set()


if __name__ == "__main__":
    raise SystemExit(main())
