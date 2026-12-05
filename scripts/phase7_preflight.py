"""Phase 7 preflight: is the Phase 6 checkpoint resumable, with its optimizer state?"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import psutil  # noqa: E402
import torch  # noqa: E402

from pickmeme import ARCH_1B  # noqa: E402
from pickmeme.memory_opt import BlockStreamingAdamW  # noqa: E402

BASE = REPO / "artifacts" / "streamed_1b_training"
PHASE6 = BASE / "recovery_1b_seq128_20261205_072601"
PHASE7 = BASE / "phase7_multistep_validation"
EXPECTED_TENSORS = 1 + ARCH_1B.n_layers * 9 + 1
EXPECTED_BYTES = 2072154112


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight() -> dict:
    PHASE7.mkdir(parents=True, exist_ok=True)
    report = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "phase": "phase7-preflight", "phase6": str(PHASE6), "phase7": str(PHASE7)}
    report["phase6_exists"] = PHASE6.exists()
    if not report["phase6_exists"]:
        report["decision"] = "BLOCKED"
        return report
    checkpoint = PHASE6 / "checkpoint_1b"
    store_state = PHASE6 / "store" / "state"
    store_weights = PHASE6 / "store" / "weights"
    manifest_path = checkpoint / "manifest.json"
    report["checkpoint_manifest_exists"] = manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    files = sorted(checkpoint.glob("*.bin"))
    hashes = {path.name: sha256(path) for path in files}
    total = sum(path.stat().st_size for path in files)
    report["checkpoint"] = {
        "files": len(files), "expected_files": EXPECTED_TENSORS,
        "bytes": total, "expected_bytes": EXPECTED_BYTES,
        "bytes_match": total == EXPECTED_BYTES,
        "manifest_tensors": manifest.get("tensors"),
        "weights_tensors": (manifest.get("weights") or {}).get("tensors"),
        "weights_bytes": (manifest.get("weights") or {}).get("bytes"),
        "step": manifest.get("step"),
        "moments_entries": len(manifest.get("moments") or {}),
        "embedding_file_present": (checkpoint / "embed_tokens__weight.bin").exists(),
        "sha256": hashes,
    }
    report["checkpoint"]["ok"] = bool(
        len(files) == EXPECTED_TENSORS and total == EXPECTED_BYTES
        and report["checkpoint"]["embedding_file_present"])

    weights_files = {path.name: path for path in store_weights.glob("*.bin")} if store_weights.exists() else {}
    matched = sum(1 for name, digest in hashes.items()
                  if name in weights_files and sha256(weights_files[name]) == digest)
    report["weights_match_checkpoint"] = {
        "checkpoint_files": len(hashes), "store_files": len(weights_files),
        "matched_sha256": matched, "all_match": matched == len(hashes) and len(hashes) == len(weights_files)}

    state_dirs = sorted(path for path in store_state.glob("*")) if store_state.exists() else []
    states = {}
    for folder in state_dirs:
        meta = folder / "meta.json"
        m_files = sorted(folder.glob("m_*.bin"))
        v_files = sorted(folder.glob("v_*.bin"))
        states[folder.name] = {
            "meta": json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else None,
            "m_files": len(m_files), "v_files": len(v_files),
        }
    report["optimizer_state"] = {
        "state_dirs": len(state_dirs), "expected_state_dirs": ARCH_1B.n_layers + 8,
        "per_folder": states,
    }
    report["optimizer_state"]["ok"] = bool(len(state_dirs) == ARCH_1B.n_layers + 8)

    reports = {}
    weights_manifest = json.loads((store_weights / "manifest.json").read_text(
        encoding="utf-8")) if (store_weights / "manifest.json").exists() else {}
    block_tensors = [(name, entry) for name, entry in
                     (weights_manifest.get("entries") or {}).items()
                     if name.startswith("blocks.0.")]
    if state_dirs and block_tensors:
        for folder in state_dirs[:1]:
            try:
                parameters = [torch.zeros(*entry.get("shape"), dtype=torch.float32)
                              for _, entry in block_tensors]
                optimizer = BlockStreamingAdamW(parameters, moment_dtype="bf16",
                                                  state_dir=folder)
                reports[folder.name] = {"step_count": optimizer.step_count,
                                          "meta_matches": optimizer.step_count == int(
                                              (states[folder.name]["meta"] or {}).get("step", -1))}
            except Exception as error:  # noqa: BLE001
                reports[folder.name] = {"error": f"{type(error).__name__}: {error}"}
    report["optimizer_resume_probe"] = reports

    disk = psutil.disk_usage(str(REPO))
    report["resources"] = {
        "disk_free_gb": round(disk.free / 1e9, 1),
        "requires_gb": 8.0, "enough_disk": bool(disk.free > 8e9),
        "ram_available_gb": round(psutil.virtual_memory().available / 1e9, 3),
    }
    pid = 2180
    try:
        process = psutil.Process(pid)
        report["pid_2180"] = {"alive": process.is_running(), "touched": False}
    except psutil.Error:
        report["pid_2180"] = {"alive": False, "touched": False}
    source = REPO / "pickmeme" / "streaming.py"
    copy = Path(r"C:\vyra\pickmeme-alpha\pickmeme\streaming.py")
    report["sync"] = {"source": sha256(source) if source.exists() else None,
                       "copy": sha256(copy) if copy.exists() else None}
    report["sync"]["in_sync"] = bool(report["sync"]["source"]
                                       and report["sync"]["source"] == report["sync"]["copy"])
    dataset = REPO / "data" / "synthetic" / "sft_train.jsonl"
    tokenizer = REPO / "tokenizer" / "pickmeme-bpe.json"
    report["inputs"] = {"dataset": str(dataset), "dataset_exists": dataset.exists(),
                        "tokenizer": str(tokenizer), "tokenizer_exists": tokenizer.exists()}

    checks = {"checkpoint_ok": report["checkpoint"]["ok"],
              "weights_match_checkpoint": report["weights_match_checkpoint"]["all_match"],
              "optimizer_state_ok": report["optimizer_state"]["ok"],
              "optimizer_resume_probe": bool(reports) and all(
                  "error" not in value for value in reports.values()),
              "enough_disk": report["resources"]["enough_disk"],
              "source_copy_sync": report["sync"]["in_sync"],
              "inputs_present": report["inputs"]["dataset_exists"]
                                  and report["inputs"]["tokenizer_exists"]}
    report["checks"] = checks
    report["decision"] = "PASS" if all(checks.values()) else "BLOCKED"
    target = PHASE7 / "preflight_report.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str),
                      encoding="utf-8")
    print(json.dumps({"decision": report["decision"], "checks": checks,
                      "checkpoint": {key: report["checkpoint"][key] for key in
                                     ("files", "bytes", "step", "moments_entries")},
                      "weights_match": report["weights_match_checkpoint"],
                      "optimizer_state_dirs": report["optimizer_state"]["state_dirs"],
                      "resources": report["resources"],
                      "sha256": sha256(target)}, indent=2, ensure_ascii=False, default=str))
    return report


if __name__ == "__main__":
    raise SystemExit(0 if preflight()["decision"] == "PASS" else 1)
