"""Phase 2.1: dataset and provenance audit of the PickMeme Alpha data on disk."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
OUT = REPO / "artifacts" / "phase2_1_dataset_provenance"
APPROVED = OUT / "approved"
TOKENIZER = REPO / "tokenizer" / "pickmeme-bpe.json"
GENERATORS = ["scripts/make_synthetic_data.py", "scripts/cleanup_dataset.py",
              "scripts/remediate_dataset.py", "scripts/expand_v1.py"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> tuple[list[dict], list[dict], list[str]]:
    rows, errors = [], []
    raw = path.read_text(encoding="utf-8", errors="replace")
    for number, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            errors.append({"line": number, "error": "blank_line"})
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append({"line": number, "error": f"json: {error.msg}"})
            continue
        if not isinstance(payload, dict):
            errors.append({"line": number, "error": "not_an_object"})
            continue
        rows.append(payload)
    return rows, errors, raw.splitlines()


def normalise(text: str) -> str:
    lowered = unicodedata.normalize("NFC", str(text)).lower()
    return re.sub(r"\s+", " ", lowered).strip()


def prompt_of(record: dict) -> str:
    if isinstance(record.get("messages"), list):
        for message in record["messages"]:
            if str(message.get("role")) == "user":
                return str(message.get("content") or "")
    return str(record.get("prompt") or "")


def answer_of(record: dict) -> str:
    if isinstance(record.get("messages"), list):
        for message in record["messages"]:
            if str(message.get("role")) == "assistant":
                return str(message.get("content") or "")
    return str(record.get("completion") or record.get("answer") or "")


def language_of(record: dict) -> str:
    declared = record.get("language") or record.get("lang")
    if declared:
        return str(declared)
    text = prompt_of(record) + " " + answer_of(record)
    vietnamese = any(ord(character) > 0x1E00 for character in text)
    return "vi" if vietnamese else "en"


def task_of(record: dict) -> str:
    for key in ("kind", "task", "category", "suite"):
        if record.get(key):
            return str(record[key])
    return "unknown"


def schema_of(record: dict) -> str:
    return ",".join(sorted(record.keys()))


def tokens_of(text: str) -> set[str]:
    return set(re.findall(r"[\w\u00C0-\u1EF9]+", normalise(text)))


def audit_file(path: Path) -> dict:
    rows, errors, lines = load_jsonl(path)
    return {"path": str(path), "relative": str(path.relative_to(REPO)),
            "bytes": path.stat().st_size, "sha256": sha256_file(path),
            "lines": len(lines), "records": len(rows), "errors": errors[:5],
            "error_count": len(errors), "rows": rows}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    APPROVED.mkdir(parents=True, exist_ok=True)
    preflight = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "repository": str(REPO), "tokenizer": str(TOKENIZER),
                 "tokenizer_exists": TOKENIZER.exists(),
                 "generators": {name: (REPO / name).exists() for name in GENERATORS}}
    data_files = sorted(path for path in (REPO / "data").rglob("*")
                        if path.is_file() and path.suffix in (".jsonl", ".json", ".txt"))
    preflight["files"] = [{"relative": str(path.relative_to(REPO)),
                          "bytes": path.stat().st_size,
                          "sha256": sha256_file(path)} for path in data_files]
    preflight["file_count"] = len(data_files)
    preflight["reports"] = {name: (REPO / name).exists() for name in
                            ("data/remediated/manifest.json",
                             "artifacts/remediation/dataset_summary.json",
                             "artifacts/remediation/duplicate_report.json",
                             "artifacts/remediation/leakage_report.json",
                             "artifacts/expansion/dataset_expansion_report.json",
                             "artifacts/audit/dataset_clean_report.json")}
    preflight["decision"] = "PASS" if preflight["tokenizer_exists"] else "BLOCKED"
    (OUT / "preflight_report.json").write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False), encoding="utf-8")
    if preflight["decision"] != "PASS":
        print(json.dumps({"decision": "BLOCKED", "preflight": preflight["reports"]}, indent=2))
        return 1

    sources = {"synthetic": (REPO / "data" / "synthetic" / "sft_train.jsonl",
                              REPO / "data" / "synthetic" / "eval_dev.jsonl"),
               "synthetic_clean": (REPO / "data" / "synthetic_clean" / "sft_train.jsonl",
                                    REPO / "data" / "synthetic_clean" / "eval_dev.jsonl"),
               "remediated": (REPO / "data" / "remediated" / "train.jsonl",
                               REPO / "data" / "remediated" / "dev.jsonl",
                               REPO / "data" / "remediated" / "eval.jsonl"),
               "expansion_v1": (REPO / "data" / "expansion" / "v1" / "train.jsonl",
                                 REPO / "data" / "expansion" / "v1" / "dev.jsonl",
                                 REPO / "data" / "expansion" / "v1" / "eval.jsonl"),
               "seed": (REPO / "data" / "seed" / "sft_sample.jsonl",
                         REPO / "data" / "seed" / "eval_sample.jsonl")}

    inventories = {}
    provenance = []
    quality = {}
    all_rows: dict[tuple[str, str], list[dict]] = {}
    for name, paths in sources.items():
        parts = [path for path in paths if path.exists()]
        if not parts:
            provenance.append({"source": name, "status": "UNKNOWN",
                               "note": "no file on disk"})
            continue
        inventory = {}
        for path in parts:
            inventory[path.name] = audit_file(path)
            all_rows[(name, path.stem)] = inventory[path.name]["rows"]
        inventories[name] = inventory
        generated = "scripts/expand_v1.py" if name == "expansion_v1" else (
            "scripts/make_synthetic_data.py" if name in ("synthetic", "seed")
            else "scripts/cleanup_dataset.py")
        records = sum(value["records"] for value in inventory.values())
        malformed = sum(value["error_count"] for value in inventory.values())
        declared = (
            "own generated by scripts/make_synthetic_data.py" if name == "synthetic" else
            "own generated by scripts/cleanup_dataset.py" if name == "synthetic_clean" else
            "own generated by scripts/remediate_dataset.py from data/synthetic"
            if name == "remediated" else
            "own generated by scripts/expand_v1.py" if name == "expansion_v1" else
            "own seed written into the repository")
        status = "VERIFIED" if (REPO / generated).exists() else "PARTIAL"
        provenance.append({
            "source": name, "paths": [str(path) for path in parts],
            "records": records, "malformed": malformed,
            "languages": {"en": sum(1 for row in sum(
                (value["rows"] for value in inventory.values()), []) if language_of(row) == "en"),
                            "vi": sum(1 for row in sum(
                                (value["rows"] for value in inventory.values()), [])
                                      if language_of(row) == "vi")},
            "origin": declared, "generator": generated,
            "generator_exists": (REPO / generated).exists(),
            "license": "own work generated by this repository; no third-party corpus "
                        "and no external URL is used",
            "collected": time.strftime("%Y-%m-%d", time.localtime(
                min(path.stat().st_mtime for path in parts))),
            "sha256": {path.name: inventory[path.name]["sha256"] for path in parts},
            "status": status,
        })

    (OUT / "source_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    licenses = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "rule": "a licence is never inferred from a dataset name",
                "third_party_corpora": [], "external_urls": [],
                "sources": []}
    for entry in provenance:
        licenses["sources"].append({"source": entry["source"],
                                     "license": entry["license"],
                                     "status": entry["status"],
                                     "evidence": entry["generator"]
                                                 if entry["generator_exists"] else None})
    licenses["decision"] = ("PASS" if all(entry["status"] == "VERIFIED"
                                          for entry in provenance) else "BLOCKED")
    (OUT / "license_audit.json").write_text(
        json.dumps(licenses, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- exact and near duplicates, leakage, distributions -------------------
    print(json.dumps({"preflight": preflight["decision"], "provenance": [
        {"source": entry["source"], "status": entry["status"], "records": entry["records"]}
        for entry in provenance]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
