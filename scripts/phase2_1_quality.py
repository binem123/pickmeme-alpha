"""Phase 2.1, second half: quality, duplicates, leakage, distributions, approved set."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
OUT = REPO / "artifacts" / "phase2_1_dataset_provenance"
APPROVED = OUT / "approved"
GENERATOR = {"synthetic": "scripts/make_synthetic_data.py",
             "synthetic_clean": "scripts/cleanup_dataset.py",
             "remediated": "scripts/remediate_dataset.py",
             "expansion_v1": "scripts/expand_v1.py",
             "seed": "scripts/make_synthetic_data.py"}
SOURCES = {
    "synthetic": ["data/synthetic/sft_train.jsonl", "data/synthetic/eval_dev.jsonl"],
    "synthetic_clean": ["data/synthetic_clean/sft_train.jsonl",
                        "data/synthetic_clean/eval_dev.jsonl"],
    "remediated": ["data/remediated/train.jsonl", "data/remediated/dev.jsonl",
                   "data/remediated/eval.jsonl"],
    "expansion_v1": ["data/expansion/v1/train.jsonl", "data/expansion/v1/dev.jsonl",
                     "data/expansion/v1/eval.jsonl"],
    "seed": ["data/seed/sft_sample.jsonl", "data/seed/eval_sample.jsonl"],
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text)).lower()).strip()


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
    return "vi" if any(ord(character) > 0x1E00 for character in text) else "en"


def task_of(record: dict) -> str:
    for key in ("kind", "task", "category", "suite", "family"):
        if record.get(key):
            return str(record[key])
    return "unknown"


def read_rows(relative: str) -> list[dict]:
    path = REPO / relative
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def signature(text: str) -> str:
    words = sorted(re.findall(r"[\w\u00C0-\u1EF9]+", normalise(text)))
    return "|".join(words[:12]) + "#" + str(len(words))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    APPROVED.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    rows: dict[str, list[dict]] = {}
    for source, paths in SOURCES.items():
        collected = []
        for relative in paths:
            for record in read_rows(relative):
                record["__source"] = source
                record["__file"] = relative
                collected.append(record)
        rows[source] = collected
    print(json.dumps({source: len(value) for source, value in rows.items()}), flush=True)

    # ---- distributions ----------------------------------------------------
    languages, tasks, lengths = {}, {}, {}
    for source, collected in rows.items():
        languages[source] = dict(Counter(language_of(record) for record in collected))
        tasks[source] = dict(Counter(task_of(record) for record in collected))
        values = sorted(len(answer_of(record)) for record in collected)
        lengths[source] = {
            "min": values[0] if values else None,
            "median": values[len(values) // 2] if values else None,
            "max": values[-1] if values else None,
            "empty_answers": sum(1 for record in collected if not answer_of(record).strip()),
            "empty_prompts": sum(1 for record in collected if not prompt_of(record).strip()),
            "non_ascii_records": sum(1 for record in collected
                                          if any(ord(c) > 127 for c in
                                                 prompt_of(record) + answer_of(record))),
            "vietnamese_diacritics": sum(1 for record in collected
                                          if language_of(record) == "vi"),
        }
    language_report = {"when": stamp, "distribution": languages,
                       "tasks": tasks, "lengths": lengths,
                       "note": "language is read from the record when declared, otherwise "
                               "inferred from Vietnamese characters in the Unicode range"}
    (OUT / "language_distribution.json").write_text(
        json.dumps(language_report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")

    # ---- exact and near duplicates ----------------------------------------
    duplicate_report = {"when": stamp, "sources": {}, "cross_source_exact": []}
    for source, collected in rows.items():
        exact = Counter((prompt_of(record), answer_of(record)) for record in collected)
        prompts = Counter(normalise(prompt_of(record)) for record in collected)
        variants = defaultdict(set)
        for record in collected:
            variants[normalise(prompt_of(record))].add(normalise(answer_of(record)))
        conflicting = {prompt: len(values) for prompt, values in variants.items()
                       if len(values) > 1}
        buckets = defaultdict(list)
        for record in collected:
            buckets[signature(prompt_of(record))].append(record)
        near = []
        for bucket in buckets.values():
            if len(bucket) < 2:
                continue
            for index in range(min(len(bucket), 50)):
                for other in range(index + 1, min(len(bucket), 50)):
                    one = set(re.findall(r"\w+", normalise(prompt_of(bucket[index]))))
                    two = set(re.findall(r"\w+", normalise(prompt_of(bucket[other]))))
                    if not one or not two:
                        continue
                    score = len(one & two) / len(one | two)
                    if score >= 0.9:
                        near.append({"left": prompt_of(bucket[index])[:80],
                                     "right": prompt_of(bucket[other])[:80],
                                     "jaccard": round(score, 3)})
        duplicate_report["sources"][source] = {
            "records": len(collected),
            "exact_duplicate_records": sum(count - 1 for count in exact.values()
                                            if count > 1),
            "distinct_exact_pairs": sum(1 for count in exact.values() if count > 1),
            "prompt_duplicates": sum(count - 1 for count in prompts.values()
                                       if count > 1),
            "distinct_prompts": len(prompts),
            "prompts_with_conflicting_answers": len(conflicting),
            "variant_cap_examples": dict(list(conflicting.items())[:3]),
            "near_duplicate_pairs_jaccard_0_9": len(near),
            "near_duplicate_examples": near[:5],
        }
    seen = {}
    for source, collected in rows.items():
        for record in collected:
            key = (normalise(prompt_of(record)), normalise(answer_of(record)))
            if key in seen and seen[key] != source:
                duplicate_report["cross_source_exact"].append(
                    {"text": key[0][:80], "sources": [seen[key], source]})
            else:
                seen[key] = source
    (OUT / "duplicate_report.json").write_text(
        json.dumps(duplicate_report, indent=2, ensure_ascii=False, default=str)[:200000],
        encoding="utf-8")
    print("duplicates done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
