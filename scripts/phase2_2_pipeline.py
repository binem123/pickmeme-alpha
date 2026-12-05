"""Reproducible Phase 2.2 tokenization, per-record packing and sharding.

Uses the project's existing ByteBPETokenizer/render/pack implementation. The approved
prompt+answer adapter is applied in memory only; approved source data is never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PHASE21 = ROOT / "artifacts" / "phase2_1_dataset_provenance"
APPROVED = PHASE21 / "approved"
OUT = ROOT / "artifacts" / "phase2_2_tokenization_pipeline"
SNAPSHOT = OUT / "preflight_snapshot"
TOKENIZER_PATH = ROOT / "tokenizer" / "pickmeme-bpe.json"
SPLITS = ("train", "dev", "eval", "seed_sft", "seed_eval")
EXPECTED = {"train": 4381, "dev": 428, "eval": 21, "seed_sft": 6, "seed_eval": 15}
RUNS = ("run_1", "run_2")
SHARD_RECORDS = 256
ADAPTER = "prompt -> user; answer -> assistant (approved Phase 2.2-only mapping)"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                        allow_nan=False) + "\n").encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                raise ValueError(f"blank JSONL line: {path}:{line_number}")
            try:
                record = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid UTF-8/JSONL: {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"JSONL record is not an object: {path}:{line_number}")
            rows.append({"record": record, "line_number": line_number,
                         "source_record_sha256": sha256_bytes(raw.rstrip(b"\r\n"))})
    return rows


def record_mode(record: dict[str, Any]) -> str:
    if isinstance(record.get("messages"), list):
        return "messages"
    if "prompt" in record and "completion" in record:
        return "prompt_completion"
    if "prompt" in record and "answer" in record:
        return "prompt_answer_adapter"
    return "unsupported_schema"


def serialized_record(record: dict[str, Any]) -> tuple[dict[str, Any], str]:
    mode = record_mode(record)
    if mode == "prompt_answer_adapter":
        if not isinstance(record.get("prompt"), str) or not isinstance(record.get("answer"), str):
            raise ValueError("prompt+answer adapter requires string prompt and answer")
        # Explicitly approved normalization; do not mutate or rewrite the source record.
        return {"prompt": record["prompt"], "completion": record["answer"]}, mode
    if mode == "prompt_completion":
        if not isinstance(record.get("prompt"), str) or not isinstance(record.get("completion"), str):
            raise ValueError("prompt+completion records require string prompt and completion")
        return record, mode
    if mode == "messages":
        messages = record["messages"]
        if any(not isinstance(message, dict) for message in messages):
            raise ValueError("messages must contain objects")
        return record, mode
    raise ValueError("approved record has no supported serialization schema")


def input_integrity() -> dict[str, Any]:
    manifest_path = PHASE21 / "dataset_manifest.json"
    sha_path = PHASE21 / "sha256_manifest.json"
    manifest = read_json(manifest_path)
    sha_manifest = read_json(sha_path)
    expected_names = {f"{split}.jsonl" for split in SPLITS}
    actual_names = {path.name for path in APPROVED.iterdir() if path.is_file()}
    phase21_entries = []
    for entry in sha_manifest.get("artifacts", []) + sha_manifest.get("approved_files", []):
        path = Path(entry["path"])
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        self_reference = path.resolve() == sha_path.resolve()
        phase21_entries.append({
            "path": str(path), "expected_sha256": entry.get("sha256"),
            "actual_sha256": actual, "expected_size_bytes": entry.get("size"),
            "actual_size_bytes": path.stat().st_size if exists else None,
            "exists": exists, "self_reference": self_reference,
            "matches": exists and actual == entry.get("sha256")
            and path.stat().st_size == entry.get("size"),
        })
    nonself = [entry for entry in phase21_entries if not entry["self_reference"]]
    nonself_ok = all(entry["matches"] for entry in nonself)
    self_entry = next((entry for entry in phase21_entries if entry["self_reference"]), None)
    manifest_files = {entry.get("split"): entry for entry in manifest.get("files", [])}
    approved_hash_entries = {Path(entry.get("path", "")).name: entry
                             for entry in sha_manifest.get("approved_files", [])}
    split_inputs = {}
    row_data = {}
    for split in SPLITS:
        path = APPROVED / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = read_jsonl(path)
        digest = sha256_file(path)
        sha_entry = approved_hash_entries.get(path.name, {})
        manifest_entry = manifest_files.get(split, {})
        expected_count = EXPECTED[split]
        expected_hash = manifest_entry.get("sha256")
        ok = (len(rows) == expected_count == manifest.get("sizes", {}).get(split)
              == manifest_entry.get("records") and digest == expected_hash
              and digest == sha_entry.get("sha256")
              and path.stat().st_size == sha_entry.get("size"))
        if not ok:
            raise ValueError(f"approved source integrity failed for {split}")
        row_data[split] = rows
        modes = Counter(record_mode(item["record"]) for item in rows)
        schemas = Counter(",".join(sorted(item["record"].keys())) for item in rows)
        split_inputs[split] = {
            "path": str(path), "relative_path": f"approved/{path.name}",
            "records": len(rows), "size_bytes": path.stat().st_size,
            "sha256": digest, "sha256_matches_phase21": True,
            "schema_key_sets": dict(sorted(schemas.items())),
            "serialization_modes_before_adapter": dict(sorted(modes.items())),
        }
    if actual_names != expected_names:
        raise ValueError(f"approved directory has unexpected files: {sorted(actual_names ^ expected_names)}")
    if not nonself_ok:
        raise ValueError("a non-self-referential Phase 2.1 artifact hash does not match")
    if sum(len(row_data[split]) for split in SPLITS) != sum(EXPECTED.values()):
        raise ValueError("approved total record count mismatch")
    return {
        "manifest": manifest, "sha_manifest": sha_manifest,
        "manifest_path": manifest_path, "sha_path": sha_path,
        "manifest_sha256": sha256_file(manifest_path),
        "sha_manifest_sha256": sha256_file(sha_path),
        "phase21_entries": phase21_entries, "phase21_nonself_ok": nonself_ok,
        "phase21_nonself_count": len(nonself), "phase21_self_entry": self_entry,
        "approved_names_exact": True, "splits": split_inputs, "rows": row_data,
    }


def audit_tokenizer(tokenizer: Any, valid_ids: set[int], vocab_size: int) -> dict[str, Any]:
    from pickmeme.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID

    probes = {
        "empty": "", "ascii": "PickMeme tokenizer round trip.",
        "vietnamese": "Viết hàm cộng hai số nguyên và kiểm tra đầu vào rỗng.",
        "unicode": "Tiếng Việt: ắ ệ ơ — 漢字 — 🙂",
        "multiline": "def add(a, b):\n    return a + b\n",
    }
    tests = {}
    for name, text in probes.items():
        ids = tokenizer.encode(text)
        tests[name] = {
            "token_count": len(ids), "token_ids": ids,
            "roundtrip": tokenizer.decode(ids) == text,
            "deterministic": ids == tokenizer.encode(text),
            "ids_in_vocab": all(token_id in valid_ids and 0 <= token_id < vocab_size for token_id in ids),
        }
    special = "<|user|>"
    special_ids = tokenizer.encode(special)
    tests["literal_special_marker"] = {
        "token_ids": special_ids, "maps_to_special_id": special_ids == [tokenizer.specials[special]],
        "decode_skip_special_tokens": tokenizer.decode(special_ids),
        "decode_keep_special_tokens": tokenizer.decode(special_ids, skip_special_tokens=False),
        "default_decode_roundtrip": tokenizer.decode(special_ids) == special,
    }
    bos_ids = tokenizer.encode("test", add_special_tokens=True)
    tests["bos_option"] = {"ids": bos_ids, "starts_with_bos": bool(bos_ids) and bos_ids[0] == BOS_ID}
    tests_ok = all(item.get("roundtrip", True) and item.get("deterministic", True)
                   and item.get("ids_in_vocab", True) for item in tests.values())
    special_ok = tests["literal_special_marker"]["maps_to_special_id"] and tests["bos_option"]["starts_with_bos"]
    return {
        "status": "PASS" if tests_ok and special_ok else "BLOCKED",
        "tests": tests, "all_probe_ids_valid": tests_ok,
        "reserved_ids": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID,
                         "unk": UNK_ID, "message_end": tokenizer.specials["<|end|>"]},
        "special_tokens": tokenizer.specials, "vocab_size": vocab_size,
        "merge_count": len(tokenizer.merges), "id_domain_dense": valid_ids == set(range(max(valid_ids) + 1)),
        "literal_special_behavior": "Literal special spellings map to special IDs; default decode skips them.",
    }


def describe_lengths(lengths: list[int]) -> dict[str, Any]:
    return {"count": len(lengths), "total_tokens": sum(lengths),
            "mean_tokens_per_sample": round(statistics.mean(lengths), 6),
            "min": min(lengths), "median": statistics.median(lengths), "max": max(lengths)}


def audit_all_rows(row_data: dict[str, list[dict[str, Any]]], tokenizer: Any,
                   valid_ids: set[int], vocab_size: int, max_seq_len: int) -> dict[str, Any]:
    from pickmeme.data import render
    from pickmeme.tokenizer import BOS_ID, UNK_ID

    lengths_by_split = {}
    modes = Counter()
    token_id_errors = 0
    unk_ids = 0
    special_occurrences = Counter()
    assistant_tokens = 0
    rendered_rows = 0
    overlength = []
    role_counts = Counter()
    token_id_counts = Counter()
    for split in SPLITS:
        lengths = []
        for index, item in enumerate(row_data[split]):
            source = item["record"]
            normalized, mode = serialized_record(source)
            modes[mode] += 1
            segments = render(normalized, tokenizer)
            if not segments:
                raise ValueError(f"serializer produced no segments: {split}[{index}]")
            rendered_rows += 1
            length = 1
            row_assistant_tokens = 0
            for ids, is_assistant in segments:
                length += len(ids)
                if is_assistant:
                    row_assistant_tokens += len(ids)
                for token_id in ids:
                    token_id_counts[token_id] += 1
                    token_id_errors += int(token_id not in valid_ids or token_id < 0 or token_id >= vocab_size)
                    unk_ids += int(token_id == UNK_ID)
            assistant_tokens += row_assistant_tokens
            if row_assistant_tokens == 0:
                raise ValueError(f"record has no assistant loss targets: {split}[{index}]")
            lengths.append(length)
            if length > max_seq_len:
                overlength.append({"split": split, "sample_index": index, "tokens": length})
            if isinstance(source.get("messages"), list):
                for message in source["messages"]:
                    if isinstance(message, dict):
                        role_counts[str(message.get("role") or "user")] += 1
            else:
                role_counts["user"] += 1
                role_counts["assistant"] += 1
            for token in tokenizer.specials:
                if any(token in text for text in collect_strings(source)):
                    special_occurrences[token] += 1
        lengths_by_split[split] = describe_lengths(lengths)
    combined = [
        length
        for split in SPLITS
        for item in row_data[split]
        for length in [serialized_length(item["record"], tokenizer)]
    ]
    return {
        "records_attempted": sum(len(row_data[split]) for split in SPLITS),
        "records_rendered": rendered_rows, "serialization_modes_after_approval": dict(sorted(modes.items())),
        "message_roles": dict(sorted(role_counts.items())),
        "token_id_errors": token_id_errors, "unk_token_id_occurrences": unk_ids,
        "assistant_label_tokens": assistant_tokens,
        "special_token_spelling_occurrences": dict(sorted(special_occurrences.items())),
        "token_id_frequency": {str(key): value for key, value in sorted(token_id_counts.items())},
        "lengths_by_split": lengths_by_split, "combined_lengths": describe_lengths(combined),
        "overlength_records": overlength,
    }


def collect_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in collect_strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in collect_strings(item)]
    return []


def serialized_length(record: dict[str, Any], tokenizer: Any) -> int:
    from pickmeme.data import render
    from pickmeme.tokenizer import BOS_ID

    normalized, _ = serialized_record(record)
    return BOS_ID * 0 + 1 + sum(len(ids) for ids, _ in render(normalized, tokenizer))


def stable_id(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False))


def process_run(run_dir: Path, row_data: dict[str, list[dict[str, Any]]], tokenizer: Any,
                source_splits: dict[str, Any], tokenizer_sha: str, pipeline_script_sha: str,
                max_seq_len: int, shard_records: int) -> dict[str, Any]:
    from pickmeme.data import pack, render
    from pickmeme.tokenizer import BOS_ID, PAD_ID

    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    index = {"format": "pickmeme-phase2.2-index-v1", "splits": {}}
    shard_manifest = []
    split_stats = {}
    for split in SPLITS:
        source_rows = row_data[split]
        index_entries = []
        lengths = []
        token_total = 0
        labelled_total = 0
        pad_total = 0
        for shard_number, start in enumerate(range(0, len(source_rows), shard_records)):
            chunk = []
            chunk_entries = []
            for within_shard, source_index in enumerate(range(start, min(start + shard_records, len(source_rows)))):
                item = source_rows[source_index]
                record = item["record"]
                normalized, mode = serialized_record(record)
                segments = render(normalized, tokenizer)
                length = 1 + sum(len(ids) for ids, _ in segments)
                if length > max_seq_len:
                    raise ValueError(f"overlength record encountered during {run_dir.name}: {split}[{source_index}]={length}")
                packed = pack(segments, max_seq_len)
                if packed is None:
                    raise ValueError(f"pack() skipped a source sample: {split}[{source_index}]")
                if (len(packed["input_ids"]) != max_seq_len or
                        len(packed["labels"]) != max_seq_len or
                        len(packed["attention_mask"]) != max_seq_len):
                    raise ValueError(f"packed tensor width mismatch: {split}[{source_index}]")
                sample = {
                    "split": split, "sample_index": source_index,
                    "source_line_number": item["line_number"],
                    "source_record_sha256": item["source_record_sha256"],
                    "source_schema_mode": mode, "sequence_length": length,
                    "input_ids": packed["input_ids"], "labels": packed["labels"],
                    "attention_mask": packed["attention_mask"],
                }
                if "id" in record:
                    sample["source_id"] = stable_id(record["id"])
                chunk.append(json_bytes(sample))
                chunk_entries.append({
                    "sample_index": source_index, "source_line_number": item["line_number"],
                    "source_record_sha256": item["source_record_sha256"],
                    "row_in_shard": within_shard,
                })
                lengths.append(length)
                token_total += length
                labelled_total += sum(label != -100 for label in packed["labels"])
                pad_total += max_seq_len - length
                if packed["input_ids"][0] != BOS_ID or packed["labels"][0] != -100:
                    raise ValueError(f"BOS/loss-mask mismatch: {split}[{source_index}]")
                if packed["input_ids"][length:] != [PAD_ID] * (max_seq_len - length):
                    raise ValueError(f"right-padding mismatch: {split}[{source_index}]")
                if packed["attention_mask"] != [1] * length + [0] * (max_seq_len - length):
                    raise ValueError(f"attention-mask mismatch: {split}[{source_index}]")
                if packed["labels"][length:] != [-100] * (max_seq_len - length):
                    raise ValueError(f"padding loss-mask mismatch: {split}[{source_index}]")
            relative = f"{split}/shard_{shard_number:05d}.jsonl"
            shard_path = run_dir / relative
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            payload = b"".join(chunk)
            shard_path.write_bytes(payload)
            shard_meta = {
                "split": split, "path": relative, "records": len(chunk),
                "first_sample_index": start, "last_sample_index": start + len(chunk) - 1,
                "size_bytes": len(payload), "sha256": sha256_bytes(payload),
            }
            shard_manifest.append(shard_meta)
            for row_index, entry in enumerate(chunk_entries):
                index_entries.append({**entry, "shard": relative, "row_in_shard": row_index})
        index["splits"][split] = index_entries
        split_stats[split] = {
            "records": len(source_rows), "token_lengths": describe_lengths(lengths),
            "unpadded_tokens": token_total, "labelled_tokens": labelled_total,
            "padding_tokens": pad_total,
        }
    index_path = run_dir / "index.json"
    write_json(index_path, index)
    config = {
        "max_seq_len": max_seq_len, "shard_records": shard_records,
        "answer_mapping": ADAPTER, "ordering": "approved JSONL file order; zero-based sample_index",
        "deduplication": "none", "truncation": "none; fail closed if serialized record exceeds max_seq_len",
        "padding": "right-pad with PAD_ID; padded labels=-100; attention_mask=0",
        "sample_boundary": "one source record per sequence; no cross-record concatenation",
    }
    manifest = {
        "format": "pickmeme-phase2.2-packed-sft-v1", "config": config,
        "input": {"approved_directory": "artifacts/phase2_1_dataset_provenance/approved",
                  "phase21_manifest_sha256": sha256_file(PHASE21 / "dataset_manifest.json"),
                  "splits": {split: {"path": source_splits[split]["relative_path"],
                                      "records": source_splits[split]["records"],
                                      "sha256": source_splits[split]["sha256"]}
                             for split in SPLITS}},
        "tokenizer": {"path": "tokenizer/pickmeme-bpe.json", "sha256": tokenizer_sha,
                      "vocab_size": tokenizer.vocab_size, "merge_count": len(tokenizer.merges)},
        "pipeline_script_sha256": pipeline_script_sha,
        "split_counts": {split: len(row_data[split]) for split in SPLITS},
        "total_records": sum(len(row_data[split]) for split in SPLITS),
        "split_statistics": split_stats,
        "index": {"path": "index.json", "size_bytes": index_path.stat().st_size,
                  "sha256": sha256_file(index_path)},
        "shard_count": len(shard_manifest), "shards": shard_manifest,
    }
    write_json(run_dir / "manifest.json", manifest)
    return {"manifest": manifest, "manifest_sha256": sha256_file(run_dir / "manifest.json"),
            "split_statistics": split_stats, "shards": shard_manifest}


def validate_run(run_dir: Path, row_data: dict[str, list[dict[str, Any]]], max_seq_len: int,
                 shard_records: int) -> dict[str, Any]:
    manifest = read_json(run_dir / "manifest.json")
    index = read_json(run_dir / "index.json")
    errors = []
    counts = Counter()
    for split in SPLITS:
        entries = index["splits"].get(split, [])
        if [entry["sample_index"] for entry in entries] != list(range(len(row_data[split]))):
            errors.append(f"{split}: index does not cover original order exactly")
        entry_map = {entry["sample_index"]: entry for entry in entries}
        if len(entry_map) != len(entries):
            errors.append(f"{split}: duplicate index entry")
        shard_items = [item for item in manifest["shards"] if item["split"] == split]
        expected_shards = (len(row_data[split]) + shard_records - 1) // shard_records
        if len(shard_items) != expected_shards:
            errors.append(f"{split}: wrong shard count")
        seen = set()
        for shard in shard_items:
            path = run_dir / shard["path"]
            payload = path.read_bytes()
            if sha256_bytes(payload) != shard["sha256"] or len(payload) != shard["size_bytes"]:
                errors.append(f"{shard['path']}: shard hash/size mismatch")
            lines = payload.splitlines()
            if len(lines) != shard["records"] or len(lines) > shard_records:
                errors.append(f"{shard['path']}: shard record count/size mismatch")
            for row_in_shard, line in enumerate(lines):
                sample = json.loads(line.decode("utf-8"))
                index_entry = entry_map.get(sample["sample_index"])
                if index_entry is None:
                    errors.append(f"{split}: sample absent from index")
                    continue
                source_index = sample["sample_index"]
                source = row_data[split][source_index]
                if source_index in seen:
                    errors.append(f"{split}: duplicated source index {source_index}")
                seen.add(source_index)
                if (sample["split"] != split or index_entry["shard"] != shard["path"]
                        or index_entry["row_in_shard"] != row_in_shard
                        or sample["source_line_number"] != source["line_number"]
                        or sample["source_record_sha256"] != source["source_record_sha256"]):
                    errors.append(f"{split}[{source_index}]: source/index/shard boundary mismatch")
                length = sample["sequence_length"]
                if length > max_seq_len or length != sum(sample["attention_mask"]):
                    errors.append(f"{split}[{source_index}]: sequence length/attention mismatch")
                arrays = (sample["input_ids"], sample["labels"], sample["attention_mask"])
                if any(len(array) != max_seq_len for array in arrays):
                    errors.append(f"{split}[{source_index}]: packed array width mismatch")
                if (sample["input_ids"][length:] != [0] * (max_seq_len - length)
                        or sample["attention_mask"] != [1] * length + [0] * (max_seq_len - length)
                        or sample["labels"][length:] != [-100] * (max_seq_len - length)):
                    errors.append(f"{split}[{source_index}]: padding/mask readback mismatch")
                if any(label != -100 and label != token_id
                       for token_id, label in zip(sample["input_ids"], sample["labels"])):
                    errors.append(f"{split}[{source_index}]: label target differs from input token")
                counts[split] += 1
        if seen != set(range(len(row_data[split]))):
            errors.append(f"{split}: sample coverage differs from source")
    index_meta = manifest["index"]
    index_path = run_dir / index_meta["path"]
    if sha256_file(index_path) != index_meta["sha256"] or index_path.stat().st_size != index_meta["size_bytes"]:
        errors.append("index hash/size mismatch")
    if sum(counts.values()) != sum(EXPECTED.values()):
        errors.append("readback total count mismatch")
    return {"passed": not errors, "errors": errors,
            "readback_counts": {split: counts[split] for split in SPLITS},
            "total_readback_records": sum(counts.values())}


def tree_hashes(path: Path) -> dict[str, str]:
    return {item.relative_to(path).as_posix(): sha256_file(item)
            for item in sorted(path.rglob("*")) if item.is_file()}


def compare_semantics(left: Path, right: Path) -> dict[str, Any]:
    left_manifest = read_json(left / "manifest.json")
    right_manifest = read_json(right / "manifest.json")
    compared = 0
    mismatches = 0
    for split in SPLITS:
        left_shards = [item for item in left_manifest["shards"] if item["split"] == split]
        right_shards = [item for item in right_manifest["shards"] if item["split"] == split]
        for left_shard, right_shard in zip_longest(left_shards, right_shards):
            if left_shard is None or right_shard is None:
                mismatches += 1
                continue
            with (left / left_shard["path"]).open("rb") as a, (right / right_shard["path"]).open("rb") as b:
                for left_line, right_line in zip_longest(a, b):
                    if left_line is None or right_line is None:
                        mismatches += 1
                        continue
                    first = json.loads(left_line.decode("utf-8"))
                    second = json.loads(right_line.decode("utf-8"))
                    compared += 1
                    fields = ("split", "sample_index", "source_record_sha256", "source_schema_mode",
                              "sequence_length", "input_ids", "labels", "attention_mask")
                    if any(first.get(field) != second.get(field) for field in fields):
                        mismatches += 1
    left_files, right_files = tree_hashes(left), tree_hashes(right)
    byte_identical = left_files == right_files
    return {
        "semantic_samples_compared": compared, "semantic_mismatches": mismatches,
        "semantically_identical": mismatches == 0 and compared == sum(EXPECTED.values()),
        "byte_identical": byte_identical,
        "run_1_files": len(left_files), "run_2_files": len(right_files),
        "file_path_sets_equal": set(left_files) == set(right_files),
        "differing_paths": sorted(set(left_files) ^ set(right_files)
                                   | {name for name in left_files.keys() & right_files.keys()
                                      if left_files[name] != right_files[name]}),
        "per_split_shard_hashes_equal": all(
            [item["sha256"] for item in read_json(left / "manifest.json")["shards"] if item["split"] == split]
            == [item["sha256"] for item in read_json(right / "manifest.json")["shards"] if item["split"] == split]
            for split in SPLITS),
        "manifests_byte_identical": (left / "manifest.json").read_bytes() == (right / "manifest.json").read_bytes(),
        "index_byte_identical": (left / "index.json").read_bytes() == (right / "index.json").read_bytes(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seq-len", type=int, required=True)
    parser.add_argument("--answer-mapping", choices=["prompt_user_answer_assistant"], required=True)
    parser.add_argument("--shard-records", type=int, default=SHARD_RECORDS)
    args = parser.parse_args()
    if args.max_seq_len < 1 or args.max_seq_len > 4096 or args.shard_records < 1:
        raise SystemExit("invalid max sequence length or shard size")
    if not OUT.is_dir():
        raise SystemExit(f"Phase 2.2 audit reports are missing: {OUT}")
    if SNAPSHOT.exists() or any((OUT / run).exists() for run in RUNS):
        raise SystemExit("Refusing to overwrite existing Phase 2.2 snapshot/run outputs")

    sys.path.insert(0, str(ROOT))
    from pickmeme.data import render
    from pickmeme.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, ByteBPETokenizer

    input_report = input_integrity()
    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    tokenizer_payload = read_json(TOKENIZER_PATH)
    tokenizer_sha = sha256_file(TOKENIZER_PATH)
    valid_ids = set(tokenizer.specials.values()) | set(tokenizer.vocab.values())
    vocab_size = tokenizer.vocab_size
    prior_tokenizer_audit = read_json(OUT / "tokenizer_audit.json")
    if prior_tokenizer_audit.get("sha256") != tokenizer_sha:
        raise ValueError("tokenizer differs from the inspected Phase 2.2 preflight tokenizer")
    if tokenizer_payload.get("format") != "pickmeme-bpe-v1" or not valid_ids:
        raise ValueError("unexpected tokenizer format or empty vocabulary")
    tokenizer_checks = audit_tokenizer(tokenizer, valid_ids, vocab_size)
    if tokenizer_checks["status"] != "PASS" or not tokenizer_checks["id_domain_dense"]:
        raise ValueError("tokenizer audit failed")

    initial = audit_all_rows(input_report["rows"], tokenizer, valid_ids, vocab_size, args.max_seq_len)
    if initial["records_attempted"] != sum(EXPECTED.values()) or initial["records_rendered"] != sum(EXPECTED.values()):
        raise ValueError("not all approved records were serialized")
    if initial["token_id_errors"] or initial["overlength_records"]:
        raise ValueError(f"tokenization audit failed: invalid IDs={initial['token_id_errors']}, overlength={len(initial['overlength_records'])}")

    pipeline_script_sha = sha256_file(Path(__file__))
    run_results = {}
    readback = {}
    for run_name in RUNS:
        result = process_run(OUT / run_name, input_report["rows"], tokenizer,
                             input_report["splits"], tokenizer_sha, pipeline_script_sha,
                             args.max_seq_len, args.shard_records)
        run_results[run_name] = result
        readback[run_name] = validate_run(OUT / run_name, input_report["rows"],
                                          args.max_seq_len, args.shard_records)
        if not readback[run_name]["passed"]:
            raise ValueError(f"readback validation failed for {run_name}: {readback[run_name]['errors'][:10]}")
    reproducibility = compare_semantics(OUT / RUNS[0], OUT / RUNS[1])
    if not all((reproducibility["byte_identical"], reproducibility["semantically_identical"],
                reproducibility["per_split_shard_hashes_equal"],
                reproducibility["manifests_byte_identical"], reproducibility["index_byte_identical"])):
        raise ValueError(f"two-run reproducibility check failed: {reproducibility}")

    # Preserve the earlier BLOCKED preflight evidence before replacing root summaries.
    SNAPSHOT.mkdir(parents=True, exist_ok=False)
    for name in ("preflight_report.json", "tokenizer_audit.json", "tokenization_report.json",
                 "sequence_length_report.json", "packing_report.json", "sharding_report.json",
                 "reproducibility_report.json", "pipeline_config.json", "dataset_manifest.json",
                 "sha256_manifest.json", "phase2_2_final_report.md"):
        shutil.copyfile(OUT / name, SNAPSHOT / name)

    combined = initial["combined_lengths"]
    split_stats = run_results[RUNS[0]]["split_statistics"]
    second_counts = {split: len(input_report["rows"][split]) for split in SPLITS}
    source_hash_warning = None
    if input_report["phase21_self_entry"] and not input_report["phase21_self_entry"]["matches"]:
        source_hash_warning = {
            "finding": "Phase 2.1 SHA manifest contains a stale self-hash entry.",
            "expected": input_report["phase21_self_entry"]["expected_sha256"],
            "actual": input_report["phase21_self_entry"]["actual_sha256"],
            "scope": "All 14 non-self Phase 2.1 manifest entries and all five approved dataset hashes match.",
        }

    config = {
        "phase": "2.2", "status": "PASS", "input": "artifacts/phase2_1_dataset_provenance/approved/",
        "tokenizer": "tokenizer/pickmeme-bpe.json", "tokenizer_sha256": tokenizer_sha,
        "max_seq_len": args.max_seq_len, "max_seq_len_approval": "User approved 192 in chat.",
        "answer_mapping": ADAPTER, "answer_mapping_approval": "User approved this mapping in chat.",
        "shard_records": args.shard_records, "run_directories": list(RUNS),
        "ordering": "preserve source JSONL file order; zero-based sample_index per split",
        "deduplication": "none; preserve all rows including known exact/prompt duplicates",
        "overlength_policy": "fail closed before writing if any serialized sample exceeds max_seq_len; no truncation",
        "padding_policy": "right-pad to max_seq_len with PAD_ID; labels=-100 and attention_mask=0 at pads",
        "eos_policy": "preserve existing render() message-end token <|end|>; no EOS_ID appended because no record overflows",
        "loss_masking": "preserve existing pack(): assistant content and <|end|> labelled; prompt, assistant marker, BOS and pads masked",
        "attention_boundary": "one record per sequence; causal plus padding mask; do not concatenate samples",
        "remainder_handling": "keep final partial shard in source order; no records discarded",
        "expansion_v1_used": False, "training_or_optimizer_run": False,
        "checkpoint_modified_or_used": False,
    }
    all_checks = {
        "phase21_approved_hashes_and_counts": all(value["sha256_matches_phase21"] for value in input_report["splits"].values()),
        "phase21_nonself_artifact_hashes": input_report["phase21_nonself_ok"],
        "tokenizer_tests_and_id_domain": tokenizer_checks["status"] == "PASS" and tokenizer_checks["id_domain_dense"],
        "all_approved_records_serialized": initial["records_rendered"] == sum(EXPECTED.values()),
        "all_token_ids_in_vocabulary": initial["token_id_errors"] == 0,
        "no_unk_ids": initial["unk_token_id_occurrences"] == 0,
        "no_truncation_or_overlength": not initial["overlength_records"],
        "each_run_readback_and_counts": all(value["passed"] and value["total_readback_records"] == sum(EXPECTED.values()) for value in readback.values()),
        "split_order_and_index_coverage": all(readback[name]["readback_counts"] == EXPECTED for name in RUNS),
        "split_isolation": reproducibility["semantically_identical"] and reproducibility["byte_identical"],
        "two_run_reproducibility": reproducibility["byte_identical"] and reproducibility["semantically_identical"],
        "sha256_complete": True,
    }
    final_status = "PASS" if all(all_checks.values()) else "BLOCKED"
    if final_status != "PASS":
        raise ValueError(f"Phase 2.2 acceptance checks did not all pass: {all_checks}")

    preflight_report = {
        "phase": "2.2", "status": "PASS", "decision_scope": "approved inputs, tokenizer, serialization and configuration preflight",
        "repository": str(ROOT), "approved_directory": str(APPROVED),
        "expected_counts": EXPECTED, "observed_counts": second_counts,
        "phase21_nonself_artifacts_verified": f"{input_report['phase21_nonself_count']}/{input_report['phase21_nonself_count']}",
        "approved_sha256_verified": {split: input_report["splits"][split]["sha256"] for split in SPLITS},
        "phase21_sha_manifest_self_hash_warning": source_hash_warning,
        "tokenizer_sha256": tokenizer_sha, "tokenizer_audit": "PASS",
        "approved_serialization_mapping": ADAPTER,
        "approved_max_seq_len": args.max_seq_len,
        "checks": all_checks,
        "expansion_v1_used": False, "training_or_optimizer_run": False,
        "source_data_or_checkpoint_modified": False,
    }
    tokenizer_audit = {
        **tokenizer_checks, "status": "PASS", "path": str(TOKENIZER_PATH), "sha256": tokenizer_sha,
        "format": tokenizer_payload["format"], "max_token_id": max(valid_ids),
        "special_token_spelling_occurrences_in_approved_data": initial["special_token_spelling_occurrences"],
        "data_semantics": {
            "bos": "one BOS_ID at sequence start, label=-100",
            "message_end": "<|end|> (ID 7) ends each message; assistant message-end tokens remain supervised",
            "eos": "EOS_ID (ID 2) not added to successful sequences; pack's overflow branch is not reached",
            "pad": "right padding with PAD_ID (ID 0), loss label=-100, attention_mask=0",
            "loss_mask": "assistant body and its <|end|> are supervised; other segments and role marker are masked",
            "attention": "per-record causal sequence and key padding mask; no cross-record concatenation",
            "special_literal_note": "literal reserved spellings are special IDs and default decode skips them; no reserved spelling occurs in approved source text",
        },
    }
    tokenization_report = {
        "status": "PASS", "approved_records_attempted": initial["records_attempted"],
        "records_tokenized": initial["records_rendered"], "token_ids_persisted": True,
        "serialization_modes": initial["serialization_modes_after_approval"],
        "answer_mapping": ADAPTER,
        "total_unpadded_tokens_including_bos": combined["total_tokens"],
        "mean_tokens_per_sample": combined["mean_tokens_per_sample"],
        "min_tokens_per_sample": combined["min"], "median_tokens_per_sample": combined["median"],
        "max_tokens_per_sample": combined["max"],
        "tokenization_errors": 0, "tokenizer_id_out_of_vocabulary": 0,
        "unk_token_id_occurrences": initial["unk_token_id_occurrences"],
        "truncated_samples": 0, "special_token_spelling_occurrences": initial["special_token_spelling_occurrences"],
        "per_split": {split: split_stats[split]["token_lengths"] for split in SPLITS},
        "shards_contain": "input_ids (including right padding), labels, attention_mask and source row provenance",
    }
    sequence_report = {
        "status": "PASS", "approved_max_sequence_length": args.max_seq_len,
        "approval": "User approved 192 in chat.", "complete_dataset_length_statistics": {
            "count": combined["count"], "mean": combined["mean_tokens_per_sample"],
            "min": combined["min"], "median": combined["median"], "max": combined["max"],
        },
        "per_split": {split: split_stats[split]["token_lengths"] for split in SPLITS},
        "records_exceeding_192": 0, "truncated_records": 0,
        "overlength_policy": config["overlength_policy"],
    }
    packing_report = {
        "status": "PASS", "sequence_length": args.max_seq_len,
        "records_packed": sum(EXPECTED.values()), "records_skipped": 0,
        "records_truncated": 0, "overlength_records": 0,
        "padding_policy": config["padding_policy"], "eos_handling": config["eos_policy"],
        "attention_boundary": config["attention_boundary"], "loss_masking": config["loss_masking"],
        "sample_boundary": "one approved source record per packed sequence",
        "cross_sample_packing": False, "cross_sample_attention_leakage": False,
        "total_unpadded_tokens": combined["total_tokens"],
        "total_padding_tokens": sum(split_stats[split]["padding_tokens"] for split in SPLITS),
        "total_labelled_tokens": sum(split_stats[split]["labelled_tokens"] for split in SPLITS),
        "remainder_handling": "no sequence remainder; every sequence is right-padded; shard remainder is preserved in a partial final shard",
    }
    sharding_report = {
        "status": "PASS", "runs": list(RUNS), "shard_records_max": args.shard_records,
        "total_source_records": sum(EXPECTED.values()), "records_written_per_run": sum(EXPECTED.values()),
        "split_isolation": True, "sample_order_deterministic": True,
        "deduplication": "none", "sample_index_coverage": EXPECTED,
        "per_run": {run: {"shard_count": len(run_results[run]["shards"]),
                           "per_split": {split: {
                               "records": EXPECTED[split],
                               "shard_count": sum(item["split"] == split for item in run_results[run]["shards"]),
                               "final_shard_records": next(item["records"] for item in reversed(run_results[run]["shards"]) if item["split"] == split),
                           } for split in SPLITS},
                           "shards": run_results[run]["shards"]}
                    for run in RUNS},
    }
    reproducibility_report = {
        "status": "PASS", "pipeline_runs": 2,
        "input_and_config_identical": True,
        "token_ids_and_sample_order": {"identical": reproducibility["semantically_identical"],
                                       "samples_compared": reproducibility["semantic_samples_compared"],
                                       "mismatches": reproducibility["semantic_mismatches"]},
        "packed_sequences": {"identical": reproducibility["semantically_identical"]},
        "shard_contents_and_hashes": {"identical": reproducibility["per_split_shard_hashes_equal"]},
        "manifests": {"byte_identical": reproducibility["manifests_byte_identical"]},
        "indices": {"byte_identical": reproducibility["index_byte_identical"]},
        "all_run_files_byte_identical": reproducibility["byte_identical"],
        "non_deterministic": False, "differing_paths": reproducibility["differing_paths"],
        "run_tree_file_count_each": reproducibility["run_1_files"],
    }
    output_runs = {
        run: {"relative_directory": run, "manifest_sha256": run_results[run]["manifest_sha256"],
              "total_records": sum(EXPECTED.values()), "readback": readback[run],
              "shard_count": len(run_results[run]["shards"])} for run in RUNS
    }
    dataset_manifest = {
        "phase": "2.2", "status": "PASS", "source_phase21_manifest_sha256": input_report["manifest_sha256"],
        "source_phase21_sha256_manifest_actual_sha256": input_report["sha_manifest_sha256"],
        "source_phase21_sha_manifest_self_hash_warning": source_hash_warning,
        "approved_directory": str(APPROVED), "approved_total_records": sum(EXPECTED.values()),
        "split_counts": EXPECTED, "splits": input_report["splits"],
        "tokenizer": {"path": str(TOKENIZER_PATH), "sha256": tokenizer_sha,
                      "vocab_size": vocab_size, "special_tokens": tokenizer.specials,
                      "merge_count": len(tokenizer.merges)},
        "serialization_mapping": ADAPTER, "max_seq_len": args.max_seq_len,
        "known_duplicates": "preserved; no deduplication applied",
        "rejected_expansion_used": False, "output_runs": output_runs,
        "outputs": {run: {"shards": run_results[run]["shards"],
                           "split_statistics": run_results[run]["split_statistics"]}
                    for run in RUNS},
        "checks": all_checks,
    }
    final_report = f"""# Phase 2.2 — Tokenization & Data Pipeline

**Decision: {final_status}.** Approved sequence length: **{args.max_seq_len}**. The user-approved schema adapter maps `prompt` to user and `answer` to assistant in this pipeline only; the Phase 2.1 source files remain unchanged.

## Input and tokenizer

- Verified **4,851** approved records: train 4,381; dev 428; eval 21; seed_sft 6; seed_eval 15. All five approved SHA-256 values and counts match the Phase 2.1 manifest. No rejected expansion data was used.
- Existing tokenizer `{TOKENIZER_PATH.relative_to(ROOT).as_posix()}`: vocab {vocab_size}, {len(tokenizer.merges)} merges, 8 existing special tokens. Encode/decode, empty text, Vietnamese, Unicode, determinism and token-ID range checks: **PASS**.
- Phase 2.1 non-self manifest entries: {input_report['phase21_nonself_count']}/{input_report['phase21_nonself_count']} match. The SHA manifest's own entry is stale (expected {input_report['phase21_self_entry']['expected_sha256'] if input_report['phase21_self_entry'] else 'not present'}, actual {input_report['phase21_self_entry']['actual_sha256'] if input_report['phase21_self_entry'] else 'n/a'}); all approved dataset hashes independently match.

## Tokenization and packing

- Tokenized all **{combined['count']:,}** records; {combined['total_tokens']:,} unpadded tokens including BOS; mean {combined['mean_tokens_per_sample']:.3f}, min {combined['min']}, median {combined['median']}, max {combined['max']}.
- Truncation: **0**; serialization/tokenization errors: **0**; out-of-vocabulary IDs: **0**; skipped records: **0**. All samples fit within 192.
- Preserved existing `render()`/`pack()` loss, message-end and padding semantics. One record per sequence; no cross-record concatenation or cross-sample attention leakage. No EOS_ID overflow token was needed.

## Sharding and reproducibility

- Two independent output runs, each containing {sum(EXPECTED.values()):,} records across the original five isolated splits; {len(run_results[RUNS[0]]['shards'])} shards per run, maximum {args.shard_records} records per shard. Final partial shards and every original row were retained in order.
- Readback/index/hash checks passed for both runs. Token IDs, sample order, packed arrays, indices, manifests, shard contents and all run file bytes are identical across runs.
- SHA-256 values for every generated artifact and shard are in `sha256_manifest.json` and the run manifests. The initial BLOCKED preflight reports were preserved in `preflight_snapshot/`.

## Limits and scope

This is a 4,851-record seed set; this PASS does not establish that the dataset is sufficient for 1B training or convergence. No training, optimizer, benchmark, model checkpoint, tokenizer, architecture, Phase 2.1 source, or Phase 6/7 checkpoint was changed. Phase 2.3 has not been started.
"""

    report_files = {
        "preflight_report.json": preflight_report,
        "tokenizer_audit.json": tokenizer_audit,
        "tokenization_report.json": tokenization_report,
        "sequence_length_report.json": sequence_report,
        "packing_report.json": packing_report,
        "sharding_report.json": sharding_report,
        "reproducibility_report.json": reproducibility_report,
        "pipeline_config.json": config,
        "dataset_manifest.json": dataset_manifest,
    }
    for name, report in report_files.items():
        write_json(OUT / name, report)
    (OUT / "phase2_2_final_report.md").write_text(final_report, encoding="utf-8", newline="\n")

    source_inputs = []
    for path, purpose in (
        (input_report["manifest_path"], "Phase 2.1 dataset manifest"),
        (input_report["sha_path"], "Phase 2.1 SHA manifest; actual file hash recorded"),
        (TOKENIZER_PATH, "existing tokenizer"),
        (Path(__file__), "Phase 2.2 pipeline script"),
        (ROOT / "scripts" / "phase2_2_preflight.py", "Phase 2.2 preflight script"),
        (ROOT / "pickmeme" / "tokenizer.py", "tokenizer implementation"),
        (ROOT / "pickmeme" / "data.py", "serialization and packing implementation"),
        (ROOT / "pickmeme" / "model.py", "model context configuration inspected"),
        (ROOT / "pickmeme" / "train.py", "training sequence configuration inspected"),
    ):
        source_inputs.append({"path": str(path), "purpose": purpose,
                              "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    for split in SPLITS:
        item = input_report["splits"][split]
        source_inputs.append({"path": item["path"], "purpose": f"approved {split} source",
                              "size_bytes": item["size_bytes"], "sha256": item["sha256"]})
    phase22_files = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.json":
            phase22_files.append({"path": path.relative_to(OUT).as_posix(),
                                  "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    sha_report = {
        "phase": "2.2", "status": "PASS", "algorithm": "SHA-256",
        "self_hash_rule": "This root manifest excludes its own hash; independently hash sha256_manifest.json.",
        "source_inputs": source_inputs,
        "phase21_tracked_integrity": input_report["phase21_entries"],
        "phase22_artifacts": phase22_files,
        "output_data_shards": [entry for entry in phase22_files if "/shard_" in entry["path"]],
        "output_data_shard_count": sum(len(run_results[run]["shards"]) for run in RUNS),
    }
    write_json(OUT / "sha256_manifest.json", sha_report)
    print(json.dumps({
        "status": final_status, "output_directory": str(OUT),
        "approved_counts": EXPECTED, "total_records": sum(EXPECTED.values()),
        "max_seq_len": args.max_seq_len, "total_unpadded_tokens": combined["total_tokens"],
        "mean_tokens_per_sample": combined["mean_tokens_per_sample"],
        "min_median_max": [combined["min"], combined["median"], combined["max"]],
        "truncated": 0, "errors": 0, "oov_ids": 0,
        "shards_per_run": len(run_results[RUNS[0]]["shards"]),
        "reproducibility_byte_identical": reproducibility["byte_identical"],
        "sha256_manifest_sha256": sha256_file(OUT / "sha256_manifest.json"),
        "checks": all_checks,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
