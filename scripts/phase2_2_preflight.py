"""Read-only Phase 2.2 preflight and tokenizer audit; stops before packing.

This script validates the closed Phase 2.1 inputs and the existing tokenizer/data
serializer. It intentionally does not write tokenized records, pack, shard, or train.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
PHASE21 = ROOT / "artifacts" / "phase2_1_dataset_provenance"
APPROVED = PHASE21 / "approved"
OUT = ROOT / "artifacts" / "phase2_2_tokenization_pipeline"
TOKENIZER_PATH = ROOT / "tokenizer" / "pickmeme-bpe.json"
EXPECTED = {"train": 4381, "dev": 428, "eval": 21, "seed_sft": 6, "seed_eval": 15}
SPLITS = tuple(EXPECTED)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def string_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from string_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from string_values(item)


def record_mode(record: dict[str, Any]) -> str:
    if isinstance(record.get("messages"), list):
        return "messages"
    if "prompt" in record and "completion" in record:
        return "prompt_completion"
    if "prompt" in record and "answer" in record:
        return "prompt_answer_unsupported_by_messages_of"
    return "unsupported_schema"


def jsonl_audit(path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    malformed = 0
    blank_lines = 0
    invalid_utf8 = 0
    with path.open("rb") as handle:
        for raw in handle:
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                invalid_utf8 += 1
                continue
            if not line.strip():
                blank_lines += 1
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(row, dict):
                malformed += 1
                continue
            rows.append(row)
    schemas = Counter(",".join(sorted(row.keys())) for row in rows)
    modes = Counter(record_mode(row) for row in rows)
    return {
        "records": len(rows),
        "malformed_or_non_object_lines": malformed,
        "blank_lines": blank_lines,
        "invalid_utf8_lines": invalid_utf8,
        "schema_key_sets": dict(sorted(schemas.items())),
        "serialization_modes": dict(sorted(modes.items())),
        "rows": rows,
    }


def describe_lengths(lengths: list[int]) -> dict[str, Any] | None:
    if not lengths:
        return None
    return {
        "count": len(lengths),
        "total_tokens": sum(lengths),
        "mean_tokens_per_sample": round(statistics.mean(lengths), 4),
        "min": min(lengths),
        "median": statistics.median(lengths),
        "max": max(lengths),
        "would_exceed_candidate_lengths_without_truncation": {
            str(limit): sum(length > limit for length in lengths)
            for limit in (128, 192, 512, 4096)
        },
    }


def main() -> int:
    refresh = "--refresh" in sys.argv[1:]
    expected_output_names = {
        "preflight_report.json", "tokenizer_audit.json", "tokenization_report.json",
        "sequence_length_report.json", "packing_report.json", "sharding_report.json",
        "reproducibility_report.json", "pipeline_config.json", "dataset_manifest.json",
        "sha256_manifest.json", "phase2_2_final_report.md",
    }
    if OUT.exists():
        existing_names = {path.name for path in OUT.iterdir() if path.is_file()}
        if not refresh or existing_names - expected_output_names or any(path.is_dir() for path in OUT.iterdir()):
            raise SystemExit(f"Refusing to overwrite unexpected Phase 2.2 output: {OUT}")

    manifest_path = PHASE21 / "dataset_manifest.json"
    sha_manifest_path = PHASE21 / "sha256_manifest.json"
    manifest = read_json(manifest_path)
    source_sha_manifest = read_json(sha_manifest_path)
    expected_names = {f"{split}.jsonl" for split in SPLITS}
    actual_names = {path.name for path in APPROVED.iterdir() if path.is_file()}

    tracked_phase21 = []
    for entry in source_sha_manifest.get("artifacts", []) + source_sha_manifest.get("approved_files", []):
        path = Path(entry["path"])
        actual = sha256_file(path) if path.is_file() else None
        self_reference = path.resolve() == sha_manifest_path.resolve()
        tracked_phase21.append({
            "path": str(path), "expected_sha256": entry.get("sha256"),
            "actual_sha256": actual, "expected_size_bytes": entry.get("size"),
            "actual_size_bytes": path.stat().st_size if path.is_file() else None,
            "exists": path.is_file(), "self_reference": self_reference,
            "matches": path.is_file() and actual == entry.get("sha256")
            and path.stat().st_size == entry.get("size"),
        })
    phase21_artifact_integrity = all(item["matches"] or item["self_reference"] for item in tracked_phase21)
    phase21_self_hash_entry = next((item for item in tracked_phase21 if item["self_reference"]), None)
    phase21_nonself_count = sum(not item["self_reference"] for item in tracked_phase21)
    phase21_nonself_matches = sum(item["matches"] for item in tracked_phase21 if not item["self_reference"])

    input_manifest_files = {item.get("split"): item for item in manifest.get("files", [])}
    input_files: dict[str, dict[str, Any]] = {}
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    schema_by_split: dict[str, dict[str, Any]] = {}
    manifest_matches = True
    for split in SPLITS:
        path = APPROVED / f"{split}.jsonl"
        observed_hash = sha256_file(path) if path.is_file() else None
        audit = jsonl_audit(path) if path.is_file() else {
            "records": 0, "malformed_or_non_object_lines": 0, "blank_lines": 0,
            "invalid_utf8_lines": 0, "schema_key_sets": {}, "serialization_modes": {}, "rows": [],
        }
        entry = input_manifest_files.get(split, {})
        approved_entry = next((item for item in source_sha_manifest.get("approved_files", [])
                               if Path(item.get("path", "")).name == path.name), {})
        matches = (
            path.is_file() and audit["records"] == EXPECTED[split]
            and audit["records"] == entry.get("records")
            and audit["records"] == manifest.get("sizes", {}).get(split)
            and observed_hash == entry.get("sha256")
            and observed_hash == approved_entry.get("sha256")
            and path.stat().st_size == approved_entry.get("size")
            and audit["malformed_or_non_object_lines"] == 0
            and audit["invalid_utf8_lines"] == 0
        )
        manifest_matches = manifest_matches and matches
        records_by_split[split] = audit.pop("rows")
        schema_by_split[split] = audit
        input_files[split] = {
            "path": str(path), "records_expected": EXPECTED[split],
            "records_observed": audit["records"], "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": observed_hash, "matches_phase21_manifests": matches,
            "schema_and_mode_audit": audit,
        }

    try:
        sys.path.insert(0, str(ROOT))
        from pickmeme.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, ByteBPETokenizer
        from pickmeme.data import messages_of, render
        data_runtime_error = None
    except Exception as exc:  # evidence is still emitted if an optional runtime dependency is absent
        from pickmeme.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, ByteBPETokenizer
        messages_of = None
        render = None
        data_runtime_error = f"{type(exc).__name__}: {exc}"

    tokenizer = ByteBPETokenizer.load(TOKENIZER_PATH)
    tokenizer_payload = read_json(TOKENIZER_PATH)
    valid_ids = set(tokenizer.specials.values()) | set(tokenizer.vocab.values())
    max_id = max(valid_ids) if valid_ids else -1
    id_domain_dense = valid_ids == set(range(max_id + 1))
    vocab_size = tokenizer.vocab_size
    special_tokens = tokenizer.specials

    probes = {
        "empty": "",
        "ascii": "PickMeme tokenizer round trip.",
        "vietnamese": "Viết hàm cộng hai số nguyên và kiểm tra đầu vào rỗng.",
        "unicode": "Tiếng Việt: ắ ệ ơ — 漢字 — 🙂",
        "multiline": "def add(a, b):\n    return a + b\n",
    }
    probe_results = {}
    for name, text in probes.items():
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        repeated = tokenizer.encode(text)
        probe_results[name] = {
            "input_chars": len(text), "token_ids": ids,
            "token_count": len(ids), "roundtrip": decoded == text,
            "deterministic": ids == repeated,
            "ids_in_vocab": all(token_id in valid_ids and 0 <= token_id < vocab_size for token_id in ids),
        }
    special_probe = "<|user|>"
    special_ids = tokenizer.encode(special_probe)
    probe_results["literal_special_marker"] = {
        "input": special_probe, "token_ids": special_ids,
        "maps_to_special_id": special_ids == [special_tokens["<|user|>"]],
        "decode_skip_special_tokens": tokenizer.decode(special_ids),
        "decode_keep_special_tokens": tokenizer.decode(special_ids, skip_special_tokens=False),
        "roundtrip_with_default_decode": tokenizer.decode(special_ids) == special_probe,
    }
    bos_probe = tokenizer.encode("test", add_special_tokens=True)
    probe_results["bos_option"] = {
        "ids": bos_probe, "starts_with_bos": bool(bos_probe) and bos_probe[0] == BOS_ID,
    }

    lengths_by_split: dict[str, list[int]] = {split: [] for split in SPLITS}
    serializer_modes: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    special_occurrences: Counter[str] = Counter()
    tokenizer_id_errors = 0
    unknown_token_ids = 0
    rendering_errors = 0
    assistant_label_tokens = 0
    supported_records = 0
    attempted_records = sum(len(rows) for rows in records_by_split.values())
    can_render = render is not None
    if can_render:
        for split, rows in records_by_split.items():
            for record in rows:
                mode = record_mode(record)
                serializer_modes[mode] += 1
                for value in string_values(record):
                    for token in special_tokens:
                        if token in value:
                            special_occurrences[token] += 1
                messages = record.get("messages")
                if isinstance(messages, list):
                    for message in messages:
                        if isinstance(message, dict):
                            role_counts[str(message.get("role") or "user")] += 1
                elif mode == "prompt_completion":
                    role_counts["user"] += 1
                    role_counts["assistant"] += 1
                try:
                    segments = render(record, tokenizer)
                except Exception:
                    rendering_errors += 1
                    continue
                if not segments:
                    continue
                supported_records += 1
                length = 1  # existing pack() prepends BOS
                for ids, is_assistant in segments:
                    length += len(ids)
                    assistant_label_tokens += len(ids) if is_assistant else 0
                    for token_id in ids:
                        if token_id not in valid_ids or token_id < 0 or token_id >= vocab_size:
                            tokenizer_id_errors += 1
                        if token_id == UNK_ID:
                            unknown_token_ids += 1
                lengths_by_split[split].append(length)

    observed_serializable = sum(len(lengths) for lengths in lengths_by_split.values())
    unsupported_records = attempted_records - observed_serializable - rendering_errors
    all_probe_pass = all(item.get("roundtrip", True) and item.get("deterministic", True)
                         and item.get("ids_in_vocab", True) for item in probe_results.values())
    tokenizer_integrity = (
        tokenizer_payload.get("format") == "pickmeme-bpe-v1"
        and special_tokens == {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
                               "<|system|>": 4, "<|user|>": 5, "<|assistant|>": 6, "<|end|>": 7}
        and all_probe_pass and tokenizer_id_errors == 0 and id_domain_dense
    )

    length_stats = {split: describe_lengths(lengths) for split, lengths in lengths_by_split.items()}
    combined_lengths = [length for lengths in lengths_by_split.values() for length in lengths]
    combined_stats = describe_lengths(combined_lengths)

    required_sources = {
        "model_config": ROOT / "pickmeme" / "model.py",
        "training_config": ROOT / "pickmeme" / "train.py",
        "training_cli": ROOT / "scripts" / "verify.py",
        "data_serializer": ROOT / "pickmeme" / "data.py",
    }
    source_hashes = {name: {"path": str(path), "sha256": sha256_file(path)}
                     for name, path in required_sources.items() if path.is_file()}
    tokenizer_hash = sha256_file(TOKENIZER_PATH)
    source_manifest_hash = sha256_file(manifest_path)
    source_sha_manifest_hash = sha256_file(sha_manifest_path)
    preflight_ok = (
        phase21_artifact_integrity and manifest_matches and actual_names == expected_names
        and attempted_records == sum(EXPECTED.values()) and all(input_files[s]["matches_phase21_manifests"] for s in SPLITS)
    )
    blockers = []
    if not phase21_artifact_integrity:
        blockers.append("One or more Phase 2.1 artifacts do not match their SHA-256 manifest.")
    if not manifest_matches or actual_names != expected_names:
        blockers.append("Approved dataset files/counts/hashes differ from the Phase 2.1 manifests or contain unexpected files.")
    if not tokenizer_integrity:
        blockers.append("Tokenizer format, vocabulary domain, encode/decode, determinism, or token-ID validation failed.")
    if data_runtime_error:
        blockers.append("The existing data serializer could not be imported for runtime validation.")
    if unsupported_records:
        blockers.append(f"The existing messages_of() serializer does not cover {unsupported_records} approved prompt/answer records.")
    blockers.append("No Phase 2.2 packing sequence length is approved; existing code exposes conflicting defaults/capacities.")

    # Evidence describes project defaults, not an applied choice.
    preflight = {
        "phase": "2.2", "status": "BLOCKED", "decision_scope": "preflight and tokenizer audit only",
        "repository": str(ROOT), "phase21_input": str(PHASE21), "approved_directory": str(APPROVED),
        "expected_counts": EXPECTED, "observed_total_records": attempted_records,
        "observed_split_counts": {split: input_files[split]["records_observed"] for split in SPLITS},
        "input_integrity": {
            "phase21_tracked_artifact_count_including_self_reference": len(tracked_phase21),
            "phase21_tracked_nonself_entries_match": phase21_artifact_integrity and phase21_nonself_matches == phase21_nonself_count,
            "phase21_nonself_entries_verified": f"{phase21_nonself_matches}/{phase21_nonself_count}",
            "phase21_sha_manifest_self_reference": {
                "present": phase21_self_hash_entry is not None,
                "expected_sha256": phase21_self_hash_entry.get("expected_sha256") if phase21_self_hash_entry else None,
                "actual_sha256": phase21_self_hash_entry.get("actual_sha256") if phase21_self_hash_entry else None,
                "matches": phase21_self_hash_entry.get("matches") if phase21_self_hash_entry else None,
                "excluded_from_other_artifact_integrity": True,
            },
            "approved_files_and_counts_match": manifest_matches,
            "approved_directory_exact_file_set": actual_names == expected_names,
            "phase21_dataset_manifest_sha256": source_manifest_hash,
            "phase21_sha256_manifest_sha256": source_sha_manifest_hash,
            "approved_files": {split: {"sha256": input_files[split]["sha256"],
                                        "matches": input_files[split]["matches_phase21_manifests"]}
                                for split in SPLITS},
        },
        "tokenizer": {"path": str(TOKENIZER_PATH), "sha256": tokenizer_hash,
                      "exists": TOKENIZER_PATH.is_file(), "format": tokenizer_payload.get("format"),
                      "specials": special_tokens, "merge_count": len(tokenizer.merges),
                      "vocab_size_reported": vocab_size, "max_token_id": max_id,
                      "id_domain_dense": id_domain_dense},
        "existing_sequence_length_values_not_approved": [
            {"value": 4096, "source": "pickmeme/model.py PickMemeConfig default / model context capacity"},
            {"value": 512, "source": "pickmeme/train.py TrainingConfig default"},
            {"value": 128, "source": "scripts/verify.py --seq-len CLI default; smoke_report records 128"},
            {"value": 192, "source": "pickmeme/model.py ARCH_LAB preset"},
        ],
        "existing_tokenization_packing_sharding": {
            "tokenization": "No separate approved-dataset tokenization pipeline found; pickmeme/tokenizer.py provides encode/decode.",
            "serialization": "pickmeme/data.py messages_of()/render() supports messages and prompt+completion only.",
            "packing": "pickmeme/data.py pack() processes one record at a time; it does not concatenate multiple samples.",
            "dataset_sharding": "No dataset tokenization/sharding pipeline or prior Phase 2.2 output found. Existing optimizer/model sharding artifacts are unrelated.",
            "checkpoint_scope": "Existing model/checkpoint artifacts were left untouched; no checkpoint was used to choose dataset sequence length.",
        },
        "blockers": blockers,
        "no_source_or_historical_artifacts_modified": True,
        "expansion_v1_used": False,
        "training_or_optimizer_run": False,
    }

    tokenizer_audit = {
        "status": "PASS" if tokenizer_integrity else "BLOCKED",
        "tokenizer_path": str(TOKENIZER_PATH), "sha256": tokenizer_hash,
        "format": tokenizer_payload.get("format"), "special_tokens": special_tokens,
        "merge_count": len(tokenizer.merges), "vocab_size": vocab_size,
        "max_token_id": max_id, "id_domain_dense": id_domain_dense,
        "id_validity_rule": "IDs must be present in specials or vocab and satisfy 0 <= id < vocab_size.",
        "reserved_ids": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "unk": UNK_ID,
                         "message_end": special_tokens.get("<|end|>")},
        "tests": probe_results,
        "test_summary": {"all_roundtrip_and_determinism_tests_pass": all_probe_pass,
                         "all_tokenizer_id_tests_pass": tokenizer_id_errors == 0,
                         "vocabulary_id_domain_dense": id_domain_dense},
        "current_data_semantics": {
            "render_appends_message_end": "<|end|> (ID 7) after each message body",
            "bos": "pack() starts each sample with BOS_ID 1; BOS label is -100",
            "eos": "EOS_ID 2 is appended only by pack() when a segment overflows; that label is -100",
            "pad": "PAD_ID 0 pads to max_seq_len; padding label is -100 and attention mask is 0",
            "loss_mask": "non-assistant segments and assistant role marker are masked; assistant message body including <|end|> is labelled",
            "attention_boundary": "one record per returned sequence plus causal and padding masks; no cross-record packed boundary is created by current pack()",
            "literal_special_strings": "encode() treats literal special spellings as special IDs; default decode skips special IDs, so literal marker text does not round-trip with default decode",
        },
        "truncation_behavior": "encode() has no max length. pack() slices a segment to max_seq_len, then detects BOS+segment overflow, appends masked EOS and stops; it can omit the overflowing and later segments, and PackedSFT only counts a wholly unlabelled record as skipped. This is not an approved truncation policy.",
        "data_module_runtime_error": data_runtime_error,
    }

    tokenization_report = {
        "status": "BLOCKED_NOT_PRODUCED",
        "mode": "read-only full-input serialization/token-ID audit; no token IDs persisted",
        "approved_records_attempted": attempted_records,
        "records_rendered_with_existing_serializer": observed_serializable,
        "records_unserializable_with_existing_serializer": unsupported_records,
        "rendering_errors": rendering_errors,
        "tokenizer_id_out_of_vocabulary": tokenizer_id_errors,
        "unk_token_id_occurrences": unknown_token_ids,
        "assistant_label_tokens_in_renderable_subset": assistant_label_tokens,
        "special_token_spelling_occurrences_in_approved_text": dict(sorted(special_occurrences.items())),
        "serialization_modes": dict(sorted(serializer_modes.items())),
        "message_roles": dict(sorted(role_counts.items())),
        "renderable_subset_token_length_statistics": length_stats,
        "renderable_subset_combined_token_length_statistics": combined_stats,
        "complete_dataset_token_statistics": None,
        "reason": "No production tokenization output was written: the existing serializer returns no segments for prompt+answer records, and the packing length/policy is not approved.",
        "data_loss": "No records were dropped from the source; 464 records are explicitly reported as unsupported by the existing serializer rather than silently skipped.",
    }

    sequence_report = {
        "status": "BLOCKED_AWAITING_APPROVAL",
        "approved_max_sequence_length": None,
        "candidate_values_not_applied": [
            {"value": 128, "evidence": "scripts/verify.py CLI default and prior smoke configuration"},
            {"value": 192, "evidence": "ARCH_LAB preset"},
            {"value": 512, "evidence": "TrainingConfig and ARCH_SMOKE defaults"},
            {"value": 4096, "evidence": "1B model context capacity, not a packing approval"},
        ],
        "observed_serialized_lengths": length_stats,
        "observed_serialized_lengths_scope": "Only records handled by the current serializer; not a complete approved-dataset distribution.",
        "truncation_count": None,
        "truncation_policy": None,
        "proposal": "Approve one explicit Phase 2.2 sequence length and whether overlength records are rejected, retained untruncated, or handled by a documented truncation strategy. No value is inferred from defaults or checkpoints.",
    }

    packing_report = {
        "status": "BLOCKED_NOT_RUN",
        "sequence_length": None,
        "padding_policy": "Existing code right-pads to max_seq_len with PAD_ID and attention_mask=0; not applied in this phase.",
        "eos_handling": "render emits <|end|> per message; pack appends EOS_ID only on overflow and masks it; no verified end-of-sample EOS policy.",
        "attention_boundary": "Existing pack returns one record per sequence, so it does not concatenate samples; no packed artifact was created.",
        "loss_masking": "Assistant body (including message-end token) is supervised; non-assistant content, assistant marker, BOS, padding and overflow EOS are masked.",
        "sample_boundary": "One source record per sequence in PackedSFT; no multi-sample packing.",
        "remainder_handling": "Not applicable before sequence length approval; existing pack stops at the first overflow segment without reporting discarded content.",
        "leakage_validation": "Not executed on output because packing was blocked. If preserving one record per sequence, there is no cross-record attention boundary to leak; any future concatenation requires explicit segment-aware attention/loss validation.",
        "records_truncated_or_dropped": None,
        "reason": "No approved sequence length, no approved policy for overlength content, and 464 approved records lack a mapping in the current serializer.",
    }

    sharding_report = {
        "status": "BLOCKED_NOT_RUN", "shards_created": 0, "samples_written": 0,
        "split_isolation": "No data shards written; source split files remain separate.",
        "shard_size": None, "index_created": False, "per_shard_sha256": [],
        "reason": "Sharding follows packing and cannot run until sequence length and serialization decisions are approved.",
    }

    reproducibility_report = {
        "status": "BLOCKED_NOT_RUN", "pipeline_runs": 0,
        "byte_identical": None, "semantically_identical": None, "non_deterministic": None,
        "compared": [], "reason": "No production tokenized/packed/sharded outputs were generated, so two-run comparison is not applicable.",
        "tokenizer_probe_determinism": all(item.get("deterministic", True) for item in probe_results.values()),
    }

    pipeline_config = {
        "phase": "2.2", "status": "BLOCKED", "input": str(APPROVED),
        "input_phase21_manifest": str(manifest_path), "input_phase21_sha256_manifest": str(sha_manifest_path),
        "tokenizer": str(TOKENIZER_PATH), "tokenizer_sha256": tokenizer_hash,
        "serialization": "existing pickmeme.data.messages_of/render only; prompt+answer normalization is not approved",
        "sequence_length": None, "padding_policy": None, "overlength_policy": None,
        "sample_boundary": "one record per sequence (existing pack; no cross-record concatenation)",
        "split_names": list(SPLITS), "expected_split_counts": EXPECTED,
        "expansion_v1_included": False, "deduplication": "none; preserve source records including known duplicates",
        "output_data_written": False, "training_run": False,
    }

    dataset_manifest = {
        "phase": "2.2", "status": "INPUT_VERIFIED" if preflight_ok else "INPUT_BLOCKED",
        "source_phase21_manifest_sha256": source_manifest_hash,
        "source_phase21_sha256_manifest_sha256": source_sha_manifest_hash,
        "approved_total_records": attempted_records,
        "expected_total_records": sum(EXPECTED.values()),
        "splits": input_files,
        "approved_directory_unexpected_files": sorted(actual_names - expected_names),
        "known_duplicate_policy": "retain; no deduplication performed",
        "rejected_expansion_used": False,
        "tokenizer_sha256": tokenizer_hash,
        "source_code_sha256": source_hashes,
        "data_pipeline_outputs": [],
    }

    tokenizer_status = tokenizer_audit["status"]
    final_report = f"""# Phase 2.2 — Tokenization & Data Pipeline

**Decision: BLOCKED.** This is a preflight/tokenizer audit only; Phase 2.2 is not a PASS.

## Verified input

- Phase 2.1 approved records: **{attempted_records:,}** (train 4,381; dev 428; eval 21; seed_sft 6; seed_eval 15).
- Phase 2.1 manifest-tracked entries excluding its self-reference: **{phase21_nonself_matches}/{phase21_nonself_count} MATCH**; approved dataset file hashes/counts: **{'MATCH' if manifest_matches else 'MISMATCH'}**.
- The Phase 2.1 SHA manifest's own listed hash is **{'MATCH' if phase21_self_hash_entry and phase21_self_hash_entry['matches'] else 'STALE/UNVERIFIABLE'}**; this self-reference is recorded but does not invalidate the independently matching approved-file hashes.
- Approved input SHA-256: see `dataset_manifest.json` and `sha256_manifest.json`.
- Rejected expansion v1 was not read as input. No source data, old artifacts, checkpoints, model, or optimizer was modified or run.

## Tokenizer audit

- Existing tokenizer: `{TOKENIZER_PATH.relative_to(ROOT).as_posix()}`; SHA-256 `{tokenizer_hash}`; {len(tokenizer.merges)} BPE merges; vocabulary size {vocab_size}; eight existing special tokens.
- Tokenizer-only encode/decode, empty string, ASCII, Vietnamese, Unicode, literal special spelling, BOS, determinism, and ID-domain checks: **{tokenizer_status}**.
- Existing `messages_of()`/`render()` handles **{observed_serializable:,}/{attempted_records:,}** approved records. It does not handle the `prompt` + `answer` schema present in **{unsupported_records:,}** records (dev/eval/seed_eval). Those records were reported, not silently dropped or adapted.
- In-memory token length statistics cover only records handled by the current serializer; see `tokenization_report.json` and `sequence_length_report.json`. No production token IDs or tokenized dataset were written.

## Blocking decisions and findings

1. **Serialization mapping:** approve whether `answer` is to be serialized as the assistant response (or provide another rule) for the 464 prompt/answer records.
2. **Sequence length:** no Phase 2.2 value is approved. Project evidence contains 128 (CLI default/smoke), 192 (lab preset), 512 (training/smoke config defaults), and 4,096 (1B model context capacity). These are conflicting defaults/capacities, not an approval.
3. Existing `pack()` is per-record, not cross-record packing. It right-pads, masks non-assistant tokens, and stops at the first overflowing segment after adding a masked EOS; it does not report discarded content. No truncation policy or exact output leakage validation was approved or run.
4. Packing, sharding, and two-run reproducibility are **not run**. No data shards or output dataset were created.

## Artifact status

- `preflight_report.json`: input and repository checks.
- `tokenizer_audit.json`: current tokenizer behavior.
- `tokenization_report.json`: explicit supported/unsupported record counts and partial token-length statistics.
- `sequence_length_report.json`, `packing_report.json`, `sharding_report.json`, `reproducibility_report.json`: blocked/not run with reasons.
- `pipeline_config.json`, `dataset_manifest.json`, `sha256_manifest.json`: no output data configured or claimed.

Do not advance to Phase 2.3 until these decisions are approved and Phase 2.2 is completed and independently verified.
"""

    if attempted_records != sum(EXPECTED.values()):
        preflight["blockers"].append("Observed total approved record count differs from expected 4,851.")
    if not preflight_ok:
        preflight["status"] = "BLOCKED"
    if not tokenizer_integrity:
        preflight["status"] = "BLOCKED"
    if data_runtime_error or unsupported_records or tokenizer_id_errors:
        preflight["status"] = "BLOCKED"

    # Create the requested report directory only after all source reads/audits finish.
    OUT.mkdir(parents=True, exist_ok=True)
    reports = {
        "preflight_report.json": preflight,
        "tokenizer_audit.json": tokenizer_audit,
        "tokenization_report.json": tokenization_report,
        "sequence_length_report.json": sequence_report,
        "packing_report.json": packing_report,
        "sharding_report.json": sharding_report,
        "reproducibility_report.json": reproducibility_report,
        "pipeline_config.json": pipeline_config,
        "dataset_manifest.json": dataset_manifest,
    }
    for name, payload in reports.items():
        write_json(OUT / name, payload)
    (OUT / "phase2_2_final_report.md").write_text(final_report, encoding="utf-8", newline="\n")

    output_entries = []
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.name != "sha256_manifest.json":
            output_entries.append({"path": path.name, "size_bytes": path.stat().st_size,
                                   "sha256": sha256_file(path)})
    source_entries = [
        {"path": str(manifest_path), "size_bytes": manifest_path.stat().st_size,
         "sha256": source_manifest_hash},
        {"path": str(sha_manifest_path), "size_bytes": sha_manifest_path.stat().st_size,
         "sha256": source_sha_manifest_hash},
        {"path": str(TOKENIZER_PATH), "size_bytes": TOKENIZER_PATH.stat().st_size,
         "sha256": tokenizer_hash},
        {"path": str(Path(__file__)), "size_bytes": Path(__file__).stat().st_size,
         "sha256": sha256_file(Path(__file__))},
    ]
    for name, item in source_hashes.items():
        path = Path(item["path"])
        source_entries.append({"path": item["path"], "size_bytes": path.stat().st_size,
                              "sha256": item["sha256"], "purpose": name})
    sha_manifest = {
        "phase": "2.2", "status": "BLOCKED", "algorithm": "SHA-256",
        "self_hash_rule": "This manifest excludes its own hash to avoid a self-reference; hash the file itself independently.",
        "source_inputs": source_entries,
        "phase21_tracked_integrity": tracked_phase21,
        "phase22_artifacts": output_entries,
        "output_data_shards": [],
    }
    write_json(OUT / "sha256_manifest.json", sha_manifest)
    print(json.dumps({
        "status": "BLOCKED", "output_directory": str(OUT),
        "approved_records": attempted_records, "rendered_records": observed_serializable,
        "unsupported_records": unsupported_records, "tokenizer_status": tokenizer_status,
        "tokenizer_vocab_size": vocab_size, "tokenizer_id_domain_dense": id_domain_dense,
        "token_length_stats_renderable_subset": combined_stats,
        "phase21_integrity": phase21_artifact_integrity and manifest_matches,
        "sha256_manifest_sha256": sha256_file(OUT / "sha256_manifest.json"),
        "blockers": preflight["blockers"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
