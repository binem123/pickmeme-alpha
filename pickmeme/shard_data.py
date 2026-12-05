"""Verified, bounded-memory reader for Phase 2.2 packed shards."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from .data import collate


class Phase22Batch(dict):
    """Normal tensor batch plus non-tensor provenance, ignored by model call sites."""

    def __init__(self, tensors: dict, metadata: dict) -> None:
        super().__init__(tensors)
        self.metadata = metadata


class Phase22ShardDataLoader:
    """Read one Phase 2.2 split in source order, caching at most one shard."""

    def __init__(self, run_dir: str | Path, split: str, batch_size: int = 1,
                 expected_seq_len: int | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.split = split
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.manifest_path = self.run_dir / "manifest.json"
        self.index_path = self.run_dir / "index.json"
        self.manifest = self._read_json(self.manifest_path)
        if self.manifest.get("format") != "pickmeme-phase2.2-packed-sft-v1":
            raise ValueError("not a Phase 2.2 packed-shard run")
        self.max_seq_len = int(self.manifest["config"]["max_seq_len"])
        if expected_seq_len is not None and self.max_seq_len != expected_seq_len:
            raise ValueError(f"shard sequence length {self.max_seq_len} != {expected_seq_len}")
        if split not in self.manifest.get("split_counts", {}):
            raise KeyError(f"unknown Phase 2.2 split: {split}")
        index_meta = self.manifest["index"]
        if index_meta["path"] != "index.json":
            raise ValueError("unsupported index path")
        index_bytes = self.index_path.read_bytes()
        if (len(index_bytes) != int(index_meta["size_bytes"])
                or hashlib.sha256(index_bytes).hexdigest() != index_meta["sha256"]):
            raise ValueError("Phase 2.2 index integrity check failed")
        self.index = json.loads(index_bytes.decode("utf-8"))
        if self.index.get("format") != "pickmeme-phase2.2-index-v1":
            raise ValueError("unsupported Phase 2.2 index format")
        self.entries = self.index.get("splits", {}).get(split)
        if not isinstance(self.entries, list):
            raise ValueError(f"split missing from Phase 2.2 index: {split}")
        self.sample_count = int(self.manifest["split_counts"][split])
        if len(self.entries) != self.sample_count:
            raise ValueError(f"index count mismatch for split {split}")
        if [int(entry["sample_index"]) for entry in self.entries] != list(range(self.sample_count)):
            raise ValueError(f"index ordering/coverage mismatch for split {split}")
        self.shards = {}
        for item in self.manifest.get("shards", []):
            if item.get("split") != split:
                continue
            relative_path = item.get("path")
            relative = Path(relative_path or "")
            if (not relative_path or relative.is_absolute() or ".." in relative.parts
                    or not relative.parts or relative.parts[0] != split
                    or relative.as_posix() != relative_path):
                raise ValueError(f"unsafe Phase 2.2 shard path: {relative_path}")
            if relative_path in self.shards:
                raise ValueError(f"duplicate Phase 2.2 shard path: {relative_path}")
            if int(item.get("records", 0)) < 1 or int(item.get("size_bytes", 0)) < 1:
                raise ValueError(f"invalid Phase 2.2 shard metadata: {relative_path}")
            if len(str(item.get("sha256", ""))) != 64:
                raise ValueError(f"invalid Phase 2.2 shard SHA-256: {relative_path}")
            self.shards[relative_path] = item
        if self.sample_count and not self.shards:
            raise ValueError(f"Phase 2.2 split has samples but no shards: {split}")
        referenced_shards = {entry.get("shard") for entry in self.entries}
        if referenced_shards != set(self.shards):
            raise ValueError(f"Phase 2.2 index/shard coverage mismatch for split {split}")
        for entry in self.entries:
            relative_path = entry["shard"]
            row_index = int(entry["row_in_shard"])
            if not 0 <= row_index < int(self.shards[relative_path]["records"]):
                raise ValueError(f"Phase 2.2 index row is out of shard range: {relative_path}")
        self.epoch = 0
        self.sample_cursor = 0
        self._cached_shard_path: str | None = None
        self._cached_rows: list[dict[str, Any]] = []
        self._shards_verified: set[str] = set()
        p22_root = self.run_dir.parent
        p22_root_manifest = p22_root / "sha256_manifest.json"
        self._root_manifest_sha256 = None
        if p22_root_manifest.is_file():
            root_bytes = p22_root_manifest.read_bytes()
            root_manifest = json.loads(root_bytes.decode("utf-8"))
            if root_manifest.get("algorithm") != "SHA-256":
                raise ValueError("unsupported Phase 2.2 root hash manifest")
            root_entries = root_manifest.get("phase22_artifacts")
            if not isinstance(root_entries, list):
                raise ValueError("Phase 2.2 root hash manifest has no artifact index")
            root_by_path = {entry.get("path"): entry for entry in root_entries}
            if len(root_by_path) != len(root_entries):
                raise ValueError("Phase 2.2 root hash manifest has duplicate paths")
            try:
                run_prefix = self.run_dir.resolve().relative_to(p22_root.resolve()).as_posix()
            except ValueError as exc:
                raise ValueError("Phase 2.2 run directory is outside its root manifest") from exc
            expected_artifacts = {
                f"{run_prefix}/manifest.json": {
                    "sha256": self._sha256_file(self.manifest_path),
                    "size_bytes": self.manifest_path.stat().st_size},
                f"{run_prefix}/index.json": {
                    "sha256": hashlib.sha256(index_bytes).hexdigest(),
                    "size_bytes": len(index_bytes)},
            }
            expected_artifacts.update({
                f"{run_prefix}/{relative_path}": {
                    "sha256": metadata["sha256"],
                    "size_bytes": int(metadata["size_bytes"])}
                for relative_path, metadata in self.shards.items()})
            for artifact_path, expected in expected_artifacts.items():
                root_entry = root_by_path.get(artifact_path)
                if (root_entry is None or root_entry.get("sha256") != expected["sha256"]
                        or int(root_entry.get("size_bytes", -1)) != expected["size_bytes"]):
                    raise ValueError(f"Phase 2.2 root hash manifest mismatch: {artifact_path}")
            self._root_manifest_sha256 = hashlib.sha256(root_bytes).hexdigest()
        self.dataset_identity = {
            "format": self.manifest["format"],
            "run_manifest_sha256": self._sha256_file(self.manifest_path),
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "phase22_sha256_manifest_sha256": self._root_manifest_sha256,
            "phase21_manifest_sha256": self.manifest["input"]["phase21_manifest_sha256"],
            "tokenizer_sha256": self.manifest["tokenizer"]["sha256"],
            "split": split,
            "split_source_sha256": self.manifest["input"]["splits"][split]["sha256"],
            "sample_count": self.sample_count,
            "max_seq_len": self.max_seq_len,
        }

    @staticmethod
    def _read_json(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def __len__(self) -> int:
        return self.sample_count

    @property
    def verified_shards(self) -> tuple[str, ...]:
        return tuple(sorted(self._shards_verified))

    @property
    def epoch_finished(self) -> bool:
        return self.sample_cursor >= self.sample_count

    @staticmethod
    def read_verified_shard(path: str | Path, expected_sha256: str,
                            expected_size_bytes: int | None = None) -> bytes:
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(source)
        raw = source.read_bytes()
        if (expected_size_bytes is not None and len(raw) != expected_size_bytes
                or hashlib.sha256(raw).hexdigest() != expected_sha256):
            raise ValueError(f"Phase 2.2 shard SHA-256/size mismatch: {source}")
        return raw

    def _load_shard(self, relative_path: str) -> None:
        metadata = self.shards.get(relative_path)
        if metadata is None:
            raise ValueError(f"index references a shard outside split {self.split}: {relative_path}")
        path = self.run_dir / relative_path
        try:
            path.resolve().relative_to(self.run_dir.resolve())
        except ValueError as exc:
            raise ValueError(f"Phase 2.2 shard escapes the run directory: {relative_path}") from exc
        raw = self.read_verified_shard(path, metadata["sha256"], int(metadata["size_bytes"]))
        rows = []
        for line_number, line in enumerate(raw.splitlines(), 1):
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSONL at {relative_path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"non-object row at {relative_path}:{line_number}")
            if row.get("split") != self.split:
                raise ValueError(f"cross-split row in {relative_path}:{line_number}")
            rows.append(row)
        if len(rows) != int(metadata["records"]):
            raise ValueError(f"shard row count mismatch: {relative_path}")
        self._cached_shard_path = relative_path
        self._cached_rows = rows
        self._shards_verified.add(relative_path)

    def _sample(self, sample_index: int) -> dict:
        entry = self.entries[sample_index]
        relative = entry["shard"]
        if self._cached_shard_path != relative:
            self._load_shard(relative)
        row_index = int(entry["row_in_shard"])
        if row_index < 0 or row_index >= len(self._cached_rows):
            raise IndexError(f"index row points outside shard: {relative}[{row_index}]")
        sample = self._cached_rows[row_index]
        if (sample.get("sample_index") != sample_index
                or sample.get("source_line_number") != entry.get("source_line_number")
                or sample.get("source_record_sha256") != entry.get("source_record_sha256")):
            raise ValueError(f"index/source provenance mismatch: {self.split}[{sample_index}]")
        for key in ("input_ids", "labels", "attention_mask"):
            values = sample.get(key)
            if not isinstance(values, list) or len(values) != self.max_seq_len:
                raise ValueError(f"invalid {key} width at {self.split}[{sample_index}]")
        length = int(sample.get("sequence_length", -1))
        if not 1 <= length <= self.max_seq_len:
            raise ValueError(f"invalid sequence length at {self.split}[{sample_index}]")
        if (sample["attention_mask"] != [1] * length + [0] * (self.max_seq_len - length)
                or sample["input_ids"][length:] != [0] * (self.max_seq_len - length)
                or sample["labels"][length:] != [-100] * (self.max_seq_len - length)):
            raise ValueError(f"padding/attention/loss mask mismatch at {self.split}[{sample_index}]")
        if any(label != -100 and label != token
               for token, label in zip(sample["input_ids"], sample["labels"])):
            raise ValueError(f"label target mismatch at {self.split}[{sample_index}]")
        return sample

    def next_batch(self) -> Phase22Batch:
        if self.epoch_finished:
            raise StopIteration
        start = self.sample_cursor
        stop = min(start + self.batch_size, self.sample_count)
        samples = [self._sample(index) for index in range(start, stop)]
        tensors = collate(samples)
        metadata = {"split": self.split, "epoch": self.epoch,
                    "sample_indices": list(range(start, stop)),
                    "next_sample_cursor": stop,
                    "source_record_sha256": [row["source_record_sha256"] for row in samples]}
        self.sample_cursor = stop
        return Phase22Batch(tensors, metadata)

    def iter_epoch(self) -> Iterator[Phase22Batch]:
        while not self.epoch_finished:
            yield self.next_batch()

    def __iter__(self) -> Iterator[Phase22Batch]:
        return self.iter_epoch()

    def begin_next_epoch(self) -> None:
        if not self.epoch_finished:
            raise RuntimeError("cannot advance epoch before consuming every indexed sample")
        self.epoch += 1
        self.sample_cursor = 0
        self._cached_shard_path = None
        self._cached_rows = []

    def state_dict(self) -> dict:
        return {"format": "pickmeme-phase22-loader-state-v1",
                "dataset_identity": self.dataset_identity,
                "split": self.split, "batch_size": self.batch_size,
                "epoch": self.epoch, "sample_cursor": self.sample_cursor,
                "max_seq_len": self.max_seq_len,
                "order_policy": "original Phase 2.2 index order; no shuffle"}

    def load_state_dict(self, state: dict) -> dict:
        if state.get("format") != "pickmeme-phase22-loader-state-v1":
            raise ValueError("unsupported Phase 2.2 loader state")
        if state.get("dataset_identity") != self.dataset_identity:
            raise ValueError("loader state belongs to a different dataset/tokenizer/run")
        if state.get("split") != self.split or int(state.get("batch_size", -1)) != self.batch_size:
            raise ValueError("loader state split or batch size mismatch")
        if int(state.get("max_seq_len", -1)) != self.max_seq_len:
            raise ValueError("loader state sequence length mismatch")
        epoch = int(state.get("epoch", -1))
        cursor = int(state.get("sample_cursor", -1))
        if epoch < 0 or not 0 <= cursor <= self.sample_count:
            raise ValueError("loader state position is out of range")
        self.epoch = epoch
        self.sample_cursor = cursor
        self._cached_shard_path = None
        self._cached_rows = []
        return {"epoch": epoch, "sample_cursor": cursor, "matches": True}
