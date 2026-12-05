"""Phase 2.3R shard-ingestion and portable streamed-checkpoint tests."""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pickmeme.model import PickMemeConfig  # noqa: E402
from pickmeme.portable_checkpoint import (restore_rng_state,
                                           validate_streamed_checkpoint)  # noqa: E402
from pickmeme.shard_data import Phase22ShardDataLoader  # noqa: E402
from pickmeme.train import Trainer, TrainingConfig  # noqa: E402


def _sample(split: str, index: int, seq_len: int) -> dict:
    middle = 8 + index % 8
    target = 16 + index % 8
    input_ids = [1, middle, target, 2] + [0] * (seq_len - 4)
    labels = [-100, -100, target, 2] + [-100] * (seq_len - 4)
    return {"input_ids": input_ids, "labels": labels,
            "attention_mask": [1, 1, 1, 1] + [0] * (seq_len - 4),
            "sample_index": index, "sequence_length": 4,
            "source_line_number": index + 1,
            "source_record_sha256": hashlib.sha256(f"{split}:{index}".encode()).hexdigest(),
            "source_schema_mode": "prompt_completion", "split": split}


def _write_json(path: Path, value: dict) -> bytes:
    raw = (json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def make_phase22_fixture(base: Path, train_count: int = 3) -> Path:
    """Create a tiny self-hashed Phase 2.2 run; never touches project artifacts."""
    phase22_root = base / "phase22"
    run_dir = phase22_root / "run_1"
    seq_len = 6
    split_rows = {"train": [_sample("train", index, seq_len)
                             for index in range(train_count)],
                  "dev": [_sample("dev", 0, seq_len)]}
    shard_entries = []
    index_splits = {}
    artifact_entries = []
    for split, rows in split_rows.items():
        index_splits[split] = []
        for shard_number, start in enumerate(range(0, len(rows), 2)):
            shard_rows = rows[start:start + 2]
            relative = f"{split}/shard_{shard_number:05d}.jsonl"
            raw = b"".join((json.dumps(row, separators=(",", ":"),
                                      ensure_ascii=False) + "\n").encode()
                            for row in shard_rows)
            shard_path = run_dir / relative
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            shard_path.write_bytes(raw)
            shard_sha = hashlib.sha256(raw).hexdigest()
            shard_entries.append({"path": relative, "split": split,
                                  "records": len(shard_rows), "size_bytes": len(raw),
                                  "sha256": shard_sha,
                                  "first_sample_index": start,
                                  "last_sample_index": start + len(shard_rows) - 1})
            artifact_entries.append({"path": f"run_1/{relative}", "sha256": shard_sha,
                                     "size_bytes": len(raw)})
            for row_index, row in enumerate(shard_rows):
                index_splits[split].append({
                    "sample_index": start + row_index, "shard": relative,
                    "row_in_shard": row_index,
                    "source_line_number": row["source_line_number"],
                    "source_record_sha256": row["source_record_sha256"]})
    index_value = {"format": "pickmeme-phase2.2-index-v1", "splits": index_splits}
    index_raw = _write_json(run_dir / "index.json", index_value)
    index_sha = hashlib.sha256(index_raw).hexdigest()
    for path, raw in ((run_dir / "index.json", index_raw),):
        artifact_entries.append({"path": f"run_1/{path.name}",
                                 "sha256": hashlib.sha256(raw).hexdigest(),
                                 "size_bytes": len(raw)})
    manifest = {"format": "pickmeme-phase2.2-packed-sft-v1",
                "config": {"max_seq_len": seq_len},
                "index": {"path": "index.json", "sha256": index_sha,
                          "size_bytes": len(index_raw)},
                "input": {"phase21_manifest_sha256": "f" * 64,
                          "splits": {split: {"sha256": ("a" if split == "train" else "b") * 64}
                                     for split in split_rows}},
                "tokenizer": {"sha256": "c" * 64},
                "split_counts": {split: len(rows) for split, rows in split_rows.items()},
                "shards": shard_entries}
    manifest_raw = _write_json(run_dir / "manifest.json", manifest)
    artifact_entries.append({"path": "run_1/manifest.json",
                             "sha256": hashlib.sha256(manifest_raw).hexdigest(),
                             "size_bytes": len(manifest_raw)})
    _write_json(phase22_root / "pipeline_config.json", {"max_seq_len": seq_len})
    _write_json(phase22_root / "sha256_manifest.json",
                {"algorithm": "SHA-256", "phase22_artifacts": artifact_entries})
    return run_dir


def _store_snapshot(root: Path) -> dict[str, bytes]:
    result = {}
    for directory in ("weights", "state", "gradients", "head"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file():
                result[path.relative_to(root).as_posix()] = path.read_bytes()
    return result


def _refresh_checkpoint_file_entry(checkpoint: Path, relative_path: str) -> None:
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = checkpoint / relative_path
    entry = next(item for item in manifest["files"] if item["path"] == relative_path)
    raw = target.read_bytes()
    entry["size_bytes"] = len(raw)
    entry["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")


class Phase22ShardLoaderTest(unittest.TestCase):
    def test_reads_all_samples_in_order_and_restores_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = make_phase22_fixture(Path(temporary), train_count=3)
            loader = Phase22ShardDataLoader(run_dir, "train", batch_size=2,
                                              expected_seq_len=6)
            first = loader.next_batch()
            self.assertEqual(first.metadata["sample_indices"], [0, 1])
            self.assertEqual(loader.verified_shards, ("train/shard_00000.jsonl",))
            saved = loader.state_dict()
            resumed = Phase22ShardDataLoader(run_dir, "train", batch_size=2,
                                              expected_seq_len=6)
            resumed.load_state_dict(saved)
            final = resumed.next_batch()
            self.assertEqual(final.metadata["sample_indices"], [2])
            self.assertEqual(int(final["input_ids"][0, 2]), 18)
            self.assertTrue(resumed.epoch_finished)
            self.assertEqual(resumed.verified_shards,
                             ("train/shard_00001.jsonl",))
            resumed.begin_next_epoch()
            self.assertEqual(resumed.next_batch().metadata["sample_indices"], [0, 1])

    def test_detects_missing_shard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = make_phase22_fixture(Path(temporary), train_count=3)
            loader = Phase22ShardDataLoader(run_dir, "train", batch_size=2)
            loader.next_batch()
            (run_dir / "train" / "shard_00001.jsonl").unlink()
            with self.assertRaises(FileNotFoundError):
                loader.next_batch()

    def test_detects_corrupt_shard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = make_phase22_fixture(Path(temporary), train_count=3)
            shard = run_dir / "train" / "shard_00000.jsonl"
            shard.write_bytes(shard.read_bytes() + b" ")
            loader = Phase22ShardDataLoader(run_dir, "train", batch_size=2)
            with self.assertRaisesRegex(ValueError, "SHA-256/size mismatch"):
                loader.next_batch()


class StreamedPortableCheckpointTest(unittest.TestCase):
    def test_trainer_api_full_state_resume_and_bit_exact_next_step(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = make_phase22_fixture(root, train_count=3)
            train_a = Phase22ShardDataLoader(run_dir, "train", batch_size=1,
                                              expected_seq_len=6)
            dev_a = Phase22ShardDataLoader(run_dir, "dev", batch_size=1,
                                            expected_seq_len=6)
            model_cfg = PickMemeConfig(vocab_size=32, d_model=8, n_layers=1,
                                       n_heads=2, n_kv_heads=1, ffn_hidden=16,
                                       max_seq_len=6)
            config_a = TrainingConfig(batch_size=1, grad_accum=1, max_seq_len=6,
                                      max_steps=1, eval_every=1, save_every=1,
                                      learning_rate=1e-3, weight_decay=0.0,
                                      seed=17, streaming=True,
                                      stream_dir=str(root / "store_a"),
                                      out_dir=str(root / "out_a"))
            random.seed(19)
            np.random.seed(19)
            torch.manual_seed(19)
            trainer_a = Trainer(model_cfg, train_a, dev_a, config_a)
            run = trainer_a.run_streamed()
            checkpoint_path = Path(run["checkpoint"]["path"])
            self.assertEqual(run["steps"], 1)
            self.assertEqual(trainer_a.step_number, 1)
            self.assertEqual(train_a.state_dict()["sample_cursor"], 1)

            validated = validate_streamed_checkpoint(checkpoint_path,
                                                       expected_identity=train_a.dataset_identity)
            self.assertEqual(validated["manifest"]["global_step"], 1)
            self.assertEqual(validated["optimizer_state_dirs"], 9)
            self.assertEqual(validated["data_loader_state"]["sample_cursor"], 1)
            self.assertTrue(validated["integrity_pass"])

            bad_mapping = root / "bad_mapping_checkpoint"
            shutil.copytree(checkpoint_path, bad_mapping)
            mapping_meta_path = bad_mapping / "optimizer_state" / "block_00" / "meta.json"
            mapping_meta = json.loads(mapping_meta_path.read_text(encoding="utf-8"))
            mapping_meta["parameter_names"][0] = "wrong.parameter.name"
            mapping_meta_path.write_text(json.dumps(mapping_meta, indent=2) + "\n",
                                         encoding="utf-8")
            _refresh_checkpoint_file_entry(
                bad_mapping, "optimizer_state/block_00/meta.json")
            with self.assertRaisesRegex(ValueError, "parameter-name mapping mismatch"):
                validate_streamed_checkpoint(bad_mapping)

            bad_moment_size = root / "bad_moment_size_checkpoint"
            shutil.copytree(checkpoint_path, bad_moment_size)
            moment_path = bad_moment_size / "optimizer_state" / "block_00" / "m_000.bin"
            moment_path.write_bytes(moment_path.read_bytes()[:-1])
            _refresh_checkpoint_file_entry(
                bad_moment_size, "optimizer_state/block_00/m_000.bin")
            with self.assertRaisesRegex(ValueError, "moment tensor byte-size mapping mismatch"): 
                validate_streamed_checkpoint(bad_moment_size)

            saved_rng = torch.load(checkpoint_path / "rng_state.pt", map_location="cpu",
                                   weights_only=False)
            restore_rng_state(saved_rng)
            expected_rng = (random.random(), float(np.random.random()), torch.rand(4))

            train_b = Phase22ShardDataLoader(run_dir, "train", batch_size=1,
                                              expected_seq_len=6)
            dev_b = Phase22ShardDataLoader(run_dir, "dev", batch_size=1,
                                            expected_seq_len=6)
            config_b = TrainingConfig(batch_size=1, grad_accum=1, max_seq_len=6,
                                      max_steps=2, eval_every=1, save_every=1,
                                      learning_rate=1e-3, weight_decay=0.0,
                                      seed=17, streaming=True,
                                      stream_dir=str(root / "store_b"),
                                      out_dir=str(root / "out_b"))
            trainer_b = Trainer(model_cfg, train_b, dev_b, config_b)
            restored = trainer_b.resume(checkpoint_path)
            self.assertEqual(restored["step"], 1)
            self.assertEqual(train_b.state_dict()["sample_cursor"], 1)
            actual_rng = (random.random(), float(np.random.random()), torch.rand(4))
            self.assertEqual(actual_rng[:2], expected_rng[:2])
            self.assertTrue(torch.equal(actual_rng[2], expected_rng[2]))

            batch_a = train_a.next_batch()
            batch_b = train_b.next_batch()
            self.assertTrue(torch.equal(batch_a["input_ids"], batch_b["input_ids"]))
            loss_a = trainer_a.train_step(batch_a)
            loss_b = trainer_b.train_step(batch_b)
            self.assertTrue(torch.equal(loss_a, loss_b),
                            f"next-step loss differs: {loss_a} != {loss_b}")
            self.assertEqual(trainer_a.step_number, 2)
            self.assertEqual(trainer_b.step_number, 2)
            self.assertEqual(trainer_a.streamed.model.optimizer_step(), 2)
            self.assertEqual(trainer_b.streamed.model.optimizer_step(), 2)
            self.assertEqual(train_a.state_dict()["sample_cursor"], 2)
            self.assertEqual(train_b.state_dict()["sample_cursor"], 2)
            self.assertEqual(_store_snapshot(Path(config_a.stream_dir)),
                             _store_snapshot(Path(config_b.stream_dir)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
