"""Versioned portable full-state checkpoints for block-streamed training."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

FORMAT = "pickmeme-streamed-full-state-v2"
SCHEMA_VERSION = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _implementation_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parent
    names = ("model.py", "memory_opt.py", "streaming.py", "train.py",
             "shard_data.py", "portable_checkpoint.py")
    return {name: sha256_file(package / name) for name in names}


def _write_json(path: Path, value: Any) -> None:
    payload = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True,
                          allow_nan=False) + "\n").encode("utf-8")
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def capture_rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _checkpoint_files(root: Path) -> list[dict]:
    return [{"path": item.relative_to(root).as_posix(), "size_bytes": item.stat().st_size,
             "sha256": sha256_file(item)}
            for item in sorted(root.rglob("*"))
            if item.is_file() and item.relative_to(root).as_posix() != "manifest.json"]


def validate_streamed_checkpoint(path: str | Path, expected_identity: dict | None = None) -> dict:
    root = Path(path)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported streamed full-state checkpoint schema")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("checkpoint manifest has no file index")
    listed_paths = [entry.get("path") for entry in entries]
    if len(set(listed_paths)) != len(listed_paths):
        raise ValueError("checkpoint manifest contains duplicate file paths")
    expected_paths = set(listed_paths)
    actual_paths = {item.relative_to(root).as_posix() for item in root.rglob("*")
                    if item.is_file() and item.relative_to(root).as_posix() != "manifest.json"}
    if expected_paths != actual_paths:
        raise ValueError("checkpoint contains missing or unindexed files")
    failures = []
    for entry in entries:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("checkpoint manifest contains unsafe relative path")
        item = root / relative
        if (item.stat().st_size != int(entry["size_bytes"])
                or sha256_file(item) != entry["sha256"]):
            failures.append(entry["path"])
    if failures:
        raise ValueError(f"checkpoint SHA-256/size check failed: {failures[:5]}")

    training = json.loads((root / "training_state.json").read_text(encoding="utf-8"))
    identity = json.loads((root / "identity.json").read_text(encoding="utf-8"))
    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    data_state = json.loads((root / "data_loader_state.json").read_text(encoding="utf-8"))
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("checkpoint dataset/tokenizer identity mismatch")
    if int(training["global_step"]) != int(manifest["global_step"]):
        raise ValueError("checkpoint global-step metadata mismatch")
    if int(manifest["global_step"]) < 0:
        raise ValueError("checkpoint global step cannot be negative")
    if int(manifest.get("optimizer_step", -1)) != int(manifest["global_step"]):
        raise ValueError("checkpoint optimizer/global step mismatch")
    if manifest.get("implementation_sha256") != _implementation_hashes():
        raise ValueError("checkpoint optimizer/model implementation identity mismatch")
    if data_state.get("format") != "pickmeme-phase22-loader-state-v1":
        raise ValueError("checkpoint data-loader state is missing or unsupported")
    if data_state.get("dataset_identity") != identity:
        raise ValueError("checkpoint data position belongs to a different dataset/tokenizer run")
    cursor = int(data_state.get("sample_cursor", -1))
    if (int(data_state.get("epoch", -1)) < 0
            or not 0 <= cursor <= int(identity.get("sample_count", -1))
            or int(data_state.get("batch_size", 0)) < 1
            or data_state.get("split") != identity.get("split")
            or int(data_state.get("max_seq_len", -1)) != int(identity.get("max_seq_len", -2))
            or data_state.get("order_policy") != "original Phase 2.2 index order; no shuffle"):
        raise ValueError("checkpoint data-loader position or order policy is invalid")

    model_cfg = configuration["model_config"]
    stream_cfg = configuration["stream_config"]
    if not model_cfg.get("tie_embeddings", False):
        raise ValueError("streamed full-state checkpoints require tied embeddings")
    if (stream_cfg.get("compute") != "fp32" or stream_cfg.get("storage") != "bf16"
            or stream_cfg.get("grad_storage") != "bf16"):
        raise ValueError("checkpoint compute/weight/gradient dtype differs from the approved stream path")
    layers = int(model_cfg["n_layers"])
    vocab_size = int(model_cfg["vocab_size"])
    d_model = int(model_cfg["d_model"])
    n_heads = int(model_cfg["n_heads"])
    kv_dim = int(model_cfg["n_kv_heads"]) * (d_model // n_heads)
    ffn_hidden = int(model_cfg["ffn_hidden"])
    expected_shapes = {"embed_tokens.weight": [vocab_size, d_model],
                       "norm.weight": [d_model]}
    block_shapes = [("attn_norm.weight", [d_model]),
                    ("attn.q_proj.weight", [d_model, d_model]),
                    ("attn.k_proj.weight", [kv_dim, d_model]),
                    ("attn.v_proj.weight", [kv_dim, d_model]),
                    ("attn.o_proj.weight", [d_model, d_model]),
                    ("ffn_norm.weight", [d_model]),
                    ("ffn.gate_proj.weight", [ffn_hidden, d_model]),
                    ("ffn.up_proj.weight", [ffn_hidden, d_model]),
                    ("ffn.down_proj.weight", [d_model, ffn_hidden])]
    for layer in range(layers):
        expected_shapes.update({f"blocks.{layer}.{name}": shape for name, shape in block_shapes})
    expected_weight_tensors = len(expected_shapes)
    weight_manifest_path = root / "weights" / "manifest.json"
    if not weight_manifest_path.is_file():
        raise ValueError("checkpoint weight-store manifest is missing")
    weight_manifest = json.loads(weight_manifest_path.read_text(encoding="utf-8"))
    weight_entries = weight_manifest.get("entries") or {}
    if set(weight_entries) != set(expected_shapes):
        raise ValueError("checkpoint model tensor-name coverage is incomplete")
    if (weight_manifest.get("dtype") != "bf16"
            or int(weight_manifest.get("tensors", -1)) != expected_weight_tensors):
        raise ValueError("checkpoint model weight file count/dtype mismatch")
    expected_weight_files = set()
    for name, shape in expected_shapes.items():
        entry = weight_entries[name]
        expected_file = name.replace(".", "__") + ".bin"
        expected_weight_files.add(expected_file)
        byte_size = math.prod(shape) * 2
        if (entry.get("file") != expected_file or entry.get("dtype") != "bf16"
                or entry.get("shape") != shape or int(entry.get("bytes", -1)) != byte_size):
            raise ValueError(f"checkpoint model tensor metadata mismatch: {name}")
        tensor_path = root / "weights" / expected_file
        if not tensor_path.is_file() or tensor_path.stat().st_size != byte_size:
            raise ValueError(f"checkpoint model tensor file missing or wrong size: {name}")
    actual_weight_files = {item.name for item in (root / "weights").glob("*.bin")}
    if actual_weight_files != expected_weight_files:
        raise ValueError("checkpoint model weight files contain missing or extra tensors")

    optimizer_root = root / "optimizer_state"
    state_dirs = sorted(item for item in optimizer_root.iterdir() if item.is_dir()) if optimizer_root.exists() else []
    global_step = int(training["global_step"])
    chunk_rows = math.ceil(vocab_size / 8)
    expected_state_names = {f"block_{index:02d}" for index in range(layers)}
    expected_state_names.update(f"embed_{index:02d}" for index in range(8)
                                if index * chunk_rows < vocab_size)
    state_summary = {}
    for folder in state_dirs:
        meta_path = folder / "meta.json"
        if not meta_path.is_file():
            raise ValueError(f"optimizer state metadata is missing: {folder.name}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if folder.name.startswith("block_"):
            try:
                layer = int(folder.name.split("_", 1)[1])
            except ValueError as exc:
                raise ValueError(f"invalid optimizer block folder: {folder.name}") from exc
            if not 0 <= layer < layers:
                raise ValueError(f"optimizer block index is out of range: {folder.name}")
            expected_names = [f"blocks.{layer}.{name}" for name, _ in block_shapes]
            expected_sizes = [math.prod(shape) * 2 for _, shape in block_shapes]
        elif folder.name.startswith("embed_"):
            try:
                chunk_index = int(folder.name.split("_", 1)[1])
            except ValueError as exc:
                raise ValueError(f"invalid optimizer embedding folder: {folder.name}") from exc
            if not 0 <= chunk_index < 8:
                raise ValueError(f"optimizer embedding index is out of range: {folder.name}")
            start = chunk_index * chunk_rows
            stop = min(start + chunk_rows, vocab_size)
            expected_names = [f"embed_tokens.weight[{start}:{stop}]"] if start < stop else []
            expected_sizes = [(stop - start) * d_model * 2] if start < stop else []
        else:
            raise ValueError(f"unknown optimizer state folder: {folder.name}")
        blocks = int(meta.get("blocks", -1))
        names = meta.get("parameter_names")
        if blocks != len(expected_names) or names != expected_names:
            raise ValueError(f"optimizer parameter-name mapping mismatch: {folder.name}")
        expected_m = {f"m_{index:03d}.bin" for index in range(blocks)}
        expected_v = {f"v_{index:03d}.bin" for index in range(blocks)}
        actual_files = {item.name for item in folder.iterdir() if item.is_file()}
        if actual_files != {"meta.json"} | expected_m | expected_v:
            raise ValueError(f"optimizer moment file coverage mismatch: {folder.name}")
        if meta.get("moment_dtype") != "bf16":
            raise ValueError(f"unexpected optimizer moment dtype in {folder.name}")
        if int(meta.get("step", -1)) != global_step:
            raise ValueError(f"optimizer step mismatch in {folder.name}")
        for index, size in enumerate(expected_sizes):
            if ((folder / f"m_{index:03d}.bin").stat().st_size != size
                    or (folder / f"v_{index:03d}.bin").stat().st_size != size):
                raise ValueError(f"optimizer moment tensor byte-size mapping mismatch: {folder.name}[{index}]")
        state_summary[folder.name] = {"step": int(meta["step"]), "blocks": blocks,
                                      "moment_dtype": meta["moment_dtype"],
                                      "parameter_names": names,
                                      "m_files": len(expected_m), "v_files": len(expected_v)}
    state_names = {folder.name for folder in state_dirs}
    if state_names and state_names != expected_state_names:
        raise ValueError("optimizer state folder names do not cover all blocks/embedding shards")
    if int(manifest.get("optimizer_state_folders", -1)) != len(state_dirs):
        raise ValueError("checkpoint optimizer state-folder manifest count mismatch")
    if global_step > 0 and state_names != expected_state_names:
        raise ValueError(f"expected optimizer state folders {sorted(expected_state_names)}; found {sorted(state_names)}")
    if global_step == 0 and state_dirs and any(int(v["step"]) != 0 for v in state_summary.values()):
        raise ValueError("fresh checkpoint has nonzero optimizer moment step")
    if int(training.get("tokens_seen", -1)) < 0 or int(training.get("epoch", -1)) < 0:
        raise ValueError("checkpoint training counters are invalid")
    if int(data_state.get("epoch", -1)) != int(training["epoch"]):
        raise ValueError("checkpoint trainer and data-loader epochs disagree")
    if "rng_state.pt" not in actual_paths:
        raise ValueError("checkpoint RNG state is missing")
    return {"manifest": manifest, "training_state": training, "data_loader_state": data_state,
            "identity": identity, "configuration": configuration,
            "optimizer_state_dirs": len(state_dirs), "optimizer_state": state_summary,
            "weight_tensors": expected_weight_tensors, "file_count": len(entries),
            "integrity_pass": True}


def save_streamed_checkpoint(trainer, path: str | Path, *, data_loader_state: dict,
                             training_state: dict, dataset_identity: dict) -> dict:
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"checkpoint target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    if temp.exists():
        raise FileExistsError(temp)
    model = trainer.model
    model.weights.flush_manifest()
    optimizer_step = model.optimizer_step()
    optimizer_step = 0 if optimizer_step is None else int(optimizer_step)
    if optimizer_step != int(trainer.step_number):
        raise ValueError(f"trainer/optimizer step mismatch: {trainer.step_number} != {optimizer_step}")
    state = {"global_step": int(trainer.step_number), "optimizer_step": optimizer_step,
             "tokens_seen": int(training_state.get("tokens_seen", 0)),
             "epoch": int(training_state.get("epoch", 0)),
             "training_config": training_state.get("training_config", {}),
             "extra": training_state.get("extra", {})}
    configuration = {"model_config": model.cfg.to_dict(),
                     "stream_config": trainer.config.to_dict()}
    try:
        temp.mkdir(parents=False, exist_ok=False)
        shutil.copytree(model.weights.root, temp / "weights")
        state_src = model.state_dir
        if state_src.is_dir():
            shutil.copytree(state_src, temp / "optimizer_state")
        else:
            (temp / "optimizer_state").mkdir()
        _write_json(temp / "training_state.json", state)
        _write_json(temp / "data_loader_state.json", data_loader_state)
        _write_json(temp / "identity.json", dataset_identity)
        _write_json(temp / "configuration.json", configuration)
        rng_path = temp / "rng_state.pt"
        with rng_path.open("wb") as handle:
            torch.save(capture_rng_state(), handle)
            handle.flush()
            os.fsync(handle.fileno())
        files = _checkpoint_files(temp)
        manifest = {"format": FORMAT, "schema_version": SCHEMA_VERSION,
                    "global_step": int(trainer.step_number),
                    "optimizer_step": optimizer_step,
                    "implementation_sha256": _implementation_hashes(),
                    "weight_tensors": len(model.weights.entries),
                    "optimizer_state_folders": len([p for p in (temp / "optimizer_state").iterdir() if p.is_dir()]),
                    "file_count": len(files), "files": files}
        _write_json(temp / "manifest.json", manifest)
        validate_streamed_checkpoint(temp, expected_identity=dataset_identity)
        os.replace(temp, target)
        return {"path": str(target), "format": FORMAT, "global_step": int(trainer.step_number),
                "file_count": len(files), "bytes": sum(entry["size_bytes"] for entry in files),
                "manifest_sha256": sha256_file(target / "manifest.json"), "atomic_rename": True}
    except Exception:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
        raise


def restore_streamed_checkpoint(path: str | Path, *, root: str | Path,
                                expected_identity: dict | None = None):
    """Restore to a new, empty root; never overwrite an existing store."""
    from .model import PickMemeConfig
    from .streaming import StreamConfig, StreamedTrainer

    checkpoint = Path(path)
    validated = validate_streamed_checkpoint(checkpoint, expected_identity=expected_identity)
    target = Path(root)
    if target.exists():
        raise FileExistsError(f"restore root must be new/empty: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.restore-{os.getpid()}-{uuid.uuid4().hex}")
    try:
        temp.mkdir(parents=False, exist_ok=False)
        shutil.copytree(checkpoint / "weights", temp / "weights")
        shutil.copytree(checkpoint / "optimizer_state", temp / "state")
        # A clean data/gradient workspace is created by BlockStreamedModel on load.
        os.replace(temp, target)
        configuration = validated["configuration"]
        stream_values = dict(configuration["stream_config"])
        stream_values["root"] = str(target)
        stream_values["betas"] = tuple(stream_values.get("betas", (0.9, 0.95)))
        trainer = StreamedTrainer(PickMemeConfig.from_dict(configuration["model_config"]),
                                  StreamConfig(**stream_values))
        expected_step = int(validated["training_state"]["global_step"])
        actual_optimizer_step = trainer.model.optimizer_step()
        actual_optimizer_step = 0 if actual_optimizer_step is None else int(actual_optimizer_step)
        if actual_optimizer_step != expected_step or trainer.step_number != 0:
            raise ValueError("restored optimizer/global-step state mismatch")
        trainer.step_number = expected_step
        trainer.history = list(validated["training_state"].get("extra", {}).get("history", []))
        rng_state = torch.load(checkpoint / "rng_state.pt", map_location="cpu", weights_only=False)
        restore_rng_state(rng_state)
        return trainer, validated
    except Exception:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        raise
