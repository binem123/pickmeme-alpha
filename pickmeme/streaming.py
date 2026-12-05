"""True block-streamed training for 1B on this CPU with 8 GB of RAM.

Nothing of the model is resident as a whole. Every weight, every gradient and every
optimizer moment lives in its own file on disk:

  forward  : one block at a time, no autograd graph, each block's input activations kept
  backward : the same block recomputed with autograd, its gradients written to disk and
             freed, then its input gradient handed to the previous block
  head     : the tied embedding head is a vocabulary-sharded cross entropy over 8192-row
             shards; its gradient is accumulated into the embedding's shard rows
  update   : BlockStreamingAdamW per block, moments memory-mapped, weights written back
  compute  : weights and moments are stored bf16; the linear algebra is done in fp32
             because that path is about a hundred times faster on this CPU
"""
from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .memory_opt import (BlockStreamingAdamW, BlockRecompute, bf16_parameters,
                          decode_bf16, encode_bf16)
from .model import Block, PickMemeConfig, PickMemeLM, RMSNorm, RotaryCache, causal_mask


@dataclass
class StreamConfig:
    root: str = "runs/streamed"
    compute: str = "fp32"
    storage: str = "bf16"
    grad_storage: str = "bf16"
    shard_rows: int = 8192
    threads: int = 2
    seed: int = 11
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8

    def to_dict(self) -> dict:
        return {"root": self.root, "compute": self.compute, "storage": self.storage,
                "grad_storage": self.grad_storage, "shard_rows": self.shard_rows,
                "threads": self.threads, "seed": self.seed,
                "learning_rate": self.learning_rate, "weight_decay": self.weight_decay,
                "betas": list(self.betas), "eps": self.eps}


def optimizer_step_counter(state_dir: str | Path, expected_folders: int | None = None) -> int:
    """The step counter every optimizer state folder agrees on."""
    folder = Path(state_dir)
    metas = sorted(folder.glob("*/meta.json"))
    if not metas:
        raise RuntimeError(f"no optimizer metadata under {folder}")
    steps = {}
    for path in metas:
        payload = json.loads(path.read_text(encoding="utf-8"))
        steps[path.parent.name] = int(payload.get("step", 0))
    values = set(steps.values())
    if len(values) != 1:
        raise RuntimeError(f"optimizer metadata steps disagree: {steps}")
    if expected_folders is not None and len(metas) != expected_folders:
        raise RuntimeError(f"expected {expected_folders} optimizer state folders, "
                            f"found {len(metas)}")
    return values.pop()


class TensorStore:
    """Per-tensor shard files: a tensor is written from fp32 and read back exactly."""

    def __init__(self, root: str | Path, dtype: str = "bf16") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dtype = dtype
        self.entries: dict[str, dict] = {}
        self.manifest_path = self.root / "manifest.json"
        if self.manifest_path.exists():
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.entries = payload.get("entries") or {}

    @property
    def numpy_dtype(self):
        return np.uint16 if self.dtype == "bf16" else np.float32

    def path_of(self, name: str) -> Path:
        return self.root / (name.replace(".", "__") + ".bin")

    def write(self, name: str, tensor) -> dict:
        path = self.path_of(name)
        values = tensor.detach().float().cpu().numpy()
        payload = encode_bf16(values) if self.dtype == "bf16" else values.astype(np.float32)
        with path.open("wb") as handle:
            handle.write(payload.tobytes())
        entry = {"file": path.name, "shape": list(tensor.shape),
                 "bytes": path.stat().st_size, "dtype": self.dtype}
        self.entries[name] = entry
        return entry

    def read(self, name: str) -> torch.Tensor:
        entry = self.entries[name]
        handle = np.memmap(self.path_of(name), dtype=self.numpy_dtype, mode="r",
                            shape=tuple(entry["shape"]))
        raw = np.asarray(handle)
        decoded = decode_bf16(raw) if self.dtype == "bf16" else raw.astype(np.float32)
        tensor = torch.from_numpy(np.array(decoded)).reshape(entry["shape"])
        del handle
        return tensor

    def read_bits(self, name: str) -> torch.Tensor:
        """The bf16 tensor as stored, without an fp32 copy."""
        entry = self.entries[name]
        handle = np.memmap(self.path_of(name), dtype=self.numpy_dtype, mode="r",
                            shape=tuple(entry["shape"]))
        raw = np.array(handle, dtype=np.uint16 if self.dtype == "bf16" else np.float32)
        del handle
        if self.dtype == "bf16":
            return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(raw)

    def view(self, name: str) -> np.memmap:
        entry = self.entries[name]
        return np.memmap(self.path_of(name), dtype=self.numpy_dtype, mode="r",
                          shape=tuple(entry["shape"]))

    def total_bytes(self) -> int:
        return sum(int(entry["bytes"]) for entry in self.entries.values())

    def flush_manifest(self) -> dict:
        manifest = {"format": "pickmeme-stream-store-v1", "dtype": self.dtype,
                    "tensors": len(self.entries), "bytes": self.total_bytes(),
                    "entries": self.entries}
        self.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
        return manifest


class BlockStreamedModel:
    """The 1B model held on disk and executed one block at a time."""

    def __init__(self, cfg: PickMemeConfig, config: StreamConfig) -> None:
        self.cfg = cfg
        self.config = config
        self.root = Path(config.root)
        self.weights = TensorStore(self.root / "weights", config.storage)
        self.gradients = TensorStore(self.root / "gradients", config.grad_storage)
        self.state_dir = self.root / "state"
        self.head_dir = self.root / "head"
        self.head_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_grad_path = self.head_dir / "embedding_grad.fp32"
        self.dtype = torch.float32 if config.compute == "fp32" else torch.bfloat16
        self.rotary = RotaryCache(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)

    # ---- construction -----------------------------------------------------

    def build(self, seed: int | None = None) -> dict:
        """Write the model to disk block by block, with PickMemeLM's own initialisation."""
        existing = len(self.weights.entries)
        if existing == 1 + self.cfg.n_layers * 9 + 1:
            self.allocate_embedding_grad()
            return {"tensors": existing, "bytes": self.weights.total_bytes(),
                    "embedding": self.weights.entries["embed_tokens.weight"]["bytes"],
                    "seed": None, "reused": True}
        seed = self.config.seed if seed is None else seed
        torch.manual_seed(seed)
        scale = (2 * self.cfg.n_layers) ** -0.5
        embedding = nn.Embedding(self.cfg.vocab_size, self.cfg.d_model)
        nn.init.normal_(embedding.weight, mean=0.0, std=self.cfg.init_std)
        written = self.weights.write("embed_tokens.weight", embedding.weight)
        del embedding
        for index in range(self.cfg.n_layers):
            block = Block(self.cfg)
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            with torch.no_grad():
                block.attn.o_proj.weight.mul_(scale)
                block.ffn.down_proj.weight.mul_(scale)
            for name, parameter in block.named_parameters():
                self.weights.write(f"blocks.{index}.{name}", parameter)
            del block
        norm = RMSNorm(self.cfg.d_model, self.cfg.rms_eps)
        self.weights.write("norm.weight", norm.weight)
        manifest = self.weights.flush_manifest()
        self.allocate_embedding_grad()
        return {"tensors": manifest["tensors"], "bytes": manifest["bytes"],
                "embedding": written["bytes"], "seed": seed}

    def allocate_embedding_grad(self) -> dict:
        size = self.cfg.vocab_size * self.cfg.d_model * 4
        with self.embedding_grad_path.open("wb") as handle:
            handle.truncate(size)
        target = np.memmap(self.embedding_grad_path, dtype=np.float32, mode="r+",
                            shape=(self.cfg.vocab_size, self.cfg.d_model))
        target[:] = 0.0
        target.flush()
        del target
        return {"bytes": size, "fresh": True}

    # ---- block residency --------------------------------------------------

    def load_block(self, index: int) -> Block:
        block = Block(self.cfg)
        with torch.no_grad():
            for name, parameter in block.named_parameters():
                values = self.weights.read(f"blocks.{index}.{name}")
                parameter.copy_(values.reshape(parameter.shape))
        return block.to(self.dtype)

    def save_block(self, index: int, block) -> int:
        written = 0
        for name, parameter in block.named_parameters():
            self.weights.write(f"blocks.{index}.{name}", parameter)
            written += 1
        return written

    def load_norm(self) -> RMSNorm:
        norm = RMSNorm(self.cfg.d_model, self.cfg.rms_eps)
        with torch.no_grad():
            norm.weight.copy_(self.weights.read("norm.weight").reshape(norm.weight.shape))
        return norm.to(self.dtype)

    def save_norm(self, norm: RMSNorm) -> None:
        self.weights.write("norm.weight", norm.weight)

    def embedding_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Gather only the rows the batch uses out of the on-disk table."""
        view = self.weights.view("embed_tokens.weight")
        unique = torch.unique(ids.reshape(-1))
        rows = np.array(view[unique.numpy()])
        del view
        decoded = decode_bf16(rows) if self.config.storage == "bf16" else rows
        table = torch.from_numpy(np.array(decoded))
        position = torch.searchsorted(unique, ids.reshape(-1))
        gathered = table[position].reshape(*ids.shape, self.cfg.d_model)
        return gathered.to(self.dtype)

    # ---- forward ----------------------------------------------------------

    def stream_forward(self, input_ids: torch.Tensor) -> dict:
        batch, seq = input_ids.shape
        cos, sin = self.rotary.to("cpu", self.dtype)
        cos, sin = cos[:seq], sin[:seq]
        mask = causal_mask(seq, "cpu", self.dtype)
        hidden = self.embedding_rows(input_ids)
        reserved: list[torch.Tensor] = []
        with torch.no_grad():
            for index in range(self.cfg.n_layers):
                reserved.append(hidden.detach().clone())
                block = self.load_block(index)
                hidden = block(hidden, cos, sin, mask)
                del block
        return {"ids": input_ids, "last": hidden.detach(), "block_inputs": reserved,
                "cos": cos, "sin": sin, "mask": mask}

    # ---- sharded tied head ------------------------------------------------

    def shard_bounds(self):
        for start in range(0, self.cfg.vocab_size, self.config.shard_rows):
            yield start, min(start + self.config.shard_rows, self.cfg.vocab_size)

    def table_shard(self, start: int, stop: int) -> torch.Tensor:
        view = self.weights.view("embed_tokens.weight")
        rows = np.array(view[start:stop])
        del view
        decoded = decode_bf16(rows) if self.config.storage == "bf16" else rows
        return torch.from_numpy(np.array(decoded))

    def head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """The whole vocabulary logits: only for parity checks on small models."""
        flat = hidden[:, :-1, :].reshape(-1, hidden.size(-1)).float()
        pieces = []
        for start, stop in self.shard_bounds():
            weight = self.table_shard(start, stop)
            pieces.append(flat @ weight.transpose(0, 1))
            del weight
        return torch.cat(pieces, dim=-1)

    def add_embedding_grad(self, start: int, stop: int, values: torch.Tensor) -> None:
        target = np.memmap(self.embedding_grad_path, dtype=np.float32, mode="r+",
                            shape=(self.cfg.vocab_size, self.cfg.d_model))
        block = values.detach().float().numpy()
        step = 1024
        for offset in range(0, stop - start, step):
            edge = min(offset + step, stop - start)
            target[start + offset:start + edge] += block[offset:edge]
        target.flush()
        del target

    def scatter_embedding_grad(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        flat_ids = ids.reshape(-1).numpy()
        flat_values = values.detach().float().reshape(-1, self.cfg.d_model).numpy()
        target = np.memmap(self.embedding_grad_path, dtype=np.float32, mode="r+",
                            shape=(self.cfg.vocab_size, self.cfg.d_model))
        np.add.at(target, flat_ids, flat_values)
        target.flush()
        del target

    def head_loss_and_grad(self, hidden: torch.Tensor, labels: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vocabulary-sharded cross entropy: loss and d/d(hidden), no full logits."""
        rows = labels[:, 1:].reshape(-1)
        flat = hidden[:, :-1, :].reshape(-1, hidden.size(-1)).float()
        valid = rows >= 0
        count = int(valid.sum())
        if count == 0:
            raise ValueError("no labelled position in this batch")
        lse = torch.full((flat.size(0),), -math.inf)
        target = torch.zeros(flat.size(0))
        for start, stop in self.shard_bounds():
            weight = self.table_shard(start, stop)
            logits = flat @ weight.transpose(0, 1)
            lse = torch.logaddexp(lse, torch.logsumexp(logits, dim=-1))
            pick = valid & (rows >= start) & (rows < stop)
            if bool(pick.any()):
                target[pick] = logits[pick, rows[pick] - start]
            del logits, weight
        loss = (lse[valid] - target[valid]).mean()
        d_flat = torch.zeros_like(flat)
        scale = 1.0 / count
        for start, stop in self.shard_bounds():
            weight = self.table_shard(start, stop)
            logits = flat @ weight.transpose(0, 1)
            probs = torch.exp(logits - lse[:, None])
            probs[~valid] = 0.0
            probs = probs * scale
            pick = valid & (rows >= start) & (rows < stop)
            if bool(pick.any()):
                probs[pick, rows[pick] - start] -= scale
            d_flat += probs @ weight
            self.add_embedding_grad(start, stop, probs.transpose(0, 1) @ flat)
            del logits, probs, weight
        d_hidden = torch.zeros_like(hidden)
        d_hidden[:, :-1, :] = d_flat.reshape(hidden.size(0), hidden.size(1) - 1,
                                              hidden.size(-1)).to(hidden.dtype)
        return loss, d_hidden

    # ---- backward ---------------------------------------------------------

    def stream_backward(self, state: dict, labels: torch.Tensor,
                        keep: bool = False) -> dict:
        clock = time.perf_counter()
        hidden = state["last"].detach().requires_grad_(True)
        norm = self.load_norm()
        norm_out = norm(hidden)
        loss, d_norm = self.head_loss_and_grad(norm_out, labels)
        grads = torch.autograd.grad(norm_out, [hidden, norm.weight], grad_outputs=d_norm)
        d_hidden = grads[0].detach()
        raw: dict[str, torch.Tensor] = {}
        if keep:
            raw["norm.weight"] = grads[1].detach().clone()
        else:
            self.gradients.write("norm.weight", grads[1])
        del grads
        order: list[int] = []
        block_seconds: list[float] = []
        for index in reversed(range(self.cfg.n_layers)):
            block_clock = time.perf_counter()
            block = self.load_block(index)
            block_in = state["block_inputs"][index].detach().requires_grad_(True)
            out = block(block_in, state["cos"], state["sin"], state["mask"])
            named = list(block.named_parameters())
            parameters = [parameter for _, parameter in named]
            grads = torch.autograd.grad(out, [block_in] + parameters, grad_outputs=d_hidden,
                                          retain_graph=False, allow_unused=False)
            d_hidden = grads[0].detach()
            for (name, _), grad in zip(named, grads[1:]):
                if keep:
                    raw[f"blocks.{index}.{name}"] = grad.detach().clone()
                else:
                    self.gradients.write(f"blocks.{index}.{name}", grad)
            del out, block, block_in, grads, parameters
            order.append(index)
            block_seconds.append(round(time.perf_counter() - block_clock, 3))
        self.scatter_embedding_grad(state["ids"], d_hidden)
        self.save_norm(norm)
        result = {"loss": float(loss.detach()), "order": order,
                  "blocks": len(order), "block_seconds": block_seconds,
                  "seconds": round(time.perf_counter() - clock, 3)}
        if keep:
            result["raw_grads"] = raw
            result["raw_d_hidden"] = d_hidden.detach().clone()
        return result


    # ---- update -----------------------------------------------------------

    def read_block_grads(self, index: int, block) -> int:
        read = 0
        for name, parameter in block.named_parameters():
            parameter.grad = self.gradients.read(f"blocks.{index}.{name}")
            read += 1
        return read

    def embedding_grad_tensor(self) -> torch.Tensor:
        chunks = []
        target = np.memmap(self.embedding_grad_path, dtype=np.float32, mode="r",
                            shape=(self.cfg.vocab_size, self.cfg.d_model))
        for start in range(0, self.cfg.vocab_size, self.config.shard_rows):
            stop = min(start + self.config.shard_rows, self.cfg.vocab_size)
            chunks.append(torch.from_numpy(np.array(target[start:stop])).to(torch.bfloat16))
        del target
        return torch.cat(chunks, dim=0)

    def update(self, learning_rate: float, step_number: int = 0) -> dict:
        clock = time.perf_counter()
        updated = 0
        seconds: list[float] = []
        for index in range(self.cfg.n_layers):
            block_clock = time.perf_counter()
            block = self.load_block(index)
            self.read_block_grads(index, block)
            named_parameters = list(block.named_parameters())
            optimizer = BlockStreamingAdamW(
                [parameter for _, parameter in named_parameters], lr=learning_rate,
                betas=self.config.betas, eps=self.config.eps,
                weight_decay=self.config.weight_decay, moment_dtype="bf16",
                parameter_names=[f"blocks.{index}.{name}" for name, _ in named_parameters],
                state_dir=self.state_dir / f"block_{index:02d}")
            optimizer.step()
            self.save_block(index, block)
            updated += 1
            seconds.append(round(time.perf_counter() - block_clock, 3))
            del block, optimizer
        chunk = math.ceil(self.cfg.vocab_size / 8)
        weight_view = np.memmap(self.weights.path_of("embed_tokens.weight"),
                                 dtype=self.weights.numpy_dtype, mode="r+",
                                 shape=(self.cfg.vocab_size, self.cfg.d_model))
        grad_view = np.memmap(self.embedding_grad_path, dtype=np.float32, mode="r",
                               shape=(self.cfg.vocab_size, self.cfg.d_model))
        embedding_state = None
        embedding_rows = 0
        for index in range(8):
            start = index * chunk
            stop = min(start + chunk, self.cfg.vocab_size)
            if start >= stop:
                continue
            weight = torch.from_numpy(
                decode_bf16(np.asarray(weight_view[start:stop]))).clone()
            weight = weight.requires_grad_(True)
            weight.grad = torch.from_numpy(np.array(grad_view[start:stop])).to(
                weight.dtype)
            optimizer = BlockStreamingAdamW(
                [weight], lr=learning_rate, betas=self.config.betas, eps=self.config.eps,
                weight_decay=self.config.weight_decay, moment_dtype="bf16",
                parameter_names=[f"embed_tokens.weight[{start}:{stop}]"],
                state_dir=self.state_dir / f"embed_{index:02d}")
            optimizer.step()
            np.copyto(weight_view[start:stop],
                      encode_bf16(weight.detach().float().numpy()))
            weight_view.flush()
            embedding_state = optimizer.state_description()
            embedding_rows += stop - start
            updated += 1
            del weight, optimizer
        del weight_view, grad_view
        self.weights.flush_manifest()
        self.gradients.flush_manifest()
        return {"step": step_number, "tensors_updated": updated,
                "embedding_rows": embedding_rows,
                "seconds": round(time.perf_counter() - clock, 3),
                "block_seconds": seconds, "embedding_state": embedding_state,
                "optimizer": "BlockStreamingAdamW"}

    # ---- one streamed step ------------------------------------------------

    def optimizer_step(self) -> int | None:
        """The optimizer's own step counter, read from every state folder."""
        try:
            return optimizer_step_counter(self.state_dir, self.cfg.n_layers + 8)
        except RuntimeError:
            if not self.state_dir.exists() or not list(self.state_dir.glob("*/meta.json")):
                return None
            raise

    def step(self, batch: dict, learning_rate: float | None = None,
             step_number: int = 0) -> dict:
        clock = time.perf_counter()
        rate = self.config.learning_rate if learning_rate is None else learning_rate
        self.allocate_embedding_grad()
        forward_clock = time.perf_counter()
        state = self.stream_forward(batch["input_ids"])
        forward_seconds = round(time.perf_counter() - forward_clock, 3)
        backward = self.stream_backward(state, batch["labels"])
        update = self.update(rate, step_number)
        state.clear()
        return {"loss": backward["loss"], "forward_seconds": forward_seconds,
                "backward_seconds": backward["seconds"], "update_seconds": update["seconds"],
                "block_backward_seconds": backward["block_seconds"],
                "block_update_seconds": update["block_seconds"],
                "order_len": len(backward["order"]),
                "order_tail": backward["order"][:3] + backward["order"][-3:],
                "tensors_updated": update["tensors_updated"],
                "seconds": round(time.perf_counter() - clock, 3),
                "optimizer": update["optimizer"]}

    # ---- sharded checkpoint ----------------------------------------------

    def save(self, path: str | Path, step: int, extra: dict | None = None) -> dict:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        weights = self.weights.flush_manifest()
        copied = 0
        for entry in weights.get("entries", {}).values():
            relative = entry.get("file")
            if not relative:
                continue
            shutil.copy2(self.weights.root / relative, target / relative)
            copied += 1
        (target / "tensors.json").write_text(
            json.dumps({"copied": copied}, indent=2), encoding="utf-8")
        summary = {"format": "pickmeme-streamed-checkpoint-v1", "step": step,
                   "config": self.config.to_dict(), "model": self.cfg.to_dict(),
                   "weights": {"tensors": weights["tensors"], "bytes": weights["bytes"]},
                   "moments": {folder.name: json.loads(
                       (folder / "meta.json").read_text(encoding="utf-8"))
                               for folder in sorted(self.state_dir.glob("*"))
                               if (folder / "meta.json").exists()},
                   "extra": extra or {}, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (target / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
        return {"path": str(target), "step": step, "bytes": weights["bytes"],
                "optimizers": len(summary["moments"])}

    def resume(self, path: str | Path) -> dict:
        target = Path(path)
        summary = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if summary.get("format") != "pickmeme-streamed-checkpoint-v1":
            raise ValueError("not a streamed checkpoint")
        steps = {name: int(meta.get("step", 0)) for name, meta in summary["moments"].items()}
        live = {}
        for folder in sorted(self.state_dir.glob("*")):
            meta_path = folder / "meta.json"
            if meta_path.exists():
                live[folder.name] = int(json.loads(meta_path.read_text(encoding="utf-8"))
                                         .get("step", 0))
        return {"step": summary.get("step"), "moments_steps_of_checkpoint": steps,
                "moments_steps_on_disk": live, "same": steps == live,
                "weights": summary.get("weights")}


def count_parameters(cfg: PickMemeConfig) -> int:
    return cfg.estimated_parameters()["total_tied" if cfg.tie_embeddings else "total_untied"]


class StreamedTrainer:
    """A trainer that only ever runs the block-streamed path, never torch.optim.AdamW."""

    def __init__(self, cfg: PickMemeConfig, config: StreamConfig,
                 build_seed: int | None = None) -> None:
        self.cfg = cfg
        self.config = config
        self.model = BlockStreamedModel(cfg, config)
        self.built = self.model.build(build_seed)
        self.step_number = 0
        self.history: list[dict] = []

    def describe(self) -> dict:
        return {"parameters": count_parameters(self.cfg), "layers": self.cfg.n_layers,
                "sequence": self.cfg.max_seq_len, "compute": self.config.compute,
                "storage": self.config.storage, "gradient_storage": self.config.grad_storage,
                "shard_rows": self.config.shard_rows,
                "weights_bytes": self.model.weights.total_bytes(),
                "gradients_bytes": self.model.gradients.total_bytes(),
                "embedding_grad_bytes": self.model.embedding_grad_path.stat().st_size
                                        if self.model.embedding_grad_path.exists() else 0,
                "optimizer": "BlockStreamingAdamW", "layers_streamed": True,
                "uses_torch_optim": False, "built": self.built}

    def train_step(self, batch: dict) -> dict:
        result = self.model.step(batch, self.config.learning_rate, self.step_number)
        self.step_number += 1
        optimizer_step = self.model.optimizer_step()
        if optimizer_step is not None:
            self.step_number = int(optimizer_step)
            result["optimizer_step"] = self.step_number
        record = {"step": self.step_number, **result}
        self.history.append(record)
        return record

    def save(self, path: str | Path) -> dict:
        return self.model.save(path, self.step_number, {"history": self.history[-5:]})

    def resume(self, path: str | Path) -> dict:
        result = self.model.resume(path)
        optimizer_step = self.model.optimizer_step()
        if optimizer_step is not None:
            self.step_number = int(optimizer_step)
        result["trainer_step"] = self.step_number
        return result

    def initialize_from_model(self, model) -> dict:
        """Copy an already-created model to the streamed store (small models/tests)."""
        if model.cfg.to_dict() != self.cfg.to_dict():
            raise ValueError("model configuration differs from streamed store")
        written = 0
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                self.model.weights.write(name, tensor)
                written += 1
        manifest = self.model.weights.flush_manifest()
        self.built = {"tensors": written, "bytes": manifest["bytes"],
                      "embedding": self.model.weights.entries["embed_tokens.weight"]["bytes"],
                      "seed": None, "reused": False, "initialized_from_model": True}
        self.model.allocate_embedding_grad()
        return self.built

    def save_checkpoint(self, path: str | Path, *, data_loader_state: dict,
                        training_state: dict, dataset_identity: dict) -> dict:
        from .portable_checkpoint import save_streamed_checkpoint

        return save_streamed_checkpoint(self, path, data_loader_state=data_loader_state,
                                        training_state=training_state,
                                        dataset_identity=dataset_identity)

    @classmethod
    def from_full_checkpoint(cls, path: str | Path, *, root: str | Path,
                             expected_identity: dict | None = None):
        from .portable_checkpoint import restore_streamed_checkpoint

        return restore_streamed_checkpoint(path, root=root,
                                           expected_identity=expected_identity)
