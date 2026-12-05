"""Memory optimisations for a 1B run that keep the architecture and gradients exact.

BlockStreamingAdamW keeps only the moments of the parameter it is updating in RAM; every
other block's moments live in a memory-mapped file on disk. Weights and gradients are bf16
where the optimizer state is bf16, and the arithmetic inside the update stays fp32.

The disk is real and slower than RAM: the streaming path trades step time for memory and is
labelled that way in the reports, never called "as fast as memory".
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch


def bf16_parameters(model: torch.nn.Module) -> int:
    """Cast every trainable tensor to bf16 in place and return how many were cast."""
    cast = 0
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point() and parameter.dtype != torch.bfloat16:
                parameter.data = parameter.data.to(torch.bfloat16)
                cast += 1
    return cast



def encode_bf16(array) -> "np.ndarray":
    """Round an fp32 array to the bf16 grid and return its 16-bit pattern.

    bf16 keeps the fp32 exponent, so a tiny second moment does not underflow the way it
    does in float16 (whose exponent is far smaller). Rounding is to nearest even.
    """
    bits = np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def decode_bf16(bits) -> "np.ndarray":
    return (np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


class BlockStreamingAdamW:
    """AdamW whose moment tensors live on disk, one parameter's moments in RAM at a time."""

    def __init__(self, parameters, lr: float = 3e-4, betas: tuple[float, float] = (0.9, 0.95),
                 eps: float = 1e-8, weight_decay: float = 0.1, state_dir: str | Path = "state",
                 moment_dtype: str = "bf16", parameter_names: list[str] | None = None) -> None:
        self.parameters = [p for p in parameters if p.requires_grad]
        self.parameter_names = list(parameter_names) if parameter_names is not None else None
        if self.parameter_names is not None and len(self.parameter_names) != len(self.parameters):
            raise ValueError("parameter_names must match trainable parameter count")
        self.lr, self.betas, self.eps = lr, betas, eps
        self.weight_decay = weight_decay
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bf16 = moment_dtype == "bf16"
        self.storage_dtype = np.uint16 if self.bf16 else np.float32
        self.shapes = [tuple(p.shape) for p in self.parameters]
        self.meta_path = self.dir / "meta.json"
        if self.meta_path.exists():
            metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.step_count = int(metadata.get("step", 0))
            stored_names = metadata.get("parameter_names")
            if (self.parameter_names is not None and stored_names is not None
                    and list(stored_names) != self.parameter_names):
                raise ValueError("optimizer parameter mapping differs from saved state")
        else:
            self.step_count = 0
        self.m_paths = [self.dir / f"m_{index:03d}.bin" for index in range(len(self.parameters))]
        self.v_paths = [self.dir / f"v_{index:03d}.bin" for index in range(len(self.parameters))]
        for path, shape in zip(self.m_paths + self.v_paths, self.shapes + self.shapes):
            if not path.exists():
                with path.open("wb") as handle:
                    handle.truncate(int(np.prod(shape) or 1) * np.dtype(self.storage_dtype).itemsize)

    def reset_state(self) -> int:
        """Zero the moments on disk, so a fresh run starts with a fresh optimiser."""
        zeroed = 0
        for path, shape in zip(self.m_paths + self.v_paths, self.shapes + self.shapes):
            count = int(np.prod(shape) or 1)
            with path.open("wb") as handle:
                handle.write(b"\x00" * (count * np.dtype(self.storage_dtype).itemsize))
                handle.flush()
                os.fsync(handle.fileno())
            zeroed += 1
        self.step_count = 0
        return zeroed

    def moments_at(self, index: int, shape) -> tuple[torch.Tensor, torch.Tensor]:
        first, second = self._moments(index)
        decoded_first = decode_bf16(first) if self.bf16 else np.array(first,
                                                                      dtype=np.float32)
        decoded_second = decode_bf16(second) if self.bf16 else np.array(second,
                                                                        dtype=np.float32)
        return (torch.from_numpy(decoded_first).reshape(shape),
                torch.from_numpy(decoded_second).reshape(shape))

    def moments_of(self, parameter) -> tuple[torch.Tensor, torch.Tensor]:
        """The stored moments for one parameter, read back as fp32 tensors."""
        index = next(position for position, item in enumerate(self.parameters)
                       if item is parameter)
        first, second = self._moments(index)
        return (torch.from_numpy(np.array(first, dtype=np.float32)).reshape(parameter.shape),
                torch.from_numpy(np.array(second, dtype=np.float32)).reshape(parameter.shape))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.parameters:
            if set_to_none:
                parameter.grad = None
            elif parameter.grad is not None:
                parameter.grad.zero_()

    def _moments(self, index: int):
        shape = self.shapes[index]
        moments = []
        for path in (self.m_paths[index], self.v_paths[index]):
            if shape:
                moments.append(np.memmap(path, dtype=self.storage_dtype, mode="r+", shape=shape))
            else:
                moments.append(np.memmap(path, dtype=self.storage_dtype, mode="r+", shape=(1,)))
        return moments

    @torch.no_grad()
    def step(self) -> dict:
        beta1, beta2 = self.betas
        correction1 = 1.0 - beta1 ** (self.step_count + 1)
        correction2 = 1.0 - beta2 ** (self.step_count + 1)
        touched = 0
        for index, parameter in enumerate(self.parameters):
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().float()
            first, second = self._moments(index)
            first_tensor = torch.from_numpy(
                decode_bf16(np.asarray(first)) if self.bf16
                else np.asarray(first, dtype=np.float32)).float()
            second_tensor = torch.from_numpy(
                decode_bf16(np.asarray(second)) if self.bf16
                else np.asarray(second, dtype=np.float32)).float()
            first_tensor.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            second_tensor.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            np.copyto(first, encode_bf16(first_tensor.numpy()) if self.bf16
                      else first_tensor.numpy())
            np.copyto(second, encode_bf16(second_tensor.numpy()) if self.bf16
                      else second_tensor.numpy())
            first.flush()
            second.flush()
            update = (first_tensor / correction1) / (
                (second_tensor / correction2).sqrt() + self.eps)
            if self.weight_decay:
                update = update + self.weight_decay * parameter.detach().float()
            parameter.add_((update * self.lr).to(parameter.dtype), alpha=-1.0)
            del first, second
            touched += 1
        self.step_count += 1
        self.save_state()
        return {"step": self.step_count, "updated": touched}

    def save_state(self) -> dict:
        """Persist the step counter, so a new optimiser resumes the bias correction."""
        self.meta_path.write_text(json.dumps({"step": self.step_count,
                                                 "moment_dtype": "bf16" if self.bf16 else "fp32",
                                                 "blocks": len(self.parameters),
                                                 "parameter_names": self.parameter_names}, indent=2),
                                         encoding="utf-8")
        return {"step": self.step_count}

    def load_state(self, expected_step: int | None = None) -> dict:
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.step_count = int(meta.get("step", 0))
        return {"step": self.step_count,
                "matches": expected_step is None or self.step_count == expected_step}

    def state_description(self) -> dict:
        size = sum(path.stat().st_size for path in self.m_paths + self.v_paths)
        return {"state_dir": str(self.dir), "blocks": len(self.parameters),
                "state_megabytes": round(size / 1048576, 1),
                "moment_dtype": "bf16" if self.bf16 else "fp32",
                "one_block_in_ram_megabytes": round(size / 1048576 / max(1, len(self.parameters)), 1)}


class BlockRecompute:
    """Recompute each block in the backward pass so its activations are not all kept."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def run(self, block, hidden, cos, sin, mask):
        if not self.enabled or not torch.is_grad_enabled():
            return block(hidden, cos, sin, mask)
        return torch.utils.checkpoint.checkpoint(block, hidden, cos, sin, mask,
                                                  use_reentrant=False)


def save_sharded(model: torch.nn.Module, directory: str | Path, config: dict) -> dict:
    """Write each tensor to its own file, so a save does not double the weight memory."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written = 0
    total = 0
    for name, tensor in model.state_dict().items():
        path = target / (name.replace(".", "__") + ".bin")
        array = tensor.detach().cpu().float().numpy()
        array.tofile(path)
        written += 1
        total += path.stat().st_size
    manifest = {"format": "pickmeme-sharded-v1", "files": written,
                "bytes": total, "config": config,
                "index": sorted(path.name for path in target.glob("*.bin"))}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    return manifest


def load_sharded(model: torch.nn.Module, directory: str | Path) -> dict:
    target = Path(directory)
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    loaded = 0
    state = model.state_dict()
    with torch.no_grad():
        for name, tensor in state.items():
            path = target / (name.replace(".", "__") + ".bin")
            array = np.fromfile(path, dtype=np.float32).reshape(tuple(tensor.shape) or (1,))
            tensor.copy_(torch.from_numpy(array).to(tensor.dtype).reshape(tensor.shape))
            loaded += 1
    return {"files": manifest.get("files"), "loaded": loaded,
            "config": manifest.get("config")}
