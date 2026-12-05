"""PickMeme Alpha model: own config, own layers, own tensors, random init.

Shape: vocab 65536 (tied) · d_model 2048 · 20 layers · 16 heads / 4 kv heads ·
head_dim 128 · SwiGLU 5632 · RoPE 1e5 · RMSNorm · max_seq 4096.
Closed form total: 134217728 + 20*45092864 + 2048 = 1036077056 params.
The counting functions below recount from the real tensors and compare to that.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class PickMemeConfig:
    vocab_size: int = 65536
    d_model: int = 2048
    n_layers: int = 20
    n_heads: int = 16
    n_kv_heads: int = 4
    ffn_hidden: int = 5632
    max_seq_len: int = 4096
    rope_theta: float = 100000.0
    rms_eps: float = 1e-5
    tie_embeddings: bool = True
    init_std: float = 0.02
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2

    def __post_init__(self) -> None:
        if self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("head counts must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must divide by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def attention_group(self) -> int:
        return self.n_heads // self.n_kv_heads

    def estimated_parameters(self) -> dict[str, int]:
        emb = self.vocab_size * self.d_model
        per_layer = (self.d_model * self.d_model + 2 * self.kv_dim * self.d_model
                     + self.d_model * self.d_model + 3 * self.d_model * self.ffn_hidden
                     + 2 * self.d_model)
        total = emb + per_layer * self.n_layers + self.d_model
        return {"embeddings": emb, "per_layer": per_layer, "total_tied": total,
                "total_untied": total + emb}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PickMemeConfig":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in data.items() if key in known})

    def with_overrides(self, **overrides) -> "PickMemeConfig":
        return replace(self, **overrides)


ARCH_1B = PickMemeConfig()
ARCH_SMOKE = PickMemeConfig(vocab_size=4096, d_model=256, n_layers=4, n_heads=4, n_kv_heads=2,
                            ffn_hidden=704, max_seq_len=512)
ARCH_LAB = PickMemeConfig(vocab_size=2048, d_model=384, n_layers=6, n_heads=6,
                            n_kv_heads=2, ffn_hidden=1056, max_seq_len=192)
PRESETS = {"1b": ARCH_1B, "smoke": ARCH_SMOKE, "lab": ARCH_LAB}


def preset(name: str) -> PickMemeConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; known: {sorted(PRESETS)}")
    return PRESETS[name]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        variance = hidden.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normed = hidden * torch.rsqrt(variance + self.eps).to(hidden.dtype)
        return normed * self.weight


class RotaryCache:
    def __init__(self, head_dim: int, max_seq_len: int, theta: float) -> None:
        if head_dim % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        self.cos = angles.cos()
        self.sin = angles.sin()

    def to(self, device, dtype):
        return self.cos.to(device=device, dtype=dtype), self.sin.to(device=device, dtype=dtype)


def rotate_positions(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = tensor[..., ::2], tensor[..., 1::2]
    pairs = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return pairs.flatten(-2)


def causal_mask(seq_len: int, device, dtype) -> torch.Tensor:
    blocked = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    return torch.triu(blocked, diagonal=1).view(1, 1, seq_len, seq_len)


class Attention(nn.Module):
    """Grouped-query attention, rotary positions, single causal mask."""

    def __init__(self, cfg: PickMemeConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.group = cfg.attention_group
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

    def forward(self, hidden, cos, sin, mask):
        batch, seq, _ = hidden.shape
        query = self.q_proj(hidden).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        query = rotate_positions(query, cos, sin)
        key = rotate_positions(key, cos, sin)
        if self.n_kv_heads != self.n_heads:
            key = key.repeat_interleave(self.group, dim=1)
            value = value.repeat_interleave(self.group, dim=1)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim) + mask
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
        merged = (weights @ value).transpose(1, 2).reshape(batch, seq, self.n_heads * self.head_dim)
        return self.o_proj(merged)


class SwiGLU(nn.Module):
    def __init__(self, cfg: PickMemeConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, hidden):
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class Block(nn.Module):
    def __init__(self, cfg: PickMemeConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, hidden, cos, sin, mask):
        hidden = hidden + self.attn(self.attn_norm(hidden), cos, sin, mask)
        return hidden + self.ffn(self.ffn_norm(hidden))



def limit_vocab(logits: torch.Tensor, vocab_limit: int | None) -> torch.Tensor:
    """Give -inf to every id this tokenizer cannot decode, so generate cannot emit it."""
    if vocab_limit is None or vocab_limit >= logits.size(-1):
        return logits
    blocked = torch.full_like(logits, torch.finfo(logits.dtype).min)
    blocked[..., :vocab_limit] = logits[..., :vocab_limit]
    return blocked


class PickMemeLM(nn.Module):
    def __init__(self, cfg: PickMemeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size,
                                                                bias=False)
        self.rotary = RotaryCache(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.apply(self.init_weights)
        self.scale_residual_projections()

    def init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def scale_residual_projections(self) -> None:
        scale = (2 * self.cfg.n_layers) ** -0.5
        with torch.no_grad():
            for block in self.blocks:
                block.attn.o_proj.weight.mul_(scale)
                block.ffn.down_proj.weight.mul_(scale)

    def forward(self, input_ids, labels=None, attention_mask=None):
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be (batch, seq)")
        batch, seq = input_ids.shape
        if seq > self.cfg.max_seq_len:
            raise ValueError(f"sequence {seq} exceeds max_seq_len {self.cfg.max_seq_len}")
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary.to(hidden.device, hidden.dtype)
        cos, sin = cos[:seq], sin[:seq]
        mask = causal_mask(seq, hidden.device, hidden.dtype)
        if attention_mask is not None:
            blocked = (1 - attention_mask.to(hidden.dtype))[:, None, None, :seq]
            mask = mask + blocked * torch.finfo(hidden.dtype).min
        for block in self.blocks:
            hidden = block(hidden, cos, sin, mask)
        hidden = self.norm(hidden)
        if self.lm_head is None:
            logits = hidden @ self.embed_tokens.weight.transpose(0, 1)
        else:
            logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            # Causal shift: the logits at position t predict the token at t+1.
            shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1)).float()
            shift_labels = labels[:, 1:].reshape(-1)
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return logits, loss

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_checkpoint(self) -> dict:
        return {"config": self.cfg.to_dict(), "model": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, payload: dict) -> "PickMemeLM":
        model = cls(PickMemeConfig.from_dict(payload["config"]))
        model.load_state_dict(payload["model"], strict=True)
        return model

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens: int = 32, temperature: float = 0.0,
                 top_k: int = 0, eos_token_id: int | None = None,
                 vocab_limit: int | None = None):
        generated = input_ids
        for _ in range(max_new_tokens):
            logits, _ = self(generated[:, -self.cfg.max_seq_len:])
            last = limit_vocab(logits[:, -1, :].float(), vocab_limit)
            if temperature <= 0:
                choice = last.argmax(dim=-1, keepdim=True)
            else:
                scaled = last / temperature
                if top_k > 0:
                    values, indices = torch.topk(scaled, min(top_k, scaled.size(-1)), dim=-1)
                    picked = torch.multinomial(values.softmax(dim=-1), num_samples=1)
                    choice = indices.gather(-1, picked)
                else:
                    choice = torch.multinomial(scaled.softmax(dim=-1), num_samples=1)
            generated = torch.cat((generated, choice), dim=1)
            if eos_token_id is not None and bool((choice == eos_token_id).all()):
                break
        return generated


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def verify_parameters(model: nn.Module, cfg: PickMemeConfig) -> dict:
    counted = count_parameters(model)
    expected = cfg.estimated_parameters()
    target = expected["total_tied"] if cfg.tie_embeddings else expected["total_untied"]
    per_block = sum(p.numel() for p in model.blocks[0].parameters()) if len(model.blocks) else 0
    return {"counted": counted, "formula": target, "difference": counted - target,
            "matches": counted == target, "billion": round(counted / 1e9, 4),
            "one_block": per_block, "embeddings": model.embed_tokens.weight.numel()}
