"""JSONL -> chat template -> packed sequences with assistant-only labels."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

import torch

from .tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, ByteBPETokenizer

ROLE_MARK = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}


def read_records(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def messages_of(record: dict) -> list[dict]:
    if isinstance(record.get("messages"), list):
        return record["messages"]
    if "prompt" in record and "completion" in record:
        return [{"role": "user", "content": str(record["prompt"])},
                {"role": "assistant", "content": str(record["completion"])}]
    return []


def render(record: dict, tokenizer: ByteBPETokenizer) -> list[tuple[list[int], bool]]:
    """The assistant marker belongs to the prompt, so it is never a label target."""
    segments: list[tuple[list[int], bool]] = []
    for message in messages_of(record):
        role = str(message.get("role") or "user")
        content = str(message.get("content") or "")
        opener = tokenizer.specials.get(ROLE_MARK.get(role, "<|user|>"), UNK_ID)
        body = tokenizer.encode(content) + [tokenizer.specials["<|end|>"]]
        if role == "assistant":
            segments.append(([opener], False))
            segments.append((body, True))
        else:
            segments.append(([opener] + body, False))
    return segments


def pack(segments: list[tuple[list[int], bool]], max_seq_len: int) -> dict | None:
    # Every packed sample starts with BOS, exactly like the eval prompt.
    input_ids: list[int] = [BOS_ID]
    labels: list[int] = [-100]
    for ids, is_assistant in segments:
        ids = ids[:max_seq_len]
        if len(input_ids) + len(ids) > max_seq_len:
            input_ids.append(EOS_ID)
            labels.append(-100)
            break
        input_ids.extend(ids)
        labels.extend(ids if is_assistant else [-100] * len(ids))
    if not input_ids or all(label == -100 for label in labels):
        return None
    attention = [1] * len(input_ids)
    pad = max_seq_len - len(input_ids)
    if pad:
        input_ids.extend([PAD_ID] * pad)
        labels.extend([-100] * pad)
        attention.extend([0] * pad)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}


class PackedSFT:
    def __init__(self, path: str | Path, tokenizer: ByteBPETokenizer, max_seq_len: int,
                 limit: int = 0) -> None:
        self.max_seq_len = max_seq_len
        self.samples: list[dict] = []
        self.skipped = 0
        rows = read_records(path)
        for record in rows[:limit] if limit else rows:
            packed = pack(render(record, tokenizer), max_seq_len)
            if packed is None:
                self.skipped += 1
            else:
                self.samples.append(packed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


def collate(samples: list[dict]) -> dict[str, torch.Tensor]:
    return {"input_ids": torch.tensor([s["input_ids"] for s in samples], dtype=torch.long),
            "labels": torch.tensor([s["labels"] for s in samples], dtype=torch.long),
            "attention_mask": torch.tensor([s["attention_mask"] for s in samples],
                                           dtype=torch.long)}


def batches(samples: PackedSFT, batch_size: int, shuffle: bool = True, seed: int = 0
            ) -> Iterator[dict[str, torch.Tensor]]:
    order = list(range(len(samples)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        yield collate([samples[index] for index in order[start:start + batch_size]])


def split_records(path: str | Path, dev_share: float = 0.1, seed: int = 0
                  ) -> tuple[list[dict], list[dict]]:
    rows = read_records(path)
    random.Random(seed).shuffle(rows)
    cut = max(1, int(len(rows) * dev_share)) if len(rows) > 1 else 0
    return rows[cut:], rows[:cut]


def statistics(samples: PackedSFT) -> dict:
    lengths = [sum(s["attention_mask"]) for s in samples.samples]
    labelled = [sum(1 for label in s["labels"] if label != -100) for s in samples.samples]
    if not lengths:
        return {"samples": 0, "skipped": samples.skipped}
    return {"samples": len(lengths), "skipped": samples.skipped, "tokens": sum(lengths),
            "labelled_tokens": sum(labelled),
            "mean_length": round(sum(lengths) / len(lengths), 1),
            "mean_labelled": round(sum(labelled) / len(labelled) if labelled else 0, 1),
            "max_seq_len": samples.max_seq_len}
