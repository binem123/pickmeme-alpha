"""Evaluation and inference: prompt in, answers graded, everything measured."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch

from .model import PickMemeLM
from .tokenizer import ByteBPETokenizer

TARGETS = {"coding": 0.90, "debugging": 0.80, "reasoning": 0.60,
           "vietnamese": 0.70, "english": 0.70}


def read_suite(path: str | Path) -> list[dict]:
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


def grade(case: dict, answer: str) -> dict:
    expected = str(case.get("answer") or "")
    kind = str(case.get("grade") or "exact_word")
    text = answer.strip()
    if kind == "numeric":
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        correct = bool(numbers) and numbers[-1] == expected
    elif kind == "exact_letter":
        match = re.search(r"\b([A-D])\b", text.upper())
        correct = bool(match) and match.group(1) == expected.upper()
    else:
        correct = bool(re.search(rf"\b{re.escape(expected.lower())}\b", text.lower()))
    return {"grade": kind, "expected": expected, "answer": answer[:400], "correct": correct}


def chat_ids(tokenizer: ByteBPETokenizer, prompt: str, system: str = "") -> list[int]:
    ids = [tokenizer.specials["<bos>"]]
    if system:
        ids += [tokenizer.specials["<|system|>"]] + tokenizer.encode(system)
        ids += [tokenizer.specials["<|end|>"]]
    ids += [tokenizer.specials["<|user|>"]] + tokenizer.encode(prompt)
    ids += [tokenizer.specials["<|end|>"], tokenizer.specials["<|assistant|>"]]
    return ids


@torch.no_grad()
def generate_text(model: PickMemeLM, tokenizer: ByteBPETokenizer, prompt: str,
                  max_new_tokens: int = 32, temperature: float = 0.0, top_k: int = 0,
                  system: str = "") -> str:
    model.eval()
    ids = chat_ids(tokenizer, prompt, system=system)[-model.cfg.max_seq_len:]
    output = model.generate(torch.tensor([ids], dtype=torch.long), max_new_tokens=max_new_tokens,
                            temperature=temperature, top_k=top_k,
                            eos_token_id=tokenizer.specials["<|end|>"],
                            vocab_limit=tokenizer.vocab_size)
    produced = output[0, len(ids):].tolist()
    stop = tokenizer.specials["<|end|>"]
    return tokenizer.decode(produced[:produced.index(stop)] if stop in produced else produced)


def run_suite(model: PickMemeLM, tokenizer: ByteBPETokenizer, cases: list[dict],
              max_new_tokens: int = 32, limit: int = 0) -> dict:
    cases = cases[:limit] if limit else cases
    started = time.perf_counter()
    results = []
    for case in cases:
        answer = generate_text(model, tokenizer, str(case.get("prompt") or ""),
                               max_new_tokens=max_new_tokens)
        graded = grade(case, answer)
        graded.update({"id": case.get("id"), "suite": case.get("suite")})
        results.append(graded)
    by_suite: dict[str, dict] = {}
    for result in results:
        suite = str(result.get("suite") or "unknown")
        bucket = by_suite.setdefault(suite, {"cases": 0, "correct": 0})
        bucket["cases"] += 1
        bucket["correct"] += int(result["correct"])
    for suite, bucket in by_suite.items():
        bucket["measured"] = round(bucket["correct"] / max(1, bucket["cases"]), 4)
        bucket["target"] = TARGETS.get(suite)
        bucket["target_met"] = bucket["target"] is not None and bucket["measured"] >= bucket["target"]
    return {"cases": len(results), "seconds": round(time.perf_counter() - started, 1),
            "by_suite": by_suite, "results": results,
            "honesty": "measured is what this model scored on these cases; target is a goal, "
                       "and a randomly initialised model answers at chance"}
