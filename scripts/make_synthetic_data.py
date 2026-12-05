"""Procedurally generated tasks this repo owns, with answers computed by code.

No third-party data: every record is built here. Tasks are simple enough that a small
model can actually learn them on a CPU, which is the point of the lab preset:
  add/sub/mul   small integer arithmetic, answer checked numerically
  reverse       reverse a string of letters
  sort          sort a short list of numbers
  next          continue an arithmetic sequence
  vowels        count vowels in a word
  vi_*          the same tasks asked in Vietnamese
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VOWELS = "aeiouy"


def make_add(rng: random.Random) -> dict:
    a, b = rng.randint(1, 40), rng.randint(1, 40)
    return {"prompt": f"Compute {a} + {b}. Reply with the number only.", "answer": str(a + b),
            "suite": "arithmetic", "grade": "numeric", "kind": "add"}


def make_sub(rng: random.Random) -> dict:
    a = rng.randint(10, 60)
    b = rng.randint(1, a)
    return {"prompt": f"Compute {a} - {b}. Reply with the number only.", "answer": str(a - b),
            "suite": "arithmetic", "grade": "numeric", "kind": "sub"}


def make_mul(rng: random.Random) -> dict:
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    return {"prompt": f"Compute {a} x {b}. Reply with the number only.", "answer": str(a * b),
            "suite": "arithmetic", "grade": "numeric", "kind": "mul"}


def make_reverse(rng: random.Random) -> dict:
    word = "".join(rng.choice("abcdefgh") for _ in range(rng.randint(4, 7)))
    return {"prompt": f"Reverse the letters of {word}. Reply with the reversed string only.",
            "answer": word[::-1], "suite": "sequence", "grade": "exact_word",
            "kind": "reverse"}


def make_sort(rng: random.Random) -> dict:
    values = rng.sample(range(1, 40), rng.randint(3, 5))
    return {"prompt": "Sort these numbers ascending: " + ", ".join(map(str, values))
                      + ". Reply with them separated by commas.",
            "answer": ", ".join(map(str, sorted(values))), "suite": "sequence",
            "grade": "exact_word", "kind": "sort"}


def make_next(rng: random.Random) -> dict:
    start, step = rng.randint(1, 9), rng.randint(2, 6)
    values = [start + step * index for index in range(4)]
    return {"prompt": "Continue this sequence with the next number: "
                      + ", ".join(map(str, values)) + ". Reply with the number only.",
            "answer": str(values[-1] + step), "suite": "sequence", "grade": "numeric",
            "kind": "next"}


def make_vowels(rng: random.Random) -> dict:
    word = "".join(rng.choice("banana apple orange music".split()) for _ in range(1))
    word = rng.choice(["banana", "apple", "orange", "music", "keyboard", "monitor"])
    count = sum(1 for char in word if char in VOWELS)
    return {"prompt": f"How many vowels are in the word {word}? Reply with the number only.",
            "answer": str(count), "suite": "count", "grade": "numeric", "kind": "vowels"}


def make_vi_add(rng: random.Random) -> dict:
    a, b = rng.randint(1, 40), rng.randint(1, 40)
    return {"prompt": f"Tính {a} + {b}. Chỉ trả lời bằng số.", "answer": str(a + b),
            "suite": "vietnamese", "grade": "numeric", "kind": "vi_add"}


def make_vi_reverse(rng: random.Random) -> dict:
    word = "".join(rng.choice("abcdefgh") for _ in range(rng.randint(4, 7)))
    return {"prompt": f"Đảo ngược các chữ cái của từ {word}. Chỉ trả lời chuỗi đảo ngược.",
            "answer": word[::-1], "suite": "vietnamese", "grade": "exact_word",
            "kind": "vi_reverse"}


MAKERS = (make_add, make_sub, make_mul, make_reverse, make_sort, make_next, make_vowels,
           make_vi_add, make_vi_reverse)
SFT = ("add", "sub", "mul", "vi_add")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                    encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(REPO / "data" / "synthetic"))
    parser.add_argument("--train", type=int, default=20000)
    parser.add_argument("--dev", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    train_cases, dev_cases = [], []
    for maker in MAKERS:
        for index in range(args.train // len(MAKERS)):
            case = maker(rng)
            case["id"] = f"syn_{case['kind']}_{index}"
            if maker.__name__ in ("make_add", "make_sub", "make_mul", "make_vi_add"):
                train_cases.append({"messages": [
                    {"role": "user", "content": case["prompt"]},
                    {"role": "assistant", "content": case["answer"]}]})
            else:
                train_cases.append({"prompt": case["prompt"], "completion": case["answer"]})
        for index in range(args.dev // len(MAKERS)):
            case = maker(rng)
            case["id"] = f"syn_{case['kind']}_dev_{index}"
            dev_cases.append(case)

    out = Path(args.out_dir)
    write_jsonl(out / "sft_train.jsonl", train_cases)
    write_jsonl(out / "eval_dev.jsonl", dev_cases)
    print(json.dumps({"train": len(train_cases), "dev": len(dev_cases),
                      "tasks": sorted({case['kind'] for case in dev_cases}),
                      "out_dir": str(out)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
