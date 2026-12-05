"""Why does the lab model answer with EOS immediately? Read-only evidence, no changes.

Checks the tokenizer, the special ids, the label mask, the packing, the prompt shape,
and the first-step distribution; then re-runs the 40 held-out cases and saves every
output to a new file. Nothing is overwritten and no training is started.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch

from pickmeme import (ByteBPETokenizer, PackedSFT, PickMemeConfig, PickMemeLM, read_records,
                       split_records)
from pickmeme.data import render
from pickmeme.eval import chat_ids, generate_text, grade
from pickmeme.tokenizer import EOS_ID, PAD_ID, BOS_ID, UNK_ID
from pickmeme.train import load_checkpoint

TOKENIZER = REPO / "tokenizer" / "pickmeme-bpe.json"
OUT = REPO / "artifacts"
PROMPTS = (
    ("Compute 12 + 13. Reply with the number only.", "25"),
    ("Compute 31 - 7. Reply with the number only.", "24"),
    ("Tính 20 + 3. Chỉ trả lời bằng số.", "23"),
)


def top_tokens(model, tokenizer, ids: list[int], count: int = 8) -> list[dict]:
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids], dtype=torch.long))
    probs = logits[0, -1].float().softmax(dim=-1)
    values, indices = torch.topk(probs, count)
    return [{"id": int(index), "prob": round(float(value), 4),
             "text": tokenizer.decode([int(index)])[:24]}
            for value, index in zip(values, indices)]


def first_token(model, tokenizer, ids: list[int]) -> dict:
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids], dtype=torch.long))
    choice = int(logits[0, -1].float().argmax())
    return {"id": choice, "text": tokenizer.decode([choice])[:24],
            "is_eos": choice == tokenizer.specials["<|end|>"]}


def main() -> int:
    tokenizer = ByteBPETokenizer.load(TOKENIZER)
    report: dict = {"tokenizer": {"specials": tokenizer.specials,
                                   "vocab_size": tokenizer.vocab_size,
                                   "merges": len(tokenizer.merges),
                                   "pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "unk": UNK_ID}}

    payload = load_checkpoint(REPO / "runs" / "lab" / "best.pt")
    step = payload.get("step")
    report["checkpoint"] = {"step": step, "metrics": payload.get("metrics"),
                            "best_dev": (payload.get("extra") or {}).get("best_dev")}
    model = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
    model.eval()

    # What a training sample really holds, token by token.
    train_path = REPO / "data" / "synthetic" / "sft_train.jsonl"
    records = read_records(train_path)[:40]
    sample_path = OUT / "diag_train_sample.jsonl"
    sample_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n",
                            encoding="utf-8")
    samples = PackedSFT(sample_path, tokenizer, 192)
    first = samples.samples[0]
    report["packing"] = {
        "samples": len(samples),
        "first_input_decode": tokenizer.decode(first["input_ids"])[:400],
        "first_label_decode": tokenizer.decode([t for t in first["labels"] if t != -100])[:400],
        "first_mask_sum": sum(first["attention_mask"]),
        "bos_inside_training_sample": BOS_ID in first["input_ids"],
        "eos_inside_training_sample": EOS_ID in first["input_ids"],
        "label_positions": sum(1 for t in first["labels"] if t != -100),
    }

    seg = render(records[0], tokenizer)
    report["render"] = [{"role": "assistant" if flag else "prompt",
                          "decode": tokenizer.decode(ids)[:200], "ids": ids[:12],
                          "length": len(ids)} for ids, flag in seg]

    # Loss on a real training sample vs the loss of an untrained distribution.
    batch = torch.tensor([first["input_ids"]])
    labels = torch.tensor([first["labels"]])
    mask = torch.tensor([first["attention_mask"]])
    with torch.no_grad():
        _, train_loss = model(batch, labels, mask)
    report["loss_on_its_own_sample"] = round(float(train_loss), 4)
    report["uniform_loss_reference"] = round(float(torch.log(torch.tensor(
        float(model.cfg.vocab_size)))), 4)

    # The prompt the eval builds, with and without the leading BOS.
    prompt, expected = PROMPTS[0]
    with_bos = chat_ids(tokenizer, prompt)
    report["eval_prompt"] = {"decode": tokenizer.decode(with_bos)[:300],
                              "ids": with_bos[:16], "starts_with_bos": with_bos[0] == BOS_ID}
    report["first_token_with_bos"] = first_token(model, tokenizer, with_bos)
    report["first_token_without_bos"] = first_token(model, tokenizer, with_bos[1:])
    report["top_with_bos"] = top_tokens(model, tokenizer, with_bos)
    report["top_without_bos"] = top_tokens(model, tokenizer, with_bos[1:])
    report["sample_answer_with_bos"] = generate_text(model, tokenizer, prompt, max_new_tokens=12)

    # Re-run the 40 held-out cases and keep every output.
    cases = read_records(REPO / "data" / "synthetic" / "eval_dev.jsonl")[:40]
    rows = []
    for case in cases:
        built = chat_ids(tokenizer, case["prompt"])
        head = first_token(model, tokenizer, built)
        answer = generate_text(model, tokenizer, case["prompt"], max_new_tokens=12)
        graded = grade(case, answer)
        rows.append({"id": case.get("id"), "kind": case.get("kind"),
                     "prompt": case["prompt"], "expected": case["expected"] if "expected" in case else case.get("answer"),
                     "answer": answer, "correct": graded["correct"],
                     "first_token": head, "grade": graded["grade"]})
    report["rerun"] = {"cases": len(rows),
                       "correct": sum(int(row["correct"]) for row in rows),
                       "eos_first": sum(int(row["first_token"]["is_eos"]) for row in rows),
                       "empty_answers": sum(1 for row in rows if not row["answer"].strip()),
                       "rows": rows}
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    (OUT / f"diagnosis_eos_step{step}.json").write_text(text, encoding="utf-8")
    print(text[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
