"""Second evidence pass: what the labels really hold and which ids cannot be decoded."""
import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch

from pickmeme import (ByteBPETokenizer, PackedSFT, PickMemeConfig, PickMemeLM, read_records)
from pickmeme.data import render
from pickmeme.eval import chat_ids
from pickmeme.tokenizer import EOS_ID, PAD_ID, BOS_ID, UNK_ID
from pickmeme.train import load_checkpoint

OUT = REPO / "artifacts"
TOKENIZER = REPO / "tokenizer" / "pickmeme-bpe.json"


def main() -> int:
    tokenizer = ByteBPETokenizer.load(TOKENIZER)
    payload = load_checkpoint(REPO / "runs" / "lab" / "best.pt")
    model = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
    model.eval()
    report: dict = {"checkpoint_step": payload.get("step"),
                    "model_vocab": model.cfg.vocab_size,
                    "tokenizer_vocab": tokenizer.vocab_size,
                    "undecodable_model_ids": model.cfg.vocab_size - tokenizer.vocab_size}

    records = read_records(REPO / "data" / "synthetic" / "sft_train.jsonl")[:40]
    path = OUT / "diag_labels.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n",
                    encoding="utf-8")
    samples = PackedSFT(path, tokenizer, 192)

    markers = {4, 5, 6}
    report["labels"] = {"marker_labels": 0, "end_labels": 0, "content_labels": 0,
                        "samples_with_marker_label": 0, "samples_starting_with_bos": 0}
    boundary = None
    for sample in samples.samples:
        ids, labels = sample["input_ids"], sample["labels"]
        if ids and ids[0] == BOS_ID:
            report["labels"]["samples_starting_with_bos"] += 1
        found = False
        for index, label in enumerate(labels):
            if label == -100:
                continue
            if label in markers:
                report["labels"]["marker_labels"] += 1
                found = True
            elif label == EOS_ID:
                report["labels"]["end_labels"] += 1
            else:
                report["labels"]["content_labels"] += 1
        report["labels"]["samples_with_marker_label"] += int(found)
        if boundary is None and found:
            index = next(i for i, label in enumerate(labels) if label in markers)
            boundary = {"position": index,
                        "input_around": ids[max(0, index - 3):index + 4],
                        "labels_around": labels[max(0, index - 3):index + 4],
                        "input_decode": tokenizer.decode(ids[max(0, index - 3):index + 4]),
                        "copies_itself": labels[index] == ids[index]}
    report["boundary"] = boundary

    # Loss split by what kind of token is being predicted.
    group_losses = {"marker": [], "end": [], "content": []}
    for sample in samples.samples[:20]:
        ids = torch.tensor([sample["input_ids"]])
        labels = torch.tensor([sample["labels"]])
        mask = torch.tensor([sample["attention_mask"]])
        with torch.no_grad():
            logits, _ = model(ids, None, mask)
        log_probs = logits[0].float().log_softmax(dim=-1)
        for position, label in enumerate(sample["labels"]):
            if label == -100:
                continue
            value = float(-log_probs[position, label])
            if label in markers:
                group_losses["marker"].append(value)
            elif label == EOS_ID:
                group_losses["end"].append(value)
            else:
                group_losses["content"].append(value)
    report["nll_by_label_type"] = {name: {"positions": len(values),
                                          "mean": round(sum(values) / len(values), 4) if values else None}
                                    for name, values in group_losses.items()}
    report["uniform_nll"] = round(float(torch.log(torch.tensor(float(model.cfg.vocab_size)))), 4)

    # Which predictions of the model cannot be decoded by this tokenizer.
    undecodable = 0
    checked = 0
    for record in read_records(REPO / "data" / "synthetic" / "eval_dev.jsonl")[:10]:
        built = torch.tensor([chat_ids(tokenizer, record["prompt"])])
        with torch.no_grad():
            logits, _ = model(built)
        top = torch.topk(logits[0, -1].float().softmax(dim=-1), 10).indices.tolist()
        checked += len(top)
        undecodable += sum(1 for token in top if token >= tokenizer.vocab_size)
    report["top10_predictions"] = {"checked": checked, "undecodable": undecodable,
                                   "rate": round(undecodable / max(1, checked), 3)}

    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    (OUT / "diagnosis_labels_step{}.json".format(payload.get("step"))).write_text(
        text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
