"""Why is dev loss 0.35 while a held sample scores 5.8? Count what dev really holds."""
import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch

from pickmeme import ByteBPETokenizer, PackedSFT, PickMemeConfig, PickMemeLM
from pickmeme.train import load_checkpoint

OUT = REPO / "artifacts"
TOKENIZER = REPO / "tokenizer" / "pickmeme-bpe.json"
MARKERS = {4, 5, 6}
END = 7


def analyse(name: str, path: Path, model, tokenizer) -> dict:
    samples = PackedSFT(path, tokenizer, 192)
    counts = {"marker": 0, "end": 0, "content": 0, "padding": 0}
    losses = {"marker": [], "end": [], "content": []}
    used = 0
    for sample in samples.samples[:60]:
        for label in sample["labels"]:
            if label == -100:
                counts["padding"] += 1
            elif label in MARKERS:
                counts["marker"] += 1
            elif label == END:
                counts["end"] += 1
            else:
                counts["content"] += 1
        ids = torch.tensor([sample["input_ids"]])
        labels = torch.tensor([sample["labels"]])
        mask = torch.tensor([sample["attention_mask"]])
        with torch.no_grad():
            logits, loss = model(ids, labels, mask)
        used += 1
        log_probs = logits[0].float().log_softmax(dim=-1)
        for position, label in enumerate(sample["labels"]):
            if label == -100:
                continue
            value = float(-log_probs[position, label])
            if label in MARKERS:
                losses["marker"].append(value)
            elif label == END:
                losses["end"].append(value)
            else:
                losses["content"].append(value)
    return {"path": str(path), "samples": len(samples), "checked": used, "labels": counts,
            "mean_nll": {key: (round(sum(values) / len(values), 4) if values else None)
                         for key, values in losses.items()}}


def main() -> int:
    tokenizer = ByteBPETokenizer.load(TOKENIZER)
    payload = load_checkpoint(REPO / "runs" / "lab" / "best.pt")
    model = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
    model.eval()
    report = {"checkpoint_step": payload.get("step"),
              "trainer_dev": analyse("trainer_dev", OUT / "train_dev.jsonl", model, tokenizer),
              "trainer_train": analyse("trainer_train", OUT / "train_train.jsonl", model, tokenizer)}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (OUT / f"diagnosis_dev_step{payload.get('step')}.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
