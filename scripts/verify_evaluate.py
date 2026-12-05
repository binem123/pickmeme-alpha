"""Re-check evaluate(): the same checkpoint, scored two ways.

(a) the trainer's own evaluate(), (b) the mean of the model's loss over the same dev
samples computed by hand. They must agree. Nothing is trained; no checkpoint is written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch

from pickmeme import ByteBPETokenizer, PackedSFT, PickMemeConfig, PickMemeLM, Trainer, TrainingConfig
from pickmeme.eval import chat_ids, generate_text
from pickmeme.train import load_checkpoint

OUT = REPO / "artifacts"


def main() -> int:
    checkpoint = REPO / "runs" / "lab" / "best.pt"
    payload = load_checkpoint(checkpoint)
    config = PickMemeConfig.from_dict(payload["config"])
    tokenizer = ByteBPETokenizer.load(REPO / "tokenizer" / "pickmeme-bpe.json")
    seq = config.max_seq_len
    model = PickMemeLM(config)

    dev = PackedSFT(OUT / "train_dev.jsonl", tokenizer, seq)
    dev.samples = dev.samples[:100]  # same 100 samples for both paths
    train = PackedSFT(OUT / "train_train.jsonl", tokenizer, seq, limit=8)
    trainer = Trainer(model, train, dev,
                       TrainingConfig(batch_size=1, max_seq_len=seq, max_steps=1,
                                      eval_every=1, save_every=1,
                                      out_dir=str(OUT / "no_write")),
                       device="cpu")
    from_trainer = trainer.evaluate()

    manual_total = 0.0
    manual_cases = 0
    for sample in dev.samples:
        ids = torch.tensor([sample["input_ids"]])
        labels = torch.tensor([sample["labels"]])
        mask = torch.tensor([sample["attention_mask"]])
        with torch.no_grad():
            _, loss = model(ids, labels, mask)
        manual_total += float(loss)
        manual_cases += 1
    manual = round(manual_total / max(1, manual_cases), 4)

    produced = model.generate(torch.tensor([chat_ids(tokenizer, "Compute 12 + 13.")]),
                               max_new_tokens=6, vocab_limit=tokenizer.vocab_size)
    first = int(produced[0, len(chat_ids(tokenizer, "Compute 12 + 13."))])

    report = {
        "checkpoint": str(checkpoint.relative_to(REPO)),
        "checkpoint_step": payload.get("step"),
        "logged_dev_loss_in_checkpoint": (payload.get("metrics") or {}).get("dev_loss"),
        "evaluate_from_trainer": from_trainer,
        "evaluate_by_hand_same_100_samples": manual,
        "agree": (from_trainer.get("dev_loss") is not None
                  and abs(float(from_trainer["dev_loss"]) - manual) < 1e-4),
        "difference": (None if from_trainer.get("dev_loss") is None
                       else round(float(from_trainer["dev_loss"]) - manual, 6)),
        "model_vocab": config.vocab_size,
        "tokenizer_vocab": tokenizer.vocab_size,
        "first_token_after_fixes": {"id": first, "in_vocab": first < tokenizer.vocab_size},
        "note": "this only checks the evaluate() code path against a direct computation; "
                "the checkpoint was trained before the fixes, so its scores are not a "
                "quality claim",
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (OUT / "evaluate_recheck.json").write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["agree"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
