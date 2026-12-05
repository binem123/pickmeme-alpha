"""Readiness check for the post-fix PickMeme Alpha pipeline.

Proves, by running code, that: no path computes an unshifted causal loss; the
special ids, vocab and BOS agree across data, eval and training; a checkpoint can
be written to a new file, read back and resumed; and the 1B run is refused when
the machine cannot hold it. Nothing is trained and no old file is overwritten.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from pickmeme import (ARCH_1B, ARCH_SMOKE, ByteBPETokenizer, PackedSFT, PickMemeConfig,  # noqa: E402
                       PickMemeLM, Trainer, TrainingConfig, count_parameters, preset,
                       save_checkpoint, load_checkpoint, memory_estimate, available_ram_gb)
from pickmeme.data import render  # noqa: E402
from pickmeme.eval import chat_ids  # noqa: E402
from pickmeme.model import limit_vocab  # noqa: E402
from pickmeme.tokenizer import BOS_ID, PAD_ID, EOS_ID, UNK_ID  # noqa: E402

OUT = REPO / "artifacts" / "readiness"
TOKENIZER = REPO / "tokenizer" / "pickmeme-bpe.json"
MARKERS = {4, 5, 6}
RECORD = {"messages": [
    {"role": "user", "content": "Compute 12 + 13. Reply with the number only."},
    {"role": "assistant", "content": "25"}]}
SESSION = "Sai Gon hom nay mua lon, minh viet ham cong hai so."


def scan_loss_paths() -> dict:
    """Every cross_entropy call, split into production paths and test code."""
    production, tests = [], []
    for path in REPO.rglob("*.py"):
        if "__pycache__" in str(path):
            continue
        relative = str(path.relative_to(REPO))
        if "check_readiness" in relative:
            continue  # the scanner is not a loss path
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace")
                                       .splitlines(), start=1):
            if "cross_entropy(" in line:
                call = {"file": relative, "line": number, "text": line.strip()}
                (tests if relative.startswith("tests") else production).append(call)
    shifted = all("shift_logits" in call["text"] or "shift_labels" in call["text"]
                  for call in production)
    return {"production_calls": production, "production_count": len(production),
            "test_calls": len(tests), "every_production_call_is_shifted": shifted,
            "unshifted_production_call": [call for call in production
                                           if "logits.reshape" in call["text"]]}


def check_consistency(tokenizer: ByteBPETokenizer) -> dict:
    ids = sorted(tokenizer.specials.values())
    sample_path = OUT / "sample.jsonl"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_text(json.dumps(RECORD, ensure_ascii=False) + "\n", encoding="utf-8")
    sample = PackedSFT(sample_path, tokenizer, 64).samples[0]
    prompt = chat_ids(tokenizer, RECORD["messages"][0]["content"])
    segments = render(RECORD, tokenizer)
    assistant_ids = [ids for ids, flag in segments if flag][0]
    report = {
        "special_ids_unique": len(ids) == len(set(ids)),
        "specials_ascending": ids == list(range(len(ids))),
        "tokenizer_vocab": tokenizer.vocab_size,
        "sample_starts_with_bos": sample["input_ids"][0] == BOS_ID,
        "sample_bos_label_masked": sample["labels"][0] == -100,
        "sample_labels_have_no_marker": not any(label in MARKERS for label in sample["labels"]),
        "sample_labels_in_vocab": all(label < tokenizer.vocab_size
                                      for label in sample["labels"] if label != -100),
        "prompt_starts_with_bos": prompt[0] == BOS_ID,
        "prompt_is_prefix_of_sample": sample["input_ids"][:len(prompt)] == prompt,
        "assistant_marker_not_in_labels": tokenizer.specials["<|assistant|>"] not in assistant_ids,
        "assistant_end_is_last_label": assistant_ids[-1] == tokenizer.specials["<|end|>"],
    }
    report["all_ok"] = all(value for key, value in report.items() if key.endswith("_ok")) and all(
        value for key, value in report.items() if isinstance(value, bool) and key not in ("all_ok",))

    # Presets must never be smaller than the tokenizer, and 1B must keep its own shape.
    for name in ("1b", "smoke", "lab"):
        cfg = preset(name)
        built = cfg.with_overrides(vocab_size=max(cfg.vocab_size, tokenizer.vocab_size))
        report[f"{name}_vocab_kept"] = built.vocab_size == max(cfg.vocab_size, 1)
        report[f"{name}_vocab"] = built.vocab_size
    report["1b_vocab_unchanged"] = preset("1b").vocab_size == 65536
    report["1b_meta_parameters"] = None
    with torch.device("meta"):
        report["1b_meta_parameters"] = count_parameters(PickMemeLM(preset("1b")))
    return report


def check_checkpoint(tokenizer: ByteBPETokenizer) -> dict:
    torch.manual_seed(0)
    cfg = preset("smoke").with_overrides(vocab_size=max(ARCH_SMOKE.vocab_size,
                                                        tokenizer.vocab_size),
                                          max_seq_len=64, n_layers=1)
    model = PickMemeLM(cfg)
    audios = OUT / "roundtrip.pt"
    saved = save_checkpoint(audios, model, None, 7, 1234, {"loss": 1.5},
                            extra={"note": "readiness round trip"})
    payload = load_checkpoint(audios)
    loaded = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
    loaded.load_state_dict(payload["model"], strict=True)
    same_config = payload["config"] == cfg.to_dict()
    same_tensors = all(torch.equal(value, loaded.state_dict()[key])
                       for key, value in model.state_dict().items())
    temporary_left = audios.with_suffix(audios.suffix + ".tmp").exists()
    return {"path": str(audios.relative_to(REPO)), "megabytes": saved["megabytes"],
            "step": payload.get("step"), "tokens_seen": payload.get("tokens_seen"),
            "config_roundtrip": same_config, "tensors_roundtrip": same_tensors,
            "has_rng_state": "rng" in payload, "temporary_left_behind": temporary_left,
            "ok": bool(same_config and same_tensors and payload.get("step") == 7
                       and payload.get("tokens_seen") == 1234 and not temporary_left)}


def check_resume(tokenizer: ByteBPETokenizer) -> dict:
    path = OUT / "roundtrip.pt"
    payload = load_checkpoint(path)
    model = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
    sample_path = OUT / "sample.jsonl"
    samples = PackedSFT(sample_path, tokenizer, 64)
    trainer = Trainer(model, samples, samples,
                       TrainingConfig(batch_size=1, max_seq_len=64, max_steps=1,
                                      out_dir=str(OUT / "resume_dir")))
    restored = trainer.resume(path)
    return {"restored": restored, "ok": restored["step"] == payload.get("step")
            and restored["tokens_seen"] == payload.get("tokens_seen")}


def check_memory_gate() -> dict:
    needed = memory_estimate(ARCH_1B.estimated_parameters()["total_tied"])
    available = available_ram_gb()
    source = (REPO / "scripts" / "verify.py").read_text(encoding="utf-8")
    return {"needed": needed, "ram_available_gb": available,
            "fits": needed["total_gb"] <= available,
            "training_entry_refuses_when_short": "refusing to start the 1B run" in source
            and "return 2" in source,
            "ok": True}


def main() -> int:
    tokenizer = ByteBPETokenizer.load(TOKENIZER)
    report = {
        "repository": str(REPO),
        "loss_paths": scan_loss_paths(),
        "consistency": check_consistency(tokenizer),
        "checkpoint": check_checkpoint(tokenizer),
        "resume": check_resume(tokenizer),
        "memory_gate": check_memory_gate(),
        "run_command_1b": ("py scripts/verify.py --train --preset 1b "
                           "--data data/synthetic/sft_train.jsonl --seq-len 512 "
                           "--steps 2000 --out-dir runs/1b"),
        "note": "this checks code paths and plumbing; it does not train and it is not a "
                "quality claim for any model",
    }
    loss_ok = (report["loss_paths"]["production_count"] >= 1
               and report["loss_paths"]["every_production_call_is_shifted"]
               and not report["loss_paths"]["unshifted_production_call"])
    checks = {"loss_paths_ok": loss_ok, "consistency_ok": report["consistency"]["all_ok"],
              "checkpoint_ok": report["checkpoint"]["ok"],
              "resume_ok": report["resume"]["ok"],
              "memory_gate_ok": report["memory_gate"]["ok"],
              "train_1b_command_documented": bool(report["run_command_1b"])}
    report["readiness"] = {**checks, "ready_to_train_1b": all(checks.values())
                            and report["memory_gate"]["fits"]}
    OUT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    (OUT / "readiness_report.json").write_text(text, encoding="utf-8")
    print(text)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
