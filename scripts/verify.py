"""Everything this build can prove, one command per proof.

  --params     build the 1B shape on meta and count from the real tensors
  --memory     how much RAM one step of the 1B shape needs
  --tokenizer  train the tokenizer from this repo's corpus and round-trip it
  --smoke      init, forward, backward, one step, checkpoint, resume, generate
  --train      continue training (resumable), writing metrics.jsonl
  --eval       score a suite and write measured vs target
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from pickmeme.eval import read_suite
from pickmeme import (ARCH_SMOKE, TARGETS, ByteBPETokenizer, PackedSFT, PickMemeConfig,
                       PickMemeLM, Trainer, TrainingConfig, count_parameters, generate_text,
                       available_ram_gb, memory_estimate, preset, read_records,
                       run_suite, save_checkpoint,
                       split_records, statistics, verify_parameters)  # noqa: E402

ARTIFACTS = REPO / "artifacts"
SEED = REPO / "data" / "seed"
ROUNDTRIP = ["Viết hàm cộng hai số nguyên và kiểm tra đầu vào rỗng.",
             "Write a function that reverses a list without using slicing.",
             "def add(a: int, b: int) -> int:\n    return a + b\n",
             "{\"tool\": \"read_file\", \"args\": {\"path\": \"main.py\"}}"]


def write(name: str, payload: dict) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False)[:5000])


def cmd_params() -> int:
    started = preset("1b")
    with torch.device("meta"):
        model = PickMemeLM(started)
    check = verify_parameters(model, started)
    payload = {"preset": "1b", "config": started.to_dict(), "counted": check["counted"],
               "billion": check["billion"], "formula": check["formula"],
               "difference": check["difference"], "matches": check["matches"],
               "one_block": check["one_block"], "embeddings": check["embeddings"],
               "memory_one_step": memory_estimate(check["counted"])}
    write("param_report.json", payload)
    if not check["matches"]:
        print("architecture and closed form disagree", file=sys.stderr)
        return 1
    if not (0.95e9 <= check["counted"] <= 1.10e9):
        print("parameter count is not near one billion", file=sys.stderr)
        return 1
    return 0


def cmd_memory() -> int:
    estimate = memory_estimate(preset("1b").estimated_parameters()["total_tied"])
    try:
        import psutil
        have = round(psutil.virtual_memory().available / 1e9, 2)
    except Exception:
        have = None
    payload = {"needed": estimate, "available_ram_gb": have,
               "fits": have is not None and estimate["total_gb"] <= have,
               "note": "weights + gradients + Adam + activations, fp32"}
    write("memory_report.json", payload)
    return 0 if payload["fits"] else 2


def seed_corpus() -> Path:
    SEED.mkdir(parents=True, exist_ok=True)
    target = SEED / "tokenizer_seed.txt"
    pieces: list[str] = []
    for pattern in ("README.md", "docs/*.md", "pickmeme/*.py", "scripts/*.py"):
        for path in sorted(REPO.glob(pattern)):
            pieces.append(path.read_text(encoding="utf-8", errors="replace"))
    pieces.extend(ROUNDTRIP * 20)
    records = read_records(SEED / "sft_sample.jsonl") if (SEED / "sft_sample.jsonl").exists() else []
    pieces.extend(json.dumps(record, ensure_ascii=False) for record in records)
    target.write_text("\n\n".join(pieces), encoding="utf-8")
    return target


def cmd_tokenizer(vocab_size: int, min_frequency: int) -> int:
    corpus = seed_corpus().read_text(encoding="utf-8", errors="replace")
    tokenizer = ByteBPETokenizer.train([corpus], vocab_size=vocab_size,
                                       min_frequency=min_frequency, verbose=True)
    path = REPO / "tokenizer" / "pickmeme-bpe.json"
    tokenizer.save(path)
    checks = [{"sample": sample[:50], "tokens": len(tokenizer.encode(sample)),
               "roundtrip": tokenizer.decode(tokenizer.encode(sample)) == sample}
              for sample in ROUNDTRIP]
    payload = {"corpus_chars": len(corpus), "requested_vocab_size": vocab_size,
               "reached_vocab_size": tokenizer.vocab_size, "merges": len(tokenizer.merges),
               "target_reached": tokenizer.vocab_size >= vocab_size,
               "roundtrip": checks, "path": str(path.relative_to(REPO)),
               "note": "the vocabulary stops where the corpus stops supporting merges"}
    write("tokenizer_report.json", payload)
    return 0 if all(check["roundtrip"] for check in checks) else 1


def cmd_smoke(steps: int, vocab_size: int, seq_len: int) -> int:
    tokenizer_path = REPO / "tokenizer" / "pickmeme-bpe.json"
    if not tokenizer_path.exists():
        if cmd_tokenizer(2048, 2) != 0:
            return 1
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    cfg = ARCH_SMOKE.with_overrides(
        vocab_size=max(ARCH_SMOKE.vocab_size, tokenizer.vocab_size),
        max_seq_len=seq_len)
    torch.manual_seed(0)
    model = PickMemeLM(cfg)

    sft = SEED / "sft_sample.jsonl"
    split_path = ARTIFACTS / "smoke_train.jsonl"
    dev_path = ARTIFACTS / "smoke_dev.jsonl"
    train_rows, dev_rows = split_records(sft, dev_share=0.3, seed=0)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    split_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in train_rows) + "\n",
                          encoding="utf-8")
    dev_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in dev_rows) + "\n",
                        encoding="utf-8")
    train = PackedSFT(split_path, tokenizer, seq_len)
    dev = PackedSFT(dev_path, tokenizer, seq_len)
    if len(train) == 0:
        print("no packed training sample; check the tokenizer and the seed jsonl", file=sys.stderr)
        return 1

    model.train()
    batch = next(iter(train_batches(train)))
    logits, loss = model(batch["input_ids"], batch["labels"], batch["attention_mask"])
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    manual = {"loss": round(float(loss.detach()), 4),
              "loss_finite": bool(torch.isfinite(loss.detach())),
              "logits_shape": list(logits.shape), "grad_tensors": len(grads),
              "grads_finite": all(bool(torch.isfinite(g).all()) for g in grads),
              "grad_norm_max": round(max(float(g.norm()) for g in grads), 4) if grads else 0.0}
    model.zero_grad(set_to_none=True)
    del logits, loss, grads

    config = TrainingConfig(batch_size=1, grad_accum=2, max_seq_len=seq_len, max_steps=steps,
                             eval_every=steps, save_every=steps, learning_rate=3e-4,
                             out_dir=str(ARTIFACTS / "smoke_run"))
    trainer = Trainer(model, train, dev, config)
    run = trainer.run()
    last = ARTIFACTS / "smoke_run" / "last.pt"
    saved = save_checkpoint(ARTIFACTS / "smoke_run" / "resume_copy.pt", model, trainer.optimizer,
                            trainer.step_number, trainer.tokens_seen, {"copy": True})

    from pickmeme.train import load_checkpoint
    payload = load_checkpoint(last)
    resumed_model = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
    resumed = Trainer(resumed_model, train, dev,
                      TrainingConfig(batch_size=1, grad_accum=2, max_seq_len=seq_len,
                                     max_steps=run["steps"] + 1, eval_every=1, save_every=1,
                                     learning_rate=3e-4,
                                     out_dir=str(ARTIFACTS / "smoke_resume")))
    restored = resumed.resume(last)
    more = resumed.run()

    sample = generate_text(model, tokenizer, "Viết hàm cộng hai số nguyên", max_new_tokens=8)
    payload = {"model_parameters": count_parameters(model),
               "tokenizer": {"vocab_size": tokenizer.vocab_size,
                              "merges": len(tokenizer.merges)},
               "data": {"train": statistics(train), "dev": statistics(dev)},
               "manual": manual, "training": {"steps": run["steps"],
                                              "tokens_seen": run["tokens_seen"],
                                              "seconds": run["seconds"],
                                              "best_dev": run["best_dev"]},
               "checkpoint": saved, "resume": {"restored": restored,
                                                "step_after": more["steps"]},
               "sample_output": sample[:200],
               "verdict": {"init_forward_backward": manual["loss_finite"] and manual["grads_finite"],
                            "optimiser_step": run["steps"] == steps,
                            "checkpoint_written": saved.get("megabytes", 0) > 0,
                            "resume_worked": more["steps"] == run["steps"] + 1,
                            "note": "machinery only: this model is randomly initialised"}}
    write("smoke_report.json", payload)
    ok = all(value for key, value in payload["verdict"].items() if isinstance(value, bool))
    return 0 if ok else 1


def train_batches(samples: PackedSFT):
    from pickmeme.data import batches

    return batches(samples, 1, shuffle=False)


def cmd_train(steps: int, resume: str, seq_len: int, preset_name: str,
              out_dir: str, data_path: str, phase22_shards: str = "") -> int:
    tokenizer = ByteBPETokenizer.load(REPO / "tokenizer" / "pickmeme-bpe.json")
    cfg = preset(preset_name)
    if phase22_shards:
        from pickmeme.shard_data import Phase22ShardDataLoader

        run_dir = Path(phase22_shards)
        pipeline_config = json.loads((run_dir.parent / "pipeline_config.json").read_text(
            encoding="utf-8"))
        approved_seq_len = int(pipeline_config["max_seq_len"])
        if seq_len != approved_seq_len:
            raise ValueError(f"--seq-len {seq_len} differs from Phase 2.2 approved "
                             f"sequence length {approved_seq_len}")
        cfg = cfg.with_overrides(vocab_size=max(cfg.vocab_size, tokenizer.vocab_size),
                                 max_seq_len=approved_seq_len)
        train = Phase22ShardDataLoader(run_dir, "train", batch_size=1,
                                       expected_seq_len=approved_seq_len)
        dev = Phase22ShardDataLoader(run_dir, "dev", batch_size=1,
                                     expected_seq_len=approved_seq_len)
        config = TrainingConfig(batch_size=1, grad_accum=1, max_seq_len=approved_seq_len,
                                max_steps=steps, eval_every=max(1, steps // 24),
                                save_every=max(1, steps // 24), out_dir=out_dir,
                                stream_dir=str(Path(out_dir) / "stream_store"), streaming=True,
                                seed=0)
        trainer = Trainer(cfg, train, dev, config)
        if resume:
            print(json.dumps(trainer.resume(resume), indent=2), flush=True)
        result = trainer.run()
        write("train_report.json", {"steps": result["steps"],
                                     "tokens_seen": result["tokens_seen"],
                                     "seconds": result["seconds"], "out_dir": out_dir,
                                     "preset": preset_name, "data_source": "Phase 2.2 shards"})
        return 0
    if preset_name == "1b":
        needed = memory_estimate(cfg.estimated_parameters()["total_tied"])
        needed_gb = needed["total_gb"]
        available = available_ram_gb()
        print(json.dumps({"memory_needed": needed, "ram_available_gb": available,
                          "fits": needed_gb <= available}, indent=2), flush=True)
        if needed_gb > available:
            print("refusing to start the 1B run: it does not fit in the RAM of this machine",
                  file=sys.stderr)
            print(f"needed {needed_gb} GB, available {available} GB", file=sys.stderr)
            return 2
    cfg = cfg.with_overrides(vocab_size=max(cfg.vocab_size, tokenizer.vocab_size),
                              max_seq_len=seq_len)
    model = PickMemeLM(cfg)
    train_rows, dev_rows = split_records(data_path, dev_share=0.05, seed=0)
    paths = []
    for name, rows in (("train", train_rows), ("dev", dev_rows)):
        path = ARTIFACTS / f"train_{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
                        encoding="utf-8")
        paths.append(path)
    train = PackedSFT(paths[0], tokenizer, seq_len)
    dev = PackedSFT(paths[1], tokenizer, seq_len)
    trainer = Trainer(model, train, dev,
                      TrainingConfig(batch_size=1, grad_accum=2, max_seq_len=seq_len,
                                     max_steps=steps, eval_every=max(1, steps // 24),
                                     save_every=max(1, steps // 24), out_dir=out_dir))
    if resume:
        print(json.dumps(trainer.resume(resume), indent=2), flush=True)
    result = trainer.run()
    write("train_report.json", {"steps": result["steps"], "tokens_seen": result["tokens_seen"],
                                 "best_dev": result["best_dev"], "seconds": result["seconds"],
                                 "out_dir": out_dir, "preset": preset_name})
    return 0


from pickmeme.train import load_checkpoint


def cmd_verify_phase22_shards(run_dir: str) -> int:
    from pickmeme.shard_data import Phase22ShardDataLoader

    started = time.perf_counter()
    root = Path(run_dir)
    report_path = ARTIFACTS / "phase2_3_remediation" / "phase22_shard_validation.json"
    payload = {"classification": "ACTUAL", "status": "BLOCKED", "run_dir": str(root),
               "splits": {}, "errors": []}
    try:
        pipeline_config = json.loads((root.parent / "pipeline_config.json").read_text(
            encoding="utf-8"))
        expected_seq_len = int(pipeline_config["max_seq_len"])
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        total_samples = 0
        for split, expected_count in sorted(manifest["split_counts"].items()):
            loader = Phase22ShardDataLoader(root, split, batch_size=32,
                                              expected_seq_len=expected_seq_len)
            cursor = 0
            batch_count = 0
            unpadded_tokens = 0
            for batch in loader.iter_epoch():
                sample_indices = batch.metadata["sample_indices"]
                if sample_indices != list(range(cursor, cursor + len(sample_indices))):
                    raise ValueError(f"nonsequential sample order in split {split}")
                cursor += len(sample_indices)
                batch_count += 1
                unpadded_tokens += int(batch["attention_mask"].sum())
            if cursor != int(expected_count) or cursor != len(loader):
                raise ValueError(f"sample count mismatch in split {split}: {cursor} != {expected_count}")
            if not loader.epoch_finished:
                raise ValueError(f"split {split} did not reach the end of its index")
            payload["splits"][split] = {
                "classification": "ACTUAL", "samples": cursor, "batches": batch_count,
                "verified_shards": list(loader.verified_shards),
                "verified_shard_count": len(loader.verified_shards),
                "unpadded_tokens": unpadded_tokens,
                "sequence_length": loader.max_seq_len,
                "index_order": "complete, contiguous Phase 2.2 sample_index order"}
            total_samples += cursor
        payload.update({"status": "PASS", "expected_sequence_length": expected_seq_len,
                        "total_samples": total_samples,
                        "run_manifest_sha256": Phase22ShardDataLoader._sha256_file(
                            root / "manifest.json"),
                        "root_sha256_manifest_checked": (root.parent / "sha256_manifest.json").is_file(),
                        "elapsed_seconds_actual": round(time.perf_counter() - started, 3),
                        "training_or_optimizer_step": "NOT_TESTED; this route is read-only"})
    except Exception as exc:
        payload["errors"].append(f"{type(exc).__name__}: {exc}")
        payload["elapsed_seconds_actual"] = round(time.perf_counter() - started, 3)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload["status"] == "PASS" else 1


def cmd_eval(suite: str, max_new_tokens: int, limit: int, checkpoint: str = "") -> int:
    tokenizer = ByteBPETokenizer.load(REPO / "tokenizer" / "pickmeme-bpe.json")
    if checkpoint:
        payload = load_checkpoint(checkpoint)
        model = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
    else:
        cfg = ARCH_SMOKE.with_overrides(
            vocab_size=max(ARCH_SMOKE.vocab_size, tokenizer.vocab_size),
            max_seq_len=256)
        model = PickMemeLM(cfg)
    result = run_suite(model, tokenizer, read_suite(suite), max_new_tokens=max_new_tokens,
                        limit=limit)
    payload = {"suite": suite, "cases": result["cases"], "by_suite": result["by_suite"],
               "targets": TARGETS, "parameters": count_parameters(model),
               "note": "randomly initialised model: measured scores are chance readings, "
                       "not capability"}
    write("eval_report.json", payload)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--tokenizer", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--data", default=str(SEED / "sft_sample.jsonl"))
    parser.add_argument("--phase22-shards", default="",
                        help="Train directly from a Phase 2.2 run directory; pass --seq-len 192")
    parser.add_argument("--verify-phase22-shards", default="",
                        help="Read-only integrity/order check for every Phase 2.2 split")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--suite", default=str(SEED / "eval_sample.jsonl"))
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--resume", default="")
    parser.add_argument("--out-dir", default=str(ARTIFACTS / "run"))
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--preset", default="smoke", choices=["1b", "smoke", "lab"])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.params:
        return cmd_params()
    if args.memory:
        return cmd_memory()
    if args.tokenizer:
        return cmd_tokenizer(args.vocab_size, args.min_frequency)
    if args.smoke:
        return cmd_smoke(args.steps, args.vocab_size, args.seq_len)
    if args.verify_phase22_shards:
        return cmd_verify_phase22_shards(args.verify_phase22_shards)
    if args.train:
        return cmd_train(args.steps, args.resume, args.seq_len, args.preset, args.out_dir,
                         args.data, args.phase22_shards)
    if args.eval:
        return cmd_eval(args.suite, args.max_new_tokens, args.limit, args.checkpoint)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
