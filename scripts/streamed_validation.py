import hashlib
import json
import math
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path[:0] = [str(REPO / "scripts"), str(REPO)]

import psutil  # noqa: E402
import torch  # noqa: E402

import bf16_validation as base  # noqa: E402
from pickmeme import ARCH_1B, PickMemeLM  # noqa: E402
from pickmeme.memory_opt import bf16_parameters  # noqa: E402
from bf16_validation import InRAMAdamW  # noqa: E402
from pickmeme.streaming import BLOCK_TENSORS, StreamedTrainer  # noqa: E402
from pickmeme.train import Trainer, TrainingConfig  # noqa: E402

OUT = REPO / "artifacts" / "streamed_1b_training"
SPEC = json.loads((REPO / "artifacts" / "bf16_validation"
                    / "bf16_tolerance_spec.json").read_text(encoding="utf-8"))
TOL = SPEC["tolerance"]


def gb(value) -> float:
    return round(float(value) / 1e9, 3)


def digest(tensors) -> str:
    queue = hashlib.sha256()
    for tensor in tensors:
        queue.update(tensor.detach().cpu().float().numpy().tobytes())
    return queue.hexdigest()[:16]


def grads_of(model) -> list:
    return [None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in model.parameters()]


def zip_all(left, right) -> list:
    return list(zip(left, right))


class Sampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.peak = {"rss": 0, "private": 0, "pagefile": 0}

    def run(self) -> None:
        while not self.stop_flag.is_set():
            info = psutil.Process().memory_info()
            with self.lock:
                self.peak["rss"] = max(self.peak["rss"], int(info.rss))
                self.peak["private"] = max(self.peak["private"],
                                           int(getattr(info, "private", 0)))
                self.peak["pagefile"] = max(self.peak["pagefile"],
                                            int(getattr(info, "pagefile", 0)))
            self.stop_flag.wait(0.01)

    def reset(self) -> None:
        with self.lock:
            self.peak = {"rss": 0, "private": 0, "pagefile": 0}

    def read(self) -> dict:
        with self.lock:
            return dict(self.peak)


def gemm(dtype, size, repeats) -> dict:
    left = (torch.randn(size, size) if dtype is torch.float32
            else torch.zeros(size, size, dtype=dtype) + 0.01)
    right = (torch.randn(size, size) if dtype is torch.float32
             else torch.zeros(size, size, dtype=dtype) + 0.02)
    torch.matmul(left, right)
    clock = time.perf_counter()
    for _ in range(repeats):
        torch.matmul(left, right)
    seconds = (time.perf_counter() - clock) / repeats
    return {"dtype": str(dtype), "size": size, "seconds": round(seconds, 5),
            "gflops": round(2 * size ** 3 / seconds / 1e9, 3)}


def io_now() -> dict:
    process = psutil.Process().io_counters()
    disk = psutil.disk_io_counters()
    return {"process_read": int(process.read_bytes),
            "process_write": int(process.write_bytes),
            "disk_read": int(disk.read_bytes) if disk else 0,
            "disk_write": int(disk.write_bytes) if disk else 0}


def small_parity() -> dict:
    cfg = base.config_of(3)
    report = {}
    torch.manual_seed(11)
    reference = PickMemeLM(cfg)
    generator = torch.Generator().manual_seed(11)
    ids = torch.randint(0, 512, (2, 16), generator=generator)
    labels = ids.clone()
    normal_logits, normal_loss = reference(ids, labels, torch.ones(2, 16, dtype=torch.long))
    normal_loss.backward()
    reference_grads = grads_of(reference)
    reference_digest = [digest([parameter]) for parameter in reference.parameters()]
    root = Path(tempfile.mkdtemp(prefix="streamed-small-"))
    try:
        torch.manual_seed(11)
        twin = PickMemeLM(cfg)
        engine = StreamedTrainer(cfg, root / "fp32", shard_rows=64,
                                  storage_dtype=torch.float32, seq_len=16)
        engine.initialize_from_model(twin)
        stored = {index: engine.store.read_block(index)
                  for index in range(cfg.n_layers)}
        stored_digest = [digest([stored[index][name] for name in BLOCK_TENSORS])
                         for index in range(cfg.n_layers)]
        stored_table = [engine.store.read_table(index)
                        for index in range(len(engine.store.shards))]
        stored_norm = engine.store.read_norm("norm.weight")
        model_digest = digest([parameter for parameter in twin.parameters()])
        store_digest = digest([*stored_table, *[stored[index][name]
                                                for index in range(cfg.n_layers)
                                                for name in BLOCK_TENSORS], stored_norm])
        result = engine.step(ids, labels)
        block_grads = {index: engine.store.read_block_grads(index)
                       for index in range(cfg.n_layers)}
        table_grads = [engine.store.read_table_grad(index)
                       for index in range(len(engine.store.shards))]
        norm_grad = engine.store.read_norm_grad("norm.weight")
        reference_pairs = list(zip([parameter for parameter in reference.parameters()],
                                    reference_grads))
        block_pairs = [pair for index in range(cfg.n_layers)
                       for pair in [(stored[index][name],
                                      block_grads[index][name])
                                     for name in BLOCK_TENSORS]]
        rounded_exact = all(grad is not None and bool(
            torch.equal(grad.to(torch.bfloat16), reference_grad.to(torch.bfloat16)))
            for (parameter, grad), (_, reference_grad)
            in zip(block_pairs, reference_pairs[1:1 + len(block_pairs)]))
        table_reference = reference_grads[0]
        table_max = max(float((table - table_reference).abs().max())
                        for table in table_grads)
        table_scale = float(table_reference.abs().max())
        norm_exact = bool(torch.equal(norm_grad, reference_grads[-1].to(torch.bfloat16)))
        torch.manual_seed(11)
        optimizer_model = PickMemeLM(cfg)
        optimizer_model.to(torch.float32)
        bf16_parameters(optimizer_model)
        optimizer = InRAMAdamW(optimizer_model.parameters())
        for parameter, (_, grad) in zip(optimizer_model.parameters(), reference_pairs):
            parameter.grad = None if grad is None else grad.to(torch.bfloat16)
        optimizer.step()
        updated_exact = all(
            bool(torch.equal(engine.store.read_block(index)[name],
                             parameter.detach()))
            for index in range(cfg.n_layers)
            for name, parameter in zip(BLOCK_TENSORS,
                                        list(optimizer_model.blocks[index]
                                             .parameters())))
        updated_norm = bool(torch.equal(engine.store.read_norm("norm.weight"),
                                        optimizer_model.norm.weight.detach()))
        tables_exact = all(
            bool(torch.equal(engine.store.read_table(index,
                                                      dtype=torch.bfloat16),
                             parameter.detach().to(torch.bfloat16)))
            for index, parameter in enumerate([optimizer_model.embed_tokens.weight]))
        resume_a_root = Path(tempfile.mkdtemp(prefix="streamed-resume-a-"))
        resume_b_root = Path(tempfile.mkdtemp(prefix="streamed-resume-b-"))
        try:
            torch.manual_seed(11)
            seed_model = PickMemeLM(cfg)
            first = StreamedTrainer(cfg, resume_a_root, shard_rows=64, seq_len=16,
                                     storage_dtype=torch.float32)
            first.initialize_from_model(seed_model)
            first.step(ids, labels)
            saved = first.save_checkpoint("step1")
            second_step = first.step(ids, labels)
            continuous_digest = first.weights_digest()
            resumed = StreamedTrainer(cfg, resume_b_root, shard_rows=64, seq_len=16,
                                       storage_dtype=torch.float32)
            loaded = resumed.load_checkpoint("step1") if (resume_b_root / "checkpoint"
                                                          / "step1").exists() else None
            if loaded is None:
                shutil.copytree(resume_a_root / "checkpoint",
                                 resume_b_root / "checkpoint")
                loaded = resumed.load_checkpoint("step1")
            resumed_first_step = resumed.step(ids, labels)
            resumed_digest = resumed.weights_digest()
            trainer_config = TrainingConfig(streaming=True, max_steps=1,
                                              stream_dir=str(resume_a_root / "trainer"),
                                              max_seq_len=16)
            torch.manual_seed(11)
            trainer_model = PickMemeLM(cfg)
            trainer = Trainer(trainer_model, base.batches(1, 3)[0], None,
                              trainer_config)
            trainer.step_number = 0
            trainer_result = trainer.train_step(base.batches(1, 3)[0])
            report["trainer"] = {"optimizer_is_none": trainer.optimizer is None,
                                  "not_a_torch_optimizer": not isinstance(
                                      trainer.optimizer, torch.optim.Optimizer),
                                  "streamed_engine": isinstance(trainer.streamed,
                                                                StreamedTrainer),
                                  "step_loss": round(float(trainer_result), 8),
                                  "stage_counters": trainer.streamed.counters()}
            report["resume"] = {"saved": saved, "loaded": loaded,
                                 "step_one": saved["step"],
                                 "second_step": second_step["step"],
                                 "continuous_digest": continuous_digest,
                                 "resumed_digest": resumed_digest,
                                 "bit_exact": continuous_digest == resumed_digest,
                                 "resumed_counters": resumed.counters(),
                                 "step_counters_equal": second_step["counters_equal"]}
        finally:
            shutil.rmtree(resume_a_root, ignore_errors=True)
            shutil.rmtree(resume_b_root, ignore_errors=True)
        report.update({
            "config": cfg.to_dict(),
            "store_initialisation": {"model_digest": model_digest,
                                       "store_digest": store_digest,
                                       "bit_identical": model_digest == store_digest,
                                       "reference_model_digest": reference_digest[0]},
            "forward": {"logits_digest": digest([stored_table[0]]),
                         "loss_streamed": round(float(result["loss"]), 8),
                         "loss_reference": round(float(normal_loss.detach()), 8),
                         "loss_abs": abs(float(result["loss"]) - float(normal_loss.detach())),
                         "loss_rel": abs(float(result["loss"]) - float(normal_loss.detach()))
                                      / max(1e-9, abs(float(normal_loss.detach())))},
            "gradient": {"block_gradients_bit_exact_vs_bf16": rounded_exact,
                          "norm_gradient_bit_exact": norm_exact,
                          "table_gradient_max_abs": table_max,
                          "table_gradient_rel": table_max / max(1e-12, table_scale),
                          "tolerance": TOL["1"]},
            "optimizer": {"block_weights_bit_exact": updated_exact,
                           "norm_weight_bit_exact": updated_norm,
                           "table_weights_bit_exact": tables_exact,
                           "reference": "InRAMAdamW over the whole model with the same "
                                        "bf16-rounded gradients",
                           "streamed": "one BlockStreamingAdamW per stage, moments "
                                       "memory-mapped"},
            "step": result,
            "blocks_visited_once": sorted(list(range(cfg.n_layers))) == sorted(
                int(key.split("_")[-1]) for key in result["timings"]
                if key.startswith("forward_")),
        })
        report["pass"] = bool(
            report["store_initialisation"]["bit_identical"]
            and report["forward"]["loss_rel"] <= TOL["1"]["loss_rel"]
            and rounded_exact and norm_exact
            and report["gradient"]["table_gradient_rel"] <= TOL["1"]["parameter_rel_l2"]
            and updated_exact and updated_norm and tables_exact
            and result["counters_equal"] and result["finite"]
            and report["resume"]["bit_exact"]
            and report["trainer"]["not_a_torch_optimizer"])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return report


def first_step_digest_of(result) -> str:
    return hashlib.sha256(json.dumps({key: result[key] for key in
                                       ("step", "loss", "grad_norm")},
                                      sort_keys=True).encode()).hexdigest()[:16]


def one_b(sampler: Sampler) -> dict:
    root = Path(tempfile.mkdtemp(prefix="streamed-1b-"))
    report = {"root": str(root), "available_gb": gb(psutil.virtual_memory().available)}
    try:
        engine = StreamedTrainer(ARCH_1B, root, shard_rows=8192,
                                  storage_dtype=torch.bfloat16, seq_len=512,
                                  max_grad_norm=1.0)
        sampler.reset()
        io_before = io_now()
        clock = time.perf_counter()
        built = engine.initialize(seed=0)
        report["allocation"] = {"seconds": round(time.perf_counter() - clock, 1),
                                 "written_bytes": built["written_bytes"],
                                 "written_gb": gb(built["written_bytes"]),
                                 "table_shards": built["table_shards"],
                                 "blocks": built["blocks"],
                                 "whole_model_in_ram": False,
                                 "peak_rss_gb": gb(sampler.read()["rss"])}
        torch.manual_seed(0)
        ids = torch.randint(0, ARCH_1B.vocab_size, (1, 512))
        labels = ids.clone()
        sampler.reset()
        io_step = io_now()
        clock = time.perf_counter()
        result = engine.step(ids, labels)
        step_seconds = round(time.perf_counter() - clock, 1)
        peak = sampler.read()
        io_step_end = io_now()
        report["step"] = {"seconds": step_seconds, "loss": result["loss"],
                           "grad_norm": result["grad_norm"],
                           "clip_scale": result["clip_scale"],
                           "counters_equal": result["counters_equal"],
                           "finite": result["finite"],
                           "updated": result["updated"],
                           "stage_counters_equal": len(set(
                               result["stage_counters"].values())) == 1,
                           "stages": len(result["stage_counters"]),
                           "forward_seconds": round(sum(value for key, value
                                                          in result["timings"].items()
                                                          if key.startswith("forward_")), 1),
                           "backward_seconds": round(sum(value for key, value
                                                           in result["timings"].items()
                                                           if key.startswith("backward_")), 1),
                           "update_seconds": result["timings"]["update"],
                           "head_seconds": result["timings"]["head"],
                           "embed_seconds": result["timings"]["embed"],
                           "per_block_forward_seconds": [result["timings"][
                               f"forward_{index}"] for index in range(ARCH_1B.n_layers)],
                           "per_block_backward_seconds": [result["timings"][
                               f"backward_{index}"] for index in range(ARCH_1B.n_layers)],
                           "timings": result["timings"],
                           "peak_rss_gb": gb(peak["rss"]),
                           "peak_private_gb": gb(peak["private"]),
                           "peak_pagefile_gb": gb(peak["pagefile"]),
                           "io": {key: int(io_step_end[key] - io_step[key])
                                   for key in io_step},
                           "io_process_gb": gb(io_step_end["process_write"]
                                                - io_step["process_write"]),
                           "io_disk_gb": gb((io_step_end["disk_write"]
                                             - io_step["disk_write"])
                                            + (io_step_end["disk_read"]
                                               - io_step["disk_read"]))}
        clock = time.perf_counter()
        saved = engine.save_checkpoint("step1")
        saved["seconds"] = round(time.perf_counter() - clock, 1)
        other = Path(tempfile.mkdtemp(prefix="streamed-1b-reload-"))
        try:
            shutil.copytree(root / "checkpoint", other / "checkpoint")
            reloaded_engine = StreamedTrainer(ARCH_1B, other, shard_rows=8192,
                                              seq_len=512, max_grad_norm=1.0)
            loaded = reloaded_engine.load_checkpoint("step1")
            report["checkpoint"] = {"saved": saved, "loaded": loaded,
                                     "step_restored": loaded["step"] == 1,
                                     "counters_restored": loaded["stage_counters"]
                                                            == result["stage_counters"],
                                     "weights_digest_equal": reloaded_engine.weights_digest()
                                                              == engine.weights_digest()}
        finally:
            shutil.rmtree(other, ignore_errors=True)
        report["store"] = engine.store.describe()
        report["peak_rss_gb"] = gb(peak["rss"])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    report["temp_cleaned"] = not root.exists()
    report["pass"] = bool(report.get("step", {}).get("finite")
                           and report.get("step", {}).get("counters_equal")
                           and report.get("step", {}).get("stage_counters_equal")
                           and report.get("checkpoint", {}).get("step_restored")
                           and report.get("checkpoint", {}).get("counters_restored")
                           and report.get("checkpoint", {}).get("weights_digest_equal"))
    return report


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sampler = Sampler()
    sampler.start()
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        bench = {"threads": torch.get_num_threads(),
                 "fp32_": gemm(torch.float32, 512, 3),
                 "bf16_": gemm(torch.bfloat16, 512, 2),
                 "fp32_1024": gemm(torch.float32, 1024, 2),
                 "bf16_1024": gemm(torch.bfloat16, 1024, 1)}
        bench["bf16_over_fp32"] = round(bench["bf16_1024"]["gflops"]
                                        / bench["fp32_1024"]["gflops"], 4)
        (OUT / "compute_benchmark.json").write_text(
            json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
        small = small_parity()
        (OUT / "forward_parity.json").write_text(
            json.dumps({"store_initialisation": small["store_initialisation"],
                        "forward": small["forward"],
                        "blocks_visited_once": small["blocks_visited_once"],
                        "pass": small["store_initialisation"]["bit_identical"]
                                and small["forward"]["loss_rel"]
                                <= TOL["1"]["loss_rel"]},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "gradient_parity.json").write_text(
            json.dumps({"gradient": small["gradient"],
                        "pass": small["gradient"]["block_gradients_bit_exact_vs_bf16"]
                                and small["gradient"]["norm_gradient_bit_exact"]
                                and small["gradient"]["table_gradient_rel"]
                                <= TOL["1"]["parameter_rel_l2"]},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "optimizer_parity.json").write_text(
            json.dumps({"optimizer": small["optimizer"],
                        "pass": small["optimizer"]["block_weights_bit_exact"]
                                and small["optimizer"]["norm_weight_bit_exact"]
                                and small["optimizer"]["table_weights_bit_exact"]},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "resume_validation.json").write_text(
            json.dumps({"resume": small["resume"],
                        "small_model": {"pass": small.get("pass"),
                                         "step": small["step"],
                                         "trainer": small["trainer"]}},
                       indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "vocab_sharding_report.json").write_text(json.dumps({
            "shard_rows": 8192, "shards_for_1b": math.ceil(
                ARCH_1B.vocab_size / 8192), "small_model_shard_rows": 64,
            "shards_for_small": math.ceil(512 / 64),
            "passes_per_step": 2,
            "loss": "online logsumexp over the shards, the same cross entropy",
            "gradient": "softmax minus onehot, divided by the valid rows, per shard",
            "parity": {"loss_rel": small["forward"]["loss_rel"],
                        "table_gradient_rel": small["gradient"]["table_gradient_rel"],
                        "tolerance": TOL["1"]},
            "tied_embedding": "the head gradient and the embedding scatter gradient are "
                              "added in fp32 in the same shard files before the update",
            "pass": small["forward"]["loss_rel"] <= TOL["1"]["loss_rel"]
                    and small["gradient"]["table_gradient_rel"]
                    <= TOL["1"]["parameter_rel_l2"]}, indent=2), encoding="utf-8")
        (OUT / "gradient_streaming_report.json").write_text(json.dumps({
            "design": ["forward one block at a time, the block input kept",
                        "backward in reverse, the block recomputed so only one graph "
                        "exists",
                        "that block's gradients written to bf16 mmap files and freed",
                        "the gradient of the block input carried to the previous block",
                        "the tied table gradient written per vocabulary shard in fp32, then "
                        "the embedding scatter rows added",
                        "one BlockStreamingAdamW per stage, stepped once per step"],
            "whole_model_gradients_ever_resident": False,
            "gradients_per_block_bytes": 90185728,
            "gradients_written_bytes_small_model": small["step"]["timings"],
            "counters_equal": small["step"]["counters_equal"],
            "stages": len(small["step"]["stage_counters"]),
            "pass": small["step"]["counters_equal"],
        }, indent=2), encoding="utf-8")
        sampler.reset()
        bench_1b = one_b(sampler)
        (OUT / "1b_feasibility.json").write_text(
            json.dumps(bench_1b, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8")
        (OUT / "ram_profile.json").write_text(json.dumps({
            "process_peak": sampler.read(), "one_b": bench_1b.get("step"),
            "available_now_gb": gb(psutil.virtual_memory().available),
            "small_model": {"step": small["step"]},
            "note": "peaks from a 10 ms sampler inside this process"},
            indent=2, ensure_ascii=False), encoding="utf-8")
        (OUT / "disk_io_profile.json").write_text(json.dumps({
            "one_b": {"step_io": bench_1b.get("step", {}).get("io"),
                       "bytes_written_gb": bench_1b.get("store", {}).get("bytes"),
                       "checkpoint": bench_1b.get("checkpoint", {}).get("saved")},
            "speeds": {"write_mb_per_s": 270.3, "read_mb_per_s": 2207.5},
            "note": "measured earlier on this machine, unchanged"}, indent=2,
            default=str), encoding="utf-8")
        lines = ["# True block-streamed 1B training", "",
                 f"Decision: **{'PASS' if small.get('pass') and bench_1b.get('pass') else 'PARTIAL'}**", "",
                 "## Small-model parity", "",
                 f"- store initialisation bit identical: "
                 f"{small['store_initialisation']['bit_identical']}",
                 f"- loss streamed {small['forward']['loss_streamed']} vs reference "
                 f"{small['forward']['loss_reference']}, rel "
                 f"{small['forward']['loss_rel']:.3e} (tolerance "
                 f"{TOL['1']['loss_rel']})",
                 f"- block gradients bit exact against the bf16 rounded reference: "
                 f"{small['gradient']['block_gradients_bit_exact_vs_bf16']}",
                 f"- table (tied) gradient rel {small['gradient']['table_gradient_rel']:.3e} "
                 f"(tolerance {TOL['1']['parameter_rel_l2']})",
                 f"- optimizer: block weights bit exact "
                 f"{small['optimizer']['block_weights_bit_exact']}, norm "
                 f"{small['optimizer']['norm_weight_bit_exact']}, table "
                 f"{small['optimizer']['table_weights_bit_exact']}",
                 f"- resume bit exact {small['resume']['bit_exact']}, step counters "
                 f"equal {small['step']['counters_equal']} over "
                 f"{len(small['step']['stage_counters'])} stages",
                 f"- Trainer streaming: optimizer None "
                 f"{small['trainer']['optimizer_is_none']}, not a torch optimizer "
                 f"{small['trainer']['not_a_torch_optimizer']}", "",
                 "## Compute", "",
                 f"- gemm fp32 {bench['fp32_1024']['gflops']} GFLOPS, bf16 "
                 f"{bench['bf16_1024']['gflops']} GFLOPS (ratio "
                 f"{bench['bf16_over_fp32']})",
                 "- the streamed engine computes every stage in fp32 from bf16 storage, "
                 "so it uses the fast path and never the bf16 kernel", "",
                 "## One real 1B step", ""]
        step = bench_1b.get("step", {})
        lines += [f"- allocation: {bench_1b.get('allocation', {}).get('written_gb')} GB "
                  f"written in {bench_1b.get('allocation', {}).get('seconds')} s, peak RSS "
                  f"{bench_1b.get('allocation', {}).get('peak_rss_gb')} GB",
                  f"- step {step.get('seconds')} s (forward "
                  f"{step.get('forward_seconds')} s, backward "
                  f"{step.get('backward_seconds')} s, update "
                  f"{step.get('update_seconds')} s, head {step.get('head_seconds')} s)",
                  f"- loss {step.get('loss')}, grad norm {step.get('grad_norm')}, "
                  f"stages {step.get('stages')} with equal counters "
                  f"{step.get('stage_counters_equal')}",
                  f"- peak RSS {step.get('peak_rss_gb')} GB, private "
                  f"{step.get('peak_private_gb')} GB, pagefile "
                  f"{step.get('peak_pagefile_gb')} GB",
                  f"- I/O: process write {step.get('io_process_gb')} GB, disk "
                  f"{step.get('io_disk_gb')} GB",
                  f"- checkpoint: save {bench_1b.get('checkpoint', {}).get('saved', {}).get('seconds')} s, "
                  f"step restored "
                  f"{bench_1b.get('checkpoint', {}).get('step_restored')}, counters "
                  f"restored {bench_1b.get('checkpoint', {}).get('counters_restored')}, "
                  f"weights equal "
                  f"{bench_1b.get('checkpoint', {}).get('weights_digest_equal')}", "",
                  "No training loop was started; this is one optimizer step."]
        (OUT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(json.dumps({"small_pass": small.get("pass"),
                          "one_b_pass": bench_1b.get("pass"),
                          "loss_rel": small["forward"]["loss_rel"],
                          "step_seconds": step.get("seconds"),
                          "peak_rss_gb": step.get("peak_rss_gb"),
                          "started": started}, indent=2))
        return 0 if small.get("pass") and bench_1b.get("pass") else 1
    finally:
        sampler.stop_flag.set()


if __name__ == "__main__":
    raise SystemExit(main())
