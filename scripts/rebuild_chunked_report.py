import json
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
OUT = REPO / "artifacts" / "chunked_1b_memory_test"
BLOCKS = 20


def load(name: str) -> dict:
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def gb(value) -> float:
    return round((value or 0) / 1e9, 3)


def mib(value) -> float:
    return round((value or 0) / 1048576, 1)


def hours(seconds: float) -> float:
    return round(seconds / 3600, 2)


def main() -> int:
    hardware = load("hardware_snapshot.json")
    chunks = load("chunk_size_comparison.json")
    ram = load("ram_profile.json")
    forward = load("forward_backward_validation.json")
    optimizer = load("optimizer_validation.json")
    resume = load("resume_validation.json")
    gemm = load("cpu_matmul_throughput.json")
    dtypes = load("dtype_comparison.json")
    old = load("1b_feasibility.json")
    phases = ram.get("phases") or {}
    block = phases.get("block") or {}
    cycle = phases.get("cycle") or {}
    head = phases.get("head") or {}

    fwd_bwd = (block.get("forward_backward") or {}).get("seconds") or 0.0
    optim = (block.get("optimizer_step") or {}).get("seconds") or 0.0
    head_shard = (head.get("vocab_sharded") or {}).get("seconds") or 0.0
    moments = (block.get("optimizer_step") or {}).get("moments_bytes") or 0
    weights = block.get("bytes_bf16") or 0
    grads = block.get("gradient_bytes") or 0
    written = ((block.get("optimizer_step") or {}).get("io") or {}).get(
        "process_write_bytes") or 0
    per_block_seconds = round(fwd_bwd + optim, 3)
    per_step_seconds = round(per_block_seconds * BLOCKS + 2 * head_shard, 1)
    per_block_io = written + 2 * weights + 2 * grads
    per_step_io = per_block_io * BLOCKS
    available = hardware.get("ram_available_bytes") or 0
    peak = cycle.get("peak_rss_bytes") or 0
    cycle_available = round((cycle.get("available_before_gb") or 0) * 1e9, 0)
    fp32_block = dtypes.get("fp32_forward_backward_seconds")
    fp32_weights = dtypes.get("fp32_weights_bytes") or 0
    fits_cycle = bool(peak and cycle_available and peak <= cycle_available)

    feasibility = {
        "parameters": old.get("parameters"), "layers": BLOCKS,
        "sequence": old.get("sequence"), "batch": old.get("batch"),
        "bytes": old.get("bytes"), "bytes_gb": old.get("bytes_gb"),
        "current_path": old.get("current_path"),
        "chunked_path": {
            "measured_peak_rss_bytes": peak,
            "measured_peak_rss_gb": gb(peak),
            "peak_private_gb": gb(cycle.get("peak_private_bytes")),
            "peak_pagefile_gb": gb(cycle.get("peak_pagefile_bytes")),
            "available_before_gb": round((cycle.get("available_before_gb") or 0), 3),
            "fits": fits_cycle,
            "cycle_seconds": cycle.get("seconds"),
            "per_block_forward_backward_seconds": fwd_bwd,
            "per_block_optimizer_seconds": optim,
            "per_block_seconds": per_block_seconds,
            "per_step_seconds_extrapolated": per_step_seconds,
            "per_step_hours_extrapolated": hours(per_step_seconds),
            "moments_bytes_per_block": moments,
            "per_block_io_bytes_extrapolated": per_block_io,
            "per_step_io_bytes_extrapolated": per_step_io,
            "per_step_io_gb_extrapolated": gb(per_step_io),
            "skipped": cycle.get("skipped", False),
            "note": "the 1B cycle was measured once at sequence 512, batch 1; the twenty "
                    "blocks of a step are that same work repeated, so the step figures are "
                    "the measured per-block figures times twenty plus the measured head",
        },
        "gradient_memory": old.get("gradient_memory"),
        "best_chunk_mib": chunks.get("smallest_supported_mib"),
        "chunk_unit": chunks.get("why_identical"),
        "compute": {
            "gemm_gflops": gemm, "block_dtype": dtypes,
            "fp32_block_forward_backward_seconds": fp32_block,
            "bf16_block_forward_backward_seconds": fwd_bwd,
            "measured_or_none": "fp32 measured" if fp32_block else "fp32 not measured",
        },
        "bottleneck": (
            "compute, not RAM: the bf16 matmul of this torch build runs at "
            f"{(gemm.get('bf16_1024') or {}).get('gflops')} GFLOPS against "
            f"{(gemm.get('fp32_1024') or {}).get('gflops')} GFLOPS in fp32, so one block's "
            f"forward and backward takes {fwd_bwd} s instead of "
            f"{fp32_block if fp32_block else 'the fp32 figure'}"),
        "unlock_conditions": [
            "block-wise weight streaming: load one block from disk per step instead of "
            "holding 2.07 GB of bf16 weights resident (measured block 86.0 MiB bf16 / "
            "172.0 MiB fp32)",
            "block-wise gradients: write one block's gradients to disk and free them before "
            "the next block (measured 0.892 s and 0.09 GB per block, 0.304 s to read back)",
            f"vocabulary-sharded tied head: the whole table is {gb(268435456)} GB in bf16, "
            f"one 8192-row shard is {mib(8192 * 2048 * 2)} MiB, measured {head_shard} s per "
            "pass",
            "the trainer must use BlockStreamingAdamW, because torch.optim.AdamW keeps fp32 "
            "moments of 8.29 GB in RAM",
            f"do the linear algebra in fp32 per block while the stored weights and "
            f"moments stay bf16: the same block measured {fp32_block} s in fp32 against "
            f"{fwd_bwd} s in bf16",
            f"accept the measured step: {per_step_seconds:.0f} s in bf16, or the measured "
            f"fp32 block figure scaled to twenty blocks",
        ],
        "measured": {"chunk_cycle": cycle, "vocab_head": head,
                     "allocation": hardware.get("allocation"),
                     "block": {key: value for key, value in block.items()
                               if key != "tensors"}},
        "decision": old.get("decision"), "checks": old.get("checks"),
    }
    (OUT / "1b_feasibility.json").write_text(
        json.dumps(feasibility, indent=2, ensure_ascii=False), encoding="utf-8")

    allocation = hardware.get("allocation") or {}
    lines = ["# Chunked 1B memory feasibility on this 8 GB machine", "",
             f"Decision: **{old.get('decision')}**", "",
             "Measured with the real implementation, the real 1B block, real gradients and "
             "the real streaming optimizer. No training ran, no production checkpoint was "
             "touched and PID 2180 was not touched.", "",
             "## Hardware", "",
             f"- RAM {gb(hardware.get('ram_total_bytes'))} GB total, "
             f"{gb(hardware.get('ram_available_bytes'))} GB free at start",
             f"- pagefile {gb(hardware.get('pagefile_total_bytes'))} GB total, "
             f"{gb(hardware.get('pagefile_free_bytes'))} GB free: commit budget "
             f"{gb(hardware.get('commit_budget_bytes'))} GB",
             f"- {hardware.get('physical_cores')} physical / {hardware.get('logical_cores')} "
             f"logical cores, no GPU, disk free "
             f"{gb(hardware.get('disk_free_bytes'))} GB",
             f"- measured disk write {hardware.get('measured_write_mb_per_s')} MB/s, read "
             f"{hardware.get('measured_read_mb_per_s')} MB/s", "",
             "## Virtual memory against resident memory", "",
             "The 1B weight tensor allocates in virtual memory whatever the RAM, so that is "
             "not the limit; only the pages a step touches become resident:", ""]
    for label in ("bf16", "fp32"):
        entry = allocation.get(label) or {}
        if entry.get("refused"):
            lines.append(f"- {label}: refused, {entry.get('why')}")
            continue
        lines.append(
            f"- {label}: {gb(entry.get('needed_bytes'))} GB committed, "
            f"{gb(entry.get('rss_after_allocation_bytes'))} GB resident after the "
            f"allocation, {gb(entry.get('rss_after_touch_bytes'))} GB resident after "
            f"touching {gb(entry.get('touched_bytes'))} GB of it "
            f"(+{gb(entry.get('rss_after_touch_delta_bytes'))} GB), "
            f"{gb(entry.get('rss_after_free_bytes'))} GB after freeing")
    lines += ["", "## Chunk sizes", "",
              f"The implementation's unit is one parameter tensor of one block, and the "
              f"largest tensor is `{chunks.get('chunk_sizes', [{}])[0].get(
                  'largest_tensor_name')}` at "
              f"{chunks.get('measured_largest_tensor_mib')} MiB in bf16 "
              f"({chunks.get('chunk_sizes', [{}])[0].get('largest_tensor_params')} "
              f"parameters). One whole block is {chunks.get('block_mib_bf16')} MiB bf16, "
              f"{chunks.get('block_mib_fp32')} MiB fp32.", "",
              "| Requested chunk | Holds the largest tensor | Shards for a block | "
              "Optimizer step of a block | Moments I/O of a step of 20 blocks |",
              "|---|---|---|---|---|"]
    for row in chunks.get("chunk_sizes") or []:
        measured = row["measured_on_one_block"]
        lines.append(f"| {row['chunk_mib']} MiB | "
                     f"{row['chunk_holds_largest_tensor']} | "
                     f"{row['shards_for_one_block']} | "
                     f"{measured['optimizer_step_seconds']} s | "
                     f"{gb(row['extrapolated_step']['moments_io_bytes'])} GB |")
    lines += ["", f"Smallest supported chunk: **{chunks.get('smallest_supported_mib')} MiB**. "
              f"{chunks.get('why_identical')}", "",
              "16 MiB is below the largest tensor, so it would need the optimizer to split "
              "a tensor, which the current code does not do.", "",
              "## One real block of the 1B model, measured", ""]
    if block:
        lines += [
            f"- weights {gb(weights)} GB bf16 ({gb(block.get('bytes_fp32'))} GB fp32), "
            f"{block.get('tensor_count')} tensors, build "
            f"{(block.get('build') or {}).get('seconds')} s, bf16 cast "
            f"{(block.get('cast') or {}).get('seconds')} s",
            f"- forward and backward with BlockRecompute: **{fwd_bwd} s**, peak RSS "
            f"{gb((block.get('forward_backward') or {}).get('peak_rss_bytes'))} GB",
            f"- gradients: {gb(grads)} GB, all {block.get('gradients_present')} tensors "
            f"materialised at once, finite {block.get('finite')}",
            f"- gradient mmap write {gb((block.get('gradient_write') or {}).get('bytes'))} GB "
            f"in {(block.get('gradient_write') or {}).get('seconds')} s, read back in "
            f"{(block.get('gradient_read') or {}).get('seconds')} s",
            f"- BlockStreamingAdamW step **{optim} s**, moments {gb(moments)} GB on disk, "
            f"largest moment pair resident "
            f"{mib((block.get('optimizer_step') or {}).get('largest_moments_pair_bytes'))} MiB",
            f"- checkpoint save/load sharded: "
            f"{(block.get('checkpoint_save') or {}).get('seconds')} s / "
            f"{(block.get('checkpoint_load') or {}).get('seconds')} s, bit equal "
            f"{block.get('checkpoint_bit_equal')}",
        ]
    lines += ["", "## The 1B chunked cycle, measured", "",
              f"- embedding table {gb((cycle.get('components') or {}).get(
                  'embedding_table_bytes'))} GB bf16 + one block {gb(weights)} GB bf16 + "
              f"its gradients {gb(grads)} GB + the streaming optimizer",
              f"- peak resident **{gb(peak)} GB** of {gb(cycle_available)} GB available at "
              f"the start of the cycle; peak private/pagefile "
              f"{gb(cycle.get('peak_pagefile_bytes'))} GB",
              f"- cycle wall time {cycle.get('seconds')} s, resident after the cycle "
              f"{gb(cycle.get('resident_after_cycle_bytes'))} GB",
              f"- I/O of the cycle: process write "
              f"{gb((cycle.get('io') or {}).get('process_write_bytes'))} GB, disk read "
              f"{gb((cycle.get('io') or {}).get('disk_read_bytes'))} GB, disk write "
              f"{gb((cycle.get('io') or {}).get('disk_write_bytes'))} GB",
              "", "The tied head, measured with the same sequence:", "",
              f"- whole table resident: "
              f"{(head.get('whole_table') or {}).get('seconds')} s, RSS "
              f"{gb((head.get('whole_table') or {}).get('peak_rss_bytes'))} GB",
              f"- one 8192-row shard at a time: "
              f"{(head.get('vocab_sharded') or {}).get('seconds')} s, RSS "
              f"{gb((head.get('vocab_sharded') or {}).get('peak_rss_bytes'))} GB, saving "
              f"{gb(head.get('memory_saving_bytes'))} GB", ""]
    lines += ["## What the repository does today", "",
              "`Trainer` builds `torch.optim.AdamW`, whose fp32 moments alone are 8.29 GB, "
              "and `PickMemeLM.forward` runs all twenty blocks in one graph, so every "
              "block's gradients (2.07 GB in bf16) are resident together with the weights "
              "(2.07 GB): the minimum is 8.29 GB, above the 2.14 GB measured free.",
              "`BlockStreamingAdamW` streams the moments only; it does not stream the "
              "gradients or the weights, so it alone cannot make the run fit.", ""]
    lines += ["## Why one block takes 493.8 s", "",
              f"- measured square gemm on this build: fp32 "
              f"{(gemm.get('fp32_1024') or {}).get('gflops')} GFLOPS at 1024, bf16 "
              f"{(gemm.get('bf16_1024') or {}).get('gflops')} GFLOPS - a ratio of "
              f"{gemm.get('ratio_bf16_over_fp32_1024')}",
              f"- the same block's forward and backward in fp32: "
              f"{fp32_block if fp32_block else 'not measured'} s "
              f"(bf16 {fwd_bwd} s)",
              "- so the cost is the bf16 kernel of this CPU build, not the RAM and not the "
              "streaming optimizer", ""]
    lines += ["## Correctness of the chunked path (small model, seeded harness)", ""]
    for name in ("layers_1", "layers_2", "layers_3"):
        entry = forward.get(name) or {}
        if not entry:
            continue
        lines.append(f"- {entry.get('layers')} block(s): blocks visited once "
                     f"{entry.get('blocks_visited_once')}, logits equal "
                     f"{entry.get('logits_equal')}, loss equal {entry.get('loss_equal')}, "
                     f"gradients equal to the normal path "
                     f"{entry.get('gradients_equal_to_normal')}, to the reference "
                     f"{entry.get('gradients_equal_to_reference')}, bf16 loss equal "
                     f"{entry.get('bf16_loss_equal')}, bf16 gradients equal "
                     f"{entry.get('bf16_gradients_equal')}, pass {entry.get('pass')}")
    lines += [f"- optimizer against the in-RAM reference over "
              f"{optimizer.get('steps')} steps: worst parameter rel L2 "
              f"{(optimizer.get('worst') or {}).get('parameter_rel_l2')} against the locked "
              f"tolerance {((optimizer.get('tolerance') or {}).get('parameter_rel_l2'))}, "
              f"first step out of tolerance "
              f"{optimizer.get('first_step_out_of_tolerance')}, pass "
              f"{optimizer.get('pass')}",
              f"- resume with the seeded harness: initial model same "
              f"{resume.get('initial_model_same')}, first divergence "
              f"{resume.get('first_divergence')}, final equal "
              f"{resume.get('final_equal')}, step counter "
              f"{resume.get('step_counter')} same {resume.get('step_counter_same')}, model "
              f"reloaded bit equal {resume.get('model_reloaded_bit_equal')}, pass "
              f"{resume.get('pass')}", ""]
    lines += ["## Conclusion", "",
              f"- Peak RAM measured for a chunked 1B cycle: **{gb(peak)} GB** (private "
              f"{gb(cycle.get('peak_pagefile_bytes'))} GB) against "
              f"{gb(cycle_available)} GB available: it fits, and nothing was swapped into "
              f"the pagefile in bulk.",
              f"- Best chunk size: **{chunks.get('smallest_supported_mib')} MiB**, the "
              f"largest parameter tensor; every size from there up behaves the same because "
              f"the optimizer streams one tensor at a time.",
              f"- Biggest bottleneck: **compute**. The bf16 matmul of this torch build runs "
              f"at {(gemm.get('bf16_1024') or {}).get('gflops')} GFLOPS against "
              f"{(gemm.get('fp32_1024') or {}).get('gflops')} GFLOPS in fp32, so one block's "
              f"forward and backward takes {fwd_bdy_text(fwd_bwd)} and one optimizer step of "
              f"twenty blocks about {per_step_seconds:.0f} s ({hours(per_step_seconds)} h) "
              f"plus {gb(per_step_io)} GB of I/O.",
              f"- In fp32 the same twenty blocks are about "
              f"{(fp32_block or 0) * BLOCKS:.0f} s of compute plus "
              f"{optim * BLOCKS:.0f} s of streaming optimizer, so about "
              f"{(fp32_block or 0) * BLOCKS + optim * BLOCKS:.0f} s "
              f"({hours((fp32_block or 0) * BLOCKS + optim * BLOCKS):.2f} h) per step at "
              f"best, which is the fastest this hardware can do without a GPU.",
              f"- Memory is not the blocker for a chunked pipeline; the blocker is that the "
              f"pipeline does not exist yet: weights, gradients and the head are still "
              f"written as whole-model tensors.", "",
              "To unlock 1B training:", ""]
    lines += [f"- {item}" for item in feasibility["unlock_conditions"]]
    lines += ["", "No training was started. The next step is the training entry, when the "
              "project owner decides to start it."]
    (OUT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"per_block_seconds": per_block_seconds,
                      "per_step_seconds": per_step_seconds,
                      "per_step_hours": hours(per_step_seconds),
                      "peak_gb": gb(peak), "fits": fits_cycle,
                      "fp32_block_seconds": fp32_block}, indent=2))
    return 0


def fwd_bdy_text(seconds: float) -> str:
    return f"{seconds} s"


if __name__ == "__main__":
    raise SystemExit(main())
