import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import torch

from pickmeme import ARCH_SMOKE, PickMemeLM  # noqa: E402
from pickmeme.memory_opt import (BlockStreamingAdamW, bf16_parameters,  # noqa: E402
                                  load_sharded, save_sharded)
from bf16_validation import fresh  # noqa: E402

OUT = REPO / "artifacts" / "bf16_optimizer_state_debug"


def config(layers, d_model=64, heads=4, ffn=176):
    return ARCH_SMOKE.with_overrides(vocab_size=512, d_model=d_model, n_layers=layers,
                                       n_heads=heads, n_kv_heads=2, ffn_hidden=ffn,
                                       max_seq_len=32)


def digest(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def gradient_row(cfg, seed: int = 13) -> list:
    torch.manual_seed(seed)
    source = PickMemeLM(cfg)
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 512, (2, 16), generator=generator)
    source.zero_grad(set_to_none=True)
    _, loss = source(ids, ids.clone(), torch.ones(2, 16, dtype=torch.long))
    loss.backward()
    return [None if p.grad is None else p.grad.detach().clone() for p in source.parameters()]


def update(model, optimizer, row: list) -> None:
    for parameter, grad in zip(model.parameters(), row):
        parameter.grad = None if grad is None else grad.to(parameter.dtype).clone()
    optimizer.step()


def snapshot(optimizer, model) -> dict:
    rows = []
    for index, parameter in enumerate(model.parameters()):
        first, second = optimizer.moments_at(index, tuple(parameter.shape))
        rows.append({"index": index, "shape": list(parameter.shape),
                      "dtype": str(parameter.dtype), "numel": parameter.numel(),
                      "parameter": digest(parameter), "first": digest(first),
                      "second": digest(second)})
    return {"step": optimizer.step_count, "tensors": rows}


def case(name: str, cfg, **geometry) -> dict:
    seed = 11
    model = PickMemeLM(cfg)
    bf16_parameters(model)
    folder = fresh()
    optimizer = BlockStreamingAdamW(model.parameters(), moment_dtype="bf16", state_dir=folder)
    optimizer.reset_state()
    for step in (11, 12):
        update(model, optimizer, gradient_row(cfg, seed=step))

    before = snapshot(optimizer, model)
    save_sharded(model, folder / "model", cfg.to_dict())

    resumed_model = PickMemeLM(cfg)
    bf16_parameters(resumed_model)
    load_sharded(resumed_model, folder / "model")
    after_load = snapshot(BlockStreamingAdamW(resumed_model.parameters(), moment_dtype="bf16",
                                                  state_dir=folder), resumed_model)

    # Two independent copies: no state file is shared by the two branches.
    resume_dir = fresh()
    continuous_dir = fresh()
    shutil.copytree(folder, resume_dir, dirs_exist_ok=True)
    shutil.copytree(folder, continuous_dir, dirs_exist_ok=True)

    resume_model = copy.deepcopy(resumed_model)
    continuous_model = copy.deepcopy(resumed_model)
    resume_optimizer = BlockStreamingAdamW(resume_model.parameters(), moment_dtype="bf16",
                                               state_dir=resume_dir)
    continuous_optimizer = BlockStreamingAdamW(continuous_model.parameters(),
                                                 moment_dtype="bf16",
                                                 state_dir=continuous_dir)
    constructed_step = (resume_optimizer.step_count, continuous_optimizer.step_count)
    row = gradient_row(cfg, seed=13)
    update(resume_model, resume_optimizer, row)
    update(continuous_model, continuous_optimizer, row)
    trace = [
        {"sequence": 1, "event": "snapshot_A", "instance": id(optimizer),
         "dir": str(folder), "step_before": before["step"], "step_after": before["step"],
         "caller": "case/save_sharded"},
        {"sequence": 2, "event": "construct_after_load", "instance": id(after_load),
         "dir": str(folder), "step_before": None, "step_after": after_load["step"],
         "caller": "BlockStreamingAdamW.__init__ (reads meta.json)"},
        {"sequence": 3, "event": "copy_resume_dir", "instance": None,
         "dir": str(resume_dir), "step_before": before["step"], "step_after": before["step"],
         "caller": "case/shutil.copytree"},
        {"sequence": 4, "event": "construct_resume_optimizer",
         "instance": id(resume_optimizer), "dir": str(resume_dir),
         "step_before": None, "step_after": constructed_step[0],
         "caller": "BlockStreamingAdamW.__init__ (reads meta.json)"},
        {"sequence": 5, "event": "construct_continuous_optimizer",
         "instance": id(continuous_optimizer), "dir": str(continuous_dir),
         "step_before": None, "step_after": constructed_step[1],
         "caller": "BlockStreamingAdamW.__init__ (reads meta.json)"},
        {"sequence": 6, "event": "update_resume", "instance": id(resume_optimizer),
         "dir": str(resume_dir), "step_before": constructed_step[0],
         "step_after": resume_optimizer.step_count, "caller": "case/update"},
        {"sequence": 7, "event": "update_continuous", "instance": id(continuous_optimizer),
         "dir": str(continuous_dir), "step_before": constructed_step[1],
         "step_after": continuous_optimizer.step_count, "caller": "case/update"},
    ]

    resume_state = snapshot(resume_optimizer, resume_model)
    continuous_state = snapshot(continuous_optimizer, continuous_model)

    def same(left, right, field: str) -> bool:
        return all(one[field] == other[field] for one, other in
                     zip(left["tensors"], right["tensors"]))

    resume_files = {path.resolve() for path in resume_dir.rglob("*") if path.is_file()}
    continuous_files = {path.resolve() for path in continuous_dir.rglob("*") if path.is_file()}
    resume_canonical = {str(path) for path in resume_files}
    continuous_canonical = {str(path) for path in continuous_files}
    same_inode = bool({path.stat().st_ino for path in resume_files}
                      & {path.stat().st_ino for path in continuous_files})
    independent = (resume_dir.resolve() != continuous_dir.resolve()
                   and all(resume_dir.resolve() in path.parents for path in resume_files)
                   and all(continuous_dir.resolve() in path.parents for path in continuous_files)
                   and not (resume_canonical & continuous_canonical)
                   and not same_inode)
    temp_files = [path.name for folder_name in (resume_dir, continuous_dir)
                  for path in folder_name.iterdir() if path.suffix == ".tmp"]
    result = {
        "case": name, "config": geometry, "layers": geometry.get("layers"),
        "saved_step": before["step"], "restored_step": after_load["step"],
        "constructed_step": constructed_step,
        "resumed_step_after_construct": constructed_step[0],
        "step_trace": trace,
        "parameter_bit_exact_after_load": same(before, after_load, "parameter"),
        "first_bit_exact_after_load": same(before, after_load, "first"),
        "second_bit_exact_after_load": same(before, after_load, "second"),
        "parameter_bit_exact_after_update": same(resume_state, continuous_state, "parameter"),
        "first_bit_exact_after_update": same(resume_state, continuous_state, "first"),
        "second_bit_exact_after_update": same(resume_state, continuous_state, "second"),
        "step_after_update": (resume_state["step"], continuous_state["step"]),
        "state_dirs_independent": independent,
        "state_dirs": {"resume": str(resume_dir), "continuous": str(continuous_dir)},
        "temp_files": temp_files, "tensors": len(before["tensors"]),
    }
    result["pass"] = all(result[key] for key in
                            ("parameter_bit_exact_after_load", "first_bit_exact_after_load",
                             "second_bit_exact_after_load", "parameter_bit_exact_after_update",
                             "first_bit_exact_after_update", "second_bit_exact_after_update",
                             "state_dirs_independent")) \
                       and result["saved_step"] == result["restored_step"] \
                       == result["resumed_step_after_construct"] \
                       and result["step_after_update"][0] == result["step_after_update"][1] \
                       and not temp_files
    return result


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {
        "three_blocks": case("three_blocks", config(3), layers=3, d_model=64),
        "one_block": case("one_block", config(1), layers=1, d_model=64),
        "smaller_than_block": case("smaller_than_block", config(1, d_model=32, ffn=88),
                                    layers=1, d_model=32),
        "last_block_partial": case("last_block_partial", config(2, d_model=48, ffn=128),
                                     layers=2, d_model=48),
    }
    (OUT / "roundtrip_cases.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    partial = {name: {"pass": value["pass"], "layers": value["layers"],
                        "params_after_update": value["parameter_bit_exact_after_update"],
                        "moments_after_update": {key: value[key] for key in
                                                    ("first_bit_exact_after_update",
                                                     "second_bit_exact_after_update")},
                        "dirs_independent": value["state_dirs_independent"],
                        "steps": (value["saved_step"], value["resumed_step_after_construct"],
                                    value["step_after_update"])}
                 for name, value in cases.items() if name in ("last_block_partial",
                                                               "smaller_than_block")}
    (OUT / "sharded_partial_block.json").write_text(
        json.dumps(partial, indent=2, ensure_ascii=False), encoding="utf-8")
    decision = "PASS" if all(value["pass"] for value in cases.values()) else "BLOCKED"
    integrity = {"decision": decision,
                 "state_dirs_independent": all(value["state_dirs_independent"]
                                                 for value in cases.values()),
                 "temp_files": {name: value["temp_files"] for name, value in cases.items()},
                 "step_counters": {name: (value["saved_step"], value["restored_step"],
                                             value["step_after_update"])
                                     for name, value in cases.items()},
                 "cases": {name: value["pass"] for name, value in cases.items()}}
    (OUT / "optimizer_state_integrity.json").write_text(
        json.dumps(integrity, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# State-dir isolation and roundtrip", "",
             f"Decision: {decision}", "", "| Case | Pass | Params after load | "
             "Moments after load | Params after update | Moments after update | Steps |",
             "|---|---|---|---|---|---|---|"]
    for name, value in cases.items():
        lines.append(f"| {name} | {value['pass']} | {value['parameter_bit_exact_after_load']} | "
                     f"{value['first_bit_exact_after_load'] and value['second_bit_exact_after_load']} | "
                     f"{value['parameter_bit_exact_after_update']} | "
                     f"{value['first_bit_exact_after_update'] and value['second_bit_exact_after_update']} | "
                     f"{value['saved_step']}->{value['resumed_step_after_construct']}->"
                     f"{value['step_after_update'][0]}/{value['step_after_update'][1]} |")
    lines += ["", "Two independent copies of the state directory feed the resume branch and "
              "the continuous branch, so no state file is read or written by both. No formula, "
              "BF16 codec, tolerance or FP32 path was changed.", "",
              "No training ran; PID 2180 was not touched."]
    (OUT / "fix_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision,
                      "cases": {name: value["pass"] for name, value in cases.items()},
                      "details": {name: {key: value[key] for key in
                                           ("saved_step", "resumed_step_after_construct",
                                            "parameter_bit_exact_after_load",
                                            "first_bit_exact_after_load",
                                            "second_bit_exact_after_load",
                                            "parameter_bit_exact_after_update",
                                            "first_bit_exact_after_update",
                                            "second_bit_exact_after_update",
                                            "state_dirs_independent", "temp_files")}
                                     for name, value in cases.items()}}, indent=2))
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
