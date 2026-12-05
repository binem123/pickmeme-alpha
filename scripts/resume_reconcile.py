import copy
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import torch

from pickmeme import PickMemeLM  # noqa: E402
from pickmeme.memory_opt import (BlockStreamingAdamW, bf16_parameters,  # noqa: E402
                                  save_sharded)
from bf16_validation import (InRAMAdamW, batches, config_of, fresh,  # noqa: E402
                               gradients)

OUT = REPO / "artifacts" / "bf16_resume_harness_reconciliation"


def digest(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def model_digest(model) -> list[str]:
    return [digest(p) for p in model.parameters()]


def moments_digest(optimizer, model) -> list[str]:
    out = []
    for index, parameter in enumerate(model.parameters()):
        first, second = optimizer.moments_at(index, tuple(parameter.shape))
        out.append(digest(first) + digest(second))
    return out


def branch(layers: int, steps: int, resume_at: int | None) -> dict:
    """The old harness, unchanged: reference InRAM optimiser plus the streamed one."""
    reference = PickMemeLM(config_of(layers))
    bf16_parameters(reference)
    streamed = copy.deepcopy(reference)
    reference_optimizer = InRAMAdamW(reference.parameters())
    folder = fresh()
    streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                               state_dir=folder)
    streamed_optimizer.reset_state()
    rows = gradients(steps, layers)
    track = []
    for index in range(steps):
        if resume_at is not None and index == resume_at:
            save_sharded(streamed, folder.parent / (folder.name + "-model"),
                           config_of(layers).to_dict())
            step_before = streamed_optimizer.step_count
            streamed_optimizer = BlockStreamingAdamW(streamed.parameters(),
                                                        moment_dtype="bf16",
                                                        state_dir=folder)
            assert streamed_optimizer.step_count == step_before
        for position, (parameter, grad) in enumerate(zip(streamed.parameters(), rows[index])):
            parameter.grad = None if grad is None else grad.to(parameter.dtype).clone()
        track.append({"global_step": index + 1, "phase": "before_update",
                       "model": model_digest(streamed),
                       "gradient": hashlib.sha256(b"".join(
                           g.float().numpy().tobytes() for g in rows[index]
                           if g is not None)).hexdigest()[:16],
                       "moments": moments_digest(streamed_optimizer, streamed),
                       "optimizer_instance": id(streamed_optimizer),
                       "dir": str(folder),
                       "step_counter": streamed_optimizer.step_count})
        streamed_optimizer.step()
        track.append({"global_step": index + 1, "phase": "after_update",
                       "model": model_digest(streamed),
                       "gradient": None,
                       "moments": moments_digest(streamed_optimizer, streamed),
                       "optimizer_instance": id(streamed_optimizer),
                       "dir": str(folder),
                       "step_counter": streamed_optimizer.step_count})
    return {"track": track, "final": model_digest(streamed), "dir": str(folder),
            "instance": id(streamed_optimizer)}


def compare(left: dict, right: dict) -> dict:
    def index(track: dict) -> dict:
        keyed = {}
        duplicates = []
        for event in track["track"]:
            key = (event["global_step"], event["phase"])
            if key in keyed:
                duplicates.append(key)
            keyed[key] = event
        return keyed, duplicates

    left_events, left_dupes = index(left)
    right_events, right_dupes = index(right)
    missing = sorted(set(left_events) ^ set(right_events))
    rows = []
    first = None
    for key in sorted(set(left_events) & set(right_events)):
        one, other = left_events[key], right_events[key]
        model_same = one["model"] == other["model"]
        moments_same = one["moments"] == other["moments"]
        row = {"global_step": key[0], "phase": key[1],
                "model_same": model_same, "gradient_same": one["gradient"] == other["gradient"],
                "moments_same": moments_same,
                "step_equal": one["step_counter"] == other["step_counter"],
                "dirs": (one["dir"], other["dir"]),
                "dirs_different": one["dir"] != other["dir"]}
        rows.append(row)
        if first is None and not (model_same and moments_same and row["step_equal"]):
            if not model_same:
                row["kind"] = "model_state_differs_before_or_after_update"
            elif not row["gradient_same"]:
                row["kind"] = "gradient_differs_before_update"
            else:
                row["kind"] = "update_differs_with_same_gradient"
            first = row
    return {"events": rows, "missing_or_extra_events": missing,
            "duplicate_events": {"left": left_dupes, "right": right_dupes},
            "first_divergence": first,
            "final_equal": left["final"] == right["final"]}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, layers in (("one_block", 1), ("partial", 2), ("three_blocks", 3)):
        continuous = branch(layers, 8, None)
        interrupted = branch(layers, 8, 4)
        result[name] = {"layers": layers,
                          "comparison": compare(continuous, interrupted),
                          "continuous_dir": continuous["dir"],
                          "interrupted_dir": interrupted["dir"],
                          "continuous_instance": continuous["instance"],
                          "interrupted_instance": interrupted["instance"]}
    (OUT / "resume_reconciliation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {"cases": {name: {"first_divergence": value["comparison"]["first_divergence"],
                                 "final_equal": value["comparison"]["final_equal"],
                                 "missing": value["comparison"]["missing_or_extra_events"],
                                 "duplicates": value["comparison"]["duplicate_events"]}
                          for name, value in result.items()}}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
