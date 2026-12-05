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
from bf16_validation import (InRAMAdamW, batches, config_of, fresh, gradients)  # noqa: E402

OUT = REPO / "artifacts" / "bf16_small_model_resume_debug"


def digest(tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def snapshot(model) -> list[str]:
    return [digest(p) for p in model.parameters()]


def first_difference(left, right) -> dict | None:
    for index, (one, other) in enumerate(zip(left, right)):
        if one != other:
            return {"index": index, "continuous": one, "resumed": other}
    return None


def branch(layers: int, steps: int, resume_at: int | None) -> dict:
    torch.manual_seed(11)
    model = PickMemeLM(config_of(layers))
    bf16_parameters(model)
    optimizer = BlockStreamingAdamW(model.parameters(), moment_dtype="bf16", state_dir=fresh())
    optimizer.reset_state()
    folder = optimizer.dir
    rows = gradients(steps, layers)
    track = []
    for index in range(steps):
        if resume_at is not None and index == resume_at:
            saved = save_sharded(model, folder.parent / (folder.name + "-model"),
                                   config_of(layers).to_dict())
            track.append({"event": "before_new_optimizer", "step": index,
                            "snapshot": snapshot(model), "dir": str(folder),
                            "saved_files": saved["files"]})
            optimizer = BlockStreamingAdamW(model.parameters(), moment_dtype="bf16",
                                                state_dir=folder)
            track.append({"event": "after_new_optimizer", "step": index,
                            "snapshot": snapshot(model), "dir": str(folder),
                            "optimizer_step": optimizer.step_count})
        for position, (parameter, grad) in enumerate(zip(model.parameters(), rows[index])):
            parameter.grad = None if grad is None else grad.to(parameter.dtype).clone()
        optimizer.step()
        track.append({"event": "after_update", "step": index + 1, "snapshot": snapshot(model),
                        "optimizer_step": optimizer.step_count})
    return {"track": track, "final": snapshot(model), "dir": str(folder)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, layers, resume_at in (("one_block", 1, 4), ("partial", 2, 4),
                                       ("three_blocks", 3, 4)):
        continuous = branch(layers, 8, None)
        interrupted = branch(layers, 8, resume_at)
        divergence = first_difference(continuous["final"], interrupted["final"])
        by_event = {}
        for left, right in zip(continuous["track"], interrupted["track"]):
            by_event[left["event"] + ":" + str(left["step"])] = first_difference(
                left["snapshot"], right["snapshot"])
        result[name] = {"layers": layers, "final_divergence": divergence,
                          "events": by_event,
                          "continuous_dir": continuous["dir"],
                          "interrupted_dir": interrupted["dir"],
                          "saved_at": next((row["saved_files"] for row in interrupted["track"]
                                               if row["event"] == "before_new_optimizer"), None)}
    (OUT / "model_state_trace.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
