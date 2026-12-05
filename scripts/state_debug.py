import copy
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import numpy as np
import torch

from pickmeme import ARCH_SMOKE, PickMemeLM  # noqa: E402
from pickmeme.memory_opt import (BlockStreamingAdamW, bf16_parameters, decode_bf16,  # noqa: E402
                                  encode_bf16, load_sharded, save_sharded)
from bf16_validation import fresh  # noqa: E402

OUT = REPO / "artifacts" / "bf16_optimizer_state_debug"


def config(layers=2):
    return ARCH_SMOKE.with_overrides(vocab_size=512, d_model=64, n_layers=layers, n_heads=4,
                                       n_kv_heads=2, ffn_hidden=176, max_seq_len=32)


def digest(tensor) -> str:
    if isinstance(tensor, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest()[:16]
    return hashlib.sha256(tensor.detach().cpu().float().numpy().tobytes()).hexdigest()[:16]


def snapshot(optimizer, model, label: str) -> list[dict]:
    rows = []
    for index, parameter in enumerate(model.parameters()):
        first, second = optimizer.moments_at(index, tuple(parameter.shape))
        rows.append({"label": label, "index": index, "shape": list(parameter.shape),
                      "dtype": str(parameter.dtype), "numel": parameter.numel(),
                      "parameter": digest(parameter), "first": digest(first),
                      "second": digest(second), "step": optimizer.step_count,
                      "block": index})
    return rows


def raw_files(optimizer) -> list[dict]:
    rows = []
    for index, shape in enumerate(optimizer.shapes):
        first = decode_bf16(np.fromfile(optimizer.m_paths[index], dtype=np.uint16))
        second = decode_bf16(np.fromfile(optimizer.v_paths[index], dtype=np.uint16))
        rows.append({"label": "B", "index": index, "shape": list(shape),
                      "first": digest(first), "second": digest(second),
                      "first_bytes": optimizer.m_paths[index].stat().st_size,
                      "second_bytes": optimizer.v_paths[index].stat().st_size})
    return rows


def update(model, optimizer, seed: int = 11) -> None:
    torch.manual_seed(seed)
    source = PickMemeLM(config())
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 512, (2, 16), generator=generator)
    source.zero_grad(set_to_none=True)
    _, loss = source(ids, ids.clone(), torch.ones(2, 16, dtype=torch.long))
    loss.backward()
    for parameter, grad in zip(model.parameters(), [p.grad for p in source.parameters()]):
        parameter.grad = None if grad is None else grad.to(parameter.dtype).clone()
    optimizer.step()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    model = PickMemeLM(config())
    bf16_parameters(model)
    folder = fresh()
    optimizer = BlockStreamingAdamW(model.parameters(), moment_dtype="bf16", state_dir=folder)
    optimizer.reset_state()
    update(model, optimizer)
    update(model, optimizer, seed=12)

    a = snapshot(optimizer, model, "A")
    saved = save_sharded(model, folder / "model", config().to_dict())
    b = raw_files(optimizer)

    new_model = PickMemeLM(config())
    bf16_parameters(new_model)
    load_sharded(new_model, folder / "model")
    new_optimizer = BlockStreamingAdamW(new_model.parameters(), moment_dtype="bf16",
                                           state_dir=folder)
    c = snapshot(new_optimizer, new_model, "C")

    def first_difference(left, right, fields) -> dict | None:
        for one, other in zip(left, right):
            for field in fields:
                if one[field] != other[field]:
                    return {"index": one["index"], "field": field,
                            "before": one[field], "after": other[field],
                            "shape": one.get("shape")}
        return None

    a_vs_b = first_difference(a, b, ("first", "second"))
    b_vs_c = first_difference(b, c, ("first", "second"))
    a_vs_c = first_difference(a, c, ("parameter", "first", "second"))

    update(model, optimizer, seed=13)
    update(new_model, new_optimizer, seed=13)
    d = snapshot(new_optimizer, new_model, "D")
    a_after = snapshot(optimizer, model, "D-continuous")
    c_vs_d = first_difference(c, d, ("first", "second"))
    d_vs_continuous = first_difference(d, a_after, ("parameter", "first", "second"))

    report = {"steps": 3, "layers": 2, "tensors": len(a),
              "state_dir": str(folder), "saved": saved,
              "digest_state_dir_before": digest(np.array([1.0], dtype=np.float32)),
              "A_vs_B": a_vs_b, "B_vs_C": b_vs_c, "A_vs_C": a_vs_c,
              "C_vs_D": c_vs_d, "D_vs_continuous": d_vs_continuous,
              "step_count": {"A": a[0]["step"], "C": c[0]["step"], "D": d[0]["step"],
                               "continuous": a_after[0]["step"]},
              "first_divergence": a_vs_b or b_vs_c or a_vs_c or c_vs_d or d_vs_continuous,
              "rows": {"A": a, "B": b, "C": c, "D": d, "continuous": a_after},
              "note": "all three models and the optimiser are bf16; A is before save, B is read "
                      "straight from the files, C is after load into a new optimiser, D is after "
                      "one more update on both"}
    (OUT / "state_trace.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "first_divergence.json").write_text(
        json.dumps({"A_vs_B": a_vs_b, "B_vs_C": b_vs_c, "A_vs_C": a_vs_c,
                      "C_vs_D": c_vs_d, "D_vs_continuous": d_vs_continuous,
                      "first": report["first_divergence"]}, indent=2), encoding="utf-8")
    (OUT / "block_mapping.json").write_text(
        json.dumps([{"index": row["index"], "block": row["block"], "shape": row["shape"],
                       "numel": row["numel"],
                       "file_bytes": (b[index]["first_bytes"], b[index]["second_bytes"])}
                      for index, row in enumerate(a)], indent=2), encoding="utf-8")
    print(json.dumps({"A_vs_B": a_vs_b, "B_vs_C": b_vs_c, "A_vs_C": a_vs_c,
                      "C_vs_D": c_vs_d, "D_vs_continuous": d_vs_continuous,
                      "steps": report["step_count"], "saved": saved}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
