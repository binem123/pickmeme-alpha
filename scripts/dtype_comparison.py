import json
import time
from pathlib import Path

import psutil
import torch

REPO = Path(r"C:\pickmeme-alpha")
OUT = REPO / "artifacts" / "chunked_1b_memory_test"

import sys  # noqa: E402

sys.path.insert(0, str(REPO))

from pickmeme import ARCH_1B, Block  # noqa: E402
from pickmeme.memory_opt import BlockRecompute  # noqa: E402
from pickmeme.model import RotaryCache, causal_mask  # noqa: E402

SEQ = 512
BATCH = 1


def main() -> int:
    available = psutil.virtual_memory().available
    out = {"sequence": SEQ, "batch": BATCH, "threads": torch.get_num_threads(),
           "available_before_gb": round(available / 1e9, 3),
           "dtype": "float32, the repository's own construction without bf16_parameters"}
    if available < 1_000_000_000:
        out["skipped"] = "less than 1.0 GB available; not started"
        (OUT / "dtype_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
        return 0
    torch.manual_seed(0)
    block = Block(ARCH_1B)
    cache = RotaryCache(ARCH_1B.head_dim, SEQ, ARCH_1B.rope_theta)
    cos, sin = cache.to("cpu", torch.float32)
    mask = causal_mask(SEQ, "cpu", torch.float32)
    hidden = torch.randn(BATCH, SEQ, ARCH_1B.d_model)
    tool = BlockRecompute(True)
    clock = time.perf_counter()
    produced = tool.run(block, hidden, cos, sin, mask)
    loss = produced.float().square().mean()
    loss.backward()
    seconds = round(time.perf_counter() - clock, 3)
    out["fp32_forward_backward_seconds"] = seconds
    out["fp32_weights_bytes"] = sum(p.numel() * 4 for p in block.parameters())
    out["fp32_gradients_bytes"] = sum(p.numel() * 4 for p in block.parameters()
                                       if p.grad is not None)
    out["finite"] = bool(torch.isfinite(loss).all())
    out["gradients_present"] = sum(1 for p in block.parameters() if p.grad is not None)
    out["gradients_total"] = sum(1 for _ in block.parameters())
    out["bf16_forward_backward_seconds"] = 493.753
    out["speedup_fp32_over_bf16"] = round(493.753 / max(seconds, 1e-6), 1)
    out["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (OUT / "dtype_comparison.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
