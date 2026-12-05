import json
import sys
import time
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from pickmeme import ARCH_1B, Block  # noqa: E402
from pickmeme.memory_opt import BlockRecompute, bf16_parameters  # noqa: E402
from pickmeme.model import RotaryCache, causal_mask, RMSNorm  # noqa: E402

OUT = REPO / "artifacts" / "chunked_1b_memory_test"


def make(*shape) -> torch.Tensor:
    return torch.empty(*shape, dtype=torch.float32).normal_(0.0, 0.02).to(torch.bfloat16)


def inputs(seq: int):
    cache = RotaryCache(ARCH_1B.head_dim, seq, ARCH_1B.rope_theta)
    cos, sin = cache.to("cpu", torch.bfloat16)
    return make(1, seq, ARCH_1B.d_model), cos, sin, causal_mask(seq, "cpu", torch.bfloat16)


def gone(model) -> None:
    for parameter in model.parameters():
        parameter.grad = None


def timed(function):
    clock = time.perf_counter()
    function()
    return round(time.perf_counter() - clock, 3)


def block_timing(seq: int) -> dict:
    torch.manual_seed(0)
    block = Block(ARCH_1B)
    bf16_parameters(block)
    hidden, cos, sin, mask = inputs(seq)
    entry = {"sequence": seq,
             "forward_only": timed(lambda: block(hidden, cos, sin, mask))}
    gone(block)
    def forward_backward():
        out = block(hidden, cos, sin, mask)
        out.float().square().mean().backward()
    entry["forward_backward"] = timed(forward_backward)
    gone(block)
    recompute = BlockRecompute(True)
    def recomputed():
        out = recompute.run(block, hidden, cos, sin, mask)
        out.float().square().mean().backward()
    entry["forward_backward_recompute"] = timed(recomputed)
    entry["flops_forward"] = 2 * 45_092_864 * seq
    entry["gflops_forward"] = round(entry["flops_forward"]
                                    / entry["forward_only"] / 1e9, 3)
    del block, hidden, cos, sin, mask
    return entry


def attention_timing(seq: int) -> dict:
    torch.manual_seed(0)
    attention = Block(ARCH_1B).attn
    bf16_parameters(attention)
    hidden, cos, sin, mask = inputs(seq)
    entry = {"sequence": seq, "forward_only": timed(
        lambda: attention(hidden, cos, sin, mask))}
    gone(attention)
    def forward_backward():
        out = attention(hidden, cos, sin, mask)
        out.float().square().mean().backward()
    entry["forward_backward"] = timed(forward_backward)
    del attention, hidden, cos, sin, mask
    return entry


def ffn_timing(seq: int) -> dict:
    torch.manual_seed(0)
    ffn = Block(ARCH_1B).ffn
    bf16_parameters(ffn)
    hidden, _, _, _ = inputs(seq)
    entry = {"sequence": seq, "forward_only": timed(lambda: ffn(hidden))}
    gone(ffn)
    def forward_backward():
        out = ffn(hidden)
        out.float().square().mean().backward()
    entry["forward_backward"] = timed(forward_backward)
    del ffn, hidden
    return entry


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"measured": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "threads": torch.get_num_threads(), "dtype": "bfloat16", "batch": 1}
    for name, function, args in (("attention", attention_timing, (128,)),
                                 ("ffn", ffn_timing, (128,)),
                                 ("block_64", block_timing, (64,)),
                                 ("block_128", block_timing, (128,)),
                                 ("block_256", block_timing, (256,))):
        try:
            report[name] = function(*args)
        except Exception as error:  # noqa: BLE001
            report[name] = {"error": repr(error)[:500]}
        print(json.dumps({name: "done" if "error" not in report[name] else "error"}),
              flush=True)
    (OUT / "block_timing_breakdown.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
