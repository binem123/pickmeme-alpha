import json
import time

import torch


def make(dtype, size):
    if dtype is torch.float32:
        return torch.randn(size, size)
    return torch.zeros(size, size, dtype=dtype) + 0.01


def rate(dtype, size=1024, repeats=3):
    left = make(dtype, size)
    right = make(dtype, size)
    torch.matmul(left, right)
    start = time.perf_counter()
    for _ in range(repeats):
        torch.matmul(left, right)
    seconds = (time.perf_counter() - start) / repeats
    return {"dtype": str(dtype), "size": size, "seconds": round(seconds, 5),
            "gflops": round(2 * size ** 3 / seconds / 1e9, 2)}


def main() -> int:
    rows = {"threads": torch.get_num_threads()}
    rows["fp32"] = rate(torch.float32)
    rows["bf16"] = rate(torch.bfloat16)
    rows["fp32_large"] = rate(torch.float32, size=2048, repeats=2)
    rows["bf16_large"] = rate(torch.bfloat16, size=2048, repeats=2)
    rows["ratio_bf16_over_fp32"] = round(rows["bf16"]["gflops"]
                                         / rows["fp32"]["gflops"], 3)
    print(json.dumps(rows, indent=2))
    with open(r"C:\pickmeme-alpha\artifacts\chunked_1b_memory_test\cpu_matmul_throughput.json",
              "w", encoding="utf-8") as handle:
        handle.write(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
