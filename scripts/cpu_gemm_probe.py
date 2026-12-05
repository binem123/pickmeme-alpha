import json
import time

import torch

OUT = r"C:\pickmeme-alpha\artifacts\chunked_1b_memory_test\cpu_matmul_throughput.json"


def make(dtype, size):
    if dtype is torch.float32:
        return torch.randn(size, size)
    return torch.zeros(size, size, dtype=dtype) + 0.01


def rate(dtype, size, repeats):
    left = make(dtype, size)
    right = make(dtype, size)
    torch.matmul(left, right)
    start = time.perf_counter()
    for _ in range(repeats):
        torch.matmul(left, right)
    seconds = (time.perf_counter() - start) / repeats
    return {"dtype": str(dtype), "size": size, "seconds": round(seconds, 5),
            "gflops": round(2 * size ** 3 / seconds / 1e9, 3)}


def main() -> int:
    rows = {"threads": torch.get_num_threads(), "torch": torch.__version__,
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "square contiguous gemm, one process alone on the machine"}
    rows["fp32_512"] = rate(torch.float32, 512, 5)
    rows["bf16_512"] = rate(torch.bfloat16, 512, 2)
    rows["fp32_1024"] = rate(torch.float32, 1024, 3)
    rows["bf16_1024"] = rate(torch.bfloat16, 1024, 1)
    rows["ratio_bf16_over_fp32_1024"] = round(rows["bf16_1024"]["gflops"]
                                              / rows["fp32_1024"]["gflops"], 4)
    print(json.dumps(rows, indent=2))
    with open(OUT, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
