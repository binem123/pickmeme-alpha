import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import bf16_validation as base  # noqa: E402

CASES = {
    "A_3block_N8_K4": (3, 8, 4),
    "B_3block_N32_K16": (3, 32, 16),
    "C_1block_N8_K4": (1, 8, 4),
    "D_partial_2block_N8_K4": (2, 8, 4),
}


def main() -> int:
    name = sys.argv[1]
    layers, steps, resume_at = CASES[name]
    initial_seed = torch.initial_seed()
    result = base.resume(steps, resume_at, layers)
    print(json.dumps({"case": name, "layers": layers, "steps": steps,
                      "resume_at": resume_at,
                      "torch_initial_seed_before_anything": initial_seed,
                      "passed": bool(result["passed"]),
                      "parameters_bit_equal": bool(result["parameters_bit_equal"]),
                      "step_count_equal": bool(result["step_count_equal"]),
                      "parameter_rel_l2": result["difference_vs_continuous"]["parameter_rel_l2"],
                      "process": "fresh interpreter, only this case ran"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
