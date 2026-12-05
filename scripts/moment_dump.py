import copy
import json
import sys
from pathlib import Path

REPO = Path(r"C:\pickmeme-alpha")
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import torch

from pickmeme import PickMemeLM  # noqa: E402
from pickmeme.memory_opt import BlockStreamingAdamW, bf16_parameters  # noqa: E402
from bf16_validation import InRAMAdamW, config_of, fresh, gradients  # noqa: E402

reference = PickMemeLM(config_of(1))
bf16_parameters(reference)
streamed = copy.deepcopy(reference)
reference_optimizer = InRAMAdamW(reference.parameters())
streamed_optimizer = BlockStreamingAdamW(streamed.parameters(), moment_dtype="bf16",
                                           state_dir=fresh())
streamed_optimizer.reset_state()
row = gradients(1, 1)[0]
for model in (reference, streamed):
    for position, (parameter, grad) in enumerate(zip(model.parameters(), row)):
        parameter.grad = grad.to(parameter.dtype).clone()
reference_optimizer.step()
streamed_optimizer.step()

print("streamed parameters", len(streamed_optimizer.parameters),
      "reference parameters", len(reference_optimizer.parameters))
for index, (left, right) in enumerate(zip(reference.parameters(), streamed.parameters())):
    first_ram, second_ram = reference_optimizer.moments_at(index, tuple(left.shape))
    first_ref, second_ref = streamed_optimizer.moments_at(index, tuple(left.shape))
    print(json.dumps({
        "index": index, "shape": list(left.shape),
        "ref_first_max": round(float(first_ram.abs().max()), 8),
        "str_first_max": round(float(first_ref.abs().max()), 8),
        "first_max_abs_error": round(float((first_ref - first_ram).abs().max()), 8),
        "ref_second_max": round(float(second_ram.abs().max()), 8),
        "str_second_max": round(float(second_ref.abs().max()), 8),
        "second_max_abs_error": round(float((second_ref - second_ram).abs().max()), 8),
        "step_string": streamed_optimizer.step_count,
        "step_reference": reference_optimizer.step_count,
    }, ensure_ascii=False))
print("state", streamed_optimizer.state_description())
