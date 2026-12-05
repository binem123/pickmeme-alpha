# PickMeme Alpha 1B

A 1-billion-parameter language model built end to end in this repository: its own architecture, its own
byte-level BPE tokenizer, its own data pipeline, training loop, checkpoint/resume and evaluation harness.
No third-party pretrained weights, no teacher model, no adapters, no distillation. It runs offline on
local hardware — no tunnel, no Colab, no hosted endpoint.

**Status: alpha / research build.** The machinery is implemented and measured; the model is not trained,
and nothing here claims capability. Every figure carries a label: `ACTUAL` (measured), `BLOCKED`
(the machine cannot run it), `NOT_BUILT` (no code yet), `NOT_TESTED` (no measurement yet).

| | |
|---|---|
| Architecture | `ACTUAL` — 1,036,077,056 parameters, counted from real tensors, zero difference to the closed form |
| Tokenizer | `ACTUAL` — byte-level BPE, 1,566 vocabulary, 1,302 merges, 4/4 exact round-trips |
| Training machinery | `ACTUAL` — init → forward → backward → optimizer step → checkpoint → resume → generate |
| 1B training run | `BLOCKED` — one optimizer step needs 17.11 GB; the reference machine has 8 GB and the trainer refuses |
| GGUF export | `NOT_BUILT` — no code writes a `.gguf` file |
| "1B beats 40B" | `NOT_TESTED` — a goal, not a result |

## Architecture (`preset("1b")`)

| | |
|---|---|
| Vocabulary, tied embedding | 65,536 |
| `d_model` | 2,048 |
| Layers | 20 |
| Heads / KV heads | 16 / 4, head dimension 128 |
| SwiGLU hidden | 5,632 |
| RoPE theta / RMSNorm eps | 1e5 / 1e-5 |
| Max sequence length | 4,096 |
| Parameters | 1,036,077,056 |

## Quickstart

```bash
git clone https://github.com/binem123/pickmeme-alpha.git
cd pickmeme-alpha
py -m pip install "torch>=2.2" "numpy>=1.24"

py scripts/verify.py --params      # count the 1B shape on the meta device
py scripts/verify.py --tokenizer   # train the tokenizer and round-trip it
py scripts/verify.py --smoke       # init/forward/backward/step/checkpoint/resume/generate
py scripts/verify.py --train --steps 6
py scripts/verify.py --eval --suite data/seed/eval_sample.jsonl
```

Exit codes: `0` passed, `1` failed, `2` refused because the machine cannot hold the run. Each command
writes its JSON report into `artifacts/`, so a PASS exists only where a measurement actually ran.

## The one real constraint

Training the 1B shape needs 17.11 GB per optimizer step (4.14 weights + 4.14 gradients + 8.29 Adam +
0.54 activations). `--train --preset 1b` measures available RAM, prints both numbers and exits with
code 2 instead of starting a run it cannot finish. The `smoke` preset (256 wide, 4 layers, 4,000,000
parameters) proves every code path without that memory. A trained 1B requires a host with 24 GB of RAM
or more, or the streamed/chunked store-on-disk path.

## Where it lives

GitHub is the only distribution path: clone the repository, and the code is what you get. Weights,
checkpoints and evidence reports are never committed — rerun the commands above to regenerate them.

The licence is undecided, so no licence file exists yet. This is experimental work published so the
measurements can be checked; it is not a production model or a hosted service.
