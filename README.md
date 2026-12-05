# PickMeme Alpha 1B

A 1-billion-parameter language model built end to end inside this repository: architecture, byte-level BPE
tokenizer, data pipeline, training loop, checkpoint/resume and evaluation harness. No third-party
pretrained weights, no teacher model, no adapters, no distillation.

**Status: alpha / research build.** The machinery is implemented, measured and reproducible. The model is
not trained, and this document makes no capability claim about it.

Every number below was measured on the reference machine (Windows, 8 GB RAM, Python 3.14.7) and carries a
label:

| Label | Meaning |
|---|---|
| `ACTUAL` | Measured by running code in this repository |
| `ESTIMATED` | Calculated from the configuration, not measured |
| `BLOCKED` | Implemented, but the machine cannot run it |
| `NOT_BUILT` | No code exists yet |
| `NOT_TESTED` | No measurement exists yet |

## 1. At a glance

| Component | State | Evidence |
|---|---|---|
| 1B architecture | `ACTUAL` | 1,036,077,056 parameters counted from real tensors on the meta device; agrees with the closed form, difference 0 |
| Byte-level BPE tokenizer | `ACTUAL` | 1,566 vocab / 1,302 merges from 61,124 characters of in-repo corpus; 4/4 exact round-trips |
| Full training machinery | `ACTUAL` | init → forward → backward → optimizer step → checkpoint → resume → generate, on the `smoke` preset |
| 1B training run | `BLOCKED` | One optimizer step needs 17.11 GB; the reference machine has 8 GB, and the trainer refuses to start |
| Complete 1B weight set | `ACTUAL` (partial) | 182 BF16 tensors, 2,072,154,112 bytes, from synthetic sequence-128 runs; no clean start on approved Phase 2.1 data |
| GGUF exporter | `NOT_BUILT` | No code in this repository writes a `.gguf` file |
| "1B beats 40B" | `NOT_TESTED` | No comparison has been run; see section 8 |
| Model capability | — | Randomly initialised. Current eval scores are chance readings, not capability |

## 2. Quickstart

```bash
# 1. Get the code (GitHub is the only distribution path: no tunnel, no Colab, no endpoint)
git clone https://github.com/binem123/pickmeme-alpha.git
cd pickmeme-alpha

# 2. Dependencies (see pyproject.toml; psutil is optional and only serves the memory gate)
py -m pip install "torch>=2.2" "numpy>=1.24"

# 3. Every proof this build can make, one command each
py scripts/verify.py --params      # count the 1B shape on the meta device, nothing allocated
py scripts/verify.py --memory      # RAM needed for one 1B step against RAM available; exit 2 if short
py scripts/verify.py --tokenizer   # train the tokenizer from this repo's corpus and round-trip it
py scripts/verify.py --smoke       # init/forward/backward/step/checkpoint/resume/generate
py scripts/verify.py --train --steps 6
py scripts/verify.py --eval --suite data/seed/eval_sample.jsonl
```

Read-only shard integrity check and the Phase 2.2 training route (`--seq-len` must equal the approved 192):

```bash
py scripts/verify.py --verify-phase22-shards artifacts/phase2_2_tokenization_pipeline/run_1
py scripts/verify.py --train --phase22-shards artifacts/phase2_2_tokenization_pipeline/run_1 --seq-len 192 --steps 1
```

Exit codes: `0` passed, `1` failed measurement, `2` refused because the machine cannot hold the run. Each
command writes a JSON report into `artifacts/`; a PASS exists only where a real measurement ran.

On Linux or macOS, use `python` in place of `py`.

## 3. Architecture (`preset("1b")`)

| Parameter | Value |
|---|---|
| Vocabulary (tied embedding) | 65,536 |
| `d_model` | 2,048 |
| Layers | 20 |
| Attention heads / KV heads | 16 / 4 (grouped-query, 4:1) |
| Head dimension | 128 |
| SwiGLU hidden | 5,632 |
| RoPE theta | 1e5 |
| Normalisation | RMSNorm, eps 1e-5 |
| Max sequence length | 4,096 |
| Init std | 0.02 |
| Special tokens | pad 0, bos 1, eos 2 |

Parameter accounting (`artifacts/param_report.json`, `ACTUAL`):

```
embeddings        134,217,728
20 x block         901,857,280   (one block: 45,092,864)
final RMSNorm            2,048
------------------------------
total            1,036,077,056
```

The count is taken from real tensors, compared with the closed form, and rejected by the script if the two
disagree or if the total leaves the range 0.95e9–1.10e9.

## 4. Memory: the honest constraint

| Item | Value |
|---|---|
| Weights, fp32 | 4.14 GB |
| Gradients | 4.14 GB |
| Adam state | 8.29 GB |
| Activations | 0.54 GB |
| One optimizer step | **17.11 GB** |
| RAM on this machine | 8 GB |

`ACTUAL`: `py scripts/verify.py --train --preset 1b` measures available RAM, prints both numbers and
exits with code 2 instead of starting a run it cannot finish. Training 1B here requires either a host with
at least 24 GB of RAM, or the approved streamed/chunked path that reads weights, moments and activations
from a store on disk (`pickmeme/streaming.py`, `pickmeme/memory_opt.py`,
`artifacts/chunked_1b_memory_test/`).

The `smoke` preset (256 wide, 4 layers, 4,000,000 parameters) exists to prove every code path is correct
without needing the memory of the 1B shape.

## 5. Tokenizer

Byte-level BPE, trained only on this repository's own material: `README.md`, `pickmeme/*.py`,
`scripts/*.py`, the seed JSONL files and repeated round-trip samples.

| Item | Value |
|---|---|
| Characters in corpus at train time | 61,124 |
| Vocabulary reached | 1,566 |
| Merges | 1,302 |
| Requested vocabulary | 65,536 |
| Round-trip | 4/4 exact (Vietnamese, English, Python, JSON tool call) |

`ACTUAL`, and `target_reached: false`: the corpus stops supporting merges long before 65,536, so most of
the embedding matrix is unused until a larger corpus exists. That is exactly why GGUF export is not built
— a GGUF file writes the vocabulary its tokenizer defines.

## 6. Training pipeline, verified end to end

The `smoke` run (`ACTUAL`, `artifacts/smoke_report.json`) proves that every step of the loop works:

| Measurement | Value |
|---|---|
| Model parameters | 4,000,000 |
| Forward loss | 6.4345, finite |
| Logits shape | `[1, 128, 4096]` |
| Gradient tensors / all finite | 38 / yes |
| Max gradient norm | 15.6261 |
| Steps / tokens seen / wall time | 6 / 1,110 / 40.2 s |
| Best dev loss | 4.7707 |
| Checkpoint written | 45.8 MB |
| Resume | restored step 6, tokens 1,110, then step 7 |

What this does **not** say: the model is randomly initialised, the generated sample is empty, and the
dev loss is a reading of untrained weights. This is machinery evidence, not a model result.

## 7. Checkpoints and resume

- For the 1B path, use `StreamedTrainer.save_checkpoint` / `from_full_checkpoint`
  (`pickmeme/streaming.py`, `pickmeme/portable_checkpoint.py`). It writes weights, optimizer moments and
  metadata for the same step, atomically, with an index file, and restores from that folder alone.
- Do not use `BlockStreamedModel.save()` / `resume()` for 1B: it copies weights and metadata only, holds no
  moments, and `resume()` compares counters rather than restoring bytes from a standalone checkpoint.
- Never pair a store written at one step with a manifest written at another.
- Current state: no clean start point (weights and moments at the same step) exists on approved Phase 2.1
  data. Full audit: `artifacts/phase2_4_first_training_pilot/model_checkpoint_audit.md`.

## 8. Evaluation and the publication rule

The target "1B beats 40B" is a **goal, not a result**. This repository treats it as a falsifiable claim
with a fixed publication rule, and applies all five conditions or writes `NOT_TESTED`:

1. A result file exists in `artifacts/`, produced by a command that can be rerun.
2. Same suite, same prompts, same seed, greedy decoding (`temperature=0`), same number of generated tokens.
3. The compared model is named exactly, with quantisation and file size, and runs on the same machine and
   runtime.
4. Absolute metrics are reported with confidence intervals; small suites state `n`.
5. Any missing item above means `NOT_TESTED` — never "beats".

Condition 1 is not met today: there is no GGUF file and no 1B checkpoint trained on approved data. The
whole section is `NOT_TESTED`.

## 9. Phase 2.4 first-training pilot

**Decision: `BLOCKED` pending approval.** No production smoke test, optimizer update, new checkpoint or
resume test was run; no earlier blocked artifact or Phase 6/7 checkpoint was overwritten.

- Target: 4,381 training records at sequence length 192; Phase 2.1 approved data and Phase 2.2 run-1 shards
  remain integrity-verified.
- Eight complete 182-tensor BF16 weight sets (2,072,154,112 bytes each) were audited. None is a clean
  persisted 1B initialisation, and several are not paired with matching live optimizer state.
- No Phase 2.4 hyperparameters are approved. Proposed defaults and their limitations are in
  `training_config_audit.md`; approval is required before any optimizer step.
- Resource snapshots recorded CPU 98.1% and 3.74 GB available RAM with no PickMeme training process
  detected; CPU readings differ by sampler and are monitored, not an automatic block.
- Full set: `artifacts/phase2_4_first_training_pilot/` (preflight, audits, risk register, SHA-256 manifest,
  final report).

## 10. Reproducibility and integrity

- Seeds are fixed on every run: data split with seed 0 (95/5 train/dev), smoke split with `dev_share` 0.3.
- Integrity is checked by SHA-256 manifest rather than trust: Phase 2.2 verified 46/46 shards, 70/70
  artifacts and 5/5 approved split entries; Phase 2.3R verified 19/19 artifacts and 7/7 source files;
  Phase 2.4 preflight passed.
- Every run writes JSON/MD evidence into `artifacts/`; no document claims PASS without a measurement.
- `artifacts/` is gitignored (about 35 GB of local stores, reports and checkpoints). Evidence is
  reproducible, not shipped: rerun the command on your own machine to regenerate it.
- Rules of the repository: do not hand-edit a checkpoint, do not edit an approved shard, do not change
  optimizer mathematics without a change manifest. Each phase carries its own report and rollback
  (`artifacts/phase2_3_remediation/ROLLBACK.md`).

## 11. Distribution: GitHub only, no tunnels

This repository has no tunnel (`cloudflared`, `ngrok`, `localtunnel`), no Colab notebook, no HTTP server
and no API key. There is no "open a tunnel and paste the URL into the group" step, so there is no dead link
and no reset in the middle of a session. To share: clone the repository or attach a release. To compare
models: run locally and export a JSON report from `artifacts/`.

## 12. Repository layout

```
pickmeme/    model, tokenizer, data, eval, training loop, streaming, sharded data,
             portable checkpoints, memory optimisation
scripts/     verify.py and one measurement script per phase
tests/       regression tests and Phase 2.3R remediation tests (unittest)
data/seed/   seed SFT/eval samples and tokenizer seed text
tokenizer/   pickmeme-bpe.json
artifacts/   generated evidence, gitignored
runs/        local training output, gitignored
```

Tests:

```bash
py -m unittest discover -s tests -v
```

The suite pins the four historical bugs (missing causal shift in the loss, the assistant marker being a
label, out-of-vocabulary logits being able to win, missing BOS) and the Phase 2.3R shard-ingestion and
portable-checkpoint paths.

## 13. Data and licensing

`data/seed/` is seed/synthetic material, not a product corpus: `sft_sample.jsonl` (1,656 bytes),
`eval_sample.jsonl` (2,999 bytes), `tokenizer_seed.txt` (63,254 bytes). Provenance, licence audit and
leakage report: `artifacts/phase2_1_dataset_provenance/` (generated locally).

No licence file has been added yet; the licence is undecided. Weights, checkpoints and logs are never
committed (`.bin`, `.pt`, `.gguf`, `*.log` are ignored).

## 14. What does not exist yet

1. A tokenizer corpus large enough to reach a real vocabulary (at least 65,536).
2. A clean 1B checkpoint on approved Phase 2.1 data, weights and moments at the same step.
3. A GGUF exporter: read the store manifest, write architecture metadata (head counts, RoPE theta, tied
   embedding, vocabulary from the tokenizer) and 182 BF16 tensors. Planned, not coded.
4. An evaluation of a trained model, and only then the publication rule of section 8.
5. A host with 24 GB of RAM or more, or an approved chunked/streamed training path for 1B.

Order matters: (1) unblocks (3), (2) and (5) unblock (4), and (4) is the only path to any "beats" claim.

## 15. Scope

This is experimental work on a small budget, published so the measurements can be checked. It is not a
production model, not a hosted service and not a recommendation. Read the labels, rerun the commands, and
treat any sentence without a label as a defect.
