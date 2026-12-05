# PickMeme Alpha 1B — bản ổn định

Transformer 1B viết hoàn toàn trong repo này: kiến trúc, tokenizer byte-level BPE, pipeline dữ liệu,
vòng train/checkpoint/resume và thang đo eval. Không Qwen, không DeepSeek, không teacher, không
adapter, không trọng số pretrained của bên thứ ba.

**Ổn định** ở đây nghĩa là: chạy offline trên máy local, không tunnel, không Colab, không endpoint
công khai có thể bị reset giữa phiên; mọi con số là số đo trên chính máy này và đều có nhãn nguồn.

Nhãn dùng trong tài liệu: **ACTUAL** (đã đo) · **ESTIMATED** (ước lượng) · **BLOCKED** (chặn bởi
tài nguyên) · **NOT_BUILT** (chưa có code) · **NOT_TESTED** (chưa kiểm).

## 0. Lấy code (không tunnel)

```bash
git clone https://github.com/binem123/pickmeme-alpha.git
cd pickmeme-alpha
```

Bản ổn định chỉ nằm trên git: không tunnel URL, không notebook Colab, không endpoint công khai bị
reset giữa phiên. `artifacts/`, checkpoint và trọng số không nằm trong git (xem `.gitignore`);
chạy lại các lệnh ở mục 6 trên máy mình để sinh lại, rồi đối chiếu SHA-256 manifest.

## 1. Trạng thái

| Hạng mục | Nhãn | Thực tế |
|---|---|---|
| Kiến trúc 1B | ACTUAL | 1.036.077.056 tham số, đếm từ tensor thật trên meta device, khớp công thức, difference 0 |
| Tokenizer byte-level BPE | ACTUAL | 1.566 vocab, 1.302 merges, corpus 61.124 ký tự, round-trip 4/4 đúng |
| Init → forward → backward → 1 optimizer step → checkpoint → resume → generate | ACTUAL | chạy được trên preset `smoke` (d_model 256, 4 layer) |
| Train 1B thật | BLOCKED | 1 optimizer step cần 17,11 GB; máy này 8 GB RAM, `--train --preset 1b` tự từ chối |
| Trọng số 1B đủ bộ | ACTUAL (một phần) | 182 tensor BF16 = 2.072.154.112 bytes, từ các run synthetic seq-128; chưa có điểm khởi đầu sạch trên dữ liệu Phase 2.1 |
| Exporter GGUF | NOT_BUILT | chưa có script nào trong repo ghi file `.gguf` |
| Đo "1B đánh bại 40B" | NOT_TESTED | chưa có phép đo nào; repo không công bố |
| Năng lực model | — | model khởi tạo ngẫu nhiên; điểm eval hiện tại là đọc mức ngẫu nhiên, không phải năng lực |

## 2. Mục tiêu "1B đánh bại 40B"

Đây là **mục tiêu**, không phải kết quả. Luật công bố của repo:

1. Chỉ ghi "đánh bại" khi có file kết quả trong `artifacts/` và lệnh tái lập được.
2. Cùng suite, cùng prompt, cùng seed, greedy decode (`temperature=0`), cùng số token sinh ra.
3. Model so sánh phải ghi rõ tên, quant và kích thước file; chạy cùng máy, cùng runtime.
4. Báo metric tuyệt đối và khoảng tin cậy; suite nhỏ thì ghi rõ `n`.
5. Thiếu bất kỳ mục nào trên → ghi `NOT_TESTED`, không ghi "đánh bại".

Hiện tại bước 1 chưa có: chưa có file GGUF, chưa có checkpoint 1B train trên dữ liệu được duyệt.
Toàn bộ mục này là `NOT_TESTED`.

## 3. Kiến trúc

| Tham số | Giá trị |
|---|---|
| vocab (tied embedding) | 65.536 |
| d_model | 2.048 |
| layer | 20 |
| head / kv head | 16 / 4 |
| head_dim | 128 |
| SwiGLU hidden | 5.632 |
| RoPE theta | 1e5 |
| Norm | RMSNorm, eps 1e-5 |
| max_seq | 4.096 |
| init std | 0,02 |
| specials | pad 0, bos 1, eos 2 |
| một block | 45.092.864 |
| embeddings | 134.217.728 |
| tổng | 1.036.077.056 |

Nguồn: `artifacts/param_report.json`. Trọng số định dạng stream-store: 182 tensor BF16,
2.072.154.112 bytes (≈ 2,07 GB).

## 4. Tokenizer

Train từ corpus trong repo (README, `docs/*.md`, `pickmeme/*.py`, `scripts/*.py`, seed jsonl):
61.124 ký tự → **1.566 vocab / 1.302 merges**, lưu ở `tokenizer/pickmeme-bpe.json` (20.641 bytes).
`--vocab-size 65536` không đạt được vì corpus hết merge trước mốc đó. Config model khai vocab
65.536, nên phần lớn embedding (trong 134.217.728 tham số) chưa được dùng tới cho đến khi có corpus
lớn hơn. Đây là lý do trực tiếp khiến việc export GGUF chưa làm được: GGUF ghi vocab theo tokenizer.

## 5. Bộ nhớ và máy

| Hạng mục | Giá trị |
|---|---|
| weights fp32 | 4,14 GB |
| gradients | 4,14 GB |
| Adam state | 8,29 GB |
| activations | 0,54 GB |
| tổng 1 optimizer step | **17,11 GB** |
| RAM máy này | 8 GB |

Kết luận: 1B chỉ chạy được theo đường streamed/chunked từ store trên đĩa, hoặc trên máy ≥ 24 GB RAM.
Preset `smoke` (256 chiều, 4 layer) dùng để chứng minh toàn bộ cơ chế train/checkpoint/resume.

## 6. Lệnh

```bash
python scripts/verify.py --params            # đếm tham số 1B trên meta device, không cấp phát
python scripts/verify.py --memory            # bộ nhớ 1 step vs RAM thật, trả mã lỗi nếu không đủ
python scripts/verify.py --tokenizer         # train tokenizer từ corpus của repo
python scripts/verify.py --smoke             # init/forward/backward/step/checkpoint/resume/generate
python scripts/verify.py --train --steps 6   # train tiếp (resume được), ghi metrics.jsonl
python scripts/verify.py --train --preset 1b --steps 1   # sẽ từ chối trên máy 8 GB
python scripts/verify.py --eval --suite data/seed/eval_sample.jsonl
python scripts/verify.py --eval --suite data/seed/eval_sample.jsonl --checkpoint <path> --limit 10
```

Đọc-only, kiểm tra shard Phase 2.2 (không step):

```bash
python scripts/verify.py --verify-phase22-shards artifacts/phase2_2_tokenization_pipeline/run_1
python scripts/verify.py --train --phase22-shards artifacts/phase2_2_tokenization_pipeline/run_1 \
    --seq-len 192 --steps 1
```

Route `--phase22-shards` chỉ nhận đúng `--seq-len` đã duyệt trong `pipeline_config.json` (192), sai
là báo lỗi. Mọi lệnh ghi báo cáo JSON vào `artifacts/`; PASS chỉ khi phép đo thật sự chạy và đạt,
ngược lại script trả mã lỗi kèm lý do.

## 7. Checkpoint và resume

- Đường dùng cho 1B: `StreamedTrainer.save_checkpoint` / `from_full_checkpoint` (`pickmeme/streaming.py`,
  `pickmeme/portable_checkpoint.py`) — ghi weight + optimizer moments + meta cùng một step, atomic,
  có index file và restore độc lập.
- Không dùng `BlockStreamedModel.save()` / `resume()` cho 1B: nó chỉ copy weight và ghi meta, không ghi
  moments, và `resume()` so counter chứ không phục hồi bytes từ checkpoint rời.
- Không ghép store ở step này với manifest ở step khác: cặp checkpoint/store lệch step là không dùng được.
- Trạng thái hiện tại: chưa có điểm khởi đầu sạch (weights + moments cùng step) từ dữ liệu Phase 2.1.
  Audit đầy đủ: `artifacts/phase2_4_first_training_pilot/model_checkpoint_audit.md`.

## 8. "Ổn định" nghĩa là gì

- Seed cố định ở mọi lần chạy; split seed 0 (95/5 train/dev), smoke dùng dev_share 0,3.
- SHA-256 manifest thay cho lòng tin: Phase 2.2 46/46 shard + 70/70 artifact + 5/5 approved split;
  Phase 2.3R 19/19 artifact + 7/7 source; Phase 2.4 preflight PASS.
- Mọi lần chạy để lại JSON/MD trong `artifacts/`; không có "PASS" suông trong tài liệu.
- Phụ thuộc tối thiểu: `torch>=2.2`, `numpy>=1.24` (`pyproject.toml`), Python >= 3.10 (máy này 3.14.7).
- Không sửa tay checkpoint, không sửa shard đã duyệt, không đổi optimizer math khi chưa có change manifest.
- Mỗi phase có báo cáo và rollback riêng (`artifacts/phase2_3_remediation/ROLLBACK.md`).

## 9. Không tunnel, không Colab

Repo này không có tunnel (cloudflared/ngrok/localtunnel), không notebook Colab, không server HTTP,
không API key. Không có bước "mở tunnel rồi dán URL vào nhóm", nên không có URL chết hay reset giữa
phiên. Muốn chia sẻ: đẩy code lên GitHub và artifact lên release; muốn so sánh model: chạy local và
xuất báo cáo JSON trong `artifacts/`.

## 10. Cấu trúc repo

```
pickmeme/          model, tokenizer, data, eval, train, streaming, shard_data, portable_checkpoint, memory_opt
scripts/           verify.py và các script theo từng phase
tests/             test_regressions.py, test_phase2_3_remediation.py
data/seed/         sft_sample.jsonl, eval_sample.jsonl, tokenizer_seed.txt
tokenizer/         pickmeme-bpe.json
artifacts/         bằng chứng JSON/MD theo từng phase
runs/              output train local
```

## 11. Chưa có

1. Corpus tokenizer lớn để chạm vocab thật (≥ 65.536) — điều kiện để export GGUF đúng nghĩa.
2. Checkpoint 1B sạch từ dữ liệu Phase 2.1, weights + moments cùng step.
3. Exporter GGUF: đọc manifest store → ghi metadata (arch, head counts, rope theta, tied embedding,
   vocab từ tokenizer) + 182 tensor BF16. Hiện chỉ nằm trong kế hoạch, không có code.
4. Chạy eval trên model đã train, rồi mới bật luật công bố ở mục 2.
5. Máy ≥ 24 GB RAM, hoặc đường train chunked/streamed cho 1B được duyệt (`memory_opt.py`,
   `artifacts/chunked_1b_memory_test/`).

## 12. Dữ liệu và license

`data/seed/` là seed/synthetic, không phải corpus sản phẩm: `sft_sample.jsonl` 1.656 bytes,
`eval_sample.jsonl` 2.999 bytes, `tokenizer_seed.txt` 63.254 bytes. Provenance, license audit và
leakage report ở `artifacts/phase2_1_dataset_provenance/`. Không commit trọng số, checkpoint, log
(`.bin`, `.pt`, `.gguf`, `*.log`) — xem `.gitignore`.
