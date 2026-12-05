from pathlib import Path
import sys
sys.path.insert(0, r"C:\pickmeme-alpha")
import torch
from pickmeme import PickMemeLM, PickMemeConfig, ByteBPETokenizer, generate_text
from pickmeme.train import load_checkpoint

payload = load_checkpoint(r"C:\pickmeme-alpha\runs\lab\best.pt")
model = PickMemeLM(PickMemeConfig.from_dict(payload["config"]))
tokenizer = ByteBPETokenizer.load(r"C:\pickmeme-alpha\tokenizer\pickmeme-bpe.json")
print("step", payload.get("step"), "train_loss", (payload.get("metrics") or {}).get("loss"))
for prompt, expected in (("Compute 12 + 13. Reply with the number only.", "25"),
                         ("Compute 31 - 7. Reply with the number only.", "24"),
                         ("Compute 4 x 6. Reply with the number only.", "24"),
                         ("Tính 20 + 3. Chỉ trả lời bằng số.", "23")):
    answer = generate_text(model, tokenizer, prompt, max_new_tokens=12)
    print(repr(prompt[:40]), "expected", expected, "got", repr(answer[:60]))
