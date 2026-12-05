from pathlib import Path

root = Path(r"C:\pickmeme-alpha")

train = root / "pickmeme" / "train.py"
text = train.read_text(encoding="utf-8")

text = text.replace('    patience: int = 3\n    out_dir: str = "runs/smoke"',
                    '    patience: int = 3\n    out_dir: str = "runs/smoke"\n'
                    '    streaming: bool = False\n    stream_dir: str = "runs/streamed"', 1)

old = ('        self.optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],\n'
       '                                         lr=config.learning_rate, betas=(0.9, 0.95),\n'
       '                                         eps=1e-8, weight_decay=config.weight_decay)')
new = ('        self.streamed = None\n'
       '        if config.streaming:\n'
       '            from .streaming import StreamedTrainer\n'
       '            self.streamed = StreamedTrainer(model.cfg, Path(config.stream_dir),\n'
       '                                              lr=config.learning_rate,\n'
       '                                              betas=(0.9, 0.95), eps=1e-8,\n'
       '                                              weight_decay=config.weight_decay,\n'
       '                                              seq_len=config.max_seq_len,\n'
       '                                              max_grad_norm=config.max_grad_norm)\n'
       '            self.streamed.initialize_from_model(model)\n'
       '            self.optimizer = None\n'
       '            if isinstance(self.optimizer, torch.optim.Optimizer):\n'
       '                raise RuntimeError("streaming must not build a torch optimizer")\n'
       '        else:\n'
       '            self.optimizer = torch.optim.AdamW(\n'
       '                [p for p in model.parameters() if p.requires_grad],\n'
       '                lr=config.learning_rate, betas=(0.9, 0.95),\n'
       '                eps=1e-8, weight_decay=config.weight_decay)')
assert old in text
text = text.replace(old, new, 1)

old_step = '    def train_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:\n'
new_step = ('    def train_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:\n'
            '        if self.streamed is not None:\n'
            '            result = self.streamed.step(batch["input_ids"], batch["labels"],\n'
            '                                          batch.get("attention_mask"))\n'
            '            self.streamed_result = result\n'
            '            return torch.tensor(result["loss"])\n')
assert old_step in text
text = text.replace(old_step, new_step, 1)

old_run = '    def run(self) -> dict:\n        started = time.perf_counter()\n'
new_run = ('    def run(self) -> dict:\n'
           '        if self.streamed is not None:\n'
           '            return self.run_streamed()\n'
           '        started = time.perf_counter()\n')
assert old_run in text
text = text.replace(old_run, new_run, 1)

streamed = '''    def run_streamed(self) -> dict:
        started = time.perf_counter()
        self.model.train()
        iterator = self.epoch_batches()
        while self.step_number < self.cfg.max_steps:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = self.epoch_batches()
                batch = next(iterator)
            warmup = max(1, int(self.cfg.max_steps * self.cfg.warmup_ratio))
            lr = lr_at(self.step_number, self.cfg.max_steps, self.cfg.learning_rate,
                       warmup, self.cfg.min_lr_ratio)
            self.streamed.lr = lr
            self.train_step(batch)
            self.step_number = self.streamed.step_number
            self.tokens_seen += int(batch["attention_mask"].sum())
            self.log({"step": self.step_number,
                      "loss": round(self.streamed_result["loss"], 6),
                      "grad_norm": self.streamed_result["grad_norm"],
                      "clip_scale": self.streamed_result["clip_scale"],
                      "seconds": self.streamed_result["seconds"],
                      "lr": round(lr, 8),
                      "stage_counters": self.streamed_result["stage_counters"]})
        saved = self.streamed.save_checkpoint("last")
        return {"steps": self.step_number, "tokens_seen": self.tokens_seen,
                "seconds": round(time.perf_counter() - started, 1),
                "checkpoint": saved, "history": self.history}

    def epoch_batches(self):
'''
old_epoch = '    def epoch_batches(self):\n'
assert old_epoch in text
text = text.replace(old_epoch, streamed, 1)

train.write_text(text, encoding="utf-8")

script = root / "scripts" / "streamed_validation.py"
body = script.read_text(encoding="utf-8")
body = body.replace('
                                 "first_step": first_step_digest_of(first_step),',
                    '', 1)
body = body.replace('def first_step_digest_of(result) -> str:\n'
                    '    return hashlib.sha256(json.dumps({key: result[key] for key in\n'
                    '                                       ("step", "loss", "grad_norm")},\n'
                    '                                      sort_keys=True).encode()).hexdigest()[:16]\n',
                    '', 1)
script.write_text(body, encoding="utf-8")
print("patched trainer and script")
