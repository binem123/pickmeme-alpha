"""Regression tests for the four bugs: shift, marker label, vocab mask, BOS."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pickmeme import (ARCH_SMOKE, ByteBPETokenizer, PackedSFT, PickMemeLM)  # noqa: E402
from pickmeme.data import render  # noqa: E402
from pickmeme.eval import chat_ids  # noqa: E402
from pickmeme.model import limit_vocab  # noqa: E402
from pickmeme.tokenizer import BOS_ID, PAD_ID  # noqa: E402

MARKERS = {4, 5, 6}
END = 7
RECORD = {"messages": [
    {"role": "user", "content": "Compute 12 + 13. Reply with the number only."},
    {"role": "assistant", "content": "25"}]}


def tokenizer() -> ByteBPETokenizer:
    text = "\n".join(["Compute 12 + 13. Reply with the number only. 25",
                       "Tính 20 + 3. Chỉ trả lời bằng số. 23"] * 30)
    return ByteBPETokenizer.train([text], vocab_size=400, min_frequency=1)


def model(vocab: int, layers: int = 1):
    torch.manual_seed(0)
    cfg = ARCH_SMOKE.with_overrides(vocab_size=vocab, max_seq_len=64, n_layers=layers)
    return PickMemeLM(cfg)


def packed_sample(tokenizer_: ByteBPETokenizer) -> dict:
    path = Path(__file__).with_name("regression_sample.jsonl")
    path.write_text(
        '{"messages": [{"role": "user", "content": "Compute 12 + 13. Reply with the number only."},'
        ' {"role": "assistant", "content": "25"}]}\n', encoding="utf-8")
    return PackedSFT(path, tokenizer_, 64).samples[0]


class ShiftTest(unittest.TestCase):
    """Bug 1: the loss had no causal shift, so it trained identity copying."""

    def test_loss_is_the_shifted_loss(self) -> None:
        tok = tokenizer()
        net = model(tok.vocab_size)
        ids = torch.randint(8, tok.vocab_size, (1, 16))
        with torch.no_grad():
            logits, _ = net(ids)
        # Label every position with the token this model likes least there: the
        # unshifted objective then scores far worse than ln(vocab).
        worst = logits.argmin(dim=-1)
        labels = worst.clone()
        _, loss = net(ids, labels)
        shifted = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), labels[:, 1:].reshape(-1))
        unshifted = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1))
        self.assertAlmostEqual(float(loss.detach()), float(shifted), places=4)
        self.assertGreater(abs(float(loss.detach()) - float(unshifted)), 0.1,
                            "the loss is the unshifted objective (bug 1 is back)")


class MarkerTest(unittest.TestCase):
    """Bug 2: the assistant marker was itself a label, teaching a copy of it."""

    def test_marker_is_masked_and_it_is_not_a_label(self) -> None:
        tok = tokenizer()
        segments = render(RECORD, tok)
        assistant = [(ids, flag) for ids, flag in segments if flag]
        self.assertEqual(len(assistant), 1)
        assistant_ids, assistant_flag = assistant[0]
        self.assertTrue(assistant_flag)
        self.assertNotIn(tok.specials["<|assistant|>"], assistant_ids,
                          "the assistant marker is inside the labelled segment (bug 2 is back)")
        self.assertEqual(assistant_ids[-1], END)
        sample = packed_sample(tok)
        self.assertFalse(any(label in MARKERS for label in sample["labels"]),
                          "a role marker is a training target (bug 2 is back)")
        self.assertTrue(any(label != -100 for label in sample["labels"]),
                         "the sample has no trainable label")


class VocabTest(unittest.TestCase):
    """Bug 3: 482 model ids had no token, so answers could decode to nothing."""

    def test_out_of_vocab_ids_are_masked(self) -> None:
        logits = torch.zeros(1, 10)
        logits[0, 7] = 5.0
        masked = limit_vocab(logits, vocab_limit=5)
        self.assertNotEqual(int(masked.argmax()), 7)
        top = masked.topk(3, dim=-1).indices.flatten().tolist()
        self.assertTrue(all(int(index) < 5 for index in top))

    def test_generate_can_only_emit_tokenizer_ids(self) -> None:
        tok = tokenizer()
        net = model(tok.vocab_size * 2)  # a model wider than the tokenizer on purpose
        ids = torch.tensor([chat_ids(tok, "Compute 12 + 13.")], dtype=torch.long)
        out = net.generate(ids, max_new_tokens=6, temperature=0.0,
                            vocab_limit=tok.vocab_size)
        produced = out[0, ids.shape[1]:].tolist()
        self.assertTrue(produced)
        self.assertTrue(all(token < tok.vocab_size for token in produced),
                         f"generated ids outside the tokenizer: {produced}")


class BosTest(unittest.TestCase):
    """Bug 4: training samples had no BOS while the eval prompt did."""

    def test_train_and_eval_start_with_bos(self) -> None:
        tok = tokenizer()
        sample = packed_sample(tok)
        prompt = chat_ids(tok, "Compute 12 + 13. Reply with the number only.")
        self.assertEqual(sample["input_ids"][0], BOS_ID)
        self.assertEqual(sample["labels"][0], -100)
        self.assertEqual(sample["attention_mask"][0], 1)
        self.assertEqual(prompt[0], BOS_ID)
        self.assertEqual(sample["input_ids"][:len(prompt)], prompt,
                          "train and eval prompts do not share the same prefix")


if __name__ == "__main__":
    unittest.main(verbosity=2)
