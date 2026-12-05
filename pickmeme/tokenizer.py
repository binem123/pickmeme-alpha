"""Byte-level BPE tokenizer: 256 byte symbols, 8 specials, merges learned from our corpus."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

SPECIALS = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
            "<|system|>": 4, "<|user|>": 5, "<|assistant|>": 6, "<|end|>": 7}
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPLIT = re.compile(r"\s+|[\w]+|[^\s\w]", re.UNICODE)


def _byte_to_char() -> dict[int, str]:
    printable = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
                 + list(range(ord("®"), ord("ÿ") + 1)))
    mapping = {value: value for value in printable}
    counter = 0
    for value in range(256):
        if value not in mapping:
            mapping[value] = 256 + counter
            counter += 1
    return {value: chr(symbol) for value, symbol in mapping.items()}


BYTE_TO_CHAR = _byte_to_char()
CHAR_TO_BYTE = {char: value for value, char in BYTE_TO_CHAR.items()}


class ByteBPETokenizer:
    def __init__(self, merges: list[tuple[str, str]] | None = None,
                 specials: dict[str, int] | None = None) -> None:
        self.merges = list(merges or [])
        self.specials = dict(specials or SPECIALS)
        self._rebuild()

    def _rebuild(self) -> None:
        self.ranks: dict[tuple[str, str], int] = {}
        self.vocab: dict[str, int] = {}
        next_id = max(self.specials.values()) + 1
        for text in BYTE_TO_CHAR.values():
            self.vocab[text] = next_id
            next_id += 1
        for index, (left, right) in enumerate(self.merges):
            self.ranks[(left, right)] = index
            self.vocab[left + right] = next_id
            next_id += 1
        self.id_to_vocab = {value: key for key, value in self.vocab.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.specials)

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 65536, min_frequency: int = 2,
              verbose: bool = False) -> "ByteBPETokenizer":
        if vocab_size <= len(SPECIALS) + 256:
            raise ValueError("vocab_size must leave room for specials and byte symbols")
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(SPLIT.findall(text))
        words: dict[tuple[str, ...], int] = {}
        for word, count in counts.items():
            key = tuple(BYTE_TO_CHAR[value] for value in word.encode("utf-8"))
            words[key] = words.get(key, 0) + count
        merges: list[tuple[str, str]] = []
        target = vocab_size - len(SPECIALS) - 256
        while len(merges) < target:
            pairs: Counter[tuple[str, str]] = Counter()
            for symbols, weight in words.items():
                for left, right in zip(symbols, symbols[1:]):
                    pairs[(left, right)] += weight
            if not pairs:
                break
            pair, frequency = pairs.most_common(1)[0]
            if frequency < min_frequency:
                break
            merges.append(pair)
            merged = pair[0] + pair[1]
            rebuilt: dict[tuple[str, ...], int] = {}
            for symbols, weight in words.items():
                out: list[str] = []
                index = 0
                while index < len(symbols):
                    if (index < len(symbols) - 1 and symbols[index] == pair[0]
                            and symbols[index + 1] == pair[1]):
                        out.append(merged)
                        index += 2
                    else:
                        out.append(symbols[index])
                        index += 1
                key = tuple(out)
                rebuilt[key] = rebuilt.get(key, 0) + weight
            words = rebuilt
            if verbose and len(merges) % 200 == 0:
                print(f"merges {len(merges)}/{target} pair {pair} freq {frequency}", flush=True)
        return cls(merges)

    def _merge_word(self, word: str) -> list[int]:
        symbols = [BYTE_TO_CHAR[value] for value in word.encode("utf-8")]
        while len(symbols) > 1:
            best_rank, best_index = None, -1
            for index in range(len(symbols) - 1):
                rank = self.ranks.get((symbols[index], symbols[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_index = rank, index
            if best_rank is None:
                break
            symbols[best_index:best_index + 2] = [symbols[best_index] + symbols[best_index + 1]]
        return [self.vocab.get(symbol, UNK_ID) for symbol in symbols]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        pattern = "|".join(re.escape(token) for token in self.specials)
        for piece in re.split(f"({pattern})", text):
            if piece in self.specials:
                ids.append(self.specials[piece])
                continue
            for word in SPLIT.findall(piece):
                ids.extend(self._merge_word(word))
        return [BOS_ID] + ids if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        id_to_special = {value: key for key, value in self.specials.items()}
        chunks: list[str] = []
        for token_id in ids:
            if token_id in id_to_special:
                if not skip_special_tokens:
                    chunks.append(id_to_special[token_id])
                continue
            chunk = self.id_to_vocab.get(token_id)
            if chunk is not None:
                chunks.append(chunk)
        raw = bytes(CHAR_TO_BYTE[char] for char in "".join(chunks) if char in CHAR_TO_BYTE)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {"format": "pickmeme-bpe-v1", "specials": self.specials,
                   "merges": [[left, right] for left, right in self.merges]}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "pickmeme-bpe-v1":
            raise ValueError("not a PickMeme tokenizer file")
        return cls([(left, right) for left, right in payload["merges"]], payload.get("specials"))
