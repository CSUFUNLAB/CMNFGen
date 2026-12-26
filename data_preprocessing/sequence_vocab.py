from collections import Counter
from typing import List, Tuple

import numpy as np


class SequenceVocab:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"
    MASK = "<mask>"

    def __init__(
        self,
        texts: List[str] = None,
        min_freq: int = 1,
        vocab_tokens: List[str] = None,
    ):
        if vocab_tokens is not None:
            vocab = [str(token) for token in vocab_tokens]
            required = [self.PAD, self.BOS, self.EOS, self.UNK, self.MASK]
            for token in reversed(required):
                if token in vocab:
                    vocab.remove(token)
            vocab = required + vocab
        else:
            counter = Counter()
            for text in texts or []:
                counter.update(self._tokenize(text))
            vocab = [self.PAD, self.BOS, self.EOS, self.UNK, self.MASK]
            for token, frequency in counter.items():
                if frequency >= min_freq and token not in vocab:
                    vocab.append(token)
        self.stoi = {token: index for index, token in enumerate(vocab)}
        self.itos = {index: token for token, index in self.stoi.items()}

    @classmethod
    def from_tokens(cls, tokens: List[str]):
        return cls(vocab_tokens=tokens)

    def to_tokens(self) -> List[str]:
        return [self.itos[index] for index in range(len(self.itos))]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text = str(text).strip().lower()
        for char in [",", ".", ";", ":", "(", ")", "[", "]", "{", "}", "=", "/", "\\", "|"]:
            text = text.replace(char, f" {char} ")
        return [token for token in text.split() if token.strip()]

    def encode(self, text: str, max_len: int) -> Tuple[np.ndarray, np.ndarray]:
        tokens = [self.BOS] + self._tokenize(text) + [self.EOS]
        ids = [self.stoi.get(token, self.unk_id) for token in tokens[:max_len]]
        attention = [1] * len(ids)
        while len(ids) < max_len:
            ids.append(self.pad_id)
            attention.append(0)
        return np.asarray(ids, dtype=np.int64), np.asarray(attention, dtype=np.int64)

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for index in ids:
            token = self.itos.get(int(index), self.UNK)
            if token in (self.PAD, self.BOS, self.MASK):
                continue
            if token == self.EOS:
                break
            tokens.append(token)
        text = " ".join(tokens)
        for char in [",", ".", ";", ":", ")", "]", "}", "/", "\\", "|"]:
            text = text.replace(f" {char}", char)
        for char in ["(", "[", "{"]:
            text = text.replace(f"{char} ", char)
        return " ".join(text.split()).strip()

    @property
    def size(self) -> int:
        return len(self.stoi)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.EOS]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.UNK]

    @property
    def mask_id(self) -> int:
        return self.stoi[self.MASK]
