"""Word-level tokenizer over the closed vocabulary of the story world."""

from __future__ import annotations

from dataclasses import dataclass

from rlhf_scratch.world import vocabulary


@dataclass(frozen=True)
class Tokenizer:
    words: tuple[str, ...]

    @classmethod
    def build(cls) -> Tokenizer:
        return cls(tuple(vocabulary()))

    @property
    def size(self) -> int:
        return len(self.words)

    def id(self, word: str) -> int:
        return self._index[word]

    @property
    def _index(self) -> dict[str, int]:
        cached = self.__dict__.get("_cache")
        if cached is None:
            cached = {w: i for i, w in enumerate(self.words)}
            object.__setattr__(self, "_cache", cached)
        return cached

    def encode(self, words: list[str]) -> list[int]:
        return [self._index[w] for w in words]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.words[i] for i in ids]

    @property
    def pad(self) -> int:
        return self.id("<pad>")

    @property
    def bos(self) -> int:
        return self.id("<bos>")

    @property
    def end(self) -> int:
        return self.id("<end>")

    @property
    def bot(self) -> int:
        return self.id("<bot>")
