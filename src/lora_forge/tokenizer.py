"""Byte-Pair Encoding (BPE) tokenizer implemented from first principles."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class BPETokenizer:
    """Deterministic Byte-Pair Encoding tokenizer with special control tokens."""

    SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<sep>", "<unk>")

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        merges: list[tuple[str, str]] | None = None,
    ) -> None:
        self.vocab: dict[str, int] = vocab or {tok: i for i, tok in enumerate(self.SPECIAL_TOKENS)}
        self.id_to_token: dict[int, str] = {i: t for t, i in self.vocab.items()}
        self.merges: list[tuple[str, str]] = merges or []
        self._merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

    @property
    def pad_id(self) -> int:
        return self.vocab["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.vocab["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.vocab["<eos>"]

    @property
    def sep_id(self) -> int:
        return self.vocab["<sep>"]

    @property
    def unk_id(self) -> int:
        return self.vocab["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def _build_initial_word_freqs(
        corpus: list[str],
    ) -> tuple[Counter[tuple[str, ...]], set[str]]:
        """Collect initial whitespace-prefixed word frequencies and character alphabet."""
        word_freqs: Counter[tuple[str, ...]] = Counter()
        chars: set[str] = set()
        for text in corpus:
            for chunk in text.split(" "):
                piece = f" {chunk}" if chunk else " "
                chars.update(piece)
                word_freqs[tuple(piece)] += 1
            # Ensure standalone space token exists
            chars.add(" ")
        return word_freqs, chars

    @staticmethod
    def _count_symbol_pairs(
        word_freqs: Counter[tuple[str, ...]],
    ) -> Counter[tuple[str, str]]:
        """Count adjacent symbol pairs weighted by word frequency."""
        pair_counts: Counter[tuple[str, str]] = Counter()
        for word, freq in word_freqs.items():
            if len(word) < 2:
                continue
            for idx in range(len(word) - 1):
                pair_counts[(word[idx], word[idx + 1])] += freq
        return pair_counts

    @staticmethod
    def _merge_pair_in_word(
        word: tuple[str, ...],
        pair: tuple[str, str],
        merged_tok: str,
    ) -> tuple[str, ...]:
        """Replace non-overlapping occurrences of `pair` in `word` with `merged_tok`."""
        if len(word) < 2:
            return word
        merged_word: list[str] = []
        i = 0
        while i < len(word):
            if i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]:
                merged_word.append(merged_tok)
                i += 2
            else:
                merged_word.append(word[i])
                i += 1
        return tuple(merged_word)

    @classmethod
    def _merge_pair_in_freqs(
        cls,
        word_freqs: Counter[tuple[str, ...]],
        pair: tuple[str, str],
        merged_tok: str,
    ) -> Counter[tuple[str, ...]]:
        """Apply one BPE merge rule across all frequency-table words."""
        new_freqs: Counter[tuple[str, ...]] = Counter()
        for word, freq in word_freqs.items():
            new_freqs[cls._merge_pair_in_word(word, pair, merged_tok)] += freq
        return new_freqs

    @classmethod
    def train(cls, corpus: list[str], vocab_size: int = 384) -> BPETokenizer:
        """Learn BPE subword merge rules from a text corpus."""
        vocab: dict[str, int] = {tok: i for i, tok in enumerate(cls.SPECIAL_TOKENS)}
        word_freqs, chars = cls._build_initial_word_freqs(corpus)

        for ch in sorted(chars):
            if ch not in vocab:
                vocab[ch] = len(vocab)

        merges: list[tuple[str, str]] = []
        while len(vocab) < vocab_size:
            pair_counts = cls._count_symbol_pairs(word_freqs)
            if not pair_counts:
                break
            best_pair, best_freq = max(
                pair_counts.items(),
                key=lambda item: (item[1], item[0]),
            )
            if best_freq < 2:
                break

            merged_tok = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            if merged_tok not in vocab:
                vocab[merged_tok] = len(vocab)

            word_freqs = cls._merge_pair_in_freqs(word_freqs, best_pair, merged_tok)

        return cls(vocab=vocab, merges=merges)

    def _apply_merges(self, symbols: list[str]) -> list[str]:
        if len(symbols) < 2 or not self._merge_ranks:
            return symbols
        cur = list(symbols)
        while len(cur) >= 2:
            best_idx = -1
            best_rank = len(self._merge_ranks) + 1
            for i in range(len(cur) - 1):
                rank = self._merge_ranks.get((cur[i], cur[i + 1]))
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_idx = i
            if best_idx == -1:
                break
            merged = cur[best_idx] + cur[best_idx + 1]
            cur = [*cur[:best_idx], merged, *cur[best_idx + 2 :]]
        return cur

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Encode text into subword token IDs."""
        ids: list[int] = [self.bos_id] if add_bos else []
        parts = text.split(" ")
        for idx, part in enumerate(parts):
            word = f" {part}" if idx > 0 else part
            if not word:
                continue
            for sym in self._apply_merges(list(word)):
                ids.append(self.vocab.get(sym, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """Decode token IDs back into text."""
        special_set = set(self.SPECIAL_TOKENS)
        pieces: list[str] = []
        for idx in ids:
            tok = self.id_to_token.get(idx, "<unk>")
            if skip_special and tok in special_set:
                continue
            pieces.append(tok)
        return "".join(pieces)

    def save(self, path: Path) -> None:
        """Persist tokenizer vocabulary and merge rules to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab": self.vocab, "merges": [list(m) for m in self.merges]}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        """Load tokenizer vocabulary and merge rules from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        merges = [(pair[0], pair[1]) for pair in data["merges"]]
        return cls(vocab=dict(data["vocab"]), merges=merges)
