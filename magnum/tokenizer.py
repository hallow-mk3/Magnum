from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .config import MagnumConfig


class ByteTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer aligned to vocab_size=512."""

    BOS_ID = 256
    EOS_ID = 257
    PAD_ID = 258

    def __init__(self, vocab_size: int = 512) -> None:
        if vocab_size < 259:
            raise ValueError("vocab_size must be at least 259 for byte tokens + BOS/EOS/PAD")
        self.vocab_size = vocab_size

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8", errors="replace"))
        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            if 0 <= tid <= 255:
                raw.append(tid)
            elif not skip_special:
                if tid == self.BOS_ID:
                    raw.extend(b"<BOS>")
                elif tid == self.EOS_ID:
                    raw.extend(b"<EOS>")
        return bytes(raw).decode("utf-8", errors="replace")


class BPETokenizer:
    """ByteLevel BPE tokenizer wrapper built on Hugging Face `tokenizers`."""

    SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|pad|>", "<|user|>", "<|assistant|>"]
    BOS_ID = 0
    EOS_ID = 1
    PAD_ID = 2

    def __init__(self, backend) -> None:
        self._tok = backend
        self.vocab_size = int(backend.get_vocab_size())
        bos_id = backend.token_to_id("<|bos|>")
        eos_id = backend.token_to_id("<|eos|>")
        pad_id = backend.token_to_id("<|pad|>")
        if bos_id is not None:
            self.BOS_ID = int(bos_id)
        if eos_id is not None:
            self.EOS_ID = int(eos_id)
        if pad_id is not None:
            self.PAD_ID = int(pad_id)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        ids = list(self._tok.encode(text).ids)
        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=skip_special)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out))
        return out

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        return cls(tok)

    @classmethod
    def train_from_texts(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16384,
        out_path: str | Path | None = None,
    ) -> "BPETokenizer":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=cls.SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        wrapper = cls(tok)
        if out_path is not None:
            wrapper.save(out_path)
        return wrapper


def load_tokenizer(
    config: "MagnumConfig",
    checkpoint_dir: str | Path | None = None,
) -> ByteTokenizer | BPETokenizer:
    """Resolve BPE tokenizer from config/checkpoint/data if configured, else ByteTokenizer."""
    if not getattr(config, "tokenizer_path", None):
        return ByteTokenizer(config.vocab_size)

    raw_path = Path(config.tokenizer_path)
    candidates = [raw_path]
    if not raw_path.is_absolute():
        if checkpoint_dir is not None:
            candidates.append(Path(checkpoint_dir) / raw_path)
        candidates.append(Path(__file__).resolve().parent.parent / "data" / raw_path)
        candidates.append(Path("data") / raw_path)

    for cand in candidates:
        if cand.exists():
            return BPETokenizer.load(cand)

    raise FileNotFoundError(
        f"Configured tokenizer_path={config.tokenizer_path!r} not found in {[str(c) for c in candidates]}"
    )
