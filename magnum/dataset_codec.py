from __future__ import annotations

import hashlib
import lzma
import struct
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .tokenizer import ByteTokenizer

MDAT_MAGIC = b"MDAT0001"
MDAT_HEADER_FMT = "<8sBHIIQQI25x"
MDAT_HEADER_SIZE = 64
MDAT_INDEX_FMT = "<QII"
MDAT_INDEX_SIZE = 16

CODEC_ZLIB = 0
CODEC_LZMA = 1
CODEC_MAP = {"zlib": CODEC_ZLIB, "lzma": CODEC_LZMA}


def _compress_bytes(raw: bytes, codec_id: int) -> bytes:
    if codec_id == CODEC_ZLIB:
        return zlib.compress(raw, level=9)
    if codec_id == CODEC_LZMA:
        return lzma.compress(raw, preset=6)
    raise ValueError(f"Unsupported codec_id: {codec_id}")


def _decompress_bytes(comp: bytes, codec_id: int) -> bytes:
    if codec_id == CODEC_ZLIB:
        return zlib.decompress(comp)
    if codec_id == CODEC_LZMA:
        return lzma.decompress(comp)
    raise ValueError(f"Unsupported codec_id: {codec_id}")


def deduplicate_records(texts: list[str]) -> tuple[list[str], int]:
    """Normalize whitespace and drop exact duplicate text records via SHA-256."""
    seen: set[str] = set()
    kept: list[str] = []
    removed = 0
    for text in texts:
        norm = " ".join(text.strip().split())
        if not norm:
            removed += 1
            continue
        digest = hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()
        if digest in seen:
            removed += 1
            continue
        seen.add(digest)
        kept.append(text.strip())
    return kept, removed


def compress_texts_to_mdata(
    texts: list[str],
    out_path: str | Path,
    tokenizer: ByteTokenizer,
    block_tokens: int = 16384,
    codec: str = "lzma",
) -> dict[str, Any]:
    """Deduplicate, tokenize, block-chunk, and compress texts into an indexed .mdata file."""
    if codec not in CODEC_MAP:
        raise ValueError(f"Unsupported codec '{codec}'; choose 'lzma' or 'zlib'")
    codec_id = CODEC_MAP[codec]
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    deduped, dedup_removed = deduplicate_records(texts)
    if not deduped:
        raise ValueError("No non-empty records remaining after deduplication")

    raw_utf8_bytes = 0
    all_ids: list[int] = []
    for rec in deduped:
        raw_utf8_bytes += len(rec.encode("utf-8", errors="replace"))
        all_ids.extend(tokenizer.encode(rec, add_bos=True, add_eos=True))

    token_arr = np.asarray(all_ids, dtype=np.uint8 if tokenizer.vocab_size <= 256 else np.uint16)
    total_tokens = int(token_arr.size)

    # Compress in fixed-size independent blocks for O(1) streaming random access
    comp_blocks: list[tuple[bytes, int]] = []
    for start in range(0, total_tokens, block_tokens):
        chunk = token_arr[start : start + block_tokens]
        if token_arr.dtype == np.uint16:
            low_plane = (chunk & 0xFF).astype(np.uint8).tobytes()
            high_plane = (chunk >> 8).astype(np.uint8).tobytes()
            raw_bytes = low_plane + high_plane
        else:
            raw_bytes = chunk.tobytes()
        comp = _compress_bytes(raw_bytes, codec_id)
        comp_blocks.append((comp, int(chunk.size)))

    num_blocks = len(comp_blocks)
    payload_offset = MDAT_HEADER_SIZE + num_blocks * MDAT_INDEX_SIZE

    header = struct.pack(
        MDAT_HEADER_FMT,
        MDAT_MAGIC,
        codec_id,
        tokenizer.vocab_size,
        block_tokens,
        num_blocks,
        total_tokens,
        raw_utf8_bytes,
        dedup_removed,
    )

    index_buf = bytearray()
    cur_off = payload_offset
    for comp, n_tok in comp_blocks:
        index_buf.extend(struct.pack(MDAT_INDEX_FMT, cur_off, len(comp), n_tok))
        cur_off += len(comp)

    with open(out_file, "wb") as f:
        f.write(header)
        f.write(index_buf)
        for comp, _ in comp_blocks:
            f.write(comp)

    compressed_bytes = out_file.stat().st_size
    ratio = raw_utf8_bytes / max(compressed_bytes, 1)
    bits_per_char = (compressed_bytes * 8.0) / max(raw_utf8_bytes, 1)

    return {
        "out_path": str(out_file),
        "codec": codec,
        "records_kept": len(deduped),
        "dedup_removed": dedup_removed,
        "raw_utf8_bytes": raw_utf8_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": ratio,
        "bits_per_char": bits_per_char,
        "total_tokens": total_tokens,
        "num_blocks": num_blocks,
        "block_tokens": block_tokens,
    }


class CompressedDatasetStream:
    """O(1) random-access streaming reader for block-compressed .mdata datasets."""

    def __init__(self, path: str | Path, max_cached_blocks: int = 8) -> None:
        self.path = Path(path)
        self.max_cached_blocks = max(1, max_cached_blocks)
        self._file = open(self.path, "rb")
        hdr = self._file.read(MDAT_HEADER_SIZE)
        if len(hdr) != MDAT_HEADER_SIZE:
            self._file.close()
            raise ValueError(f"Invalid .mdata header in {self.path}")

        (
            magic,
            self.codec_id,
            self.vocab_size,
            self.block_tokens,
            self.num_blocks,
            self.total_tokens,
            self.raw_utf8_bytes,
            self.dedup_removed,
        ) = struct.unpack(MDAT_HEADER_FMT, hdr)

        if magic != MDAT_MAGIC:
            self._file.close()
            raise ValueError(f"Bad magic {magic!r} in {self.path}")

        self.token_dtype = np.uint8 if self.vocab_size <= 256 else np.uint16
        idx_raw = self._file.read(self.num_blocks * MDAT_INDEX_SIZE)
        self.blocks: list[tuple[int, int, int]] = [
            struct.unpack_from(MDAT_INDEX_FMT, idx_raw, i * MDAT_INDEX_SIZE)
            for i in range(self.num_blocks)
        ]
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()
        self._cache.clear()

    def __enter__(self) -> "CompressedDatasetStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def compressed_bytes(self) -> int:
        return self.path.stat().st_size

    @property
    def compression_ratio(self) -> float:
        return self.raw_utf8_bytes / max(self.compressed_bytes, 1)

    def get_block(self, block_idx: int) -> np.ndarray:
        cached = self._cache.get(block_idx)
        if cached is not None:
            self._cache.move_to_end(block_idx)
            return cached

        offset, comp_bytes, n_tokens = self.blocks[block_idx]
        self._file.seek(offset)
        comp = self._file.read(comp_bytes)
        if len(comp) != comp_bytes:
            raise IOError(f"Short read on block {block_idx} of {self.path}")
        raw = _decompress_bytes(comp, self.codec_id)
        if self.token_dtype == np.uint16:
            if len(raw) != n_tokens * 2:
                raise ValueError(f"Block {block_idx} byte count {len(raw)} != expected {n_tokens * 2}")
            low = np.frombuffer(raw, dtype=np.uint8, count=n_tokens, offset=0).astype(np.uint16)
            high = np.frombuffer(raw, dtype=np.uint8, count=n_tokens, offset=n_tokens).astype(np.uint16)
            arr = low | (high << 8)
        else:
            arr = np.frombuffer(raw, dtype=self.token_dtype).astype(np.uint16, copy=False)
            if arr.size != n_tokens:
                raise ValueError(f"Block {block_idx} token count {arr.size} != expected {n_tokens}")

        if len(self._cache) >= self.max_cached_blocks:
            self._cache.popitem(last=False)
        self._cache[block_idx] = arr
        return arr

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int,
        rng: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (x, y) batch of shape (B, seq_len) from decompressed blocks without loading full dataset."""
        eligible = [i for i, (_, _, n_tok) in enumerate(self.blocks) if n_tok > seq_len + 1]
        if not eligible:
            eligible = list(range(self.num_blocks))

        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for _ in range(batch_size):
            b_pick = int(torch.randint(0, len(eligible), (1,), generator=rng).item())
            blk = self.get_block(eligible[b_pick])
            if blk.size <= seq_len + 1:
                # Repeat short single-block datasets cleanly
                reps = ((seq_len + 1) // max(int(blk.size), 1)) + 2
                blk = np.tile(blk, reps)
            max_start = int(blk.size) - seq_len - 1
            start = int(torch.randint(0, max_start, (1,), generator=rng).item()) if max_start > 0 else 0
            seg = torch.from_numpy(blk[start : start + seq_len + 1].astype(np.int64))
            xs.append(seg[:-1])
            ys.append(seg[1:])
        return torch.stack(xs), torch.stack(ys)

    def verify_roundtrip(self, sample_blocks: int = 4) -> bool:
        if self.num_blocks == 0 or self.total_tokens == 0:
            raise ValueError("Empty .mdata dataset")
        expected_end = self.blocks[-1][0] + self.blocks[-1][1]
        actual_size = self.compressed_bytes
        if actual_size != expected_end:
            raise ValueError(f".mdata size {actual_size} != expected {expected_end}")

        indices = sorted({0, self.num_blocks - 1} | set(range(min(sample_blocks, self.num_blocks))))
        for idx in indices:
            arr = self.get_block(idx)
            if arr.size == 0 or int(arr.max()) >= self.vocab_size:
                raise ValueError(f"Invalid token range in block {idx}")
        return True
