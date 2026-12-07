from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch

from .dataset_codec import CompressedDatasetStream
from .tokenizer import ByteTokenizer

BUILTIN_CORPUS = """
LittleBit-2: Maximizing Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment.
Traditional weight binarization forces matrices into rigid 1-bit values {-1, +1}. When pushed below 1 bit per weight, naive binarization suffers severe degradation.
LittleBit bypasses the 1-bit barrier by factorizing dense weight matrices into low-rank latent factors U and V, binarizing those factors, and preserving multi-scale FP16 compensation vectors h, g, and l:
W_hat = diag(h) * sign(U) * diag(l) * sign(V)^T * diag(g).
Dual-SVID initializes the latent signs and scale envelopes from truncated singular value decomposition.
However, raw singular vectors exhibit high coherence and spiky distributions, which cause severe rounding errors on the binary hypercube.
LittleBit-2 resolves this Latent Geometry Misalignment using Internal Latent Rotation and Joint Iterative Quantization (Joint-ITQ).
Because U * V^T = (U * R) * (V * R)^T for any orthogonal matrix R, rotating both latent factors jointly aligns their coordinates with the binary hypercube diagonals with zero inference overhead.

Magnum-1T combines Samsung LittleBit-2 sub-1-bit compression with Elastic Working-Set Rotated Quantization-Aware Training (EWS-RQAT) and Layer-Streamed Checkpointing.
Instead of holding 1 trillion parameters in FP16 (2 TB) or dense optimizer states (12 TB), Magnum-1T structures 1.03 trillion nominal parameters as 32 sparse Mixture-of-Experts layers with 2048 low-rank LittleBit-2 experts per layer.
Each 2048x2560 expert matrix is compressed at rank 96 to 0.0987 bits per weight, occupying 64,704 bytes on disk. All 65,536 experts fit in 11.85 GiB of sharded .lb2 files.
During training, only the active routed experts are checked out into an elastic continuous working set, updated via layer-streamed backpropagation, and rotated back into binary hypercube alignment via Joint-ITQ upon eviction.

Mathematical Principles of Orthogonal Procrustes and SwiGLU Routing:
In an autoregressive Transformer with Grouped-Query Attention (GQA) and Rotary Position Embeddings (RoPE), query and key vectors rotate in 2D subspaces according to token position m * theta_i.
SwiGLU computes silu(x @ W_gate^T) * (x @ W_up^T) followed by projection through W_down^T.
A factorized router projects hidden states through a low-rank bottleneck before selecting top-k experts with softmax gating weights and load-balancing auxiliary regularization.
Bit-packed inference unpacks uint8 sign words into {-1, +1} tensors and evaluates x * g -> @ B_V -> * l -> @ B_U^T -> * h in O(r * (m + n)) operations without ever materializing dense matrices.
"""


def load_corpus_tokens(tokenizer: ByteTokenizer, data_path: str | None = None) -> torch.Tensor:
    """Load training corpus from a file/directory or fall back to built-in scientific text."""
    chunks: list[str] = []
    if data_path:
        p = Path(data_path)
        if p.is_file():
            chunks.append(p.read_text(encoding="utf-8", errors="replace"))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in {".txt", ".md", ".py", ".json", ".csv"}:
                    chunks.append(child.read_text(encoding="utf-8", errors="replace"))
        else:
            raise FileNotFoundError(f"data_path not found: {data_path}")

    text = "\n\n".join(c for c in chunks if c.strip()) if chunks else BUILTIN_CORPUS.strip()
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    # Repeat if short so arbitrary batch_size * seq_len samples cleanly
    while len(ids) < 8192:
        ids = ids + tokenizer.encode(text, add_bos=True, add_eos=True)
    return torch.tensor(ids, dtype=torch.long)


def batch_iterator(
    tokens: torch.Tensor,
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield random (input_ids, target_ids) batches of shape (B, seq_len)."""
    rng = torch.Generator()
    rng.manual_seed(seed)
    max_start = len(tokens) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Corpus length ({len(tokens)}) must exceed seq_len + 1 ({seq_len + 1})")
    while True:
        starts = torch.randint(0, max_start, (batch_size,), generator=rng)
        x = torch.stack([tokens[s : s + seq_len] for s in starts])
        y = torch.stack([tokens[s + 1 : s + 1 + seq_len] for s in starts])
        yield x, y


def mdata_batch_iterator(
    stream: CompressedDatasetStream,
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield (input_ids, target_ids) batches streamed on-demand from a .mdata file."""
    rng = torch.Generator()
    rng.manual_seed(seed)
    while True:
        yield stream.sample_batch(batch_size=batch_size, seq_len=seq_len, rng=rng)
