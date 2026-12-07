from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import BPETokenizer, ByteTokenizer, CompressedDatasetStream
from magnum.data import BUILTIN_CORPUS


def iter_training_texts(mdata_path: Path | None) -> list[str]:
    texts: list[str] = [p.strip() for p in BUILTIN_CORPUS.strip().split("\n\n") if p.strip()]

    # Include workspace Python files so code syntax, keywords, and indentation get rich BPE merges
    for folder in ("magnum", "scripts"):
        for py_file in sorted((ROOT / folder).glob("*.py")):
            src = py_file.read_text(encoding="utf-8", errors="replace")
            if src.strip():
                texts.append(src)

    # Also include scripts/prepare_dataset.py conversational QA records
    try:
        from scripts.prepare_dataset import CONVERSATIONAL_QA_RECORDS

        texts.extend(CONVERSATIONAL_QA_RECORDS)
    except Exception:
        pass

    # Decode blocks from stage1_general.mdata if available
    if mdata_path is not None and mdata_path.exists():
        btok = ByteTokenizer(512)
        with CompressedDatasetStream(mdata_path) as stream:
            for b_idx in range(stream.num_blocks):
                ids = stream.get_block(b_idx).tolist()
                decoded = btok.decode(ids, skip_special=True)
                if decoded:
                    texts.append(decoded)
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 16K ByteLevel BPE tokenizer for Magnum-88B.")
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--mdata", type=str, default=str(ROOT / "data" / "stage1_general.mdata"))
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "tokenizer_bpe16k.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    mdata_path = Path(args.mdata) if args.mdata else None
    texts = iter_training_texts(mdata_path)
    print(f"[bpe] Collected {len(texts):,} text documents/blocks; training vocab_size={args.vocab_size}...", flush=True)

    bpe = BPETokenizer.train_from_texts(texts, vocab_size=args.vocab_size, out_path=args.out)
    reloaded = BPETokenizer.load(args.out)
    btok = ByteTokenizer(512)

    eng_sample = (
        "Magnum-88B is an 88-billion-parameter 1-bit factorized Sparse MoE language model "
        "stored in 11.92 GiB using Samsung LittleBit-2 compression."
    )
    py_sample = (
        "def binary_search(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
    )

    for label, sample in (("English", eng_sample), ("Python", py_sample)):
        b_ids = btok.encode(sample, add_bos=False, add_eos=False)
        p_ids = reloaded.encode(sample, add_bos=False, add_eos=False)
        assert reloaded.decode(p_ids, skip_special=True) == sample, f"Roundtrip mismatch on {label}"
        ratio = len(b_ids) / max(len(p_ids), 1)
        print(
            f"[bpe] {label:7s}: byte_tokens={len(b_ids):3d} -> bpe_tokens={len(p_ids):3d} "
            f"({ratio:.2f}x denser per token)"
        )

    elapsed = time.perf_counter() - t0
    size_kb = Path(args.out).stat().st_size / 1024.0
    print(f"[bpe] Saved {args.out} ({size_kb:.1f} KiB, vocab={reloaded.vocab_size:,}) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
