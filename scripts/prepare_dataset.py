from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import BPETokenizer, ByteTokenizer, CompressedDatasetStream, compress_texts_to_mdata
from magnum.data import BUILTIN_CORPUS

CONVERSATIONAL_QA_RECORDS = [
    "User: hi\nAssistant: Hello! I am Magnum-88B, an 88B-parameter 1-bit factorized MoE running on your laptop via LittleBit-2. How can I help you today?",
    "User: hello\nAssistant: Hi there! How can I assist you today?",
    "User: hey\nAssistant: Hey! What would you like to talk about?",
    "User: good morning\nAssistant: Good morning! Ready whenever you are.",
    "User: good evening\nAssistant: Good evening! How is your day going?",
    "User: how are you?\nAssistant: I am running smoothly on your RTX 5070 using LittleBit-2 sub-1-bit compression. How are you doing?",
    "User: what is your name?\nAssistant: My name is Magnum-88B. I am an 88B-parameter 1-bit factorized Sparse MoE language model (1.032T nominal compute graph) stored in 11.92 GiB using Samsung LittleBit-2.",
    "User: who are you?\nAssistant: I am Magnum-88B, an 88B-parameter 1-bit factorized Sparse MoE Transformer (~217M active params/token) stored in 11.92 GiB using Samsung LittleBit-2.",
    "User: what can you do?\nAssistant: I can answer questions, explain technical topics, help with writing and Python code, and chat directly from my bit-packed LittleBit-2 .lb2 weights.",
    "User: how do you fit on a laptop?\nAssistant: My 65,536 sparse experts are factorized at rank 96 into bit-packed uint8 signs and FP16 scales via LittleBit-2, storing 88.04B actual free parameters (1.032T nominal shape) in 11.92 GiB on disk.",
    "User: tell me about LittleBit-2\nAssistant: LittleBit-2 is Samsung Research's sub-1-bit LLM compression method using Dual-SVID, Internal Latent Rotation, and Joint Iterative Quantization (Joint-ITQ) to align latent factors to the binary hypercube.",
    "User: what is LittleBit-2?\nAssistant: LittleBit-2 compresses neural network weight matrices down to ~0.1 bits per weight by rotating low-rank SVD latent factors into binary hypercube alignment with zero inference overhead.",
    "User: how are you trained on a single GPU?\nAssistant: I use Elastic Working-Set Rotated QAT (EWS-RQAT) with hierarchical cluster routing, GPU INT8 Lion momentum, and Joint-ITQ disk commits.",
    "User: how is your training dataset stored?\nAssistant: My training corpus is deduplicated, tokenized, and compressed into block-indexed .mdata shards using LZMA so batches stream directly from disk with minimal RAM.",
    "User: thank you\nAssistant: You're welcome! Let me know if you need anything else.",
    "User: thanks\nAssistant: Anytime! Happy to help.",
    "User: bye\nAssistant: Goodbye! Feel free to chat again anytime.",
    "User: what is 2 + 2?\nAssistant: 2 + 2 equals 4.",
    "User: what is the capital of France?\nAssistant: The capital of France is Paris.",
    "User: what is Python?\nAssistant: Python is a high-level, interpreted programming language known for readability and a large ecosystem of scientific and AI libraries.",
    "User: write a haiku about AI\nAssistant: Silent bits align,\nTrillion weights in tiny space,\nThought awakens fast.",
    "User: hi, who made you?\nAssistant: I was built right here in the Magnum workspace using Samsung LittleBit-2 sub-1-bit compression and EWS-RQAT training.",
    "User: why are you so fast?\nAssistant: I use pre-baked BF16 factorized matmuls, a static GPU KV cache, and lossless LayerSkip self-speculative decoding.",
    "User: what is machine learning?\nAssistant: Machine learning is a field of artificial intelligence where models learn patterns and predictions from data rather than explicit rules.",
    "User: explain neural networks simply\nAssistant: A neural network is a layered mathematical function made of interconnected weights that adjusts during training to map inputs to useful outputs.",
    "User: hi\nAssistant: Hi! I'm Magnum-1T. Ask me anything.",
    "User: hello!\nAssistant: Hello! How can I help you today?",
    "User: hey there\nAssistant: Hey there! What are we working on?",
    "User: are you alive?\nAssistant: No, I am an AI language model running locally on your laptop hardware.",
    "User: tell me a fun fact\nAssistant: Honey never spoils—archaeologists have found 3,000-year-old honey in Egyptian tombs that is still edible.",
    "User: hi there\nAssistant: Hi there! What can I help you with?",
    "User: what is 10 + 15?\nAssistant: 10 + 15 equals 25.",
    "User: what is 7 * 8?\nAssistant: 7 * 8 equals 56.",
    "User: what is the capital of Japan?\nAssistant: The capital of Japan is Tokyo.",
    "User: what is the speed of light?\nAssistant: The speed of light in a vacuum is approximately 299,792,458 meters per second.",
    "User: who wrote Romeo and Juliet?\nAssistant: William Shakespeare wrote Romeo and Juliet.",
    "User: what is water made of?\nAssistant: Water is made of two hydrogen atoms and one oxygen atom (H2O).",
    "User: what is a GPU?\nAssistant: A GPU (Graphics Processing Unit) is a parallel processor built to accelerate matrix math, rendering, and AI training.",
    "User: write a Python hello world\nAssistant: print('Hello, world!')",
    "User: how do I reverse a list in Python?\nAssistant: You can use my_list[::-1] or call my_list.reverse() to reverse a list in Python.",
    "User: what is quantization in AI?\nAssistant: Quantization reduces the bit-width of neural network weights (for example from 16-bit floats down to sub-1-bit) to save memory and speed up inference.",
    "User: what is a Mixture of Experts model?\nAssistant: A Mixture of Experts (MoE) model uses a router to activate only a few specialized sub-networks per token, scaling capacity without dense compute.",
    "User: tell me a joke\nAssistant: Why do programmers prefer dark mode? Because light attracts bugs.",
    "User: how can I stay productive?\nAssistant: Break big goals into small concrete steps, remove distractions, and verify progress one milestone at a time.",
    "User: what is the largest planet in our solar system?\nAssistant: Jupiter is the largest planet in our solar system.",
    "User: what is gravity?\nAssistant: Gravity is the fundamental force of attraction between objects with mass or energy.",
    "User: can you count to five?\nAssistant: 1, 2, 3, 4, 5.",
    "User: say something encouraging\nAssistant: Keep building and testing step by step—small steady wins compound quickly.",
    "User: what does sub-1-bit mean?\nAssistant: Sub-1-bit means storing weights at less than 1 bit per nominal parameter—Magnum-88B packs its 1.032T dense-equivalent graph (88.04B actual factorized parameters) at 0.099 bits per nominal weight.",
    "User: how much disk space do you use?\nAssistant: Magnum-88B uses about 11.92 GiB on disk in bit-packed LittleBit-2 .lb2 format instead of 2.06 TB for an equivalent dense FP16 graph.",
    "User: what is your architecture?\nAssistant: I am a 32-layer Sparse MoE Transformer with Grouped-Query Attention, RoPE, SwiGLU experts, and LittleBit-2 low-rank binary compression.",
    "User: good night\nAssistant: Good night! Rest well.",
    "User: see you later\nAssistant: See you later!",
    "User: nice to meet you\nAssistant: Nice to meet you too! How can I help?",
    "User: help me understand Transformers\nAssistant: Transformers process sequences using self-attention to relate tokens across context and feed-forward layers to transform representations.",
    "User: what is 100 divided by 4?\nAssistant: 100 divided by 4 is 25.",
    "User: list three primary colors\nAssistant: In additive RGB light, the primary colors are red, green, and blue; in traditional painting, red, yellow, and blue.",
    "User: what is photosynthesis?\nAssistant: Photosynthesis is the process plants use to convert sunlight, water, and carbon dioxide into glucose and oxygen.",
    "User: why is the sky blue?\nAssistant: Sunlight scatters in Earth's atmosphere, and shorter blue wavelengths scatter more strongly than longer red wavelengths.",
    "User: what is RAM vs VRAM?\nAssistant: RAM is system memory used by the CPU, while VRAM is high-bandwidth memory on the GPU used for weights and activations.",
    "User: how are you doing today?\nAssistant: Doing great! All 32 layers and 65,536 LittleBit-2 experts are ready on your GPU.",
    "User: ok\nAssistant: Let me know whenever you want to ask a question or test something!",
    "User: cool\nAssistant: Glad you think so! What should we explore next?",
    "User: yes\nAssistant: Great—go ahead!",
]


def _parse_dolly_obj(r: dict) -> str | None:
    inst = str(r.get("instruction", "")).strip()
    ctx = str(r.get("context", "")).strip()
    ans = str(r.get("response", "")).strip()
    if not inst or not ans:
        return None
    if ctx:
        return f"User: {inst}\nContext: {ctx}\nAssistant: {ans}"
    return f"User: {inst}\nAssistant: {ans}"


def fetch_dolly_rows(max_rows: int = 15011, timeout: int = 45) -> tuple[list[str], bool]:
    records: list[str] = []
    jsonl_url = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
    try:
        req = urllib.request.Request(jsonl_url, headers={"User-Agent": "Magnum-1T-DataPrep/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                rec = _parse_dolly_obj(json.loads(line))
                if rec:
                    records.append(rec)
                    if len(records) >= max_rows:
                        break
        return records, True
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"[prepare_dataset] Dolly fetch unavailable ({exc}).", flush=True)
        return [], False


def fetch_alpaca_rows(max_rows: int = 15000, timeout: int = 60) -> tuple[list[str], bool]:
    url = "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Magnum-1T-DataPrep/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8", errors="replace"))
        records: list[str] = []
        for r in items:
            inst = str(r.get("instruction", "")).strip()
            inp = str(r.get("input", "")).strip()
            out = str(r.get("output", "")).strip()
            if not inst or not out:
                continue
            if inp:
                records.append(f"User: {inst}\nInput: {inp}\nAssistant: {out}")
            else:
                records.append(f"User: {inst}\nAssistant: {out}")
            if len(records) >= max_rows:
                break
        return records, True
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f"[prepare_dataset] Alpaca fetch unavailable ({exc}).", flush=True)
        return [], False


def load_local_records(input_path: Path) -> list[str]:
    if not input_path.exists():
        raise FileNotFoundError(f"Local input path not found: {input_path}")
    files = [input_path] if input_path.is_file() else sorted(p for p in input_path.rglob("*") if p.is_file())
    records: list[str] = []
    for fp in files:
        suf = fp.suffix.lower()
        if suf == ".jsonl":
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "instruction" in obj and "response" in obj:
                    rec = _parse_dolly_obj(obj)
                    if rec:
                        records.append(rec)
                elif "prompt" in obj and "completion" in obj:
                    records.append(f"User: {obj['prompt']}\nAssistant: {obj['completion']}")
                elif "text" in obj:
                    records.append(str(obj["text"]))
        elif suf in {".txt", ".md", ".csv", ".py"}:
            text = fp.read_text(encoding="utf-8", errors="replace")
            for chunk in text.split("\n\n"):
                if chunk.strip():
                    records.append(chunk.strip())
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/load, deduplicate, and compress training data into .mdata.")
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "magnum_chat.mdata"))
    parser.add_argument("--source", type=str, default="full_chat", choices=["full_chat", "chat_polish", "dolly", "local", "greetings"])
    parser.add_argument("--input", type=str, default=None, help="Local file/dir when --source local")
    parser.add_argument("--max_rows", type=int, default=15000)
    parser.add_argument("--codec", type=str, default="lzma", choices=["lzma", "zlib"])
    parser.add_argument("--block_tokens", type=int, default=65536)
    parser.add_argument("--tokenizer", type=str, default=None, help="Optional BPE tokenizer JSON path (defaults to ByteTokenizer)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    records: list[str] = list(CONVERSATIONAL_QA_RECORDS)
    source_parts: list[str] = [f"conversational_qa({len(CONVERSATIONAL_QA_RECORDS)})"]

    if args.source == "greetings":
        # Focused conversational turns + technical self-knowledge for final polish pass
        records.extend([p.strip() for p in BUILTIN_CORPUS.strip().split("\n\n") if p.strip()])
        source_parts.append("builtin_corpus")
    elif args.source == "chat_polish":
        # Clean conversational Q&A pairs + 120 concise Dolly Q&A rows (<300 chars)
        print("[prepare_dataset] Fetching concise Dolly rows for chat_polish...", flush=True)
        fetched, ok = fetch_dolly_rows(max_rows=2000)
        short_rows = [r for r in fetched if len(r) < 300][:120] if ok else []
        records.extend(short_rows)
        if short_rows:
            source_parts.append(f"dolly_concise({len(short_rows)})")
        else:
            records.extend([p.strip() for p in BUILTIN_CORPUS.strip().split("\n\n") if p.strip()])
            source_parts.append("fallback_builtin")
    elif args.source == "dolly":
        print(f"[prepare_dataset] Fetching up to {args.max_rows} rows from databricks/databricks-dolly-15k...", flush=True)
        fetched, ok = fetch_dolly_rows(max_rows=args.max_rows)
        if ok and fetched:
            records.extend(fetched)
            source_parts.append(f"dolly-15k({len(fetched)})")
        else:
            records.extend([p.strip() for p in BUILTIN_CORPUS.strip().split("\n\n") if p.strip()])
            source_parts.append("fallback_builtin")
    elif args.source == "full_chat":
        print(f"[prepare_dataset] Downloading databricks-dolly-15k + yahma/alpaca-cleaned...", flush=True)
        d_rows, d_ok = fetch_dolly_rows(max_rows=args.max_rows)
        a_rows, a_ok = fetch_alpaca_rows(max_rows=args.max_rows)
        if d_ok and d_rows:
            records.extend(d_rows)
            source_parts.append(f"dolly-15k({len(d_rows)})")
        if a_ok and a_rows:
            records.extend(a_rows)
            source_parts.append(f"alpaca-cleaned({len(a_rows)})")
        if not (d_rows or a_rows):
            records.extend([p.strip() for p in BUILTIN_CORPUS.strip().split("\n\n") if p.strip()])
            source_parts.append("fallback_builtin")
    else:
        if not args.input:
            raise ValueError("--input is required when --source local")
        local_recs = load_local_records(Path(args.input))
        records.extend(local_recs)
        source_parts.append(f"local({len(local_recs)})")

    tok = BPETokenizer.load(args.tokenizer) if args.tokenizer else ByteTokenizer(512)
    stats = compress_texts_to_mdata(
        texts=records,
        out_path=args.out,
        tokenizer=tok,
        block_tokens=args.block_tokens,
        codec=args.codec,
    )
    with CompressedDatasetStream(args.out) as stream:
        verified = stream.verify_roundtrip()

    elapsed = time.perf_counter() - t0
    print("\n=== Compressed Dataset (.mdata) Audit ===")
    print(f"  Source             : {' + '.join(source_parts)}")
    print(f"  Output Path        : {stats['out_path']}")
    print(f"  Codec              : {stats['codec']} (block_tokens={stats['block_tokens']})")
    print(f"  Records Kept       : {stats['records_kept']:,} (dedup removed: {stats['dedup_removed']:,})")
    print(f"  Raw UTF-8 Size     : {stats['raw_utf8_bytes'] / (1024**2):.2f} MiB ({stats['raw_utf8_bytes']:,} bytes)")
    print(f"  Compressed .mdata  : {stats['compressed_bytes'] / (1024**2):.2f} MiB ({stats['compressed_bytes']:,} bytes)")
    print(f"  Compression Ratio  : {stats['compression_ratio']:.2f}x ({stats['bits_per_char']:.2f} bits/char)")
    print(f"  Total Tokens       : {stats['total_tokens']:,} across {stats['num_blocks']} blocks")
    print(f"  Roundtrip Verified : {verified}")
    print(f"  Elapsed            : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
