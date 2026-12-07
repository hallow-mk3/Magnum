from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import FastLB2InferenceEngine, MagnumModel, load_tokenizer, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from Magnum-88B stored in LittleBit-2 format.")
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints" / "magnum_1t"))
    parser.add_argument("--prompt", type=str, default="LittleBit-2 compression ")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--draft_layers", type=int, default=4)
    parser.add_argument("--speculative_k", type=int, default=8)
    parser.add_argument("--no_speculative", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    device = select_device(args.device, verbose=True)

    t0 = time.perf_counter()
    model = MagnumModel.load_from_dir(ckpt, readonly=True)
    engine = FastLB2InferenceEngine(model, device=device) if device.type == "cuda" else None
    load_sec = time.perf_counter() - t0

    tok = load_tokenizer(model.config, checkpoint_dir=ckpt)
    prompt_ids = tok.encode(args.prompt, add_bos=True, add_eos=False)
    spec_k = 0 if args.no_speculative else args.speculative_k

    if engine is not None:
        out_ids, stats = engine.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            draft_layers=args.draft_layers,
            speculative_k=spec_k,
        )
        gen_sec = stats["elapsed_sec"]
        tok_s = stats["tok_per_sec"]
        accept = stats["draft_accept_rate"] * 100.0
    else:
        t1 = time.perf_counter()
        out_ids = model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )
        gen_sec = time.perf_counter() - t1
        tok_s = args.max_new_tokens / max(gen_sec, 1e-6)
        accept = 0.0

    model.store.close()

    generated_only = tok.decode(out_ids[len(prompt_ids) :])
    full_text = tok.decode(out_ids)
    print(
        f"\n[generate_1t] Loaded in {load_sec:.2f}s | Generated {len(out_ids) - len(prompt_ids)} tokens "
        f"in {gen_sec:.3f}s ({tok_s:.1f} tok/s | accept={accept:.1f}%)"
    )
    print(f"Prompt    : {args.prompt!r}")
    print(f"Generated : {generated_only!r}")
    print(f"Full Text : {full_text}")


if __name__ == "__main__":
    main()
