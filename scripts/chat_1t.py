from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import FastLB2InferenceEngine, MagnumModel, load_tokenizer, select_device


def _trim_history(history: str, user_msg: str, tok, max_prompt_tokens: int) -> str:
    cur = history
    candidate = f"{cur}User: {user_msg.strip()}\nAssistant: "
    while cur and len(tok.encode(candidate, add_bos=True, add_eos=False)) > max_prompt_tokens:
        nxt = cur.find("User:", 1)
        if nxt == -1:
            cur = ""
        else:
            cur = cur[nxt:]
        candidate = f"{cur}User: {user_msg.strip()}\nAssistant: "
    return candidate


def run_turn(
    model: MagnumModel,
    tok,
    history: str,
    user_msg: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device,
    engine: FastLB2InferenceEngine | None = None,
    draft_layers: int = 4,
    speculative_k: int = 8,
) -> tuple[str, str, dict]:
    budget = max(32, model.config.max_seq_len - max_new_tokens - 2)
    turn_prompt = _trim_history(history, user_msg, tok, budget)

    prompt_ids = tok.encode(turn_prompt, add_bos=True, add_eos=False)
    if len(prompt_ids) > budget:
        prompt_ids = prompt_ids[-budget:]
    if engine is not None:
        out_ids, stats = engine.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            stop_token_ids=(tok.EOS_ID,),
            draft_layers=draft_layers,
            speculative_k=speculative_k,
        )
    else:
        t0 = time.perf_counter()
        out_ids = model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
            stop_token_ids=(tok.EOS_ID,),
        )
        dt = time.perf_counter() - t0
        n_gen = len(out_ids) - len(prompt_ids)
        stats = {
            "generated_tokens": n_gen,
            "elapsed_sec": dt,
            "tok_per_sec": n_gen / max(dt, 1e-6),
            "draft_accept_rate": 0.0,
            "peak_vram_mb": 0.0,
        }

    new_ids = out_ids[len(prompt_ids) :]
    reply = tok.decode(new_ids, skip_special=True)
    if "\nUser:" in reply:
        reply = reply.split("\nUser:", 1)[0]
    reply = reply.strip()
    updated_history = f"{turn_prompt}{reply}\n"
    return reply, updated_history, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive chat with Magnum-88B stored in LittleBit-2 format.")
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints" / "magnum_1t"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--draft_layers", type=int, default=4)
    parser.add_argument("--speculative_k", type=int, default=8)
    parser.add_argument("--no_speculative", action="store_true")
    parser.add_argument("--once", type=str, default=None, help="Single-turn non-interactive prompt")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if not (ckpt / "manifest.json").exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt}. Run scripts/build_1t.py first.")

    device = select_device(args.device, verbose=True)
    t0 = time.perf_counter()
    model = MagnumModel.load_from_dir(ckpt, readonly=True)
    engine = FastLB2InferenceEngine(model, device=device) if device.type == "cuda" else None
    load_sec = time.perf_counter() - t0
    tok = load_tokenizer(model.config, checkpoint_dir=ckpt)
    params = model.config.nominal_param_breakdown()["total_nominal_params"]
    actual = model.config.actual_param_breakdown()["total_actual_params"]
    spec_k = 0 if args.no_speculative else args.speculative_k

    print(
        f"[chat_1t] Loaded {model.config.name} ({actual / 1e9:.2f}B actual / {params:,} nominal) in {load_sec:.2f}s | "
        f"engine={'FastLB2-BF16(spec_k=' + str(spec_k) + ')' if engine else 'CPU-Stream'}"
    )

    history = ""
    try:
        if args.once is not None:
            reply, _, stats = run_turn(
                model,
                tok,
                history,
                args.once,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
                device,
                engine=engine,
                draft_layers=args.draft_layers,
                speculative_k=spec_k,
            )
            print(f"You: {args.once}")
            print(f"{model.config.name}: {reply}")
            print(
                f"[stats] {stats['generated_tokens']} tokens in {stats['elapsed_sec']:.3f}s "
                f"({stats['tok_per_sec']:.1f} tok/s) | accept={stats['draft_accept_rate']*100:.1f}% | "
                f"vram={stats['peak_vram_mb']:.1f}MB"
            )
            return

        print("Commands: /reset (clear history), /stats (model info), /quit (exit)\n")
        while True:
            try:
                user_msg = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_msg:
                continue
            if user_msg.lower() in {"/quit", "/exit"}:
                break
            if user_msg.lower() == "/reset":
                history = ""
                print("[chat_1t] Conversation history cleared.\n")
                continue
            if user_msg.lower() == "/stats":
                st = model.config.lb2_storage_breakdown()
                print(
                    f"[stats] nominal_params={params:,} | disk={st['total_lb2_gib']:.3f} GiB "
                    f"({st['overall_bpw']:.4f} bpw) | device={device}\n"
                )
                continue

            reply, history, stats = run_turn(
                model,
                tok,
                history,
                user_msg,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
                device,
                engine=engine,
                draft_layers=args.draft_layers,
                speculative_k=spec_k,
            )
            print(f"{model.config.name}: {reply}")
            print(
                f"  ({stats['generated_tokens']} tok in {stats['elapsed_sec']:.3f}s | "
                f"{stats['tok_per_sec']:.1f} tok/s | accept={stats['draft_accept_rate']*100:.1f}%)\n"
            )
    finally:
        model.store.close()


if __name__ == "__main__":
    main()
