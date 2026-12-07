from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import BPETokenizer, ExpertLB2Store, MagnumModel, magnum_1t_config, magnum_88b_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify Magnum LittleBit-2 checkpoint store.")
    parser.add_argument("--preset", type=str, default="88b", choices=["88b", "1t"])
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default=str(ROOT / "data" / "tokenizer_bpe16k.json"))
    parser.add_argument("--clusters", type=str, default=None, help="Comma-separated initial domain cluster IDs (e.g. 0,1,2,3)")
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Overwrite existing checkpoint directory")
    args = parser.parse_args()

    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else ROOT / "checkpoints" / ("magnum_88b" if args.preset == "88b" else "magnum_1t")
    )

    if out_dir.exists():
        if args.force:
            shutil.rmtree(out_dir)
        elif (out_dir / "manifest.json").exists():
            print(f"[build_1t] Checkpoint already exists at {out_dir}. Auditing...")
            audit = ExpertLB2Store.verify_store(out_dir, sample_experts=16)
            for k, v in audit.items():
                print(f"  {k}: {v}")
            return

    if args.preset == "88b":
        tok_src = Path(args.tokenizer)
        if not tok_src.exists():
            raise FileNotFoundError(
                f"BPE tokenizer not found at {tok_src}. Run scripts/train_bpe_tokenizer.py first."
            )
        bpe = BPETokenizer.load(tok_src)
        clusters = (
            [int(x.strip()) for x in args.clusters.split(",") if x.strip()]
            if args.clusters is not None
            else [0, 1, 2, 3]
        )
        seq_len = args.seq_len or 1024
        cfg = magnum_88b_config(
            vocab_size=bpe.vocab_size,
            max_seq_len=seq_len,
            tokenizer_path="tokenizer_bpe16k.json",
            trained_clusters=clusters,
        )
    else:
        cfg = magnum_1t_config()
        if args.seq_len:
            cfg.max_seq_len = args.seq_len
        if args.clusters is not None:
            cfg.trained_clusters = [int(x.strip()) for x in args.clusters.split(",") if x.strip()]

    params = cfg.nominal_param_breakdown()
    actual = cfg.actual_param_breakdown()
    actual_active = cfg.actual_active_params_per_token()
    storage = cfg.lb2_storage_breakdown()

    print(f"=== {cfg.name} Architecture & LittleBit-2 Compression Plan ===")
    print(f"  Actual Stored Params : {actual['total_actual_params']:,} ({actual['total_actual_params'] / 1e9:.2f} B)")
    print(f"  Actual Active/Token  : {actual_active:,} ({actual_active / 1e6:.2f} M)")
    print(f"  Nominal Dense Shape  : {params['total_nominal_params']:,} ({params['total_nominal_params'] / 1e12:.4f} T)")
    print(f"  Vocab / Max Seq Len  : {cfg.vocab_size:,} / {cfg.max_seq_len} (tied={cfg.tie_word_embeddings})")
    print(f"  Domain Clusters      : {cfg.trained_clusters}")
    print(f"  Sparse Experts       : {cfg.num_layers} layers x {cfg.num_experts} experts = {cfg.num_layers * cfg.num_experts:,}")
    print(f"  Bytes / Expert       : {storage['bytes_per_expert']:,} bytes (rank={cfg.expert_lb2_rank})")
    print(f"  Expected Sparse Disk : {storage['sparse_lb2_gib']:.3f} GiB ({storage['sparse_bpw']:.4f} bpw)")
    print(f"  FP16 Baseline Size   : {storage['fp16_tb']:.3f} TB")

    t0 = time.perf_counter()
    store = ExpertLB2Store.initialize_store(cfg, out_dir, seed=args.seed, chunk_size=64, progress=True)
    if args.preset == "88b":
        shutil.copy2(tok_src, out_dir / "tokenizer_bpe16k.json")
    print(f"[build_1t] Initializing and LittleBit-2 packing {cfg.num_layers}-layer shared backbone...")
    model = MagnumModel(cfg, store)
    model.save_backbone(out_dir, use_itq=False)
    store.close()

    audit = ExpertLB2Store.verify_store(out_dir, sample_experts=16)
    elapsed = time.perf_counter() - t0
    print(f"\n=== {cfg.name} Verified Disk Audit ===")
    print(f"  Verified             : {audit['verified']}")
    print(f"  Total Experts        : {audit['total_experts']:,}")
    print(f"  Actual Stored Params : {actual['total_actual_params']:,}")
    print(f"  Nominal Params       : {audit['nominal_total_params']:,}")
    print(f"  Sparse Shards Size   : {audit['actual_sparse_gib']:.3f} GiB")
    print(f"  Backbone Size        : {audit['backbone_mib']:.2f} MiB")
    print(f"  Total .lb2 On Disk   : {audit['total_disk_gib']:.3f} GiB")
    print(f"  Effective Bitrate    : {audit['effective_bpw']:.4f} bits/nominal weight")
    print(f"  Compression vs FP16  : {(audit['nominal_total_params'] * 2) / audit['total_disk_bytes']:.1f}x")
    print(f"  Build Time           : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
