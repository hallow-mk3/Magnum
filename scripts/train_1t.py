from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import EWSRQATTrainer, ExpertLB2Store, MagnumModel, select_device


def _system_ram_used_gb() -> tuple[float, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    total = stat.ullTotalPhys / (1024**3)
    avail = stat.ullAvailPhys / (1024**3)
    return total - avail, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Magnum-88B using EWS-RQAT + LittleBit-2.")
    parser.add_argument("--checkpoint", type=str, default=str(ROOT / "checkpoints" / "magnum_1t"))
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--max_resident_experts", type=int, default=512)
    parser.add_argument("--low_vram", action="store_true", help="Force layer-streamed CPU offload (<200 MB VRAM)")
    parser.add_argument("--itq_iters", type=int, default=4)
    parser.add_argument("--cluster_window_steps", type=int, default=50)
    parser.add_argument("--clusters", type=str, default=None, help="Comma-separated domain cluster IDs (e.g. 0,1,2,3)")
    parser.add_argument("--mtp_loss_weight", type=float, default=0.5)
    parser.add_argument("--draft_layers", type=int, default=4)
    parser.add_argument("--draft_loss_weight", type=float, default=0.0)
    parser.add_argument("--router_guided_window", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    allowed_clusters = (
        [int(x.strip()) for x in args.clusters.split(",") if x.strip()]
        if args.clusters
        else None
    )

    ckpt = Path(args.checkpoint)
    if not (ckpt / "manifest.json").exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt}. Run scripts/build_1t.py first.")

    device = select_device(args.device, verbose=True)
    model = MagnumModel.load_from_dir(ckpt, readonly=False)
    params = model.config.nominal_param_breakdown()
    actual_params = model.config.actual_param_breakdown()
    actual_active = model.config.actual_active_params_per_token()
    print(
        f"[train_1t] Loaded {model.config.name} "
        f"({actual_params['total_actual_params']:,} actual / {actual_active:,} active | "
        f"{params['total_nominal_params']:,} nominal graph | working_set={args.max_resident_experts} experts)"
    )

    trainer = EWSRQATTrainer(
        model=model,
        device=device,
        max_resident_experts=args.max_resident_experts,
        itq_iters=args.itq_iters,
        gpu_resident=False if args.low_vram else None,
        cluster_window_steps=args.cluster_window_steps,
        mtp_loss_weight=args.mtp_loss_weight,
        draft_layers=args.draft_layers,
        draft_loss_weight=args.draft_loss_weight,
        router_guided_window=args.router_guided_window,
        allowed_clusters=allowed_clusters,
    )
    print(f"[train_1t] Mode: {trainer.mode_label}", flush=True)
    summary = trainer.train(
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        lr=args.lr,
        data_path=args.data_path,
        seed=args.seed,
        flush_every=args.flush_every if hasattr(args, "flush_every") else 50,
        save_dir=ckpt,
        verbose=True,
        grad_accum_steps=args.grad_accum,
    )
    model.store.close()

    audit = ExpertLB2Store.verify_store(ckpt, sample_experts=8)
    used_ram, total_ram = _system_ram_used_gb()
    peak_vram = max((h["peak_vram_mb"] for h in summary["history"]), default=0.0)

    print("\n=== Magnum-88B Training Summary ===")
    print(f"  Steps Completed       : {summary['steps']}")
    print(f"  Initial -> Final Loss : {summary['initial_loss']:.4f} -> {summary['final_loss']:.4f}")
    print(f"  Total Train Time      : {summary['total_time_sec']:.2f}s")
    print(f"  Unique Experts Touched: {summary['unique_experts_touched']}")
    print(f"  Joint-ITQ Disk Commits: {summary['total_joint_itq_commits']} (evictions={summary['evictions_committed']}, flushes={summary['flushes_committed']})")
    print(f"  Peak GPU VRAM Used    : {peak_vram:.1f} MiB")
    print(f"  System RAM Used       : {used_ram:.2f} / {total_ram:.2f} GiB")
    print(f"  Verified Disk Store   : {audit['total_disk_gib']:.3f} GiB ({audit['effective_bpw']:.4f} bpw)")


if __name__ == "__main__":
    main()
