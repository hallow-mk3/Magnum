from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import (
    ByteTokenizer,
    EWSRQATTrainer,
    ExpertLB2Store,
    FastLB2InferenceEngine,
    MagnumModel,
    dual_svid_compress,
    littlebit2_linear_forward,
    magnum_micro_config,
    pack_signs_np,
    packed_linear_forward,
    reconstruct_dense,
    select_device,
    unpack_signs_np,
    unpack_signs_torch,
)


def test_bit_packing() -> None:
    rng = np.random.default_rng(7)
    mat = rng.choice([-1.0, 1.0], size=(64, 96)).astype(np.float32)
    packed = pack_signs_np(mat)
    assert packed.dtype == np.uint8 and packed.shape == (64, 12)

    unpacked_np = unpack_signs_np(packed)
    assert np.array_equal(mat, unpacked_np), "NumPy pack/unpack mismatch"

    unpacked_t = unpack_signs_torch(torch.from_numpy(packed), dtype=torch.float32).numpy()
    assert np.array_equal(mat, unpacked_t), "PyTorch pack/unpack mismatch"
    print("[PASS] Test 1: Bit-pack/unpack exact bit-identity (NumPy & PyTorch)")


def test_factorized_matmul() -> None:
    torch.manual_seed(11)
    W = torch.randn(256, 192, dtype=torch.float32)
    packed = dual_svid_compress(W, rank=32, use_itq=True, n_itq_iters=16)
    W_hat = reconstruct_dense(packed, device="cpu", dtype=torch.float32)

    x = torch.randn(4, 16, 192, dtype=torch.float32)
    y_dense = x @ W_hat.t()
    y_packed = packed_linear_forward(x, packed)

    B_U = torch.from_numpy(unpack_signs_np(packed.B_U_packed))
    B_V = torch.from_numpy(unpack_signs_np(packed.B_V_packed))
    h = torch.from_numpy(packed.h).float()
    g = torch.from_numpy(packed.g).float()
    l = torch.from_numpy(packed.l).float()
    y_fact = littlebit2_linear_forward(x, B_U, B_V, h, g, l)

    diff1 = float((y_dense - y_packed).abs().max().item())
    diff2 = float((y_dense - y_fact).abs().max().item())
    assert diff1 < 1e-3, f"packed_linear_forward mismatch: {diff1}"
    assert diff2 < 1e-3, f"littlebit2_linear_forward mismatch: {diff2}"
    print(f"[PASS] Test 2: Factorized matmul matches dense reconstruction (max_diff={max(diff1, diff2):.2e})")


def _make_spiky_powerlaw_matrix(size: int = 1024, eff_rank: int = 128, seed: int = 42) -> torch.Tensor:
    """Create a realistic LLM-like weight matrix with power-law spectrum and spiky coherent singular vectors."""
    gen = torch.Generator().manual_seed(seed)
    # Heavy-tailed coherent rows create spiky singular vectors that challenge unrotated binarization
    spikes_u = torch.exp(torch.randn(size, 1, generator=gen) * 1.1)
    spikes_v = torch.exp(torch.randn(size, 1, generator=gen) * 1.1)
    U_raw = torch.randn(size, eff_rank, generator=gen) * spikes_u
    V_raw = torch.randn(size, eff_rank, generator=gen) * spikes_v
    U_q, _ = torch.linalg.qr(U_raw)
    V_q, _ = torch.linalg.qr(V_raw)
    s = (torch.arange(1, eff_rank + 1, dtype=torch.float32) ** -0.7)
    W = (U_q * s[None, :]) @ V_q.t()
    return W / W.std()


def test_joint_itq_vs_dual_svid() -> None:
    W = _make_spiky_powerlaw_matrix(size=1024, eff_rank=192, seed=2026)
    w_energy = float(W.pow(2).sum().item())

    # Ranks corresponding to ~0.10, ~0.25, and ~0.50 bpw on a 1024x1024 matrix
    benchmarks = [
        ("0.10 bpw", 40),
        ("0.25 bpw", 112),
        ("0.50 bpw", 240),
    ]
    print("[INFO] Test 3: LittleBit-2 (Joint-ITQ) vs LittleBit-1 (Dual-SVID) on spiky 1024x1024 matrix")
    for label, rank in benchmarks:
        p_lb1 = dual_svid_compress(W, rank=rank, use_itq=False, als_iters=6)
        p_lb2 = dual_svid_compress(W, rank=rank, use_itq=True, n_itq_iters=25, als_iters=6, seed=rank)

        W_1 = reconstruct_dense(p_lb1, dtype=torch.float32)
        W_2 = reconstruct_dense(p_lb2, dtype=torch.float32)

        mse_1 = float((W - W_1).pow(2).mean().item())
        mse_2 = float((W - W_2).pow(2).mean().item())
        ret_1 = 1.0 - float((W - W_1).pow(2).sum().item()) / w_energy
        ret_2 = 1.0 - float((W - W_2).pow(2).sum().item()) / w_energy
        actual_bpw = (p_lb2.byte_size * 8.0) / W.numel()

        print(
            f"  {label} (r={rank:3d}, actual={actual_bpw:.3f} bpw): "
            f"LB1 MSE={mse_1:.5f} (energy={ret_1*100:.2f}%) | "
            f"LB2 MSE={mse_2:.5f} (energy={ret_2*100:.2f}%)"
        )
        assert mse_2 < mse_1, f"Expected Joint-ITQ MSE ({mse_2}) < Dual-SVID MSE ({mse_1}) at {label}"
        assert ret_2 > ret_1, f"Expected Joint-ITQ spectral energy ({ret_2}) > Dual-SVID ({ret_1}) at {label}"
    print("[PASS] Test 3: LittleBit-2 Joint-ITQ strictly beats unrotated Dual-SVID across all bitrates")


def test_micro_e2e_training() -> None:
    tmp_dir = ROOT / "checkpoints" / "_test_micro"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    try:
        cfg = magnum_micro_config()
        device = select_device("auto", verbose=True)

        store = ExpertLB2Store.initialize_store(cfg, tmp_dir, seed=99, chunk_size=16, progress=False)
        model = MagnumModel(cfg, store)
        model.save_backbone(tmp_dir, use_itq=True)

        # Force 3 cluster rotations + Joint-ITQ commits across 15 steps
        trainer = EWSRQATTrainer(model, device=device, max_resident_experts=8, itq_iters=6, cluster_window_steps=5)
        summary = trainer.train(
            steps=15,
            seq_len=48,
            batch_size=2,
            lr=3e-3,
            flush_every=5,
            save_dir=tmp_dir,
            verbose=True,
        )
        store.close()

        assert summary["initial_loss"] is not None and summary["final_loss"] is not None
        assert summary["final_loss"] < summary["initial_loss"] * 0.75, (
            f"Loss did not drop enough: {summary['initial_loss']:.4f} -> {summary['final_loss']:.4f}"
        )
        assert summary["total_joint_itq_commits"] > 0, "Expected Joint-ITQ commits to occur"

        audit = ExpertLB2Store.verify_store(tmp_dir, sample_experts=8)
        assert audit["verified"] is True

        reloaded = MagnumModel.load_from_dir(tmp_dir, readonly=True)
        tok = ByteTokenizer(cfg.vocab_size)
        # Verify zero save/reload loss jump (exact QAT packing preserves trained weights)
        from magnum.trainer import WindowedClusterBank, _forward_layer_with_cluster
        probe_ids = torch.tensor([tok.encode("LittleBit-2 compression ")], dtype=torch.long, device=device)
        reloaded.to(device)
        cb_pre = WindowedClusterBank(model, device=device, resident_device=device)
        cb_pre.load_window(0)
        cb_post = WindowedClusterBank(reloaded, device=device, resident_device=device)
        cb_post.load_window(0)
        with torch.no_grad():
            h1 = model.embed_tokens(probe_ids[:, :-1].to(device))
            h2 = reloaded.embed_tokens(probe_ids[:, :-1])
            for i in range(cfg.num_layers):
                h1, _ = _forward_layer_with_cluster(model.layers[i], h1, model.rope, cb_pre.bundles[i], cb_pre.c_size)
                h2, _ = _forward_layer_with_cluster(reloaded.layers[i], h2, reloaded.rope, cb_post.bundles[i], cb_post.c_size)
            l1 = torch.nn.functional.cross_entropy(model.lm_head(model.final_norm(h1)).view(-1, cfg.vocab_size), probe_ids[:, 1:].reshape(-1)).item()
            l2 = torch.nn.functional.cross_entropy(reloaded.lm_head(reloaded.final_norm(h2)).view(-1, cfg.vocab_size), probe_ids[:, 1:].reshape(-1)).item()
        assert abs(l1 - l2) < 0.05, f"Save/reload loss jump detected: before={l1:.4f}, after={l2:.4f}"
        print(f"[PASS] Test 4a: Exact QAT save/reload consistency (before={l1:.4f}, after={l2:.4f})")

        p_ids = tok.encode("LittleBit-2 ")
        out_ids = reloaded.generate(
            p_ids,
            max_new_tokens=20,
            temperature=0.7,
            top_k=16,
            device=device,
        )
        if device.type == "cuda":
            eng = FastLB2InferenceEngine(reloaded, device=device)
            ids_std, _ = eng.generate(p_ids, max_new_tokens=20, temperature=0.0, speculative_k=0)
            ids_spec, st_spec = eng.generate(p_ids, max_new_tokens=20, temperature=0.0, draft_layers=2, speculative_k=4)
            assert ids_std == ids_spec, f"Greedy speculative mismatch: {ids_std} != {ids_spec}"
            print(f"[PASS] Test 4b: FastLB2InferenceEngine lossless greedy spec-decode match ({st_spec['tok_per_sec']:.1f} tok/s)")
        reloaded.store.close()
        decoded = tok.decode(out_ids)
        assert len(out_ids) > len(tok.encode("LittleBit-2 "))
        print(
            f"[PASS] Test 4: Micro E2E training ({summary['initial_loss']:.3f} -> {summary['final_loss']:.3f}), "
            f"evictions={summary['evictions_committed']}, generated={decoded!r}"
        )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    test_bit_packing()
    test_factorized_matmul()
    test_joint_itq_vs_dual_svid()
    test_micro_e2e_training()
    print("\nALL LITTLEBIT-2 & EWS-RQAT VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
