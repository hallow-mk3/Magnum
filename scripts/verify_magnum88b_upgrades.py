from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magnum import (
    BPETokenizer,
    CompressedDatasetStream,
    EWSRQATTrainer,
    ExpertLB2Store,
    FastLB2InferenceEngine,
    MagnumConfig,
    MagnumModel,
    compress_texts_to_mdata,
    load_tokenizer,
    magnum_88b_config,
    select_device,
)


def _micro_bpe_config(tok_path: Path) -> MagnumConfig:
    return MagnumConfig(
        name="magnum-88b-micro",
        vocab_size=16384,
        max_seq_len=1024,
        num_layers=2,
        d_model=128,
        num_heads=4,
        num_kv_heads=2,
        d_ff=256,
        num_experts=16,
        top_k=2,
        cluster_size=4,
        active_clusters=1,
        router_rank=32,
        expert_lb2_rank=16,
        backbone_lb2_rank=32,
        aux_loss_weight=0.01,
        surrogate="ste",
        tanh_beta=2.0,
        tie_word_embeddings=True,
        tokenizer_path=str(tok_path),
        trained_clusters=[0, 1],
    )


def test_bpe_and_mdata(tok_path: Path, tmp_dir: Path) -> None:
    tok = BPETokenizer.load(tok_path)
    assert tok.vocab_size == 16384, f"Expected vocab_size=16384, got {tok.vocab_size}"
    code = "def add(x: int, y: int) -> int:\n    return x + y\n"
    ids = tok.encode(code, add_bos=True, add_eos=True)
    assert ids[0] == tok.BOS_ID and ids[-1] == tok.EOS_ID
    assert tok.decode(ids, skip_special=True) == code

    mdata_file = tmp_dir / "code_test.mdata"
    compress_texts_to_mdata(
        texts=[code * 20, "User: write python\nAssistant: print('hi')"] * 4,
        out_path=mdata_file,
        tokenizer=tok,
        block_tokens=1024,
        codec="lzma",
    )
    with CompressedDatasetStream(mdata_file) as stream:
        assert stream.vocab_size == 16384
        assert stream.verify_roundtrip(), "BPE .mdata roundtrip failed"
    print("[PASS] Test 1: BPE-16K tokenizer + uint16 .mdata compression roundtrip")


def test_config_tying_and_persistence(tok_path: Path, tmp_dir: Path) -> None:
    cfg88 = magnum_88b_config(tokenizer_path=str(tok_path))
    actual = cfg88.actual_param_breakdown()["total_actual_params"]
    nominal = cfg88.nominal_param_breakdown()["total_nominal_params"]
    assert 87e9 < actual < 89e9, f"Unexpected actual params: {actual}"
    assert 1.02e12 < nominal < 1.04e12, f"Unexpected nominal params: {nominal}"

    ckpt_dir = tmp_dir / "ckpt"
    cfg = _micro_bpe_config(tok_path)
    store = ExpertLB2Store.initialize_store(cfg, ckpt_dir, seed=7, progress=False)
    model = MagnumModel(cfg, store)
    assert model.lm_head.weight is model.embed_tokens.weight, "Word embeddings not tied"
    assert model.mtp_share_lm_head is True, "Expected shared-LM-head MTP heads"
    assert model.mtp_heads[0].out.weight.shape == (cfg.d_model, 128)
    model.save_backbone(ckpt_dir, use_itq=False)
    store.close()

    reloaded = MagnumModel.load_from_dir(ckpt_dir, readonly=True)
    assert reloaded.lm_head.weight is reloaded.embed_tokens.weight, "Reloaded model lost tied weights"
    assert reloaded.mtp_share_lm_head is True
    assert reloaded.config.trained_clusters == [0, 1]
    assert reloaded.layers[0].router.allowed_clusters == [0, 1]
    loaded_tok = load_tokenizer(reloaded.config, checkpoint_dir=ckpt_dir)
    assert isinstance(loaded_tok, BPETokenizer)
    reloaded.store.close()
    print("[PASS] Test 2: Tied embeddings, shared-head MTP, Magnum-88B accounting & persistence")


def test_grad_accum_chunked_ce_and_domain_clusters(tok_path: Path, tmp_dir: Path) -> None:
    ckpt_dir = tmp_dir / "ckpt"
    device = select_device("auto", verbose=False)
    model = MagnumModel.load_from_dir(ckpt_dir, readonly=False)

    try:
        trainer = EWSRQATTrainer(
            model=model,
            device=device,
            cluster_window_steps=2,
            itq_iters=2,
            allowed_clusters=[0, 1],
        )
        # seq_len=640 (> 512 chunk_tokens) exercises chunked LM-head CE + grad_accum_steps=2
        summary = trainer.train(
            steps=4,
            seq_len=640,
            batch_size=1,
            grad_accum_steps=2,
            lr=8e-4,
            data_path=str(tmp_dir / "code_test.mdata"),
            save_dir=ckpt_dir,
            verbose=False,
        )
        touched = trainer.cluster_bank.unique_experts_touched
        assert len(touched) > 0, "Expected touched experts"
        # cluster_size=4 -> clusters {0, 1} cover expert IDs 0..7 only
        assert all(0 <= e_id < 8 for _, e_id in touched), f"Unexpected expert outside clusters [0, 1]: {touched}"
        assert summary["grad_accum_steps"] == 2
        assert summary["trained_clusters"] == [0, 1]
        assert summary["final_loss"] is not None and summary["final_loss"] > 0.0

        # Verify FastLB2InferenceEngine respects domain masking and shared MTP heads
        tok = load_tokenizer(model.config, checkpoint_dir=ckpt_dir)
        prompt_ids = tok.encode("def add(x, y):", add_bos=True, add_eos=False)
        if device.type == "cuda":
            engine = FastLB2InferenceEngine(model, device=device, max_cache_len=256)
            out_ids, stats = engine.generate(prompt_ids, max_new_tokens=16, speculative_k=4, temperature=0.8)
            assert len(out_ids) > len(prompt_ids)
            for l_idx, cl in enumerate(engine.active_clusters):
                assert cl is not None and cl.cluster_id in (0, 1), f"Layer {l_idx} routed to masked cluster {cl}"
            decoded = tok.decode(out_ids[len(prompt_ids) :], skip_special=True)
            assert isinstance(decoded, str)
            print(
                f"[PASS] Test 3: Chunked CE (seq=640), grad_accum=2, cluster masking [0,1], "
                f"& FastLB2 CUDA inference ({stats['tok_per_sec']:.1f} tok/s)"
            )
        else:
            out_ids = model.generate(prompt_ids, max_new_tokens=16, device=device)
            assert len(out_ids) > len(prompt_ids)
            print("[PASS] Test 3: Chunked CE (seq=640), grad_accum=2, cluster masking [0,1], & CPU inference")
    finally:
        model.store.close()


def main() -> None:
    tok_path = ROOT / "data" / "tokenizer_bpe16k.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"{tok_path} not found. Run scripts/train_bpe_tokenizer.py first.")

    with tempfile.TemporaryDirectory(prefix="magnum88b_test_") as td:
        tmp_dir = Path(td)
        test_bpe_and_mdata(tok_path, tmp_dir)
        test_config_tying_and_persistence(tok_path, tmp_dir)
        test_grad_accum_chunked_ce_and_domain_clusters(tok_path, tmp_dir)
    print("[PASS] All Magnum-88B upgrade tests passed!")


if __name__ == "__main__":
    main()
