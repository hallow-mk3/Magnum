# Magnum-1T: 1-Trillion-Parameter Model Trained & Stored via Samsung LittleBit-2

**Magnum-1T** is a PyTorch research and systems implementation combining **Samsung Research's LittleBit-2** sub-1-bit compression (*ICML 2026*) with **EWS-RQAT (Elastic Working-Set Rotated Quantization-Aware Training)** and **Layer-Streamed Checkpointing** to build, store, train, and run inference on a **1.032-Trillion-parameter** Sparse MoE Transformer directly on a single consumer laptop.

---

## 1. Samsung LittleBit-2 Math Implemented

Dense weight matrices $W \in \mathbb{R}^{m \times n}$ are compressed to sub-1-bit factorized form with multi-scale compensation:

$$\widehat{W} = \operatorname{diag}(h) \cdot \operatorname{sign}(U) \cdot \operatorname{diag}(\ell) \cdot \operatorname{sign}(V)^T \cdot \operatorname{diag}(g)$$

- **Bit-Packed Binary Latents**: $\operatorname{sign}(U) \in \{-1, +1\}^{m \times r}$ and $\operatorname{sign}(V) \in \{-1, +1\}^{n \times r}$ are packed into contiguous `uint8` bit-words (`np.packbits` / vectorized bitwise GPU unpack).
- **Multi-Scale ALS Compensation**: $h \in \mathbb{R}^m$, $g \in \mathbb{R}^n$, and $\ell \in \mathbb{R}^r$ are fit in $O(r^2(m + n))$ without ever materializing dense $m \times n$ matrices.
- **Dual-SVID**: Initializes signs and scale envelopes from truncated SVD of dense weights.
- **Internal Latent Rotation + Joint-ITQ** (*LittleBit-2*): Raw SVD singular vectors are spiky and coherent, creating severe binary rounding error. Because $UV^T = (UR)(VR)^T$ for any orthogonal matrix $R \in O(r)$, `joint_itq_align` alternates hypercube projection and orthogonal Procrustes SVD on $Z = [U; V]$ to align latent coordinates with the binary hypercube diagonals at **zero inference overhead**.

---

## 2. How 1.032 Trillion Parameters Fit & Train on a Laptop

| Component | Configuration | Dense FP16 Baseline | Magnum-1T LittleBit-2 |
|---|---|---|---|
| **Architecture** | 32 layers, `d_model=2048`, `d_ff=2560`, GQA (16Q/4KV), `2048` experts/layer (`top_k=2`) + 1 shared expert | **1,031,650,019,328** params (**2.06 TB**) | **~11.90 GiB** on disk (~`0.099 bpw`) |
| **Sparse Experts (65,536 total)** | Rank `r=96` bit-packed SwiGLU (`gate, up, down`) | 2.06 TB | **11.848 GiB** (`194,112 B/expert`, `0.0987 bpw`) |
| **Shared Backbone (32 layers)** | Rank `r=128` LittleBit-2 attention + shared experts + factorized routers + embeddings | 1.72 GB | **~50 MiB** (`backbone.lb2`) |
| **Peak VRAM / RAM During Training** | Layer-streamed checkpointing + Elastic Working Set | > 12 TB | **< 300 MiB VRAM**, **< 1.5 GiB RAM** |

### EWS-RQAT (Elastic Working-Set Rotated QAT)
1. **O(1)-Seek Sharded `.lb2` Store** (`magnum/storage.py`): 32 shard files (`experts_layer_00..31.lb2`), each with a 64-byte header and fixed `194,112`-byte expert records.
2. **Elastic Expert Working Set** (`magnum/model.py`): An LRU pool keeps only recently active routed experts in continuous differentiable latent form `(U, V, h, g, l)`. Two-stage **Hierarchical Cluster Routing** (`256 clusters × 8 experts/layer`) keeps per-step active working-set footprint bounded while preserving full 2,048-expert routing capacity via load-balancing across the entire expert bank. When an expert is evicted or flushed, GPU-accelerated **Joint-ITQ** rotates its updated latent factors back into binary hypercube alignment and writes the packed `194 KB` record back to `.lb2`.
3. **Layer-Streamed Checkpointing** (`magnum/trainer.py`): Forward pass streams 1 layer at a time (`no_grad`), storing only `H_0..H_L` layer boundaries; backward recomputes 1 layer at a time from `L-1` down to `0`, updating backbone layers with CPU-resident AdamW-lite and active experts with stateless scale-aware trust-ratio steps (requiring **zero** optimizer state memory for cold experts).

---

## 3. Quickstart

```powershell
# 1. Verify LittleBit-2 math, Joint-ITQ > Dual-SVID benchmark, and micro E2E training
.venv\Scripts\python.exe scripts\verify_littlebit2.py

# 2. Build the 1.032-Trillion-parameter sharded .lb2 checkpoint (~11.9 GiB)
.venv\Scripts\python.exe scripts\build_1t.py

# 3. Prepare & compress a Q&A chat dataset into block-indexed .mdata (LZMA)
.venv\Scripts\python.exe -u scripts\prepare_dataset.py --max_rows 1500 --codec lzma

# 4. Train Magnum-1T on your laptop using EWS-RQAT + streaming .mdata
.venv\Scripts\python.exe -u scripts\train_1t.py --data_path data\magnum_chat.mdata --steps 24 --seq_len 64 --batch_size 1 --device auto

# 5. Talk to Magnum-1T interactively (or generate raw continuations)
.venv\Scripts\python.exe -u scripts\chat_1t.py --device auto
.venv\Scripts\python.exe -u scripts\generate_1t.py --prompt "LittleBit-2 compression " --max_new_tokens 48 --device auto
```

---

## 4. Honest Hardware & Scaling Notes

- **What this solves**: Memory wall (2.06 TB → ~11.9 GiB disk), VRAM wall (< 300 MiB peak), optimizer state wall (zero persistent state for cold experts), and sub-1-bit QAT geometric alignment (Joint-ITQ).
- **What physics still bounds**: Pretraining a 1T model to foundation-model intelligence from scratch requires ~20 trillion tokens ($> 10^{25}$ FLOPs), which would take decades on a single 90W laptop GPU. On a laptop, Magnum-1T is an executable systems & algorithm platform for sub-1-bit 1T architecture training, fine-tuning/adaptation on local corpora (`--data_path`), and disk-streamed inference.
