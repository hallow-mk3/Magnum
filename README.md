# Magnum

### A Factorized 1.032T Dense-Equivalent Sparse MoE on Consumer Hardware

Magnum-88B is an experimental PyTorch research and systems implementation exploring large-scale sparse Mixture-of-Experts architectures using sub-1-bit factorized weight representations.

It combines **Samsung Research's LittleBit-2 compression approach**, quantization-aware training (QAT), hierarchical expert routing, disk-backed expert storage and memory-conscious inference.

The architecture contains **1.032 trillion dense-equivalent parameters**, represented using approximately **88.04 billion factorized degrees of freedom**, with approximately **216.9 million active stored parameters per token**.

The project investigates how a model with an extremely large nominal expert inventory can be stored, trained and executed on a consumer laptop with 8 GB of GPU memory.

> **Project maturity:** Experimental systems and architecture prototype. Storage, selected inference performance and training execution have been measured. Competitive language-model capability has not yet been established through standard downstream benchmarks.

---

## 1. Architecture Overview

| Component | Configuration |
|---|---|
| Architecture | Sparse Mixture-of-Experts Transformer |
| Transformer layers | 32 |
| Hidden dimension | 2,048 |
| Feed-forward dimension | 2,560 |
| Attention | GQA, 16 query heads / 4 KV heads |
| Sparse experts per layer | 2,048 |
| Total sparse experts | 65,536 |
| Expert clusters | 256 clusters × 8 experts per layer |
| Sparse routing | Top-2 experts |
| Shared experts | 1 per layer |
| Sparse expert factorization | LittleBit-2, rank 96 |
| Backbone factorization | LittleBit-2, rank 128 |
| Tokenizer | Byte-level, vocabulary size 512 |
| Maximum sequence length | 256 tokens |

Each layer contains a shared expert and a sparse expert bank.

For each token, the model activates:
- One always-on shared expert.
- Two selected sparse experts within the selected eight-expert cluster.

The router scores the available expert clusters and selects a working cluster for the current inference turn.

### Parameter accounting

| Parameter representation | Count |
|---|---:|
| Dense-equivalent parameter inventory | 1,031,650,019,328 |
| Factorized stored degrees of freedom | ~88.04B |
| Active stored parameters per token | ~216.9M |
| Dense-equivalent active matrix shape | ~1.863B |

The 1.032T figure describes the architecture's dense-equivalent matrix inventory. It does not mean that 1.032 trillion independent scalar parameters are stored.

The model is trained directly using factorized latent representations rather than first training a conventional dense 1T model and compressing it afterward.

---

## 2. LittleBit-2 Factorization

Magnum represents dense-equivalent weight matrices using structured low-rank binary factors and multi-scale compensation.

For a matrix \(W \in \mathbb{R}^{m \times n}\), the approximate reconstruction is:

\[
\widehat{W} =
\operatorname{diag}(h)
\operatorname{sign}(U)
\operatorname{diag}(\ell)
\operatorname{sign}(V)^T
\operatorname{diag}(g)
\]

Where:

- \(U \in \mathbb{R}^{m \times r}\) is a continuous latent factor.
- \(V \in \mathbb{R}^{n \times r}\) is a continuous latent factor.
- \(h \in \mathbb{R}^{m}\) contains row scales.
- \(g \in \mathbb{R}^{n}\) contains column scales.
- \(\ell \in \mathbb{R}^{r}\) contains rank-wise scales.
- \(r\) is the selected factorization rank.

The binary factors are:

\[
B_U = \operatorname{sign}(U)
\]

\[
B_V = \operatorname{sign}(V)
\]

Their values are restricted to \(\{-1,+1\}\).

### Bit-packed representation

The binary factors are packed into contiguous `uint8` storage, representing eight binary values per byte.

This avoids storing binary matrices as ordinary floating-point tensors on disk.

### Multi-Scale ALS Compensation

The row, column and rank scales compensate for approximation errors introduced by binary factorization.

The implementation uses Multi-Scale Alternating Least Squares (ALS) to fit these scales without materializing the full dense matrix.

### Dual-SVID and Joint-ITQ

The compression pipeline incorporates:

- **Dual-SVID:** Initialization of factor signs and scale envelopes from truncated singular-value decomposition.
- **Joint-ITQ:** Joint latent-space rotation to improve alignment with binary hypercube directions.
- **Multi-Scale ALS:** Optimization of the compensation scales.

The underlying factorization admits orthogonal latent rotations:

\[
UV^T = (UR)(VR)^T
\]

for orthogonal \(R\).

Joint-ITQ exploits this freedom to improve binary approximation quality without adding a separate inference-time rotation operation.

The repository's synthetic-matrix verification tests compare Joint-ITQ against unrotated Dual-SVID at 0.10, 0.25 and 0.50 bits per weight.

These tests establish an improvement in the tested reconstruction error; they do not establish equivalent quality to an uncompressed language model.

---

## 3. Quantization-Aware Training

Magnum uses quantization-aware training over continuous latent factors.

The active factor matrices remain continuous during optimization:

\[
(U,V,h,g,\ell)
\]

During the forward pass, binary factors are produced using a Straight-Through Estimator (STE), allowing gradients to update the continuous latent representation.

The training pipeline uses:

- Fused CUDA AdamW for backbone parameters.
- Scale-aware normalized gradient updates for active sparse expert clusters.
- BF16 stochastic rounding for expert updates.
- Bit-packed binary factors and compensation scales when writing updated experts to persistent storage.

Cold experts do not require persistent AdamW optimizer states.

This reduces optimizer-state memory requirements for experts that are not part of the current working set.

---

## 4. Hierarchical Routing and Disk-Backed Expert Storage

The complete sparse expert bank contains 65,536 experts.

Keeping every expert resident in GPU memory would defeat the purpose of the architecture's bounded working set.

Magnum instead uses a sharded, fixed-record expert store.

### Sharded storage

The expert bank is distributed across 32 layer-specific shard files:

```text
experts_layer_00.lb2
experts_layer_01.lb2
...
experts_layer_31.lb2
```

Each expert record occupies 194,112 bytes.

The storage format uses a 64-byte shard header and fixed-size expert records, enabling direct seeking to individual records.

### Hierarchical cluster selection

Each layer contains:

- 2,048 experts.
- 256 clusters.
- 8 experts per cluster.

At prefill, the router scores the available experts and selects a cluster.

The selected cluster is loaded from the corresponding layer shard.

During decode, the selected cluster remains pinned for the remainder of the turn. Top-2 routing operates within those eight experts.

A new prefill can select a different cluster for the next turn.

### Expert loading and caching

On a cluster cache miss:

1. The corresponding eight expert records are read from disk.
2. Their binary factors are unpacked.
3. The compensation scales are applied.
4. Contiguous GPU tensors are prepared.
5. The selected cluster replaces the previous working-set entry for that layer.

CUDA graphs are invalidated and recaptured when the active cluster changes.

This design bounds the resident expert working set rather than requiring the complete expert bank to occupy GPU memory.

---

## 5. Storage Footprint

The complete reported weight storage is approximately **11.924 GiB**.

| Component | Storage |
|---|---:|
| Sparse expert bank | ~11.848 GiB |
| Shared backbone and other components | ~50 MiB |
| Total reported weight storage | ~11.924 GiB |

Each sparse expert contains three factorized SwiGLU projections:

- Gate
- Up
- Down

Each projection uses rank 96.

The reported per-matrix representation contains:

- 442,368 binary weights.
- 4,704 FP16 scale values.
- 447,072 stored degrees of freedom.

The total storage is approximately 0.099 bits per dense-equivalent parameter.

### Dense FP16 comparison

A conventional FP16 representation of the 1.032T dense-equivalent matrix inventory would require approximately:

\[
1.032 \times 10^{12} \times 2
\]

\[
\approx 2.06\ \text{TB}
\]

This is a storage comparison, not a claim that Magnum has the same learned representation or language-model capability as a dense FP16 trillion-parameter model.

---

## 6. Inference Implementation

Magnum's inference engine uses factorized matrix operations rather than materializing complete reconstructed dense matrices.

For an input activation \(x\), the factorized operation can be expressed as:

\[
y =
\left(
\left(
(x \odot g)B_V
\right)
\odot \ell
\right)
B_U^T
\odot h
\]

This applies the low-rank factors sequentially.

The intended computational complexity is:

\[
O(r(m+n))
\]

rather than the dense matrix multiplication complexity:

\[
O(mn)
\]

The implementation also uses CUDA graphs and a cached active expert working set to reduce repeated execution overhead.

### Measured inference results

| Metric | Reported result |
|---|---:|
| Warm throughput | Up to 142.3 byte-level tokens/s |
| Cold-turn throughput | 83.8–110.0 byte-level tokens/s |
| Batch size | 1 |
| Generated tokens in measured turn | 80 |
| Tested context length | Up to 256 byte tokens |
| PyTorch peak allocated VRAM | ~975 MiB |

**Tokenizer caveat:** Throughput is measured in byte-level tokens, not conventional BPE tokens. The estimated BPE-equivalent throughput is approximately 35–40 tokens/s, with an estimated 28–35 words/s.

The BPE conversion is an approximation, not a directly measured tokenizer benchmark.

The reported VRAM figure is PyTorch peak allocated memory. Total GPU memory consumption, including CUDA context, drivers and other applications, was not separately isolated for inference.

---

## 7. Training Configuration and Results

### Hardware

| Component | Specification |
|---|---|
| CPU | Intel Core Ultra 9 275HX |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| Dedicated VRAM | 8 GB |
| System RAM | 32 GB |
| Usable system RAM | 31.38 GiB |
| Storage | Internal laptop SSD |

### Training configuration

| Setting | Value |
|---|---|
| Batch size | 8 |
| Sequence length | 256 |
| Tokens per step | 2,048 |
| Backbone optimizer | Fused CUDA AdamW |
| Backbone learning rate | 4e-4 |
| Learning-rate schedule | Cosine |
| Sparse expert updates | Stateless normalized updates |
| Expert update precision | BF16 stochastic rounding |

### Measured resource usage

| Metric | Reported result |
|---|---:|
| Training PyTorch peak allocated VRAM | 4,281 MiB |
| System-wide GPU memory usage at observed peak | 7,710 / 8,151 MiB |
| Warm steady-state step time | ~1.9 seconds |
| Recently observed throttled step time | ~11–12 seconds |

System RAM consumption during warm and cold inference has not yet been separately measured.

### Training progress

At the reported checkpoint:

- Current Stage 1 run: step 100 / 250.
- Current run processed: 204,800 tokens.
- Cumulative tokens on the clean checkpoint lineage: approximately 340,480.
- Unique sparse experts touched in Stage 1: 512.
- Experts committed to disk: 256.

The initial two-stage experiment targets approximately 1.02 million training tokens.

### Training loss

| Step | Loss | Perplexity |
|---:|---:|---:|
| 1 | 3.7583 | — |
| 5 | 3.0418 | — |
| 20 | 2.6206 | — |
| 80 | 2.3956 | 10.97 |
| 100 | 2.4592 | 11.70 |

The current learning-rate configuration has produced a substantially more stable run than earlier higher-learning-rate experiments.

The loss increase between steps 80 and 100 is being monitored.

These results are early training diagnostics, not evidence of competitive downstream performance.

---

## 8. Dataset

The current experimental training pipeline uses two datasets.

### Stage 1: General instruction data

File: `stage1_general.mdata`

- Approximately 8.14 MiB compressed.
- Approximately 23.64 million byte-level tokens.
- 30,049 deduplicated Q&A records.
- Sources include Databricks Dolly 15K, Alpaca-cleaned and 64 conversational Q&A pairs.

### Stage 2: Conversational data

File: `stage2_chat.mdata`

- Approximately 11.4 KiB.
- Approximately 28.9K byte-level tokens.
- 184 conversational records.

The current training budget is smaller than the complete dataset size. Dataset availability and tokens actually processed should therefore be distinguished when interpreting results.

---

## 9. Verification and Current Limitations

### Verified or measured

- LittleBit-2 factorized storage implementation.
- Binary factor packing and unpacking.
- Synthetic Joint-ITQ versus Dual-SVID reconstruction tests.
- Sharded expert storage.
- Fixed-size expert records and direct record access.
- Hierarchical expert selection and active-cluster caching.
- Measured single-stream inference throughput.
- Measured PyTorch inference and training VRAM allocation.
- Training execution and checkpoint progress.

### Not yet established

- WikiText-2 perplexity.
- MMLU performance.
- HumanEval or other coding benchmarks.
- Comparative performance against conventional smaller language models.
- Competitive general-purpose conversational ability.
- Full-bank expert utilization and long-term expert specialization.
- Total system RAM usage during inference.
- Total isolated GPU memory usage during inference.
- Long-context performance beyond the current 256-token configuration.

Magnum is an experimental architecture and systems platform. Its parameter inventory and storage efficiency should not be interpreted as proof of foundation-model-level intelligence.

---

## 10. Current Development Roadmap

### Stage 1 — Validate the current architecture

- Complete the initial training validation.
- Verify checkpoint integrity.
- Test expert persistence and reload behavior.
- Measure system RAM and total GPU memory consumption.
- Run held-out language-model evaluations.

### Stage 2 — Improve tokenization and context

- Replace the byte-level tokenizer with a tied BPE tokenizer.
- Target a vocabulary of approximately 16K.
- Increase sequence length to 1,024 or higher.
- Update embeddings, output projections and associated training components.

### Stage 3 — Domain specialization

- Prepare curated Python and coding datasets.
- Develop focused domain-specific expert training.
- Evaluate routing distribution and expert utilization.
- Measure performance against conventional smaller models.

### Stage 4 — Scaling and reproducibility

- Improve training throughput.
- Evaluate longer training schedules.
- Improve checkpoint recovery and reproducibility.
- Publish benchmark methodology and verified results.

---

## 11. Quickstart

The following commands represent the experimental workflow.

### 1. Verify the factorization implementation

```powershell
.venv\Scripts\python.exe scripts\verify_littlebit2.py
```

### 2. Build the sharded expert checkpoint

```powershell
.venv\Scripts\python.exe scripts\build_1t.py
```

### 3. Prepare a dataset

```powershell
.venv\Scripts\python.exe -u scripts\prepare_dataset.py --max_rows 1500 --codec lzma
```

### 4. Run a small training experiment

```powershell
.venv\Scripts\python.exe -u scripts\train_1t.py --data_path data\magnum_chat.mdata --steps 24 --seq_len 64 --batch_size 1 --device auto
```

### 5. Start interactive inference

```powershell
.venv\Scripts\python.exe -u scripts\chat_1t.py --device auto
```

### 6. Generate a continuation

```powershell
.venv\Scripts\python.exe -u scripts\generate_1t.py --prompt "LittleBit-2 compression" --max_new_tokens 48 --device auto
```

These are experimental commands, not a claim that the current configuration is a production-ready training recipe.

---

## 12. Research Scope

Magnum investigates several connected systems problems:

1. **Representation efficiency:** Representing a trillion-scale dense-equivalent matrix inventory through low-rank binary factors.
2. **Memory management:** Loading and caching only the expert working set required for execution.
3. **Sparse computation:** Routing tokens through a small subset of a large expert inventory.
4. **Quantization-aware optimization:** Training continuous latent factors while using binary representations during forward computation.
5. **Consumer hardware execution:** Exploring how large sparse architectures can be experimented with under laptop GPU memory constraints.

The current implementation is not a trillion-parameter foundation model trained to convergence.

Training a model at that scale to foundation-model quality would require vastly more training data and compute than the current laptop experiment provides.

The objective of Magnum is to investigate the engineering and algorithmic feasibility of its factorized sparse architecture, then progressively establish its actual language-model capabilities through reproducible experiments.

---

**Magnum-88B — Experimental Research Project**

A 1.032T dense-equivalent sparse architecture, represented through approximately 88.04B factorized degrees of freedom, developed and tested on consumer laptop hardware.
