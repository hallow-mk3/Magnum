from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import torch


@dataclass
class MagnumConfig:
    """Architecture and LittleBit-2 compression configuration for Magnum models."""

    name: str = "magnum-1t"
    vocab_size: int = 512
    max_seq_len: int = 256
    num_layers: int = 32
    d_model: int = 2048
    num_heads: int = 16
    num_kv_heads: int = 4
    d_ff: int = 2560
    num_experts: int = 2048
    top_k: int = 2
    cluster_size: int = 8
    active_clusters: int = 1
    router_rank: int = 128
    expert_lb2_rank: int = 96
    backbone_lb2_rank: int = 128
    aux_loss_weight: float = 0.01
    surrogate: str = "ste"  # "ste" or "tanh"
    tanh_beta: float = 2.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    tokenizer_path: str | None = None
    trained_clusters: list[int] | None = None

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})")
        if self.expert_lb2_rank % 8 != 0:
            raise ValueError(f"expert_lb2_rank ({self.expert_lb2_rank}) must be a multiple of 8")
        if self.backbone_lb2_rank % 8 != 0:
            raise ValueError(f"backbone_lb2_rank ({self.backbone_lb2_rank}) must be a multiple of 8")
        if self.surrogate not in ("ste", "tanh"):
            raise ValueError(f"Unsupported surrogate: {self.surrogate}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MagnumConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @staticmethod
    def lb2_free_params(out_features: int, in_features: int, rank: int) -> int:
        """Exact count of stored free parameters (1-bit signs + FP16 scales) in one LB2 matrix."""
        return (out_features + in_features) * rank + (out_features + in_features + rank)

    @staticmethod
    def lb2_matrix_bytes(out_features: int, in_features: int, rank: int) -> int:
        """Exact packed byte size of one LittleBit-2 factorized matrix."""
        binary_bytes = ((out_features + in_features) * rank) // 8
        scale_bytes = 2 * (out_features + in_features + rank)  # float16 h, g, l
        return binary_bytes + scale_bytes

    def expert_matrix_bytes(self) -> int:
        return self.lb2_matrix_bytes(self.d_ff, self.d_model, self.expert_lb2_rank)

    def bytes_per_expert(self) -> int:
        # 3 SwiGLU projections: gate (d_ff, d_model), up (d_ff, d_model), down (d_model, d_ff)
        return (
            self.lb2_matrix_bytes(self.d_ff, self.d_model, self.expert_lb2_rank) * 2
            + self.lb2_matrix_bytes(self.d_model, self.d_ff, self.expert_lb2_rank)
        )

    def nominal_param_breakdown(self) -> dict[str, int]:
        """Exact count of dense-equivalent nominal parameters in the architecture."""
        params_per_expert = 3 * self.d_model * self.d_ff
        sparse_experts = self.num_layers * self.num_experts * params_per_expert
        shared_experts = self.num_layers * params_per_expert

        attn_per_layer = (
            self.d_model * self.d_model  # q_proj
            + self.kv_dim * self.d_model  # k_proj
            + self.kv_dim * self.d_model  # v_proj
            + self.d_model * self.d_model  # o_proj
        )
        attention = self.num_layers * attn_per_layer

        routers = self.num_layers * (self.d_model * self.router_rank + self.router_rank * self.num_experts)
        layer_norms = self.num_layers * (2 * self.d_model)
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * self.d_model
        embeddings_and_norms = (
            self.vocab_size * self.d_model  # token_emb
            + self.d_model  # final_norm
            + lm_head_params  # lm_head (untied unless tie_word_embeddings=True)
            + layer_norms
        )

        total = sparse_experts + shared_experts + attention + routers + embeddings_and_norms
        return {
            "sparse_experts": sparse_experts,
            "shared_experts": shared_experts,
            "attention": attention,
            "routers": routers,
            "embeddings_and_norms": embeddings_and_norms,
            "total_nominal_params": total,
        }

    def active_params_per_token(self) -> int:
        """Dense-equivalent parameters activated per forward token."""
        params_per_expert = 3 * self.d_model * self.d_ff
        attn_per_layer = 2 * self.d_model * self.d_model + 2 * self.kv_dim * self.d_model
        router_per_layer = self.d_model * self.router_rank + self.router_rank * self.num_experts
        per_layer = attn_per_layer + router_per_layer + (1 + self.top_k) * params_per_expert + 2 * self.d_model
        return self.num_layers * per_layer + self.vocab_size * self.d_model + self.d_model

    def actual_param_breakdown(self) -> dict[str, int]:
        """Exact count of stored free parameters (1-bit LB2 factors + FP16 scales + dense heads/routers)."""
        r_e = self.expert_lb2_rank
        r_b = self.backbone_lb2_rank
        actual_per_expert = (
            2 * self.lb2_free_params(self.d_ff, self.d_model, r_e)
            + self.lb2_free_params(self.d_model, self.d_ff, r_e)
        )
        sparse_experts = self.num_layers * self.num_experts * actual_per_expert
        actual_shared = (
            2 * self.lb2_free_params(self.d_ff, self.d_model, r_b)
            + self.lb2_free_params(self.d_model, self.d_ff, r_b)
        )
        shared_experts = self.num_layers * actual_shared
        actual_attn = (
            2 * self.lb2_free_params(self.d_model, self.d_model, r_b)
            + 2 * self.lb2_free_params(self.kv_dim, self.d_model, r_b)
        )
        attention = self.num_layers * actual_attn
        routers = self.num_layers * (self.d_model * self.router_rank + self.router_rank * self.num_experts)
        embed_mult = 1 if self.tie_word_embeddings else 2
        embeddings_and_norms = embed_mult * self.vocab_size * self.d_model + self.d_model + self.num_layers * (2 * self.d_model)
        total = sparse_experts + shared_experts + attention + routers + embeddings_and_norms
        return {
            "sparse_experts": sparse_experts,
            "shared_experts": shared_experts,
            "attention": attention,
            "routers": routers,
            "embeddings_and_norms": embeddings_and_norms,
            "total_actual_params": total,
        }

    def actual_active_params_per_token(self) -> int:
        """Actual stored free parameters activated per forward token."""
        r_e = self.expert_lb2_rank
        r_b = self.backbone_lb2_rank
        actual_per_expert = (
            2 * self.lb2_free_params(self.d_ff, self.d_model, r_e)
            + self.lb2_free_params(self.d_model, self.d_ff, r_e)
        )
        actual_shared = (
            2 * self.lb2_free_params(self.d_ff, self.d_model, r_b)
            + self.lb2_free_params(self.d_model, self.d_ff, r_b)
        )
        actual_attn = (
            2 * self.lb2_free_params(self.d_model, self.d_model, r_b)
            + 2 * self.lb2_free_params(self.kv_dim, self.d_model, r_b)
        )
        router_per_layer = self.d_model * self.router_rank + self.router_rank * self.num_experts
        per_layer = actual_attn + actual_shared + self.top_k * actual_per_expert + router_per_layer + 2 * self.d_model
        return self.num_layers * per_layer + self.vocab_size * self.d_model + self.d_model

    def lb2_storage_breakdown(self) -> dict[str, float | int]:
        """Exact byte counts and bits-per-weight for LittleBit-2 disk storage."""
        shard_header_bytes = 64
        sparse_payload_bytes = self.num_layers * self.num_experts * self.bytes_per_expert()
        sparse_total_bytes = sparse_payload_bytes + self.num_layers * shard_header_bytes

        # Backbone layers: attention (q, k, v, o) + shared expert (gate, up, down) in LittleBit-2
        r_b = self.backbone_lb2_rank
        attn_bytes = (
            self.lb2_matrix_bytes(self.d_model, self.d_model, r_b) * 2
            + self.lb2_matrix_bytes(self.kv_dim, self.d_model, r_b) * 2
        )
        shared_bytes = (
            self.lb2_matrix_bytes(self.d_ff, self.d_model, r_b) * 2
            + self.lb2_matrix_bytes(self.d_model, self.d_ff, r_b)
        )
        router_bytes = 2 * (self.d_model * self.router_rank + self.router_rank * self.num_experts)
        norm_bytes = 2 * (2 * self.d_model)
        backbone_layers_bytes = self.num_layers * (attn_bytes + shared_bytes + router_bytes + norm_bytes)

        embed_mult = 1 if self.tie_word_embeddings else 2
        embed_bytes = 2 * (embed_mult * self.vocab_size * self.d_model + self.d_model)
        backbone_total_bytes = backbone_layers_bytes + embed_bytes
        total_bytes = sparse_total_bytes + backbone_total_bytes

        params = self.nominal_param_breakdown()
        sparse_bpw = (sparse_payload_bytes * 8.0) / params["sparse_experts"]
        overall_bpw = (total_bytes * 8.0) / params["total_nominal_params"]
        fp16_bytes = params["total_nominal_params"] * 2

        return {
            "bytes_per_expert": self.bytes_per_expert(),
            "bytes_per_expert_matrix": self.expert_matrix_bytes(),
            "sparse_payload_bytes": sparse_payload_bytes,
            "sparse_total_bytes": sparse_total_bytes,
            "backbone_total_bytes": backbone_total_bytes,
            "total_lb2_bytes": total_bytes,
            "total_lb2_gib": total_bytes / (1024**3),
            "sparse_lb2_gib": sparse_total_bytes / (1024**3),
            "backbone_lb2_mib": backbone_total_bytes / (1024**2),
            "sparse_bpw": sparse_bpw,
            "overall_bpw": overall_bpw,
            "fp16_tb": fp16_bytes / (1000**4),
            "compression_ratio_vs_fp16": fp16_bytes / total_bytes,
        }


def magnum_1t_config() -> MagnumConfig:
    """Legacy byte-level Magnum config (1.03T nominal / ~88B actual LB2 params)."""
    return MagnumConfig(
        name="magnum-1t",
        vocab_size=512,
        max_seq_len=256,
        num_layers=32,
        d_model=2048,
        num_heads=16,
        num_kv_heads=4,
        d_ff=2560,
        num_experts=2048,
        top_k=2,
        router_rank=128,
        expert_lb2_rank=96,
        backbone_lb2_rank=128,
        aux_loss_weight=0.01,
        surrogate="ste",
        tanh_beta=2.0,
    )


def magnum_88b_config(
    vocab_size: int = 16384,
    max_seq_len: int = 1024,
    tokenizer_path: str | None = "tokenizer_bpe16k.json",
    trained_clusters: list[int] | None = None,
) -> MagnumConfig:
    """Magnum-88B BPE-16K config (~88.0B actual 1-bit factorized params, 1.032T nominal graph)."""
    return MagnumConfig(
        name="magnum-88b",
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        num_layers=32,
        d_model=2048,
        num_heads=16,
        num_kv_heads=4,
        d_ff=2560,
        num_experts=2048,
        top_k=2,
        router_rank=128,
        expert_lb2_rank=96,
        backbone_lb2_rank=128,
        aux_loss_weight=0.01,
        surrogate="ste",
        tanh_beta=2.0,
        tie_word_embeddings=True,
        tokenizer_path=tokenizer_path,
        trained_clusters=trained_clusters if trained_clusters is not None else [0, 1, 2, 3],
    )


def magnum_micro_config() -> MagnumConfig:
    """Small fast config for automated unit & integration tests."""
    return MagnumConfig(
        name="magnum-micro",
        vocab_size=512,
        max_seq_len=128,
        num_layers=4,
        d_model=128,
        num_heads=4,
        num_kv_heads=2,
        d_ff=256,
        num_experts=16,
        top_k=2,
        router_rank=32,
        expert_lb2_rank=16,
        backbone_lb2_rank=32,
        aux_loss_weight=0.01,
        surrogate="ste",
        tanh_beta=2.0,
    )


def select_device(requested: str = "auto", probe_mb: int = 128, verbose: bool = True) -> torch.device:
    """Select CUDA if usable with sufficient free VRAM, or fall back safely to multi-core CPU."""
    req = requested.lower()
    if req == "cpu":
        threads = min(16, os.cpu_count() or 8)
        torch.set_num_threads(threads)
        if verbose:
            print(f"[device] Using CPU ({threads} threads)")
        return torch.device("cpu")

    if not torch.cuda.is_available():
        if req == "cuda":
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
        threads = min(16, os.cpu_count() or 8)
        torch.set_num_threads(threads)
        if verbose:
            print(f"[device] CUDA unavailable; using CPU ({threads} threads)")
        return torch.device("cpu")

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_mb = free_bytes / (1024**2)
        total_mb = total_bytes / (1024**2)
        # Probe allocation & matmul to ensure Blackwell kernel & free VRAM work cleanly
        probe_elems = (probe_mb * 1024 * 1024) // 2
        buf = torch.empty(probe_elems, dtype=torch.float16, device="cuda")
        a = torch.randn(512, 512, dtype=torch.float16, device="cuda")
        _ = (a @ a).sum().item()
        del buf, a
        torch.cuda.empty_cache()
        if verbose:
            name = torch.cuda.get_device_name(0)
            print(f"[device] Using CUDA: {name} ({free_mb:.0f} / {total_mb:.0f} MiB free)")
        return torch.device("cuda")
    except Exception as exc:
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            vram_msg = f"{free_bytes / (1024**2):.0f} / {total_bytes / (1024**2):.0f} MiB free"
        except Exception:
            vram_msg = "VRAM query unavailable"
        if req == "cuda":
            raise RuntimeError(f"CUDA probe failed ({vram_msg}): {exc}") from exc
        threads = min(16, os.cpu_count() or 8)
        torch.set_num_threads(threads)
        if verbose:
            print(f"[device] CUDA probe failed ({vram_msg}: {exc}); falling back to CPU ({threads} threads)")
        return torch.device("cpu")
