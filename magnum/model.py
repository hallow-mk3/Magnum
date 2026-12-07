from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MagnumConfig
from .littlebit2 import LittleBit2Linear, PackedLB2Matrix, packed_linear_forward
from .storage import ExpertLB2Store, load_packed_backbone, save_packed_backbone


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(self, seq_len: int, offset: int, device: torch.device, dtype: torch.dtype):
        end = offset + seq_len
        if end > self.cos_cached.shape[0]:
            t = torch.arange(end, dtype=torch.float32, device=self.inv_freq.device)
            freqs = torch.outer(t, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            self.cos_cached = emb.cos()
            self.sin_cached = emb.sin()
        cos = self.cos_cached[offset:end].to(device=device, dtype=dtype)[None, None, :, :]
        sin = self.sin_cached[offset:end].to(device=device, dtype=dtype)[None, None, :, :]
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class FactorizedRouter(nn.Module):
    """Two-stage hierarchical low-rank Top-k MoE router with Switch load-balancing loss."""

    def __init__(
        self,
        d_model: int,
        router_rank: int,
        num_experts: int,
        top_k: int,
        cluster_size: int = 8,
        active_clusters: int = 1,
        allowed_clusters: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.cluster_size = cluster_size
        self.active_clusters = active_clusters
        self.allowed_clusters = list(allowed_clusters) if allowed_clusters else None
        self.down = nn.Linear(d_model, router_rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(router_rank, num_experts, bias=False, dtype=torch.float32)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (N, d_model)
        logits = self.up(self.down(x.to(self.down.weight.dtype))).float()
        probs_full = F.softmax(logits, dim=-1)

        use_hierarchical = (
            self.cluster_size > 0
            and self.num_experts >= self.cluster_size
            and self.num_experts % self.cluster_size == 0
            and self.active_clusters * self.cluster_size < self.num_experts
        )
        if use_hierarchical:
            num_clusters = self.num_experts // self.cluster_size
            cluster_scores = logits.view(logits.shape[0], num_clusters, self.cluster_size).max(dim=-1).values.mean(dim=0)
            k_c = self.active_clusters
            if self.allowed_clusters:
                valid_ids = [c for c in self.allowed_clusters if 0 <= c < num_clusters]
                if valid_ids:
                    mask = torch.ones(num_clusters, device=cluster_scores.device, dtype=torch.bool)
                    mask[torch.tensor(valid_ids, device=cluster_scores.device, dtype=torch.long)] = False
                    cluster_scores = cluster_scores.masked_fill(mask, float("-inf"))
                    k_c = min(k_c, len(valid_ids))
            top_c = torch.topk(cluster_scores, k=k_c).indices
            offsets = torch.arange(self.cluster_size, device=logits.device)
            allowed_experts = (top_c[:, None] * self.cluster_size + offsets[None, :]).reshape(-1)
            sub_logits = logits[:, allowed_experts]
            sub_probs = F.softmax(sub_logits, dim=-1)
            topk_w, local_idx = torch.topk(sub_probs, k=self.top_k, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            topk_idx = allowed_experts[local_idx]
        else:
            topk_w, topk_idx = torch.topk(probs_full, k=self.top_k, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        # Switch-style load balancing auxiliary loss across full expert bank
        flat_idx = topk_idx.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=self.num_experts).float()
        f = counts / float(flat_idx.numel())
        p = probs_full.mean(dim=0)
        aux_loss = float(self.num_experts) * (f * p).sum()
        return topk_idx, topk_w.to(x.dtype), aux_loss


class ExpertModule(nn.Module):
    """Single SwiGLU expert parameterized with 3 LittleBit-2 factorized linear layers."""

    def __init__(self, config: MagnumConfig, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        down_scale = 1.0 / ((2.0 * config.num_layers * config.expert_lb2_rank * config.d_ff) ** 0.5)
        self.gate = LittleBit2Linear(
            config.d_ff,
            config.d_model,
            config.expert_lb2_rank,
            surrogate=config.surrogate,
            tanh_beta=config.tanh_beta,
            dtype=dtype,
        )
        self.up = LittleBit2Linear(
            config.d_ff,
            config.d_model,
            config.expert_lb2_rank,
            surrogate=config.surrogate,
            tanh_beta=config.tanh_beta,
            dtype=dtype,
        )
        self.down = LittleBit2Linear(
            config.d_model,
            config.d_ff,
            config.expert_lb2_rank,
            surrogate=config.surrogate,
            tanh_beta=config.tanh_beta,
            dtype=dtype,
            init_scale=down_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))

    @torch.no_grad()
    def to_packed(
        self,
        use_itq: bool = True,
        n_itq_iters: int = 12,
        seed: int = 0,
        device: torch.device | None = None,
    ) -> dict[str, PackedLB2Matrix]:
        return {
            "gate": self.gate.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed, device=device),
            "up": self.up.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed + 1, device=device),
            "down": self.down.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed + 2, device=device),
        }

    @classmethod
    def from_packed(
        cls,
        mats: dict[str, PackedLB2Matrix],
        config: MagnumConfig,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> "ExpertModule":
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.gate = LittleBit2Linear.from_packed(
            mats["gate"], surrogate=config.surrogate, tanh_beta=config.tanh_beta, dtype=dtype, device=device
        )
        mod.up = LittleBit2Linear.from_packed(
            mats["up"], surrogate=config.surrogate, tanh_beta=config.tanh_beta, dtype=dtype, device=device
        )
        mod.down = LittleBit2Linear.from_packed(
            mats["down"], surrogate=config.surrogate, tanh_beta=config.tanh_beta, dtype=dtype, device=device
        )
        return mod


class ElasticExpertWorkingSet:
    """LRU working set of continuous-latent experts backed by sharded .lb2 disk storage."""

    def __init__(
        self,
        store: ExpertLB2Store,
        config: MagnumConfig,
        max_resident_experts: int = 96,
        itq_iters: int = 12,
        device: torch.device | None = None,
        resident_device: torch.device | None = None,
    ) -> None:
        self.store = store
        self.config = config
        self.max_resident = max(8, max_resident_experts)
        self.itq_iters = itq_iters
        self.device = device
        self.resident_device = resident_device
        self.pool: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions_committed = 0
        self.flushes_committed = 0
        self.unique_experts_touched: set[tuple[int, int]] = set()

    def checkout(self, layer_idx: int, expert_id: int, mark_dirty: bool = False) -> ExpertModule:
        key = (layer_idx, expert_id)
        self.unique_experts_touched.add(key)
        entry = self.pool.get(key)
        if entry is not None:
            self.hits += 1
            self.pool.move_to_end(key)
            if mark_dirty:
                entry["dirty"] = True
            return entry["module"]

        self.misses += 1
        while len(self.pool) >= self.max_resident:
            self._evict_oldest()

        mats = self.store.read_expert(layer_idx, expert_id)
        mod = ExpertModule.from_packed(mats, self.config, dtype=torch.float32, device=self.resident_device)
        self.pool[key] = {"module": mod, "dirty": mark_dirty}
        return mod

    def mark_dirty(self, layer_idx: int, expert_id: int) -> None:
        entry = self.pool.get((layer_idx, expert_id))
        if entry is not None:
            entry["dirty"] = True

    def _evict_oldest(self) -> None:
        (l_idx, e_id), entry = self.pool.popitem(last=False)
        if entry["dirty"]:
            packed = entry["module"].to_packed(
                use_itq=True,
                n_itq_iters=self.itq_iters,
                seed=l_idx * 100000 + e_id,
                device=self.device,
            )
            self.store.write_expert(l_idx, e_id, packed)
            self.evictions_committed += 1

    def flush_all(self) -> int:
        """Align all dirty resident experts via Joint-ITQ and commit them back to .lb2 storage."""
        committed = 0
        for (l_idx, e_id), entry in self.pool.items():
            if entry["dirty"]:
                packed = entry["module"].to_packed(
                    use_itq=True,
                    n_itq_iters=self.itq_iters,
                    seed=l_idx * 100000 + e_id,
                    device=self.device,
                )
                self.store.write_expert(l_idx, e_id, packed)
                entry["dirty"] = False
                committed += 1
                self.flushes_committed += 1
        self.store.flush()
        return committed


class MagnumBackboneLayer(nn.Module):
    """One Transformer layer's shared backbone (GQA Attention + Shared Expert + Router + Norms)."""

    def __init__(self, config: MagnumConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        d_m = config.d_model
        kv_dim = config.kv_dim
        r_b = config.backbone_lb2_rank
        attn_out_scale = 1.0 / ((2.0 * config.num_layers * r_b * d_m) ** 0.5)
        ffn_down_scale = 1.0 / ((2.0 * config.num_layers * r_b * config.d_ff) ** 0.5)

        self.attn_norm = RMSNorm(d_m, config.rms_norm_eps)
        self.q_proj = LittleBit2Linear(d_m, d_m, r_b, config.surrogate, config.tanh_beta)
        self.k_proj = LittleBit2Linear(kv_dim, d_m, r_b, config.surrogate, config.tanh_beta)
        self.v_proj = LittleBit2Linear(kv_dim, d_m, r_b, config.surrogate, config.tanh_beta)
        self.o_proj = LittleBit2Linear(d_m, d_m, r_b, config.surrogate, config.tanh_beta, init_scale=attn_out_scale)

        self.ffn_norm = RMSNorm(d_m, config.rms_norm_eps)
        self.router = FactorizedRouter(
            d_m,
            config.router_rank,
            config.num_experts,
            config.top_k,
            cluster_size=config.cluster_size,
            active_clusters=config.active_clusters,
            allowed_clusters=config.trained_clusters,
        )

        self.shared_gate = LittleBit2Linear(config.d_ff, d_m, r_b, config.surrogate, config.tanh_beta)
        self.shared_up = LittleBit2Linear(config.d_ff, d_m, r_b, config.surrogate, config.tanh_beta)
        self.shared_down = LittleBit2Linear(d_m, config.d_ff, r_b, config.surrogate, config.tanh_beta, init_scale=ffn_down_scale)

    def forward_attention(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, T, self.config.num_heads, self.config.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.config.num_kv_heads, self.config.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.config.num_kv_heads, self.config.head_dim).transpose(1, 2)

        cos, sin = rope.get_cos_sin(T, offset, x.device, q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k.detach(), v.detach())

        n_rep = self.config.num_heads // self.config.num_kv_heads
        if n_rep > 1:
            k_attn = k.repeat_interleave(n_rep, dim=1)
            v_attn = v.repeat_interleave(n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = kv_cache is None and T > 1
        attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.config.d_model)
        return x + self.o_proj(attn_out), new_cache

    def forward_ffn_with_experts(
        self,
        x_attn: torch.Tensor,
        expert_lookup_fn,
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        B, T, D = x_attn.shape
        h = self.ffn_norm(x_attn)
        shared_out = self.shared_down(F.silu(self.shared_gate(h)) * self.shared_up(h))

        h_flat = h.view(B * T, D)
        topk_idx, topk_w, aux_loss = self.router(h_flat)
        unique_experts = torch.unique(topk_idx).tolist()

        sparse_out = torch.zeros_like(h_flat)
        for e_id in unique_experts:
            tok_pos, slot_pos = torch.where(topk_idx == e_id)
            x_e = h_flat[tok_pos]
            y_e = expert_lookup_fn(e_id, x_e)
            w_e = topk_w[tok_pos, slot_pos].unsqueeze(-1).to(y_e.dtype)
            sparse_out.index_add_(0, tok_pos, y_e * w_e)

        out = x_attn + shared_out + sparse_out.view(B, T, D)
        return out, aux_loss, unique_experts

    @torch.no_grad()
    def to_packed_state(self, use_itq: bool = True, n_itq_iters: int = 8) -> dict[str, Any]:
        seed_base = self.layer_idx * 100
        return {
            "attn_norm": self.attn_norm.weight.detach().cpu().to(torch.float16),
            "ffn_norm": self.ffn_norm.weight.detach().cpu().to(torch.float16),
            "router_down": self.router.down.weight.detach().cpu().to(torch.float16),
            "router_up": self.router.up.weight.detach().cpu().to(torch.float16),
            "q_proj": self.q_proj.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed_base + 1),
            "k_proj": self.k_proj.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed_base + 2),
            "v_proj": self.v_proj.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed_base + 3),
            "o_proj": self.o_proj.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed_base + 4),
            "shared_gate": self.shared_gate.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed_base + 5),
            "shared_up": self.shared_up.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed_base + 6),
            "shared_down": self.shared_down.to_packed(use_itq=use_itq, n_itq_iters=n_itq_iters, seed=seed_base + 7),
        }

    @classmethod
    def from_packed_state(cls, state: dict[str, Any], config: MagnumConfig, layer_idx: int) -> "MagnumBackboneLayer":
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer.config = config
        layer.layer_idx = layer_idx

        layer.attn_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        layer.attn_norm.weight = nn.Parameter(state["attn_norm"].float())
        layer.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        layer.ffn_norm.weight = nn.Parameter(state["ffn_norm"].float())

        layer.router = FactorizedRouter(
            config.d_model,
            config.router_rank,
            config.num_experts,
            config.top_k,
            cluster_size=config.cluster_size,
            active_clusters=config.active_clusters,
            allowed_clusters=config.trained_clusters,
        )
        layer.router.down.weight = nn.Parameter(state["router_down"].float())
        layer.router.up.weight = nn.Parameter(state["router_up"].float())

        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "shared_gate", "shared_up", "shared_down"):
            setattr(
                layer,
                name,
                LittleBit2Linear.from_packed(
                    state[name],
                    surrogate=config.surrogate,
                    tanh_beta=config.tanh_beta,
                    dtype=torch.float32,
                ),
            )
        return layer


class MTPHead(nn.Module):
    """Lightweight Multi-Token Prediction draft head for parallel speculative decoding."""

    def __init__(self, d_model: int, vocab_size: int, share_lm_head: bool = False) -> None:
        super().__init__()
        hidden = min(512, d_model)
        self.share_lm_head = share_lm_head
        self.proj = nn.Linear(d_model, hidden, bias=False, dtype=torch.float32)
        out_dim = d_model if share_lm_head else vocab_size
        self.out = nn.Linear(hidden, out_dim, bias=False, dtype=torch.float32)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.normal_(self.out.weight, std=0.02)

    def forward(self, h_norm: torch.Tensor, lm_head_weight: torch.Tensor | None = None) -> torch.Tensor:
        h_out = self.out(F.silu(self.proj(h_norm)))
        if self.share_lm_head:
            if lm_head_weight is None:
                raise ValueError("lm_head_weight is required when share_lm_head=True")
            return F.linear(h_out, lm_head_weight.to(h_out.dtype))
        return h_out


class MagnumModel:
    """Layer-streamed Magnum-88B model holding backbone layers on CPU/GPU and experts in .lb2."""

    def __init__(self, config: MagnumConfig, store: ExpertLB2Store) -> None:
        self.config = config
        self.store = store
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, dtype=torch.float32)
        nn.init.normal_(self.embed_tokens.weight, std=0.02)
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False, dtype=torch.float32)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)
        self.mtp_k = 8
        self.mtp_share_lm_head = bool(config.tie_word_embeddings or config.vocab_size > 2048)
        self.mtp_heads = nn.ModuleList(
            [MTPHead(config.d_model, config.vocab_size, share_lm_head=self.mtp_share_lm_head) for _ in range(self.mtp_k)]
        )
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len * 2, config.rope_theta)
        self.layers: list[MagnumBackboneLayer] = [
            MagnumBackboneLayer(config, i) for i in range(config.num_layers)
        ]

    def to(self, device: torch.device | str) -> "MagnumModel":
        dev = torch.device(device)
        self.embed_tokens.to(dev)
        self.final_norm.to(dev)
        self.lm_head.to(dev)
        self.mtp_heads.to(dev)
        self.rope.to(dev)
        for layer in self.layers:
            layer.to(dev)
        return self

    def save_backbone(self, root_dir, use_itq: bool = False) -> None:
        payload: dict[str, Any] = {
            "config": self.config.to_dict(),
            "tie_word_embeddings": self.config.tie_word_embeddings,
            "mtp_share_lm_head": self.mtp_share_lm_head,
            "embed_tokens": self.embed_tokens.weight.detach().cpu().to(torch.float16),
            "final_norm": self.final_norm.weight.detach().cpu().to(torch.float16),
            "mtp_heads": [
                {
                    "proj": head.proj.weight.detach().cpu().to(torch.float16),
                    "out": head.out.weight.detach().cpu().to(torch.float16),
                }
                for head in self.mtp_heads
            ],
            "layers": [layer.to_packed_state(use_itq=use_itq) for layer in self.layers],
        }
        if not self.config.tie_word_embeddings:
            payload["lm_head"] = self.lm_head.weight.detach().cpu().to(torch.float16)
        save_packed_backbone(root_dir, payload)

    @classmethod
    def load_from_dir(cls, root_dir, readonly: bool = False) -> "MagnumModel":
        payload = load_packed_backbone(root_dir)
        config = MagnumConfig.from_dict(payload["config"])
        store = ExpertLB2Store(root_dir, config, readonly=readonly)
        model = cls.__new__(cls)
        model.config = config
        model.store = store
        model.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, dtype=torch.float32)
        model.embed_tokens.weight = nn.Parameter(payload["embed_tokens"].float())
        model.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        model.final_norm.weight = nn.Parameter(payload["final_norm"].float())
        model.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False, dtype=torch.float32)
        if config.tie_word_embeddings or "lm_head" not in payload:
            model.lm_head.weight = model.embed_tokens.weight
        else:
            model.lm_head.weight = nn.Parameter(payload["lm_head"].float())
        model.mtp_k = 8
        mtp_list = payload.get("mtp_heads")
        if "mtp_share_lm_head" in payload:
            share_lm = bool(payload["mtp_share_lm_head"])
        elif mtp_list and mtp_list[0]["out"].shape[0] == config.d_model and config.d_model != config.vocab_size:
            share_lm = True
        else:
            share_lm = bool(config.tie_word_embeddings or config.vocab_size > 2048)
        model.mtp_share_lm_head = share_lm
        model.mtp_heads = nn.ModuleList(
            [MTPHead(config.d_model, config.vocab_size, share_lm_head=share_lm) for _ in range(model.mtp_k)]
        )
        if mtp_list:
            for head, st in zip(model.mtp_heads, mtp_list):
                head.proj.weight = nn.Parameter(st["proj"].float())
                head.out.weight = nn.Parameter(st["out"].float())
        model.rope = RotaryEmbedding(config.head_dim, config.max_seq_len * 2, config.rope_theta)
        model.layers = [
            MagnumBackboneLayer.from_packed_state(st, config, i)
            for i, st in enumerate(payload["layers"])
        ]
        return model

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 48,
        temperature: float = 0.8,
        top_k: int = 32,
        device: torch.device | str = "cpu",
        expert_cache_size: int = 128,
        stop_token_ids: tuple[int, ...] = (),
        gpu_resident: bool = True,
    ) -> list[int]:
        """Autoregressive generation directly from .lb2 packed storage (GPU-resident when VRAM allows)."""
        dev = torch.device(device)
        keep_resident = False
        if dev.type == "cuda" and gpu_resident:
            try:
                free_bytes, _ = torch.cuda.mem_get_info(dev.index or 0)
                keep_resident = free_bytes >= 750 * 1024 * 1024
            except Exception:
                keep_resident = False

        ro_cache: OrderedDict[tuple[int, int], dict[str, PackedLB2Matrix]] = OrderedDict()

        def get_packed_expert(l_idx: int, e_id: int) -> dict[str, PackedLB2Matrix]:
            key = (l_idx, e_id)
            val = ro_cache.get(key)
            if val is not None:
                ro_cache.move_to_end(key)
                return val
            if len(ro_cache) >= expert_cache_size:
                ro_cache.popitem(last=False)
            val = self.store.read_expert(l_idx, e_id)
            ro_cache[key] = val
            return val

        if keep_resident:
            self.to(dev)
        else:
            self.embed_tokens.to(dev)
            self.final_norm.to(dev)
            self.lm_head.to(dev)
            self.rope.to(dev)

        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * self.config.num_layers
        tokens = list(prompt_ids)
        cur_input = torch.tensor([tokens], dtype=torch.long, device=dev)
        offset = 0

        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.amp.autocast("cpu", enabled=False)
        with amp_ctx:
            for step in range(max_new_tokens):
                h = self.embed_tokens(cur_input)
                seq_t = h.shape[1]
                for l_idx, layer in enumerate(self.layers):
                    if not keep_resident:
                        layer.to(dev)
                    layer_kv = kv_caches[l_idx]
                    if layer_kv is not None and not keep_resident and dev.type == "cuda":
                        layer_kv = (layer_kv[0].to(dev), layer_kv[1].to(dev))
                    h_attn, new_cache = layer.forward_attention(h, self.rope, kv_cache=layer_kv, offset=offset)
                    if keep_resident or dev.type != "cuda":
                        kv_caches[l_idx] = new_cache
                    else:
                        kv_caches[l_idx] = (new_cache[0].cpu(), new_cache[1].cpu())

                    def expert_eval(e_id: int, x_e: torch.Tensor) -> torch.Tensor:
                        mats = get_packed_expert(l_idx, e_id)
                        g = packed_linear_forward(x_e, mats["gate"])
                        u = packed_linear_forward(x_e, mats["up"])
                        return packed_linear_forward(F.silu(g) * u, mats["down"])

                    h, _, _ = layer.forward_ffn_with_experts(h_attn, expert_eval)
                    if not keep_resident and dev.type == "cuda":
                        layer.to("cpu")
                offset += seq_t

                logits = self.lm_head(self.final_norm(h[:, -1:, :])).squeeze(1).float()
                if temperature <= 0:
                    next_id = int(logits.argmax(dim=-1).item())
                else:
                    scaled = logits / temperature
                    if 0 < top_k < scaled.shape[-1]:
                        v, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())

                tokens.append(next_id)
                if stop_token_ids and next_id in stop_token_ids:
                    break
                cur_input = torch.tensor([[next_id]], dtype=torch.long, device=dev)

        if keep_resident:
            self.to("cpu")
        else:
            self.embed_tokens.to("cpu")
            self.final_norm.to("cpu")
            self.lm_head.to("cpu")
            self.rope.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return tokens
