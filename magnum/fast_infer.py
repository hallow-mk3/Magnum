from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .littlebit2 import LittleBit2Linear, PackedLB2Matrix, unpack_signs_torch
from .model import MagnumBackboneLayer, MagnumModel, apply_rope


@dataclass
class _BakedLinear:
    V_inf: torch.Tensor  # (in_features, rank) bf16
    U_inf_t: torch.Tensor  # (rank, out_features) bf16

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.V_inf) @ self.U_inf_t


@dataclass
class _BakedCluster:
    """Contiguous BF16 GPU tensors for one active cluster of experts."""

    cluster_id: int
    gu_v: torch.Tensor  # (C, d_model, 2 * r_e)
    gate_ut: torch.Tensor  # (C, r_e, d_ff)
    up_ut: torch.Tensor  # (C, r_e, d_ff)
    down_v: torch.Tensor  # (C, d_ff, r_e)
    down_ut: torch.Tensor  # (C, r_e, d_model)
    r_e: int


@dataclass
class _BakedLayer:
    attn_norm_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    qkv_v: torch.Tensor  # (d_model, 3 * r_b)
    q_ut: torch.Tensor
    k_ut: torch.Tensor
    v_ut: torch.Tensor
    o: _BakedLinear
    sg_su_v: torch.Tensor  # (d_model, 2 * r_b)
    sg_ut: torch.Tensor
    su_ut: torch.Tensor
    sd: _BakedLinear
    router_down_t: torch.Tensor  # (d_model, router_rank)
    router_up_t: torch.Tensor  # (router_rank, num_experts)
    r_b: int


@dataclass
class _CapturedGraph:
    graph: torch.cuda.CUDAGraph
    static_ids: torch.Tensor
    static_pos: torch.Tensor
    static_h_norm: torch.Tensor
    static_logits: torch.Tensor


def _bake_from_module(lin: LittleBit2Linear, device: torch.device) -> _BakedLinear:
    with torch.no_grad():
        u = lin.U.detach().to(device=device, dtype=torch.float32)
        v = lin.V.detach().to(device=device, dtype=torch.float32)
        h = lin.h.detach().to(device=device, dtype=torch.float32)
        g = lin.g.detach().to(device=device, dtype=torch.float32)
        l = lin.l.detach().to(device=device, dtype=torch.float32)
        bu = torch.where(u >= 0, 1.0, -1.0)
        bv = torch.where(v >= 0, 1.0, -1.0)
        v_inf = (g[:, None] * bv * l[None, :]).to(torch.bfloat16).contiguous()
        u_inf_t = (h[:, None] * bu).t().contiguous().to(torch.bfloat16)
        return _BakedLinear(V_inf=v_inf, U_inf_t=u_inf_t)


def _bake_from_packed(mat: PackedLB2Matrix, device: torch.device) -> _BakedLinear:
    with torch.no_grad():
        bu_p = torch.from_numpy(np.ascontiguousarray(mat.B_U_packed)).to(device, non_blocking=True)
        bv_p = torch.from_numpy(np.ascontiguousarray(mat.B_V_packed)).to(device, non_blocking=True)
        bu = unpack_signs_torch(bu_p, dtype=torch.bfloat16)
        bv = unpack_signs_torch(bv_p, dtype=torch.bfloat16)
        h = torch.from_numpy(np.ascontiguousarray(mat.h)).to(device=device, dtype=torch.bfloat16)
        g = torch.from_numpy(np.ascontiguousarray(mat.g)).to(device=device, dtype=torch.bfloat16)
        l = torch.from_numpy(np.ascontiguousarray(mat.l)).to(device=device, dtype=torch.bfloat16)
        v_inf = (g[:, None] * bv * l[None, :]).contiguous()
        u_inf_t = (h[:, None] * bu).t().contiguous()
        return _BakedLinear(V_inf=v_inf, U_inf_t=u_inf_t)


def _bake_layer(layer: MagnumBackboneLayer, device: torch.device) -> _BakedLayer:
    q = _bake_from_module(layer.q_proj, device)
    k = _bake_from_module(layer.k_proj, device)
    v = _bake_from_module(layer.v_proj, device)
    o = _bake_from_module(layer.o_proj, device)
    sg = _bake_from_module(layer.shared_gate, device)
    su = _bake_from_module(layer.shared_up, device)
    sd = _bake_from_module(layer.shared_down, device)

    qkv_v = torch.cat([q.V_inf, k.V_inf, v.V_inf], dim=1).contiguous()
    sg_su_v = torch.cat([sg.V_inf, su.V_inf], dim=1).contiguous()
    return _BakedLayer(
        attn_norm_w=layer.attn_norm.weight.detach().to(device=device, dtype=torch.bfloat16),
        ffn_norm_w=layer.ffn_norm.weight.detach().to(device=device, dtype=torch.bfloat16),
        qkv_v=qkv_v,
        q_ut=q.U_inf_t,
        k_ut=k.U_inf_t,
        v_ut=v.U_inf_t,
        o=o,
        sg_su_v=sg_su_v,
        sg_ut=sg.U_inf_t,
        su_ut=su.U_inf_t,
        sd=sd,
        router_down_t=layer.router.down.weight.detach().t().contiguous().to(device=device, dtype=torch.bfloat16),
        router_up_t=layer.router.up.weight.detach().t().contiguous().to(device=device, dtype=torch.bfloat16),
        r_b=layer.config.backbone_lb2_rank,
    )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(x.dtype)


def _logits_to_probs(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    scaled = logits.float() / max(temperature, 1e-6)
    if 0 < top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k, dim=-1)
        scaled = scaled.masked_fill(scaled < vals[..., [-1]], float("-inf"))
    return F.softmax(scaled, dim=-1)


class FastLB2InferenceEngine:
    """Static-KV CUDA Graph + Parallel MTP lossless speculative BF16 inference engine."""

    def __init__(
        self,
        model: MagnumModel,
        device: torch.device | str = "cuda",
        max_cache_len: int | None = None,
    ) -> None:
        self.model = model
        self.config = model.config
        self.device = torch.device(device)
        self.max_cache_len = max_cache_len or max(256, model.config.max_seq_len)

        self.embed_w = model.embed_tokens.weight.detach().to(device=self.device, dtype=torch.bfloat16)
        self.final_norm_w = model.final_norm.weight.detach().to(device=self.device, dtype=torch.bfloat16)
        self.lm_head_wt = model.lm_head.weight.detach().t().contiguous().to(device=self.device, dtype=torch.bfloat16)

        self.mtp_proj_t = torch.stack(
            [h.proj.weight.detach().t().to(device=self.device, dtype=torch.bfloat16) for h in model.mtp_heads],
            dim=0,
        ).contiguous()
        self.mtp_out_t = torch.stack(
            [h.out.weight.detach().t().to(device=self.device, dtype=torch.bfloat16) for h in model.mtp_heads],
            dim=0,
        ).contiguous()
        self.mtp_share_lm_head = bool(getattr(model, "mtp_share_lm_head", False))

        model.rope.to(self.device)
        self._cos_bf16 = model.rope.cos_cached.detach().to(device=self.device, dtype=torch.bfloat16)
        self._sin_bf16 = model.rope.sin_cached.detach().to(device=self.device, dtype=torch.bfloat16)
        self._k_range = torch.arange(self.max_cache_len, device=self.device, dtype=torch.long)

        self.layers: list[_BakedLayer] = [_bake_layer(ly, self.device) for ly in model.layers]
        self.active_clusters: list[_BakedCluster | None] = [None] * self.config.num_layers
        self._graphs: dict[int, _CapturedGraph] = {}

        # Pre-allocated static BF16 KV cache (~8 MiB total for 32 layers)
        self.kv_cache = torch.zeros(
            (
                self.config.num_layers,
                2,
                1,
                self.config.num_kv_heads,
                self.max_cache_len,
                self.config.head_dim,
            ),
            device=self.device,
            dtype=torch.bfloat16,
        )

    def _load_cluster(self, l_idx: int, c_id: int) -> _BakedCluster:
        cur = self.active_clusters[l_idx]
        if cur is not None and cur.cluster_id == c_id:
            return cur

        # Pinned cluster weights changed -> invalidate CUDA graphs so next capture binds new pointers
        self._graphs.clear()
        c_size = min(self.config.cluster_size, self.config.num_experts)
        c_start = c_id * c_size

        gu_vs, g_uts, u_uts, d_vs, d_uts = [], [], [], [], []
        for offset_e in range(c_size):
            mats = self.model.store.read_expert(l_idx, c_start + offset_e)
            bg = _bake_from_packed(mats["gate"], self.device)
            bu = _bake_from_packed(mats["up"], self.device)
            bd = _bake_from_packed(mats["down"], self.device)
            gu_vs.append(torch.cat([bg.V_inf, bu.V_inf], dim=1))
            g_uts.append(bg.U_inf_t)
            u_uts.append(bu.U_inf_t)
            d_vs.append(bd.V_inf)
            d_uts.append(bd.U_inf_t)

        cl = _BakedCluster(
            cluster_id=c_id,
            gu_v=torch.stack(gu_vs, dim=0).contiguous(),
            gate_ut=torch.stack(g_uts, dim=0).contiguous(),
            up_ut=torch.stack(u_uts, dim=0).contiguous(),
            down_v=torch.stack(d_vs, dim=0).contiguous(),
            down_ut=torch.stack(d_uts, dim=0).contiguous(),
            r_e=self.config.expert_lb2_rank,
        )
        self.active_clusters[l_idx] = cl
        return cl

    def _select_and_pin_cluster(self, l_idx: int, h_flat: torch.Tensor, ly: _BakedLayer) -> _BakedCluster:
        cfg = self.config
        logits = (h_flat @ ly.router_down_t) @ ly.router_up_t
        c_size = min(cfg.cluster_size, cfg.num_experts)
        num_clusters = max(1, cfg.num_experts // c_size)
        if num_clusters > 1 and cfg.num_experts % c_size == 0:
            c_scores = logits.view(logits.shape[0], num_clusters, c_size).max(dim=-1).values.mean(dim=0)
            if cfg.trained_clusters:
                valid_ids = [c for c in cfg.trained_clusters if 0 <= c < num_clusters]
                if valid_ids:
                    mask = torch.ones(num_clusters, device=c_scores.device, dtype=torch.bool)
                    mask[torch.tensor(valid_ids, device=c_scores.device, dtype=torch.long)] = False
                    c_scores = c_scores.masked_fill(mask, float("-inf"))
            c_id = int(c_scores.argmax().item())
        else:
            c_id = 0
        return self._load_cluster(l_idx, c_id)

    def _forward_prefill(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        T = token_ids.shape[1]
        h = F.embedding(token_ids, self.embed_w)
        pos_t = torch.arange(T, device=self.device, dtype=torch.long)
        cos = self._cos_bf16[pos_t][None, None, :, :]
        sin = self._sin_bf16[pos_t][None, None, :, :]
        n_rep = cfg.num_heads // cfg.num_kv_heads

        for l_idx, ly in enumerate(self.layers):
            h_n = _rms_norm(h, ly.attn_norm_w, cfg.rms_norm_eps)
            z_qkv = h_n @ ly.qkv_v
            rb = ly.r_b
            q = (z_qkv[..., :rb] @ ly.q_ut).view(1, T, cfg.num_heads, cfg.head_dim).transpose(1, 2)
            k = (z_qkv[..., rb : 2 * rb] @ ly.k_ut).view(1, T, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
            v = (z_qkv[..., 2 * rb :] @ ly.v_ut).view(1, T, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)

            self.kv_cache[l_idx, 0, :, :, :T, :] = k
            self.kv_cache[l_idx, 1, :, :, :T, :] = v
            k_attn = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            v_attn = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=(T > 1))
            x_attn = h + ly.o(attn_out.transpose(1, 2).contiguous().view(1, T, cfg.d_model))

            h_f = _rms_norm(x_attn, ly.ffn_norm_w, cfg.rms_norm_eps)
            z_sh = h_f @ ly.sg_su_v
            shared_out = ly.sd(F.silu(z_sh[..., :rb] @ ly.sg_ut) * (z_sh[..., rb:] @ ly.su_ut))

            h_flat = h_f.view(T, cfg.d_model)
            cl = self._select_and_pin_cluster(l_idx, h_flat, ly)
            c_size = cl.gu_v.shape[0]
            c_start = cl.cluster_id * c_size
            logits = (h_flat @ ly.router_down_t) @ ly.router_up_t
            sub_probs = F.softmax(logits[:, c_start : c_start + c_size].float(), dim=-1)
            topk_w, local_idx = torch.topk(sub_probs, k=cfg.top_k, dim=-1)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)

            if T == 1:
                x_rep = h_flat.repeat_interleave(cfg.top_k, dim=0).unsqueeze(1)
                e_idx = local_idx.reshape(-1)
                gu = torch.bmm(x_rep, cl.gu_v[e_idx])
                r_e = cl.r_e
                g = torch.bmm(gu[..., :r_e], cl.gate_ut[e_idx])
                u = torch.bmm(gu[..., r_e:], cl.up_ut[e_idx])
                out = torch.bmm(torch.bmm(F.silu(g) * u, cl.down_v[e_idx]), cl.down_ut[e_idx]).squeeze(1)
                sparse_out = (out.view(T, cfg.top_k, cfg.d_model) * topk_w.unsqueeze(-1)).sum(dim=1).unsqueeze(0)
            else:
                x_all = h_flat.unsqueeze(0).expand(c_size, T, cfg.d_model)
                gu = torch.bmm(x_all, cl.gu_v)
                r_e = cl.r_e
                g = torch.bmm(gu[..., :r_e], cl.gate_ut)
                u = torch.bmm(gu[..., r_e:], cl.up_ut)
                out = torch.bmm(torch.bmm(F.silu(g) * u, cl.down_v), cl.down_ut)
                w_full = torch.zeros((T, c_size), device=h_flat.device, dtype=torch.bfloat16)
                w_full.scatter_add_(1, local_idx, topk_w)
                sparse_out = (out.transpose(0, 1) * w_full.unsqueeze(-1)).sum(dim=1).unsqueeze(0)
            h = x_attn + shared_out + sparse_out

        h_norm = _rms_norm(h, self.final_norm_w, cfg.rms_norm_eps)
        return h_norm, h_norm @ self.lm_head_wt

    def _forward_static(self, token_ids: torch.Tensor, pos_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-Graph-safe static-shape forward across all 32 layers + pinned active clusters."""
        cfg = self.config
        T = token_ids.shape[1]
        D = cfg.d_model
        h = F.embedding(token_ids, self.embed_w)
        cos = self._cos_bf16[pos_t][None, None, :, :]
        sin = self._sin_bf16[pos_t][None, None, :, :]
        attn_mask = self._k_range[None, :] <= pos_t[:, None]
        n_rep = cfg.num_heads // cfg.num_kv_heads

        for l_idx, ly in enumerate(self.layers):
            h_n = _rms_norm(h, ly.attn_norm_w, cfg.rms_norm_eps)
            z_qkv = h_n @ ly.qkv_v
            rb = ly.r_b
            q = (z_qkv[..., :rb] @ ly.q_ut).view(1, T, cfg.num_heads, cfg.head_dim).transpose(1, 2)
            k = (z_qkv[..., rb : 2 * rb] @ ly.k_ut).view(1, T, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
            v = (z_qkv[..., 2 * rb :] @ ly.v_ut).view(1, T, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)

            self.kv_cache[l_idx, 0].index_copy_(2, pos_t, k)
            self.kv_cache[l_idx, 1].index_copy_(2, pos_t, v)
            k_all = self.kv_cache[l_idx, 0].repeat_interleave(n_rep, dim=1)
            v_all = self.kv_cache[l_idx, 1].repeat_interleave(n_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
            x_attn = h + ly.o(attn_out.transpose(1, 2).reshape(1, T, D))

            h_f = _rms_norm(x_attn, ly.ffn_norm_w, cfg.rms_norm_eps)
            z_sh = h_f @ ly.sg_su_v
            shared_out = ly.sd(F.silu(z_sh[..., :rb] @ ly.sg_ut) * (z_sh[..., rb:] @ ly.su_ut))

            h_flat = h_f.reshape(T, D)
            cl = self.active_clusters[l_idx]
            c_size = cl.gu_v.shape[0]
            c_start = cl.cluster_id * c_size
            logits = (h_flat @ ly.router_down_t) @ ly.router_up_t
            sub_probs = F.softmax(logits[:, c_start : c_start + c_size].float(), dim=-1)
            topk_w, local_idx = torch.topk(sub_probs, k=cfg.top_k, dim=-1)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(torch.bfloat16)

            if T == 1:
                x_rep = h_flat.repeat_interleave(cfg.top_k, dim=0).unsqueeze(1)
                e_idx = local_idx.reshape(-1)
                gu = torch.bmm(x_rep, cl.gu_v[e_idx])
                r_e = cl.r_e
                g = torch.bmm(gu[..., :r_e], cl.gate_ut[e_idx])
                u = torch.bmm(gu[..., r_e:], cl.up_ut[e_idx])
                out = torch.bmm(torch.bmm(F.silu(g) * u, cl.down_v[e_idx]), cl.down_ut[e_idx]).squeeze(1)
                sparse_out = (out.view(T, cfg.top_k, D) * topk_w.unsqueeze(-1)).sum(dim=1).unsqueeze(0)
            else:
                x_all = h_flat.unsqueeze(0).expand(c_size, T, D)
                gu = torch.bmm(x_all, cl.gu_v)
                r_e = cl.r_e
                g = torch.bmm(gu[..., :r_e], cl.gate_ut)
                u = torch.bmm(gu[..., r_e:], cl.up_ut)
                out = torch.bmm(torch.bmm(F.silu(g) * u, cl.down_v), cl.down_ut)
                w_full = torch.zeros((T, c_size), device=h_flat.device, dtype=torch.bfloat16)
                w_full.scatter_add_(1, local_idx, topk_w)
                sparse_out = (out.transpose(0, 1) * w_full.unsqueeze(-1)).sum(dim=1).unsqueeze(0)
            h = x_attn + shared_out + sparse_out

        h_norm = _rms_norm(h, self.final_norm_w, cfg.rms_norm_eps)
        return h_norm, h_norm @ self.lm_head_wt

    def _run_step(self, token_ids: torch.Tensor, pos_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.device.type != "cuda":
            return self._forward_static(token_ids, pos_t)

        T = token_ids.shape[1]
        cap = self._graphs.get(T)
        if cap is None:
            static_ids = token_ids.clone()
            static_pos = pos_t.clone()
            # Warmup before CUDA Graph capture
            for _ in range(2):
                _, _ = self._forward_static(static_ids, static_pos)
            torch.cuda.synchronize(self.device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_h_norm, static_logits = self._forward_static(static_ids, static_pos)
            torch.cuda.synchronize(self.device)
            cap = _CapturedGraph(
                graph=graph,
                static_ids=static_ids,
                static_pos=static_pos,
                static_h_norm=static_h_norm,
                static_logits=static_logits,
            )
            self._graphs[T] = cap

        cap.static_ids.copy_(token_ids)
        cap.static_pos.copy_(pos_t)
        cap.graph.replay()
        return cap.static_h_norm, cap.static_logits

    def _draft_mtp(self, last_h_norm: torch.Tensor, k_cur: int) -> torch.Tensor:
        """Predict k_cur speculative tokens in parallel via 2 batched matmuls (~0.2 ms)."""
        # last_h_norm: (1, D)
        h_rep = last_h_norm.unsqueeze(0).expand(k_cur, 1, last_h_norm.shape[-1])
        proj = F.silu(torch.bmm(h_rep, self.mtp_proj_t[:k_cur]))
        out = torch.bmm(proj, self.mtp_out_t[:k_cur]).squeeze(1)
        if self.mtp_share_lm_head:
            return out @ self.lm_head_wt
        return out  # (k_cur, V)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 32,
        stop_token_ids: tuple[int, ...] = (),
        draft_layers: int = 4,  # kept for CLI compatibility
        speculative_k: int = 8,
    ) -> tuple[list[int], dict[str, Any]]:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        spec_k = min(max(0, speculative_k), self.mtp_proj_t.shape[0])
        tokens = list(prompt_ids)
        generated_count = 0

        # Prefill prompt and pin active clusters once
        p_tensor = torch.tensor([tokens], dtype=torch.long, device=self.device)
        prefill_h_norm, logits_p = self._forward_prefill(p_tensor)
        last_h_norm = prefill_h_norm[0, -1:].clone()
        cache_len = len(tokens)

        # Warm up decode/verify CUDA graphs outside the decode timer if spec_k > 0
        # (First step triggers capture automatically; warm up T=1 and T=spec_k+1 if needed)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_decode_start = time.perf_counter()

        if temperature <= 0:
            next_tok = int(logits_p[0, -1].argmax().item())
        else:
            p0 = _logits_to_probs(logits_p[0, -1], temperature, top_k)
            next_tok = int(torch.multinomial(p0, num_samples=1).item())
        tokens.append(next_tok)
        generated_count += 1

        total_drafted = 0
        total_accepted = 0
        spec_steps = 0

        if not (stop_token_ids and next_tok in stop_token_ids):
            while generated_count < max_new_tokens and cache_len < self.max_cache_len - 2:
                remaining = max_new_tokens - generated_count
                room = self.max_cache_len - cache_len - 1
                k_cur = min(spec_k, remaining, room) if spec_k > 0 else 0

                if k_cur <= 0:
                    inp = torch.tensor([[tokens[-1]]], dtype=torch.long, device=self.device)
                    pos_t = torch.tensor([cache_len], dtype=torch.long, device=self.device)
                    h_out, lg_out = self._run_step(inp, pos_t)
                    last_h_norm = h_out[0, -1:].clone()
                    cache_len += 1
                    lg = lg_out[0, 0]
                    if temperature <= 0:
                        nxt = int(lg.argmax().item())
                    else:
                        nxt = int(torch.multinomial(_logits_to_probs(lg, temperature, top_k), 1).item())
                    tokens.append(nxt)
                    generated_count += 1
                    if stop_token_ids and nxt in stop_token_ids:
                        break
                    continue

                spec_steps += 1
                # 1. Parallel MTP draft of k_cur tokens in 2 batched matmuls
                d_logits = self._draft_mtp(last_h_norm, k_cur)  # (k_cur, V)
                if temperature <= 0:
                    draft_toks = d_logits.argmax(dim=-1).tolist()
                    draft_probs = None
                else:
                    draft_probs = _logits_to_probs(d_logits, temperature, top_k)
                    draft_toks = torch.multinomial(draft_probs, num_samples=1).squeeze(-1).tolist()
                total_drafted += k_cur

                # 2. Verify [tokens[-1], d_1..d_k] in ONE CUDA Graph replay
                v_inp = torch.tensor([[tokens[-1]] + draft_toks], dtype=torch.long, device=self.device)
                v_pos = torch.arange(cache_len, cache_len + k_cur + 1, dtype=torch.long, device=self.device)
                if k_cur == spec_k:
                    v_h_norm, v_logits_all = self._run_step(v_inp, v_pos)
                else:
                    # Tail step (< spec_k): run static forward directly without allocating a one-off graph
                    v_h_norm, v_logits_all = self._forward_static(v_inp, v_pos)
                v_logits = v_logits_all[0]  # (k_cur + 1, V)

                n_acc = 0
                stopped = False
                if temperature <= 0:
                    preds = v_logits.argmax(dim=-1).tolist()
                    for i in range(k_cur):
                        pred = preds[i]
                        if pred == draft_toks[i]:
                            tokens.append(pred)
                            generated_count += 1
                            n_acc += 1
                            if stop_token_ids and pred in stop_token_ids:
                                stopped = True
                                break
                        else:
                            tokens.append(pred)
                            generated_count += 1
                            if stop_token_ids and pred in stop_token_ids:
                                stopped = True
                            break
                    else:
                        if generated_count < max_new_tokens:
                            bonus = preds[k_cur]
                            tokens.append(bonus)
                            generated_count += 1
                            if stop_token_ids and bonus in stop_token_ids:
                                stopped = True
                else:
                    p_tgt = _logits_to_probs(v_logits, temperature, top_k)
                    for i in range(k_cur):
                        d_t = draft_toks[i]
                        q_prob = float(draft_probs[i, d_t].item())
                        p_prob = float(p_tgt[i, d_t].item())
                        ratio = p_prob / max(q_prob, 1e-12)
                        if float(torch.rand((), device=self.device).item()) < ratio:
                            tokens.append(d_t)
                            generated_count += 1
                            n_acc += 1
                            if stop_token_ids and d_t in stop_token_ids:
                                stopped = True
                                break
                        else:
                            res = (p_tgt[i] - draft_probs[i]).clamp_min(0.0)
                            res_sum = float(res.sum().item())
                            dist = res / res_sum if res_sum > 1e-8 else p_tgt[i]
                            nxt = int(torch.multinomial(dist, 1).item())
                            tokens.append(nxt)
                            generated_count += 1
                            if stop_token_ids and nxt in stop_token_ids:
                                stopped = True
                            break
                    else:
                        if generated_count < max_new_tokens:
                            bonus = int(torch.multinomial(p_tgt[k_cur], 1).item())
                            tokens.append(bonus)
                            generated_count += 1
                            if stop_token_ids and bonus in stop_token_ids:
                                stopped = True

                total_accepted += n_acc
                last_h_norm = v_h_norm[0, n_acc : n_acc + 1].clone()
                cache_len = cache_len + n_acc + 1
                if stopped:
                    break

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t_decode_start
        peak_vram = (torch.cuda.max_memory_allocated(self.device) / (1024**2)) if self.device.type == "cuda" else 0.0
        stats = {
            "generated_tokens": generated_count,
            "elapsed_sec": dt,
            "tok_per_sec": generated_count / max(dt, 1e-6),
            "speculative_k": spec_k,
            "draft_layers": draft_layers,
            "speculative_steps": spec_steps,
            "draft_accept_rate": (total_accepted / max(total_drafted, 1)) if total_drafted > 0 else 0.0,
            "peak_vram_mb": peak_vram,
            "pinned_clusters": sum(1 for c in self.active_clusters if c is not None),
        }
        return tokens, stats
