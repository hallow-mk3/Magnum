from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import batch_iterator, load_corpus_tokens, mdata_batch_iterator
from .dataset_codec import CompressedDatasetStream
from .littlebit2 import (
    PackedLB2Matrix,
    _pack_from_factors,
    fit_multiscale_als,
    joint_itq_align,
    littlebit2_linear_forward,
    reconstruct_latents,
    smooth_sign,
)
from .model import MagnumModel
from .tokenizer import ByteTokenizer, load_tokenizer


@torch.no_grad()
def _stochastic_round_bf16_(dst: torch.Tensor, src_fp32: torch.Tensor) -> None:
    """Unbiased IEEE-754 stochastic rounding from FP32 tensor into BF16 destination."""
    src = src_fp32.contiguous()
    noise = torch.randint(0, 65536, src.shape, device=src.device, dtype=torch.int32)
    rounded = ((src.view(torch.int32) + noise) & ~0xFFFF).view(torch.float32)
    dst.copy_(rounded.to(torch.bfloat16))


class CPUAdamWLite:
    """Memory-lightweight AdamW storing optimizer moments on CPU for backbone & head params."""

    def __init__(self, betas: tuple[float, float] = (0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.01) -> None:
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.state: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def step_params(self, params: list[nn.Parameter], lr: float, max_grad_norm: float = 1.0) -> None:
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return
        total_norm_sq = sum(float(g.float().pow(2).sum().item()) for g in grads)
        clip_coef = min(1.0, max_grad_norm / (math.sqrt(total_norm_sq) + 1e-6))

        bc1 = 1.0 - self.beta1 ** self.step_count
        bc2 = 1.0 - self.beta2 ** self.step_count

        for p in params:
            if p.grad is None:
                continue
            g = (p.grad.detach().float() * clip_coef).cpu()
            pid = id(p)
            if pid not in self.state:
                m = torch.zeros_like(g, dtype=torch.float32)
                v = torch.zeros_like(g, dtype=torch.float32)
                self.state[pid] = (m, v)
            else:
                m, v = self.state[pid]

            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            update = (m / bc1) / ((v / bc2).sqrt() + self.eps)

            p_cpu = p.data.detach().float().cpu()
            if self.weight_decay > 0.0 and p.ndim >= 2:
                p_cpu.mul_(1.0 - lr * self.weight_decay)
            p_cpu.add_(update, alpha=-lr)
            p.data.copy_(p_cpu.to(device=p.device, dtype=p.dtype))
            p.grad = None


class GPUInt8Lion:
    """Memory-compact Lion optimizer storing INT8 quantized momentum on GPU (~0.25 bytes/param)."""

    def __init__(
        self,
        params: list[nn.Parameter],
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.beta1, self.beta2 = betas
        self.weight_decay = weight_decay
        self.m_q: list[torch.Tensor] = [
            torch.zeros(p.shape, dtype=torch.int8, device=p.device) for p in self.params
        ]
        self.m_scale: list[torch.Tensor] = [
            torch.ones((), dtype=torch.float32, device=p.device) for p in self.params
        ]

    @torch.no_grad()
    def step(self, lr: float, max_grad_norm: float = 1.0) -> None:
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=max_grad_norm)
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            m = self.m_q[idx].float() * self.m_scale[idx]

            c = self.beta1 * m + (1.0 - self.beta1) * g
            p_f = p.data.detach().float()
            if p.ndim == 1:
                p_mag = float(p_f.abs().mean().clamp(1e-4, 1.0).item())
                eff_lr = lr * 0.1 * p_mag
            else:
                eff_lr = lr
            if self.weight_decay > 0.0 and p.ndim >= 2:
                p_f.mul_(1.0 - eff_lr * self.weight_decay)
            rms = c.pow(2).mean().sqrt().clamp_min(1e-8)
            upd = (c / rms).clamp(-3.0, 3.0)
            p_f.add_(upd, alpha=-eff_lr)

            if p.dtype == torch.bfloat16:
                _stochastic_round_bf16_(p.data, p_f)
            else:
                p.data.copy_(p_f.to(dtype=p.dtype))

            m_new = self.beta2 * m + (1.0 - self.beta2) * g
            new_scale = (m_new.abs().max() / 127.0).clamp_min(1e-8)
            self.m_q[idx].copy_((m_new / new_scale).round().clamp(-127, 127).to(torch.int8))
            self.m_scale[idx].copy_(new_scale)
            p.grad = None


class _ClusterBundle(nn.Module):
    """Contiguous trainable LittleBit-2 tensors for one cluster of C experts in one layer."""

    def __init__(self, c_id: int, tensors: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.cluster_id = c_id
        for k, v in tensors.items():
            setattr(self, k, nn.Parameter(v))
        self.dirty = False

    def forward_experts(
        self,
        h_flat: torch.Tensor,
        local_idx: torch.Tensor,
        topk_w: torch.Tensor,
        surrogate: str,
        beta: float,
    ) -> torch.Tensor:
        dtype = h_flat.dtype
        c_size = self.U_gate.shape[0]
        # Compute sign() once on the 8-expert cluster (~3.9 MB) instead of replicating per token!
        bu_g = smooth_sign(self.U_gate, surrogate, beta).to(dtype)
        bv_g = smooth_sign(self.V_gate, surrogate, beta).to(dtype)
        bu_u = smooth_sign(self.U_up, surrogate, beta).to(dtype)
        bv_u = smooth_sign(self.V_up, surrogate, beta).to(dtype)
        bu_d = smooth_sign(self.U_down, surrogate, beta).to(dtype)
        bv_d = smooth_sign(self.V_down, surrogate, beta).to(dtype)

        h_g, g_g, l_g = self.h_gate.to(dtype), self.g_gate.to(dtype), self.l_gate.to(dtype)
        h_u, g_u, l_u = self.h_up.to(dtype), self.g_up.to(dtype), self.l_up.to(dtype)
        h_d, g_d, l_d = self.h_down.to(dtype), self.g_down.to(dtype), self.l_down.to(dtype)

        sparse_out = torch.zeros_like(h_flat)
        for c in range(c_size):
            tok_pos, slot_pos = torch.where(local_idx == c)
            if tok_pos.numel() == 0:
                continue
            x_c = h_flat[tok_pos]
            g_c = littlebit2_linear_forward(x_c, bu_g[c], bv_g[c], h_g[c], g_g[c], l_g[c])
            u_c = littlebit2_linear_forward(x_c, bu_u[c], bv_u[c], h_u[c], g_u[c], l_u[c])
            y_c = littlebit2_linear_forward(F.silu(g_c) * u_c, bu_d[c], bv_d[c], h_d[c], g_d[c], l_d[c])
            w_c = topk_w[tok_pos, slot_pos].unsqueeze(-1).to(y_c.dtype)
            sparse_out.index_add_(0, tok_pos, y_c * w_c)
        return sparse_out


@torch.no_grad()
def _stateless_cluster_step(bundle: _ClusterBundle, lr: float, max_grad_norm: float = 1.0) -> None:
    """Stateless scale-aware update for contiguous cluster tensors with BF16 stochastic rounding."""
    params = [p for p in bundle.parameters() if p.grad is not None]
    if not params:
        return
    total_norm_sq = sum(float(p.grad.float().pow(2).sum().item()) for p in params)
    clip_coef = min(1.0, max_grad_norm / (math.sqrt(total_norm_sq) + 1e-6))

    for p in params:
        g = p.grad.detach().float() * clip_coef
        p_f = p.data.detach().float()
        g_scale = g.abs().mean().clamp_min(1e-7)
        upd = (g / g_scale).clamp(-2.0, 2.0)
        if p.ndim >= 2:
            p_f.add_(upd, alpha=-lr * 0.5)
        else:
            p_mag = float(p_f.abs().mean().clamp(1e-5, 1.0).item())
            p_f.add_(upd, alpha=-lr * 0.1 * p_mag)
        if p.dtype == torch.bfloat16:
            _stochastic_round_bf16_(p.data, p_f)
        else:
            p.data.copy_(p_f.to(dtype=p.dtype))
        p.grad = None


class WindowedClusterBank:
    """Manages contiguous active clusters (8 experts/layer) rotated across the 1T .lb2 bank."""

    def __init__(
        self,
        model: MagnumModel,
        device: torch.device,
        resident_device: torch.device | None,
        itq_iters: int = 4,
        keep_backbone_on_device: bool = False,
        allowed_clusters: list[int] | None = None,
    ) -> None:
        self.model = model
        self.config = model.config
        self.store = model.store
        self.device = device
        self.resident_device = resident_device
        self.itq_iters = itq_iters
        self.keep_backbone_on_device = keep_backbone_on_device

        c_size = min(self.config.cluster_size, self.config.num_experts)
        if c_size <= 0 or self.config.num_experts % c_size != 0:
            c_size = self.config.num_experts
        self.c_size = c_size
        self.num_clusters = max(1, self.config.num_experts // self.c_size)
        raw_allowed = allowed_clusters if allowed_clusters is not None else self.config.trained_clusters
        valid_allowed = sorted({int(c) for c in raw_allowed if 0 <= int(c) < self.num_clusters}) if raw_allowed else None
        self.allowed_clusters: list[int] | None = valid_allowed

        self.bundles: list[_ClusterBundle | None] = [None] * self.config.num_layers
        self.unique_experts_touched: set[tuple[int, int]] = set()
        self.clusters_used: set[int] = set()
        self.commits = 0
        self.window_rotations = 0

    def load_window(self, window_idx: int, cluster_ids: list[int] | None = None) -> None:
        """Flush any dirty previous window and load next (or router-guided) cluster per layer."""
        if any(b is not None and b.dirty for b in self.bundles):
            self.flush_all()
            self.window_rotations += 1

        target_dev = self.resident_device
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        for l_idx in range(self.config.num_layers):
            if cluster_ids is not None:
                c_id = cluster_ids[l_idx]
            elif self.allowed_clusters:
                c_id = self.allowed_clusters[window_idx % len(self.allowed_clusters)]
            else:
                c_id = (window_idx * 7 + l_idx * 13) % self.num_clusters
            self._load_single_cluster(l_idx, c_id, target_dev, dtype)

    def _load_single_cluster(
        self,
        l_idx: int,
        c_id: int,
        target_dev: torch.device | None,
        dtype: torch.dtype,
    ) -> _ClusterBundle:
        c_start = c_id * self.c_size
        self.clusters_used.add(c_id)
        parts: dict[str, list[torch.Tensor]] = {
            f"{k}_{proj}": []
            for proj in ("gate", "up", "down")
            for k in ("U", "V", "h", "g", "l")
        }
        for e_off in range(self.c_size):
            e_id = c_start + e_off
            self.unique_experts_touched.add((l_idx, e_id))
            mats = self.store.read_expert(l_idx, e_id)
            for proj in ("gate", "up", "down"):
                u, v, h, g, l = reconstruct_latents(mats[proj], dtype=dtype, device=target_dev)
                parts[f"U_{proj}"].append(u)
                parts[f"V_{proj}"].append(v)
                parts[f"h_{proj}"].append(h)
                parts[f"g_{proj}"].append(g)
                parts[f"l_{proj}"].append(l)

        stacked = {k: torch.stack(vs, dim=0).contiguous() for k, vs in parts.items()}
        bundle = _ClusterBundle(c_id, stacked)
        self.bundles[l_idx] = bundle
        return bundle

    @torch.no_grad()
    def load_router_guided_window(self, sample_ids: torch.Tensor) -> list[int]:
        """Select and load each layer's top router cluster matching FastLB2InferenceEngine."""
        if any(b is not None and b.dirty for b in self.bundles):
            self.flush_all()
            self.window_rotations += 1

        dev = self.device
        model = self.model
        cfg = self.config
        target_dev = self.resident_device
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.amp.autocast("cpu", enabled=False)
        )

        chosen_cids: list[int] = []
        with amp_ctx:
            model.embed_tokens.to(dev)
            model.rope.to(dev)
            h = model.embed_tokens(sample_ids.to(dev))
            if not self.keep_backbone_on_device and dev.type == "cuda":
                model.embed_tokens.to("cpu")

            for l_idx, layer in enumerate(model.layers):
                if not self.keep_backbone_on_device and dev.type == "cuda":
                    layer.to(dev)
                h_attn, _ = layer.forward_attention(h, model.rope, kv_cache=None, offset=0)
                h_norm = layer.ffn_norm(h_attn)
                h_flat = h_norm.view(-1, cfg.d_model)
                logits = layer.router.up(layer.router.down(h_flat.to(layer.router.down.weight.dtype))).float()
                if self.num_clusters > 1:
                    c_scores = logits.view(logits.shape[0], self.num_clusters, self.c_size).max(dim=-1).values.mean(dim=0)
                    if self.allowed_clusters:
                        mask = torch.ones(self.num_clusters, device=c_scores.device, dtype=torch.bool)
                        mask[torch.tensor(self.allowed_clusters, device=c_scores.device, dtype=torch.long)] = False
                        c_scores = c_scores.masked_fill(mask, float("-inf"))
                    c_id = int(c_scores.argmax().item())
                else:
                    c_id = 0
                chosen_cids.append(c_id)
                bundle = self._load_single_cluster(l_idx, c_id, target_dev, dtype)
                if target_dev is None and dev.type == "cuda":
                    bundle.to(dev)

                shared_out = layer.shared_down(F.silu(layer.shared_gate(h_norm)) * layer.shared_up(h_norm))
                c_start = c_id * self.c_size
                sub_probs = F.softmax(logits[:, c_start : c_start + self.c_size], dim=-1)
                topk_w, local_idx = torch.topk(sub_probs, k=cfg.top_k, dim=-1)
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                sparse_out = bundle.forward_experts(h_flat, local_idx, topk_w, cfg.surrogate, cfg.tanh_beta)
                h = h_attn + shared_out + sparse_out.view(h_attn.shape)

                if target_dev is None and dev.type == "cuda":
                    bundle.to("cpu")
                if not self.keep_backbone_on_device and dev.type == "cuda":
                    layer.to("cpu")
        return chosen_cids

    @torch.no_grad()
    def flush_all(self) -> int:
        """Align all dirty experts in the current window via GPU Joint-ITQ and write to .lb2."""
        committed = 0
        itq_dev = self.device if self.device.type == "cuda" else torch.device("cpu")

        for l_idx, bundle in enumerate(self.bundles):
            if bundle is None or not bundle.dirty:
                continue
            c_start = bundle.cluster_id * self.c_size
            for e_off in range(self.c_size):
                e_id = c_start + e_off
                packed_mats: dict[str, PackedLB2Matrix] = {}
                for p_i, proj in enumerate(("gate", "up", "down")):
                    u_f = getattr(bundle, f"U_{proj}").data[e_off].to(device=itq_dev, dtype=torch.float32)
                    v_f = getattr(bundle, f"V_{proj}").data[e_off].to(device=itq_dev, dtype=torch.float32)
                    h_f = getattr(bundle, f"h_{proj}").data[e_off].to(device=itq_dev, dtype=torch.float32)
                    g_f = getattr(bundle, f"g_{proj}").data[e_off].to(device=itq_dev, dtype=torch.float32)
                    l_f = getattr(bundle, f"l_{proj}").data[e_off].to(device=itq_dev, dtype=torch.float32)

                    bu_curr = torch.where(u_f >= 0, 1.0, -1.0)
                    bv_curr = torch.where(v_f >= 0, 1.0, -1.0)
                    h_rms = h_f.pow(2).mean().sqrt().clamp_min(1e-8)
                    g_rms = g_f.pow(2).mean().sqrt().clamp_min(1e-8)
                    packed_mats[proj] = _pack_from_factors(
                        bu_curr,
                        bv_curr,
                        h_f / h_rms,
                        g_f / g_rms,
                        l_f * (h_rms * g_rms),
                    )

                self.store.write_expert(l_idx, e_id, packed_mats)
                committed += 1
                self.commits += 1
            bundle.dirty = False

        self.store.flush()
        return committed


def _forward_layer_with_cluster(
    layer,
    h_in: torch.Tensor,
    rope,
    bundle: _ClusterBundle,
    c_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward one Transformer layer using batched torch.bmm inside the active cluster."""
    cfg = layer.config
    h_attn, _ = layer.forward_attention(h_in, rope, kv_cache=None, offset=0)
    B, T, D = h_attn.shape
    h_norm = layer.ffn_norm(h_attn)
    shared_out = layer.shared_down(F.silu(layer.shared_gate(h_norm)) * layer.shared_up(h_norm))

    h_flat = h_norm.view(B * T, D)
    logits = layer.router.up(layer.router.down(h_flat.to(layer.router.down.weight.dtype))).float()
    probs_full = F.softmax(logits, dim=-1)

    c_start = bundle.cluster_id * c_size
    sub_probs = F.softmax(logits[:, c_start : c_start + c_size], dim=-1)
    topk_w, local_idx = torch.topk(sub_probs, k=cfg.top_k, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    global_idx = c_start + local_idx
    flat_idx = global_idx.reshape(-1)
    counts = torch.bincount(flat_idx, minlength=cfg.num_experts).float()
    aux_loss = float(cfg.num_experts) * ((counts / float(flat_idx.numel())) * probs_full.mean(dim=0)).sum()

    sparse_out = bundle.forward_experts(h_flat, local_idx, topk_w, cfg.surrogate, cfg.tanh_beta)
    return h_attn + shared_out + sparse_out.view(B, T, D), aux_loss


class EWSRQATTrainer:
    """Windowed-Cluster Rotated QAT trainer with BF16-SR, GPU INT8-Lion, and MTP distillation."""

    def __init__(
        self,
        model: MagnumModel,
        device: torch.device,
        max_resident_experts: int = 512,
        itq_iters: int = 4,
        gpu_resident: bool | None = None,
        cluster_window_steps: int = 50,
        mtp_loss_weight: float = 0.5,
        draft_layers: int = 4,
        draft_loss_weight: float = 0.0,
        router_guided_window: bool = False,
        allowed_clusters: list[int] | None = None,
    ) -> None:
        self.model = model
        self.config = model.config
        self.device = device
        self.cluster_window_steps = max(1, cluster_window_steps)
        self.mtp_loss_weight = mtp_loss_weight
        self.draft_layers = max(1, min(draft_layers, model.config.num_layers - 1))
        self.draft_loss_weight = draft_loss_weight
        self.router_guided_window = router_guided_window
        self.allowed_clusters = allowed_clusters if allowed_clusters is not None else model.config.trained_clusters

        free_bytes = 0
        if device.type == "cuda":
            try:
                free_bytes, _ = torch.cuda.mem_get_info(device.index or 0)
            except Exception as exc:
                print(f"[trainer] VRAM query failed ({exc}); using low-VRAM streamed mode.", flush=True)
                free_bytes = 0

        if gpu_resident is None:
            self.gpu_resident = bool(device.type == "cuda" and free_bytes >= int(4.5 * 1024**3))
            self.gpu_backbone = bool(
                not self.gpu_resident and device.type == "cuda" and free_bytes >= int(620 * 1024**2)
            )
        elif gpu_resident:
            self.gpu_resident = device.type == "cuda"
            self.gpu_backbone = False
        else:
            self.gpu_resident = False
            self.gpu_backbone = False

        self.use_fused_adam = bool(self.gpu_resident and free_bytes >= int(4.5 * 1024**3))

        if self.gpu_resident:
            model.to(device)
            self.backbone_params = self._collect_backbone_params(model)
            if self.use_fused_adam:
                named_backbone = [
                    *((f"embed_tokens.{n}", p) for n, p in model.embed_tokens.named_parameters()),
                    *((f"final_norm.{n}", p) for n, p in model.final_norm.named_parameters()),
                    *((f"lm_head.{n}", p) for n, p in model.lm_head.named_parameters()),
                    *((f"mtp_heads.{n}", p) for n, p in model.mtp_heads.named_parameters()),
                    *(
                        (f"layers.{i}.{n}", p)
                        for i, layer in enumerate(model.layers)
                        for n, p in layer.named_parameters()
                    ),
                ]
                p_dense_2d, p_lb2_uv, p_lb2_l, p_1d_other = [], [], [], []
                seen_ids: set[int] = set()
                for name, p in named_backbone:
                    if not p.requires_grad or id(p) in seen_ids:
                        continue
                    seen_ids.add(id(p))
                    if name.endswith((".U", ".V")):
                        p_lb2_uv.append(p)
                    elif name.endswith(".l"):
                        p_lb2_l.append(p)
                    elif p.ndim >= 2:
                        p_dense_2d.append(p)
                    else:
                        p_1d_other.append(p)
                groups = [
                    g for g in (
                        {"params": p_dense_2d, "lr": 8e-4, "lr_mult": 1.0, "weight_decay": 0.01},
                        {"params": p_lb2_uv, "lr": 8e-4, "lr_mult": 1.0, "weight_decay": 0.0},
                        {"params": p_lb2_l, "lr": 8e-6, "lr_mult": 0.01, "weight_decay": 0.0},
                        {"params": p_1d_other, "lr": 8e-5, "lr_mult": 0.1, "weight_decay": 0.0},
                    )
                    if g["params"]
                ]
                self.fused_adam = torch.optim.AdamW(
                    groups,
                    betas=(0.9, 0.95),
                    fused=True,
                )
                self.int8_lion = None
            else:
                self.fused_adam = None
                self.int8_lion = GPUInt8Lion(self.backbone_params, betas=(0.9, 0.99), weight_decay=0.01)
            self.adam = None
            resident_dev = device
        elif self.gpu_backbone:
            # Cast backbone weights to BF16 on GPU (~238 MiB) + INT8 Lion (~114 MiB) -> zero WDDM spill!
            model.to(device)
            self._cast_backbone_dtype(model, torch.bfloat16)
            self.backbone_params = self._collect_backbone_params(model)
            self.fused_adam = None
            self.int8_lion = GPUInt8Lion(self.backbone_params, betas=(0.9, 0.99), weight_decay=0.01)
            self.adam = None
            resident_dev = None
        else:
            self.backbone_params = []
            self.fused_adam = None
            self.int8_lion = None
            self.adam = CPUAdamWLite()
            resident_dev = None

        self.cluster_bank = WindowedClusterBank(
            model=model,
            device=device,
            resident_device=resident_dev,
            itq_iters=itq_iters,
            keep_backbone_on_device=(self.gpu_resident or self.gpu_backbone),
            allowed_clusters=self.allowed_clusters,
        )

    @staticmethod
    def _collect_backbone_params(model: MagnumModel) -> list[nn.Parameter]:
        raw = (
            list(model.embed_tokens.parameters())
            + list(model.final_norm.parameters())
            + list(model.lm_head.parameters())
            + list(model.mtp_heads.parameters())
            + [p for layer in model.layers for p in layer.parameters()]
        )
        seen: set[int] = set()
        unique: list[nn.Parameter] = []
        for p in raw:
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                unique.append(p)
        return unique

    @staticmethod
    def _cast_backbone_dtype(model: MagnumModel, dtype: torch.dtype) -> None:
        model.embed_tokens.to(dtype)
        model.final_norm.to(dtype)
        model.lm_head.to(dtype)
        model.mtp_heads.to(dtype)
        for layer in model.layers:
            layer.to(dtype)

    @property
    def mode_label(self) -> str:
        if self.gpu_resident and self.fused_adam is not None:
            return "GPU-Resident FP32 + Fused AdamW + GPU-Clusters"
        if self.gpu_resident:
            return "GPU-Resident FP32 + INT8-Lion + GPU-Clusters"
        if self.gpu_backbone:
            return "GPU-Backbone BF16-SR + INT8-Lion + Streamed-Clusters"
        return "Layer-Streamed Low-VRAM"

    def _lr_for_step(self, step: int, total_steps: int, base_lr: float) -> float:
        warmup = max(1, min(8, total_steps // 10))
        if step < warmup:
            return base_lr * float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        return base_lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    def _lm_head_ce_backward(
        self,
        h_final: torch.Tensor,
        tgt_gpu: torch.Tensor,
        amp_ctx,
        loss_scale: float = 1.0,
        chunk_tokens: int = 512,
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        """Compute LM-head cross-entropy and backward pass, chunked along tokens for large vocabs."""
        model = self.model
        cfg = self.config
        D = cfg.d_model
        h_flat = h_final.reshape(-1, D)
        tgt_flat = tgt_gpu.reshape(-1)
        n_tok = int(tgt_flat.numel())

        if cfg.vocab_size <= 2048 or n_tok <= chunk_tokens:
            with amp_ctx:
                h_norm = model.final_norm(h_final)
                logits = model.lm_head(h_norm)
                ce_loss = F.cross_entropy(logits.float().view(-1, cfg.vocab_size), tgt_flat)
            loss_val = float(ce_loss.item())
            (ce_loss * loss_scale).backward()
            return loss_val, h_final.grad.detach(), h_norm.detach()

        total_ce_sum = 0.0
        grad_chunks: list[torch.Tensor] = []
        norm_chunks: list[torch.Tensor] = []
        scale_per_tok = loss_scale / float(max(n_tok, 1))
        for start in range(0, n_tok, chunk_tokens):
            end = min(start + chunk_tokens, n_tok)
            h_c = h_flat[start:end].detach().requires_grad_(True)
            with amp_ctx:
                h_n_c = model.final_norm(h_c)
                logits_c = model.lm_head(h_n_c)
                ce_c = F.cross_entropy(logits_c.float(), tgt_flat[start:end], reduction="sum")
            total_ce_sum += float(ce_c.item())
            norm_chunks.append(h_n_c.detach())
            (ce_c * scale_per_tok).backward()
            grad_chunks.append(h_c.grad.detach())

        grad_h = torch.cat(grad_chunks, dim=0).view_as(h_final)
        h_norm_det = torch.cat(norm_chunks, dim=0).view_as(h_final)
        return total_ce_sum / float(max(n_tok, 1)), grad_h, h_norm_det

    def _train_mtp_heads(
        self,
        h_final_norm: torch.Tensor,
        tgt_gpu: torch.Tensor,
        loss_scale: float = 1.0,
    ) -> float:
        if self.mtp_loss_weight <= 0.0 or len(self.model.mtp_heads) == 0:
            return 0.0
        T = tgt_gpu.shape[1]
        n_heads = min(len(self.model.mtp_heads), max(0, T - 1))
        if n_heads == 0:
            return 0.0
        h_det = h_final_norm.detach()
        share_lm = bool(getattr(self.model, "mtp_share_lm_head", False))
        lm_w = self.model.lm_head.weight.detach() if share_lm else None
        head_weight = (loss_scale * self.mtp_loss_weight) / float(n_heads)
        total_mtp_val = 0.0
        for k in range(n_heads):
            shift = k + 1
            logits_k = self.model.mtp_heads[k](h_det[:, :-shift, :], lm_head_weight=lm_w)
            loss_k = F.cross_entropy(
                logits_k.float().reshape(-1, self.config.vocab_size),
                tgt_gpu[:, shift:].reshape(-1),
            )
            total_mtp_val += float(loss_k.item())
            (loss_k * head_weight).backward()
        return total_mtp_val / float(n_heads)

    def train_step(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        lr: float,
        loss_scale: float = 1.0,
        step_optim: bool = True,
    ) -> dict[str, Any]:
        if self.gpu_resident or self.gpu_backbone:
            return self._train_step_gpu(input_ids, targets, lr, loss_scale=loss_scale, step_optim=step_optim)
        return self._train_step_streamed(input_ids, targets, lr, loss_scale=loss_scale, step_optim=step_optim)

    def _train_step_gpu(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        lr: float,
        loss_scale: float = 1.0,
        step_optim: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        dev = self.device
        model = self.model
        cfg = self.config

        torch.cuda.reset_peak_memory_stats(dev)
        ids_gpu = input_ids.to(dev, non_blocking=True)
        tgt_gpu = targets.to(dev, non_blocking=True)
        c_size = self.cluster_bank.c_size
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)

        # 1. Forward pass in BF16 storing only layer boundary activations on GPU
        saved_inputs: list[torch.Tensor] = []
        with torch.no_grad(), amp_ctx:
            h = model.embed_tokens(ids_gpu)
            saved_inputs.append(h.detach())
            for l_idx, layer in enumerate(model.layers):
                bundle = self.cluster_bank.bundles[l_idx]
                if not self.gpu_resident:
                    bundle.to(dev)
                h, _ = _forward_layer_with_cluster(layer, h, model.rope, bundle, c_size)
                if not self.gpu_resident:
                    bundle.to("cpu")
                saved_inputs.append(h.detach())

        # 2. Chunked LM Head + memory-safe MTP draft heads
        h_final = saved_inputs[-1].detach().requires_grad_(True)
        loss_val, grad_h, h_norm_det = self._lm_head_ce_backward(
            h_final, tgt_gpu, amp_ctx=amp_ctx, loss_scale=loss_scale
        )
        with amp_ctx:
            _ = self._train_mtp_heads(h_norm_det, tgt_gpu, loss_scale=loss_scale)

        # 3. Reverse layer-by-layer recomputation + backward via batched bmm
        aux_loss_total = 0.0
        for l_idx in range(cfg.num_layers - 1, -1, -1):
            layer = model.layers[l_idx]
            bundle = self.cluster_bank.bundles[l_idx]
            if not self.gpu_resident:
                bundle.to(dev)
            h_in = saved_inputs[l_idx].detach().requires_grad_(True)

            with amp_ctx:
                h_out, aux_loss = _forward_layer_with_cluster(layer, h_in, model.rope, bundle, c_size)
                scaled_aux = (cfg.aux_loss_weight * loss_scale) * aux_loss
                bwd_outs = [h_out, scaled_aux]
                bwd_grads = [grad_h, torch.ones_like(scaled_aux)]
                if self.draft_loss_weight > 0.0 and l_idx == self.draft_layers - 1:
                    d_logits = model.lm_head(model.final_norm(h_out))
                    d_ce = F.cross_entropy(d_logits.float().view(-1, cfg.vocab_size), tgt_gpu.view(-1))
                    scaled_d = (self.draft_loss_weight * loss_scale) * d_ce
                    bwd_outs.append(scaled_d)
                    bwd_grads.append(torch.ones_like(scaled_d))
            aux_loss_total += float(aux_loss.item())

            torch.autograd.backward(bwd_outs, bwd_grads)
            grad_h = h_in.grad.detach()

            if step_optim:
                _stateless_cluster_step(bundle, lr=lr)
                bundle.dirty = True
            if not self.gpu_resident:
                bundle.to("cpu")

        # 4. Embedding backward + Fused AdamW or INT8 Lion update across full backbone
        with amp_ctx:
            emb_out = model.embed_tokens(ids_gpu)
        emb_out.backward(grad_h)
        if step_optim:
            if self.fused_adam is not None:
                torch.nn.utils.clip_grad_norm_(self.backbone_params, max_norm=1.0)
                for pg in self.fused_adam.param_groups:
                    pg["lr"] = lr * pg["lr_mult"]
                self.fused_adam.step()
                self.fused_adam.zero_grad(set_to_none=True)
            else:
                self.int8_lion.step(lr=lr)

        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        peak_vram_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
        tokens = int(input_ids.numel())
        return {
            "loss": loss_val,
            "ppl": math.exp(min(loss_val, 20.0)),
            "aux_loss": aux_loss_total / cfg.num_layers,
            "lr": lr,
            "step_sec": dt,
            "tok_per_sec": tokens / max(dt, 1e-6),
            "peak_vram_mb": peak_vram_mb,
            "resident_experts": cfg.num_layers * c_size,
            "unique_experts_touched": len(self.cluster_bank.unique_experts_touched),
            "evictions_committed": self.cluster_bank.commits,
        }

    def _train_step_streamed(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        lr: float,
        loss_scale: float = 1.0,
        step_optim: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        dev = self.device
        model = self.model
        cfg = self.config
        if step_optim:
            self.adam.step_count += 1
        c_size = self.cluster_bank.c_size

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.amp.autocast("cpu", enabled=False)
        )
        saved_inputs: list[torch.Tensor] = []
        with torch.no_grad(), amp_ctx:
            model.embed_tokens.to(dev)
            h = model.embed_tokens(input_ids.to(dev))
            if dev.type == "cuda":
                model.embed_tokens.to("cpu")
            saved_inputs.append(h.detach().cpu())

            model.rope.to(dev)
            for l_idx, layer in enumerate(model.layers):
                layer.to(dev)
                bundle = self.cluster_bank.bundles[l_idx]
                bundle.to(dev)
                h, _ = _forward_layer_with_cluster(layer, h, model.rope, bundle, c_size)
                if dev.type == "cuda":
                    bundle.to("cpu")
                    layer.to("cpu")
                saved_inputs.append(h.detach().cpu())

        h_final = saved_inputs[-1].to(dev).detach().requires_grad_(True)
        tgt_dev = targets.to(dev)
        model.final_norm.to(dev)
        model.lm_head.to(dev)
        model.mtp_heads.to(dev)
        loss_val, grad_h_dev, h_norm_det = self._lm_head_ce_backward(
            h_final, tgt_dev, amp_ctx=amp_ctx, loss_scale=loss_scale
        )
        grad_h = grad_h_dev.cpu()
        with amp_ctx:
            _ = self._train_mtp_heads(h_norm_det, tgt_dev, loss_scale=loss_scale)

        if step_optim:
            head_params = list(model.final_norm.parameters()) + list(model.mtp_heads.parameters())
            if not cfg.tie_word_embeddings:
                head_params.extend(list(model.lm_head.parameters()))
            self.adam.step_params(head_params, lr=lr)
        if dev.type == "cuda":
            model.final_norm.to("cpu")
            model.lm_head.to("cpu")
            model.mtp_heads.to("cpu")

        aux_loss_total = 0.0
        for l_idx in range(cfg.num_layers - 1, -1, -1):
            layer = model.layers[l_idx]
            bundle = self.cluster_bank.bundles[l_idx]
            h_in = saved_inputs[l_idx].to(dev).detach().requires_grad_(True)
            layer.to(dev)
            bundle.to(dev)

            with amp_ctx:
                h_out, aux_loss = _forward_layer_with_cluster(layer, h_in, model.rope, bundle, c_size)
                scaled_aux = (cfg.aux_loss_weight * loss_scale) * aux_loss
            aux_loss_total += float(aux_loss.item())

            torch.autograd.backward([h_out, scaled_aux], [grad_h.to(dev), torch.ones_like(scaled_aux)])
            grad_h = h_in.grad.detach().cpu()

            if step_optim:
                self.adam.step_params(list(layer.parameters()), lr=lr)
                _stateless_cluster_step(bundle, lr=lr)
                bundle.dirty = True
            if dev.type == "cuda":
                bundle.to("cpu")
                layer.to("cpu")
                torch.cuda.empty_cache()

        model.embed_tokens.to(dev)
        emb_out = model.embed_tokens(input_ids.to(dev))
        emb_out.backward(grad_h.to(dev))
        if step_optim:
            self.adam.step_params(list(model.embed_tokens.parameters()), lr=lr)
        if dev.type == "cuda":
            model.embed_tokens.to("cpu")
            model.rope.to("cpu")
            torch.cuda.empty_cache()

        dt = time.perf_counter() - t0
        peak_vram_mb = (torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
        tokens = int(input_ids.numel())
        return {
            "loss": loss_val,
            "ppl": math.exp(min(loss_val, 20.0)),
            "aux_loss": aux_loss_total / cfg.num_layers,
            "lr": lr,
            "step_sec": dt,
            "tok_per_sec": tokens / max(dt, 1e-6),
            "peak_vram_mb": peak_vram_mb,
            "resident_experts": cfg.num_layers * c_size,
            "unique_experts_touched": len(self.cluster_bank.unique_experts_touched),
            "evictions_committed": self.cluster_bank.commits,
        }

    def train(
        self,
        steps: int,
        seq_len: int = 128,
        batch_size: int = 2,
        lr: float = 8e-4,
        data_path: str | None = None,
        seed: int = 42,
        flush_every: int = 50,
        save_dir: str | Path | None = None,
        verbose: bool = True,
        grad_accum_steps: int = 1,
    ) -> dict[str, Any]:
        grad_accum_steps = max(1, int(grad_accum_steps))
        tokenizer = load_tokenizer(self.config, checkpoint_dir=save_dir)
        stream: CompressedDatasetStream | None = None
        if data_path is not None and str(data_path).lower().endswith(".mdata"):
            stream = CompressedDatasetStream(data_path)
            if verbose:
                comp_kb = stream.compressed_bytes / 1024.0
                print(
                    f"[data] Streaming compressed .mdata ({comp_kb:.1f} KiB on disk | "
                    f"{stream.total_tokens:,} tokens | ratio={stream.compression_ratio:.2f}x | "
                    f"blocks={stream.num_blocks})",
                    flush=True,
                )
            batches = mdata_batch_iterator(stream, batch_size=batch_size, seq_len=seq_len, seed=seed)
        else:
            tokens = load_corpus_tokens(tokenizer, data_path=data_path)
            batches = batch_iterator(tokens, batch_size=batch_size, seq_len=seq_len, seed=seed)

        history: list[dict[str, Any]] = []
        t_start = time.perf_counter()
        window_idx = 0
        if self.router_guided_window:
            sample_x, _ = next(batches)
            cids = self.cluster_bank.load_router_guided_window(sample_x[:1])
            if verbose:
                print(f"[train] Router-guided window clusters (first 8 layers): {cids[:8]}", flush=True)
        else:
            self.cluster_bank.load_window(window_idx)

        loss_scale = 1.0 / float(grad_accum_steps)
        try:
            for step in range(steps):
                if step > 0 and (step % self.cluster_window_steps == 0):
                    window_idx += 1
                    if self.router_guided_window:
                        sample_x, _ = next(batches)
                        self.cluster_bank.load_router_guided_window(sample_x[:1])
                    else:
                        self.cluster_bank.load_window(window_idx)

                cur_lr = self._lr_for_step(step, steps, lr)
                if grad_accum_steps == 1:
                    x, y = next(batches)
                    metrics = self.train_step(x, y, lr=cur_lr, loss_scale=1.0, step_optim=True)
                else:
                    losses, auxes = [], []
                    total_sec = 0.0
                    total_toks = 0
                    max_vram = 0.0
                    last_m: dict[str, Any] = {}
                    for micro in range(grad_accum_steps):
                        x, y = next(batches)
                        is_last = micro == (grad_accum_steps - 1)
                        m = self.train_step(x, y, lr=cur_lr, loss_scale=loss_scale, step_optim=is_last)
                        losses.append(m["loss"])
                        auxes.append(m["aux_loss"])
                        total_sec += m["step_sec"]
                        total_toks += int(x.numel())
                        max_vram = max(max_vram, m["peak_vram_mb"])
                        last_m = m
                    avg_loss = sum(losses) / len(losses)
                    metrics = {
                        "loss": avg_loss,
                        "ppl": math.exp(min(avg_loss, 20.0)),
                        "aux_loss": sum(auxes) / len(auxes),
                        "lr": cur_lr,
                        "step_sec": total_sec,
                        "tok_per_sec": total_toks / max(total_sec, 1e-6),
                        "peak_vram_mb": max_vram,
                        "resident_experts": last_m["resident_experts"],
                        "unique_experts_touched": last_m["unique_experts_touched"],
                        "evictions_committed": last_m["evictions_committed"],
                    }

                metrics["step"] = step + 1
                history.append(metrics)

                if verbose and (step < 5 or (step + 1) % 10 == 0 or step == steps - 1):
                    print(
                        f"[train] step {step + 1:03d}/{steps:03d} | "
                        f"loss={metrics['loss']:.4f} ppl={metrics['ppl']:.2f} | "
                        f"tok/s={metrics['tok_per_sec']:.1f} ({metrics['step_sec']:.2f}s) | "
                        f"vram={metrics['peak_vram_mb']:.1f}MB | "
                        f"touched={metrics['unique_experts_touched']} commits={self.cluster_bank.commits}",
                        flush=True,
                    )
        finally:
            if stream is not None:
                stream.close()

        final_flushed = self.cluster_bank.flush_all()
        if self.allowed_clusters is not None and self.cluster_bank.clusters_used:
            merged = sorted(set(self.config.trained_clusters or []) | set(self.cluster_bank.clusters_used))
            self.config.trained_clusters = merged
            for layer in self.model.layers:
                layer.router.allowed_clusters = merged
        if save_dir is not None:
            self.model.save_backbone(save_dir, use_itq=False)

        summary = {
            "steps": steps,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "device": str(self.device),
            "mode": self.mode_label,
            "initial_loss": history[0]["loss"] if history else None,
            "final_loss": history[-1]["loss"] if history else None,
            "total_time_sec": time.perf_counter() - t_start,
            "unique_experts_touched": len(self.cluster_bank.unique_experts_touched),
            "trained_clusters": self.config.trained_clusters,
            "evictions_committed": self.cluster_bank.commits,
            "flushes_committed": final_flushed,
            "total_joint_itq_commits": self.cluster_bank.commits,
            "window_rotations": self.cluster_bank.window_rotations,
            "final_flushed": final_flushed,
            "history": history,
        }
        if save_dir is not None:
            (Path(save_dir) / "training_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
