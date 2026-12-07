from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn


@dataclass
class PackedLB2Matrix:
    """Bit-packed LittleBit-2 representation of one linear weight matrix."""

    out_features: int
    in_features: int
    rank: int
    B_U_packed: np.ndarray  # uint8, shape (out_features, rank // 8)
    B_V_packed: np.ndarray  # uint8, shape (in_features, rank // 8)
    h: np.ndarray  # float16, shape (out_features,)
    g: np.ndarray  # float16, shape (in_features,)
    l: np.ndarray  # float16, shape (rank,)
    residual: "PackedLB2Matrix | None" = None

    @property
    def byte_size(self) -> int:
        total = (
            self.B_U_packed.nbytes
            + self.B_V_packed.nbytes
            + self.h.nbytes
            + self.g.nbytes
            + self.l.nbytes
        )
        if self.residual is not None:
            total += self.residual.byte_size
        return total


class SmoothSignSTE(torch.autograd.Function):
    """Binary sign activation with STE or LittleBit smooth-tanh surrogate gradient."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        surrogate: str = "ste",
        beta: float = 2.0,
    ) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.surrogate = surrogate
        ctx.beta = beta
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        if ctx.surrogate == "tanh":
            t = torch.tanh(ctx.beta * x)
            grad = grad_output * (ctx.beta * (1.0 - t * t))
        else:
            grad = grad_output * (x.abs() <= 1.0).to(grad_output.dtype)
        return grad, None, None


def smooth_sign(x: torch.Tensor, surrogate: str = "ste", beta: float = 2.0) -> torch.Tensor:
    return SmoothSignSTE.apply(x, surrogate, beta)


def pack_signs_np(mat: np.ndarray) -> np.ndarray:
    """Pack float/bool matrix of shape (rows, rank) into uint8 bit-words (rows, rank // 8)."""
    if mat.ndim != 2 or mat.shape[1] % 8 != 0:
        raise ValueError(f"Expected 2D matrix with cols % 8 == 0, got shape {mat.shape}")
    bits = (mat >= 0).astype(np.uint8)
    return np.packbits(bits, axis=-1)


def unpack_signs_np(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 bit-words (rows, rank // 8) into float32 {-1.0, +1.0} (rows, rank)."""
    bits = np.unpackbits(packed, axis=-1)
    return bits.astype(np.float32) * 2.0 - 1.0


_SHIFTS_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_shifts(device: torch.device) -> torch.Tensor:
    t = _SHIFTS_CACHE.get(device)
    if t is None:
        t = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)
        _SHIFTS_CACHE[device] = t
    return t


def unpack_signs_torch(packed: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Vectorized GPU/CPU unpack of uint8 (rows, rank // 8) -> {-1, +1} (rows, rank)."""
    shifts = _get_shifts(packed.device)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    rows, words = packed.shape
    return bits.reshape(rows, words * 8).to(dtype) * 2.0 - 1.0


def packed_to_torch_factors(
    packed: PackedLB2Matrix,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack a PackedLB2Matrix onto target device and dtype."""
    bu_p = torch.from_numpy(np.ascontiguousarray(packed.B_U_packed)).to(device)
    bv_p = torch.from_numpy(np.ascontiguousarray(packed.B_V_packed)).to(device)
    B_U = unpack_signs_torch(bu_p, dtype=dtype)
    B_V = unpack_signs_torch(bv_p, dtype=dtype)
    h = torch.from_numpy(np.ascontiguousarray(packed.h)).to(device=device, dtype=dtype)
    g = torch.from_numpy(np.ascontiguousarray(packed.g)).to(device=device, dtype=dtype)
    l = torch.from_numpy(np.ascontiguousarray(packed.l)).to(device=device, dtype=dtype)
    return B_U, B_V, h, g, l


def littlebit2_linear_forward(
    x: torch.Tensor,
    B_U: torch.Tensor,
    B_V: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    l: torch.Tensor,
) -> torch.Tensor:
    """Evaluate y = x @ (diag(h) @ B_U @ diag(l) @ B_V^T @ diag(g))^T in O(r*(m+n))."""
    x1 = x * g
    z = x1 @ B_V
    z1 = z * l
    y1 = z1 @ B_U.t()
    return y1 * h


def packed_linear_forward(x: torch.Tensor, packed: PackedLB2Matrix) -> torch.Tensor:
    """Unpack and apply a PackedLB2Matrix (including optional residual path)."""
    B_U, B_V, h, g, l = packed_to_torch_factors(packed, device=x.device, dtype=x.dtype)
    out = littlebit2_linear_forward(x, B_U, B_V, h, g, l)
    if packed.residual is not None:
        out = out + packed_linear_forward(x, packed.residual)
    return out


@torch.no_grad()
def _factorized_frobenius_sq(
    U_t: torch.Tensor,
    V_t: torch.Tensor,
    A_scaled: torch.Tensor,
    C: torch.Tensor,
) -> float:
    """Compute ||U_t @ V_t^T - A_scaled @ C^T||_F^2 in O(r^2 * (m + n))."""
    uu = U_t.t() @ U_t
    vv = V_t.t() @ V_t
    term1 = (uu * vv).sum()

    ua = U_t.t() @ A_scaled
    cv = C.t() @ V_t
    term2 = 2.0 * (ua * cv.t()).sum()

    aa = A_scaled.t() @ A_scaled
    cc = C.t() @ C
    term3 = (aa * cc).sum()
    return float((term1 - term2 + term3).clamp_min(0.0).item())


@torch.no_grad()
@torch.amp.autocast("cuda", enabled=False)
def fit_multiscale_als(
    U_t: torch.Tensor,
    V_t: torch.Tensor,
    B_U: torch.Tensor,
    B_V: torch.Tensor,
    n_iters: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit multi-scale compensation vectors (h, g, l) for target U_t @ V_t^T in O(r^2*(m+n))."""
    U_f = U_t.float()
    V_f = V_t.float()
    BU = B_U.float()
    BV = B_V.float()
    r = BU.shape[1]
    eye_r = torch.eye(r, device=BU.device, dtype=torch.float32)

    h = U_f.abs().mean(dim=1).clamp_min(1e-6)
    g = V_f.abs().mean(dim=1).clamp_min(1e-6)
    l = torch.ones(r, device=BU.device, dtype=torch.float32)

    for _ in range(n_iters):
        # 1. Update l via exact r x r normal equations
        A = h[:, None] * BU
        C = g[:, None] * BV
        gram = (A.t() @ A) * (C.t() @ C) + 1e-4 * eye_r
        rhs = ((A.t() @ U_f) * (C.t() @ V_f)).sum(dim=1)
        l = torch.linalg.solve(gram, rhs)

        # 2. Update h row-wise
        M = C * l[None, :]
        VM = V_f.t() @ M
        num_h = (BU * (U_f @ VM)).sum(dim=1)
        den_h = ((BU @ (M.t() @ M)) * BU).sum(dim=1).clamp_min(1e-8)
        h = num_h / den_h

        # 3. Update g row-wise
        N = A * l[None, :]
        UN = U_f.t() @ N
        num_g = (BV * (V_f @ UN)).sum(dim=1)
        den_g = ((BV @ (N.t() @ N)) * BV).sum(dim=1).clamp_min(1e-8)
        g = num_g / den_g

    # Normalize h and g to unit RMS and absorb product into l for clean FP16 range
    h_rms = h.pow(2).mean().sqrt().clamp_min(1e-8)
    g_rms = g.pow(2).mean().sqrt().clamp_min(1e-8)
    h = h / h_rms
    g = g / g_rms
    l = l * (h_rms * g_rms)
    return h, g, l


def _pack_from_factors(
    B_U: torch.Tensor,
    B_V: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor,
    l: torch.Tensor,
) -> PackedLB2Matrix:
    m, r = B_U.shape
    n = B_V.shape[0]
    return PackedLB2Matrix(
        out_features=m,
        in_features=n,
        rank=r,
        B_U_packed=pack_signs_np(B_U.detach().cpu().numpy()),
        B_V_packed=pack_signs_np(B_V.detach().cpu().numpy()),
        h=h.detach().cpu().to(torch.float16).numpy(),
        g=g.detach().cpu().to(torch.float16).numpy(),
        l=l.detach().cpu().to(torch.float16).numpy(),
    )


@torch.no_grad()
@torch.amp.autocast("cuda", enabled=False)
def joint_itq_align(
    U_t: torch.Tensor,
    V_t: torch.Tensor,
    n_iters: int = 20,
    seed: int = 0,
    als_iters: int = 6,
) -> PackedLB2Matrix:
    """LittleBit-2 Internal Latent Rotation + Joint-ITQ with zero inference overhead."""
    U_f = U_t.float()
    V_f = V_t.float()
    r = U_f.shape[1]
    Z = torch.cat([U_f, V_f], dim=0)  # (m + n, r)

    gen = torch.Generator(device=Z.device)
    gen.manual_seed(seed)
    R0 = torch.randn(r, r, generator=gen, device=Z.device, dtype=torch.float32)
    R, _ = torch.linalg.qr(R0)

    for _ in range(n_iters):
        Y = Z @ R
        row_scale = Y.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
        B = torch.where(Y >= 0, row_scale, -row_scale)
        P, _, Qt = torch.linalg.svd(Z.t() @ B, full_matrices=False)
        R = P @ Qt

    U_rot = U_f @ R
    V_rot = V_f @ R
    B_U = torch.where(U_rot >= 0, 1.0, -1.0)
    B_V = torch.where(V_rot >= 0, 1.0, -1.0)
    h, g, l = fit_multiscale_als(U_rot, V_rot, B_U, B_V, n_iters=als_iters)
    return _pack_from_factors(B_U, B_V, h, g, l)


@torch.no_grad()
def dual_svid_compress(
    W: torch.Tensor,
    rank: int,
    use_itq: bool = True,
    residual_path: bool = False,
    n_itq_iters: int = 20,
    als_iters: int = 6,
    seed: int = 0,
) -> PackedLB2Matrix:
    """Compress dense matrix W (m, n) into LittleBit-2 (or LittleBit-1 if use_itq=False)."""
    if rank % 8 != 0:
        raise ValueError(f"rank ({rank}) must be a multiple of 8")
    W_f = W.float()
    m, n = W_f.shape
    if rank > min(m, n):
        raise ValueError(f"rank ({rank}) cannot exceed min(m, n) ({min(m, n)})")

    U, S, Vh = torch.linalg.svd(W_f, full_matrices=False)
    sqrt_s = S[:rank].clamp_min(0.0).sqrt()
    U_t = U[:, :rank] * sqrt_s[None, :]
    V_t = Vh[:rank, :].t() * sqrt_s[None, :]

    if use_itq:
        packed = joint_itq_align(U_t, V_t, n_iters=n_itq_iters, seed=seed, als_iters=als_iters)
    else:
        B_U = torch.where(U_t >= 0, 1.0, -1.0)
        B_V = torch.where(V_t >= 0, 1.0, -1.0)
        h, g, l = fit_multiscale_als(U_t, V_t, B_U, B_V, n_iters=als_iters)
        packed = _pack_from_factors(B_U, B_V, h, g, l)

    if residual_path:
        W_hat = reconstruct_dense(packed, device=W_f.device, dtype=torch.float32)
        W_res = W_f - W_hat
        packed.residual = dual_svid_compress(
            W_res,
            rank=rank,
            use_itq=use_itq,
            residual_path=False,
            n_itq_iters=n_itq_iters,
            als_iters=als_iters,
            seed=seed + 1,
        )
    return packed


@torch.no_grad()
def reconstruct_dense(
    packed: PackedLB2Matrix,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Materialize dense approximation of PackedLB2Matrix (for tests & small/medium matrices)."""
    dev = torch.device(device)
    B_U, B_V, h, g, l = packed_to_torch_factors(packed, device=dev, dtype=dtype)
    W_hat = (h[:, None] * B_U) @ (l[:, None] * (B_V * g[:, None]).t())
    if packed.residual is not None:
        W_hat = W_hat + reconstruct_dense(packed.residual, device=dev, dtype=dtype)
    return W_hat


@torch.no_grad()
def reconstruct_latents(
    packed: PackedLB2Matrix,
    dtype: torch.dtype = torch.float16,
    latent_init_scale: float = 0.01,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct continuous latents (U, V, h, g, l) from packed binary storage for QAT."""
    if device is not None and torch.device(device).type == "cuda":
        dev = torch.device(device)
        bu_p = torch.from_numpy(np.ascontiguousarray(packed.B_U_packed)).to(dev, non_blocking=True)
        bv_p = torch.from_numpy(np.ascontiguousarray(packed.B_V_packed)).to(dev, non_blocking=True)
        B_U = unpack_signs_torch(bu_p, dtype=dtype) * latent_init_scale
        B_V = unpack_signs_torch(bv_p, dtype=dtype) * latent_init_scale
        h = torch.from_numpy(np.ascontiguousarray(packed.h)).to(device=dev, dtype=dtype)
        g = torch.from_numpy(np.ascontiguousarray(packed.g)).to(device=dev, dtype=dtype)
        l = torch.from_numpy(np.ascontiguousarray(packed.l)).to(device=dev, dtype=dtype)
        return B_U, B_V, h, g, l

    B_U = torch.from_numpy(unpack_signs_np(packed.B_U_packed)).to(dtype) * latent_init_scale
    B_V = torch.from_numpy(unpack_signs_np(packed.B_V_packed)).to(dtype) * latent_init_scale
    h = torch.from_numpy(np.ascontiguousarray(packed.h)).to(dtype)
    g = torch.from_numpy(np.ascontiguousarray(packed.g)).to(dtype)
    l = torch.from_numpy(np.ascontiguousarray(packed.l)).to(dtype)
    return B_U, B_V, h, g, l


class LittleBit2Linear(nn.Module):
    """Trainable LittleBit-2 sub-1-bit factorized linear layer."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        rank: int,
        surrogate: Literal["ste", "tanh"] = "ste",
        tanh_beta: float = 2.0,
        dtype: torch.dtype = torch.float32,
        init_scale: float | None = None,
    ) -> None:
        super().__init__()
        if rank % 8 != 0:
            raise ValueError(f"rank ({rank}) must be a multiple of 8")
        self.out_features = out_features
        self.in_features = in_features
        self.rank = rank
        self.surrogate = surrogate
        self.tanh_beta = tanh_beta

        # Continuous latent factors initialized near +/- 0.01 for agile STE sign flipping
        U_init = torch.randn(out_features, rank, dtype=dtype) * 0.01
        V_init = torch.randn(in_features, rank, dtype=dtype) * 0.01
        self.U = nn.Parameter(U_init)
        self.V = nn.Parameter(V_init)

        # Variance-preserving multi-scale compensation vectors
        if init_scale is None:
            init_scale = 1.0 / ((rank * in_features) ** 0.5)
        self.h = nn.Parameter(torch.ones(out_features, dtype=dtype))
        self.g = nn.Parameter(torch.ones(in_features, dtype=dtype))
        self.l = nn.Parameter(torch.full((rank,), float(init_scale), dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = x.dtype
        B_U = smooth_sign(self.U, self.surrogate, self.tanh_beta).to(target_dtype)
        B_V = smooth_sign(self.V, self.surrogate, self.tanh_beta).to(target_dtype)
        h = self.h.to(target_dtype)
        g = self.g.to(target_dtype)
        l = self.l.to(target_dtype)
        return littlebit2_linear_forward(x, B_U, B_V, h, g, l)

    @torch.no_grad()
    def to_packed(
        self,
        use_itq: bool = False,
        n_itq_iters: int = 12,
        seed: int = 0,
        device: torch.device | None = None,
    ) -> PackedLB2Matrix:
        """Pack trained QAT latents directly (use_itq=False) or rotate via Joint-ITQ."""
        target_dev = device if device is not None else self.U.device
        u_f = self.U.detach().to(device=target_dev, dtype=torch.float32)
        v_f = self.V.detach().to(device=target_dev, dtype=torch.float32)
        h_f = self.h.detach().to(device=target_dev, dtype=torch.float32)
        g_f = self.g.detach().to(device=target_dev, dtype=torch.float32)
        l_f = self.l.detach().to(device=target_dev, dtype=torch.float32)

        B_U_curr = torch.where(u_f >= 0, 1.0, -1.0)
        B_V_curr = torch.where(v_f >= 0, 1.0, -1.0)

        if not use_itq:
            # Exact lossless QAT packing: preserve sign(U), sign(V), and RMS-normalized (h, g, l)
            h_rms = h_f.pow(2).mean().sqrt().clamp_min(1e-8)
            g_rms = g_f.pow(2).mean().sqrt().clamp_min(1e-8)
            return _pack_from_factors(B_U_curr, B_V_curr, h_f / h_rms, g_f / g_rms, l_f * (h_rms * g_rms))

        l_abs = l_f.abs().clamp_min(1e-8)
        l_sign = torch.where(l_f >= 0, 1.0, -1.0)
        sqrt_l = l_abs.sqrt()
        U_eff = (h_f[:, None] * B_U_curr) * (sqrt_l * l_sign)[None, :]
        V_eff = (g_f[:, None] * B_V_curr) * sqrt_l[None, :]
        return joint_itq_align(U_eff, V_eff, n_iters=n_itq_iters, seed=seed, als_iters=4)

    @classmethod
    def from_packed(
        cls,
        packed: PackedLB2Matrix,
        surrogate: Literal["ste", "tanh"] = "ste",
        tanh_beta: float = 2.0,
        dtype: torch.dtype = torch.float32,
        latent_init_scale: float = 0.01,
        device: torch.device | None = None,
    ) -> "LittleBit2Linear":
        layer = cls.__new__(cls)
        nn.Module.__init__(layer)
        layer.out_features = packed.out_features
        layer.in_features = packed.in_features
        layer.rank = packed.rank
        layer.surrogate = surrogate
        layer.tanh_beta = tanh_beta
        U, V, h, g, l = reconstruct_latents(
            packed,
            dtype=dtype,
            latent_init_scale=latent_init_scale,
            device=device,
        )
        layer.U = nn.Parameter(U)
        layer.V = nn.Parameter(V)
        layer.h = nn.Parameter(h)
        layer.g = nn.Parameter(g)
        layer.l = nn.Parameter(l)
        return layer
