from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import MagnumConfig
from .littlebit2 import PackedLB2Matrix

SHARD_MAGIC = b"LB2E0001"
SHARD_HEADER_SIZE = 64
SHARD_HEADER_FMT = "<8sIIIII36x"  # magic(8), layer(4), num_experts(4), d_model(4), d_ff(4), rank(4), pad(36)


def _matrix_byte_layout(out_features: int, in_features: int, rank: int) -> tuple[int, int, int, int, int, int]:
    bu_bytes = (out_features * rank) // 8
    bv_bytes = (in_features * rank) // 8
    h_bytes = out_features * 2
    g_bytes = in_features * 2
    l_bytes = rank * 2
    total = bu_bytes + bv_bytes + h_bytes + g_bytes + l_bytes
    return bu_bytes, bv_bytes, h_bytes, g_bytes, l_bytes, total


def serialize_matrix(mat: PackedLB2Matrix) -> bytes:
    return (
        np.ascontiguousarray(mat.B_U_packed, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(mat.B_V_packed, dtype=np.uint8).tobytes()
        + np.ascontiguousarray(mat.h, dtype=np.float16).tobytes()
        + np.ascontiguousarray(mat.g, dtype=np.float16).tobytes()
        + np.ascontiguousarray(mat.l, dtype=np.float16).tobytes()
    )


def deserialize_matrix(
    buf: memoryview | bytes,
    offset: int,
    out_features: int,
    in_features: int,
    rank: int,
) -> tuple[PackedLB2Matrix, int]:
    bu_b, bv_b, h_b, g_b, l_b, total = _matrix_byte_layout(out_features, in_features, rank)
    words = rank // 8
    pos = offset

    B_U_packed = np.frombuffer(buf, dtype=np.uint8, count=bu_b, offset=pos).reshape(out_features, words).copy()
    pos += bu_b
    B_V_packed = np.frombuffer(buf, dtype=np.uint8, count=bv_b, offset=pos).reshape(in_features, words).copy()
    pos += bv_b
    h = np.frombuffer(buf, dtype=np.float16, count=out_features, offset=pos).copy()
    pos += h_b
    g = np.frombuffer(buf, dtype=np.float16, count=in_features, offset=pos).copy()
    pos += g_b
    l = np.frombuffer(buf, dtype=np.float16, count=rank, offset=pos).copy()
    pos += l_b

    mat = PackedLB2Matrix(
        out_features=out_features,
        in_features=in_features,
        rank=rank,
        B_U_packed=B_U_packed,
        B_V_packed=B_V_packed,
        h=h,
        g=g,
        l=l,
    )
    return mat, offset + total


class ExpertLB2Store:
    """Sharded O(1)-seek disk store for bit-packed LittleBit-2 MoE experts."""

    def __init__(self, root_dir: str | Path, config: MagnumConfig, readonly: bool = False) -> None:
        self.root_dir = Path(root_dir)
        self.config = config
        self.readonly = readonly
        self.bytes_per_expert = config.bytes_per_expert()
        self._handles: dict[int, Any] = {}

    def shard_path(self, layer_idx: int) -> Path:
        return self.root_dir / f"experts_layer_{layer_idx:02d}.lb2"

    def _get_handle(self, layer_idx: int):
        f = self._handles.get(layer_idx)
        if f is None or f.closed:
            mode = "rb" if self.readonly else "r+b"
            f = open(self.shard_path(layer_idx), mode)
            self._handles[layer_idx] = f
        return f

    def close(self) -> None:
        for f in self._handles.values():
            if not f.closed:
                f.flush()
                f.close()
        self._handles.clear()

    def __enter__(self) -> "ExpertLB2Store":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def read_expert(self, layer_idx: int, expert_id: int) -> dict[str, PackedLB2Matrix]:
        if not (0 <= layer_idx < self.config.num_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range")
        if not (0 <= expert_id < self.config.num_experts):
            raise IndexError(f"expert_id {expert_id} out of range")

        f = self._get_handle(layer_idx)
        f.seek(SHARD_HEADER_SIZE + expert_id * self.bytes_per_expert)
        raw = f.read(self.bytes_per_expert)
        if len(raw) != self.bytes_per_expert:
            raise IOError(
                f"Short read on layer {layer_idx} expert {expert_id}: got {len(raw)}, expected {self.bytes_per_expert}"
            )
        mv = memoryview(raw)
        d_m, d_f, r = self.config.d_model, self.config.d_ff, self.config.expert_lb2_rank
        gate, pos = deserialize_matrix(mv, 0, d_f, d_m, r)
        up, pos = deserialize_matrix(mv, pos, d_f, d_m, r)
        down, pos = deserialize_matrix(mv, pos, d_m, d_f, r)
        return {"gate": gate, "up": up, "down": down}

    def write_expert(self, layer_idx: int, expert_id: int, matrices: dict[str, PackedLB2Matrix]) -> None:
        if self.readonly:
            raise PermissionError("ExpertLB2Store opened in readonly mode")
        payload = (
            serialize_matrix(matrices["gate"])
            + serialize_matrix(matrices["up"])
            + serialize_matrix(matrices["down"])
        )
        if len(payload) != self.bytes_per_expert:
            raise ValueError(f"Serialized expert size {len(payload)} != expected {self.bytes_per_expert}")
        f = self._get_handle(layer_idx)
        f.seek(SHARD_HEADER_SIZE + expert_id * self.bytes_per_expert)
        f.write(payload)

    def flush(self) -> None:
        for f in self._handles.values():
            if not f.closed:
                f.flush()

    @classmethod
    def initialize_store(
        cls,
        config: MagnumConfig,
        root_dir: str | Path,
        seed: int = 42,
        chunk_size: int = 64,
        progress: bool = True,
    ) -> "ExpertLB2Store":
        """Create manifest.json and initialize all 32 sharded .lb2 expert files on disk."""
        root = Path(root_dir)
        root.mkdir(parents=True, exist_ok=True)

        d_m = config.d_model
        d_f = config.d_ff
        r = config.expert_lb2_rank
        words = r // 8
        bpe = config.bytes_per_expert()

        # Variance-preserving LittleBit-2 scale initialization
        l_gate_val = np.float16(1.0 / np.sqrt(r * d_m))
        l_down_val = np.float16(1.0 / np.sqrt(2.0 * config.num_layers * r * d_f))

        h_df = np.ones((1, d_f), dtype=np.float16)
        g_dm = np.ones((1, d_m), dtype=np.float16)
        h_dm = np.ones((1, d_m), dtype=np.float16)
        g_df = np.ones((1, d_f), dtype=np.float16)
        l_gate = np.full((1, r), l_gate_val, dtype=np.float16)
        l_down = np.full((1, r), l_down_val, dtype=np.float16)

        bu_df_bytes = d_f * words
        bv_dm_bytes = d_m * words
        bu_dm_bytes = d_m * words
        bv_df_bytes = d_f * words

        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()

        for layer_idx in range(config.num_layers):
            shard_file = root / f"experts_layer_{layer_idx:02d}.lb2"
            header = struct.pack(
                SHARD_HEADER_FMT,
                SHARD_MAGIC,
                layer_idx,
                config.num_experts,
                d_m,
                d_f,
                r,
            )
            with open(shard_file, "wb") as f:
                f.write(header)
                remaining = config.num_experts
                while remaining > 0:
                    bs = min(chunk_size, remaining)
                    # Build a contiguous structured record array for bs experts at once
                    dtype_expert = np.dtype(
                        [
                            ("gate_bu", np.uint8, (bu_df_bytes,)),
                            ("gate_bv", np.uint8, (bv_dm_bytes,)),
                            ("gate_h", np.float16, (d_f,)),
                            ("gate_g", np.float16, (d_m,)),
                            ("gate_l", np.float16, (r,)),
                            ("up_bu", np.uint8, (bu_df_bytes,)),
                            ("up_bv", np.uint8, (bv_dm_bytes,)),
                            ("up_h", np.float16, (d_f,)),
                            ("up_g", np.float16, (d_m,)),
                            ("up_l", np.float16, (r,)),
                            ("down_bu", np.uint8, (bu_dm_bytes,)),
                            ("down_bv", np.uint8, (bv_df_bytes,)),
                            ("down_h", np.float16, (d_m,)),
                            ("down_g", np.float16, (d_f,)),
                            ("down_l", np.float16, (r,)),
                        ]
                    )
                    assert dtype_expert.itemsize == bpe
                    rec = np.empty(bs, dtype=dtype_expert)

                    # Generate balanced random packed bits via rng.bytes (~5+ GB/s)
                    n_rand = bs * (2 * (bu_df_bytes + bv_dm_bytes) + bu_dm_bytes + bv_df_bytes)
                    raw_rand = np.frombuffer(rng.bytes(n_rand), dtype=np.uint8)
                    off = 0
                    for field, count in [
                        ("gate_bu", bu_df_bytes),
                        ("gate_bv", bv_dm_bytes),
                        ("up_bu", bu_df_bytes),
                        ("up_bv", bv_dm_bytes),
                        ("down_bu", bu_dm_bytes),
                        ("down_bv", bv_df_bytes),
                    ]:
                        span = bs * count
                        rec[field] = raw_rand[off : off + span].reshape(bs, count)
                        off += span

                    rec["gate_h"] = h_df
                    rec["gate_g"] = g_dm
                    rec["gate_l"] = l_gate
                    rec["up_h"] = h_df
                    rec["up_g"] = g_dm
                    rec["up_l"] = l_gate
                    rec["down_h"] = h_dm
                    rec["down_g"] = g_df
                    rec["down_l"] = l_down

                    f.write(rec.tobytes())
                    remaining -= bs

            if progress and ((layer_idx + 1) % 4 == 0 or layer_idx == config.num_layers - 1):
                elapsed = time.perf_counter() - t0
                written_gib = ((layer_idx + 1) * config.num_experts * bpe) / (1024**3)
                print(
                    f"[storage] Layer {layer_idx + 1:02d}/{config.num_layers} initialized "
                    f"({written_gib:.2f} GiB in {elapsed:.1f}s)"
                )

        manifest = {
            "format": "magnum-lb2-v1",
            "config": config.to_dict(),
            "actual_params": config.actual_param_breakdown(),
            "nominal_params": config.nominal_param_breakdown(),
            "storage_breakdown": config.lb2_storage_breakdown(),
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return cls(root_dir=root, config=config)

    @classmethod
    def verify_store(cls, root_dir: str | Path, sample_experts: int = 8, seed: int = 123) -> dict[str, Any]:
        """Audit manifest, shard headers, exact file sizes, and sample expert deserialization."""
        root = Path(root_dir)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest.json in {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = MagnumConfig.from_dict(manifest["config"])
        expected_shard_bytes = SHARD_HEADER_SIZE + config.num_experts * config.bytes_per_expert()

        actual_sparse_bytes = 0
        for layer_idx in range(config.num_layers):
            sp = root / f"experts_layer_{layer_idx:02d}.lb2"
            if not sp.exists():
                raise FileNotFoundError(f"Missing shard: {sp}")
            sz = sp.stat().st_size
            if sz != expected_shard_bytes:
                raise ValueError(f"{sp.name} size {sz} != expected {expected_shard_bytes}")
            with open(sp, "rb") as f:
                hdr = f.read(SHARD_HEADER_SIZE)
            magic, l_idx, n_exp, d_m, d_f, r = struct.unpack(SHARD_HEADER_FMT, hdr)
            if magic != SHARD_MAGIC or l_idx != layer_idx or n_exp != config.num_experts or d_m != config.d_model or d_f != config.d_ff or r != config.expert_lb2_rank:
                raise ValueError(f"Corrupt header in {sp.name}")
            actual_sparse_bytes += sz

        rng = np.random.default_rng(seed)
        with cls(root, config, readonly=True) as store:
            for _ in range(sample_experts):
                l_idx = int(rng.integers(0, config.num_layers))
                e_id = int(rng.integers(0, config.num_experts))
                mats = store.read_expert(l_idx, e_id)
                for name, m in mats.items():
                    if not (np.all(np.isfinite(m.h)) and np.all(np.isfinite(m.g)) and np.all(np.isfinite(m.l))):
                        raise ValueError(f"Non-finite scales in layer {l_idx} expert {e_id} {name}")

        backbone_path = root / "backbone.lb2"
        backbone_bytes = backbone_path.stat().st_size if backbone_path.exists() else 0
        total_disk_bytes = actual_sparse_bytes + backbone_bytes
        return {
            "verified": True,
            "num_layers": config.num_layers,
            "num_experts_per_layer": config.num_experts,
            "total_experts": config.num_layers * config.num_experts,
            "actual_sparse_bytes": actual_sparse_bytes,
            "actual_sparse_gib": actual_sparse_bytes / (1024**3),
            "backbone_bytes": backbone_bytes,
            "backbone_mib": backbone_bytes / (1024**2),
            "total_disk_bytes": total_disk_bytes,
            "total_disk_gib": total_disk_bytes / (1024**3),
            "nominal_total_params": config.nominal_param_breakdown()["total_nominal_params"],
            "effective_bpw": (total_disk_bytes * 8.0) / config.nominal_param_breakdown()["total_nominal_params"],
        }


def save_packed_backbone(root_dir: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(root_dir) / "backbone.lb2"
    torch.save(payload, path)
    return path


def load_packed_backbone(root_dir: str | Path) -> dict[str, Any]:
    path = Path(root_dir) / "backbone.lb2"
    return torch.load(path, map_location="cpu", weights_only=False)
