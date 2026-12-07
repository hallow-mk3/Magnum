"""Magnum-88B: 88B-Parameter 1-Bit Factorized MoE (1.03T Nominal Graph) via Samsung LittleBit-2."""

from .config import (
    MagnumConfig,
    magnum_1t_config,
    magnum_88b_config,
    magnum_micro_config,
    select_device,
)
from .dataset_codec import (
    CompressedDatasetStream,
    compress_texts_to_mdata,
    deduplicate_records,
)
from .fast_infer import FastLB2InferenceEngine
from .littlebit2 import (
    LittleBit2Linear,
    PackedLB2Matrix,
    SmoothSignSTE,
    dual_svid_compress,
    fit_multiscale_als,
    joint_itq_align,
    littlebit2_linear_forward,
    pack_signs_np,
    packed_linear_forward,
    reconstruct_dense,
    reconstruct_latents,
    unpack_signs_np,
    unpack_signs_torch,
)
from .model import (
    ElasticExpertWorkingSet,
    FactorizedRouter,
    MagnumBackboneLayer,
    MagnumModel,
    RMSNorm,
    RotaryEmbedding,
)
from .storage import ExpertLB2Store
from .tokenizer import BPETokenizer, ByteTokenizer, load_tokenizer
from .trainer import EWSRQATTrainer

__all__ = [
    "BPETokenizer",
    "ByteTokenizer",
    "CompressedDatasetStream",
    "EWSRQATTrainer",
    "ElasticExpertWorkingSet",
    "ExpertLB2Store",
    "FactorizedRouter",
    "FastLB2InferenceEngine",
    "LittleBit2Linear",
    "MagnumBackboneLayer",
    "MagnumConfig",
    "MagnumModel",
    "PackedLB2Matrix",
    "RMSNorm",
    "RotaryEmbedding",
    "SmoothSignSTE",
    "compress_texts_to_mdata",
    "deduplicate_records",
    "dual_svid_compress",
    "fit_multiscale_als",
    "joint_itq_align",
    "littlebit2_linear_forward",
    "load_tokenizer",
    "magnum_1t_config",
    "magnum_88b_config",
    "magnum_micro_config",
    "pack_signs_np",
    "packed_linear_forward",
    "reconstruct_dense",
    "reconstruct_latents",
    "select_device",
    "unpack_signs_np",
    "unpack_signs_torch",
]
