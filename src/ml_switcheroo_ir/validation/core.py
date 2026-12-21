"""Core validation types, levels, errors, and Levenshtein edit distance."""

from __future__ import annotations

from ml_switcheroo_types.diagnostics import (
    VALIDATION_ERRORS_MONOID,
    VALIDATION_ERRORS_NE_SEMIGROUP,
    VALIDATION_ERRORS_SEMIGROUP,
    VALIDATION_LEVEL_EQ,
    VALIDATION_LEVEL_LATTICE,
    VALIDATION_LEVEL_ORD,
    ValidationError,
    ValidationLevel,
    ValidationRule,
    combine_rules,
    compute_levenshtein,
    errors_from_validation,
    rule_from_errors_fn,
    validation_level_rank,
    when_predicate,
)
from ml_switcheroo_types.diagnostics import (
    _ValidationErrorPayload as _ValidationErrorPayload,
)

from ml_switcheroo_ir.schema.base import REGISTRY_LOCK, LazyMetadataMap
from ml_switcheroo_ir.schema.canonical import COMMON_FRONTEND_TO_ONNX_OP_ALIASES
from ml_switcheroo_ir.schema.mlir_registry import build_core_mlir_dialects

__all__ = [
    "CORE_MLIR_DIALECTS",
    "KNOWN_SYNONYMS",
    "VALIDATION_ERRORS_MONOID",
    "VALIDATION_ERRORS_NE_SEMIGROUP",
    "VALIDATION_ERRORS_SEMIGROUP",
    "VALIDATION_LEVEL_EQ",
    "VALIDATION_LEVEL_LATTICE",
    "VALIDATION_LEVEL_ORD",
    "ValidationError",
    "ValidationLevel",
    "ValidationRule",
    "combine_rules",
    "compute_levenshtein",
    "errors_from_validation",
    "rule_from_errors_fn",
    "validation_level_rank",
    "when_predicate",
]

KNOWN_SYNONYMS: dict[tuple[str, str], str] = {
    ("stablehlo", "matmul"): "stablehlo.dot_general",
    ("stablehlo", "linear"): "stablehlo.dot_general",
    ("stablehlo", "conv2d"): "stablehlo.convolution",
    ("arith", "mul"): "arith.mulf",
    ("arith", "add"): "arith.addf",
    ("math", "exp2"): "math.exp",
    ("torch", "rms_norm"): "torch.nn.RMSNorm",
    ("torch", "layer_norm"): "torch.nn.LayerNorm",
    ("torch", "group_norm"): "torch.nn.GroupNorm",
    ("torch", "batch_norm"): "torch.nn.BatchNorm2d",
    ("torch", "gelu"): "torch.nn.GELU",
    ("torch", "relu"): "torch.nn.ReLU",
    ("torch", "silu"): "torch.nn.SiLU",
    ("torch", "all_reduce"): "torch.distributed.all_reduce",
    ("torch", "all_gather"): "torch.distributed.all_gather",
    ("torch", "reduce_scatter"): "torch.distributed.reduce_scatter",
    ("jax", "rms_norm"): "jax.nn.standardize",
    ("jax", "gelu"): "jax.nn.gelu",
    ("jax", "relu"): "jax.nn.relu",
    ("jax", "silu"): "jax.nn.silu",
    ("jax", "softmax"): "jax.nn.softmax",
    ("jax", "scaled_dot_product_attention"): "jax.nn.dot_product_attention",
    ("tf", "rms_norm"): "tf.keras.layers.RMSNormalization",
    ("tf", "layer_norm"): "tf.keras.layers.LayerNormalization",
    ("tf", "gelu"): "tf.nn.gelu",
    ("tf", "relu"): "tf.nn.relu",
    ("tf", "silu"): "tf.nn.silu",
    ("optax", "cross_entropy"): "optax.losses.softmax_cross_entropy",
    ("optax", "adam_w"): "optax.adamw",
    ("orbax", "checkpointer"): "orbax.checkpoint.PyTreeCheckpointer",
    ("chex", "assert_allclose"): "chex.assert_trees_all_close",
    ("grain", "DataLoader"): "grain.DataLoader",
    **{("ai.onnx", alias): target for alias, target in COMMON_FRONTEND_TO_ONNX_OP_ALIASES.items()},
    **{("onnx", alias): target for alias, target in COMMON_FRONTEND_TO_ONNX_OP_ALIASES.items()},
}


def _load_core_mlir_dialects() -> None:
    """Populate ``CORE_MLIR_DIALECTS`` lazily from the unified ``MLIR_REGISTRY``."""
    with REGISTRY_LOCK:
        CORE_MLIR_DIALECTS.mark_loaded()
        for dialect, ops in build_core_mlir_dialects().items():
            CORE_MLIR_DIALECTS[dialect] = ops


CORE_MLIR_DIALECTS: LazyMetadataMap[dict[str, int]] = LazyMetadataMap(
    "CORE_MLIR_DIALECTS", loader=_load_core_mlir_dialects
)
