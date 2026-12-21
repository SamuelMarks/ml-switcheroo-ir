"""Broadcasting, matrix multiplication shape inference, axis normalization, and feedback tracking."""

from __future__ import annotations

from ml_switcheroo_types.shapes.inference import _ATTENTION_TRANSFER_OPS as _ATTENTION_TRANSFER_OPS
from ml_switcheroo_types.shapes.inference import _BINARY_BOOL_TRANSFER_OPS as _BINARY_BOOL_TRANSFER_OPS
from ml_switcheroo_types.shapes.inference import _BINARY_TRANSFER_OPS as _BINARY_TRANSFER_OPS
from ml_switcheroo_types.shapes.inference import _UNARY_TRANSFER_OPS as _UNARY_TRANSFER_OPS
from ml_switcheroo_types.shapes.inference import (
    DEFAULT_SHAPE_RULE_REGISTRY,
    DIMENSION_EQ,
    DIMENSION_SEMIRING,
    DTYPE_TRANSFER_REGISTRY,
    SHAPE_RULE_REGISTRY_MONOID,
    SHAPE_TRANSFER_REGISTRY,
    SHAPE_TRANSFER_WITNESSES,
    DTypeTransferContext,
    DTypeTransferFn,
    ShapeInferenceRuleRegistry,
    ShapeNodeProtocol,
    ShapeTracker,
    ShapeTransferContext,
    ShapeTransferWitness,
    SupportsDirectShapeProtocol,
    SupportsShapeMetadataProtocol,
    SupportsShapeNodesProtocol,
    TelemetryValueType,
    broadcast_dimension,
    broadcast_dimension_result,
    broadcast_shapes,
    broadcast_shapes_result,
    infer_node_shapes,
    infer_op_output_dtype,
    infer_op_output_dtype_result,
    infer_op_output_shape,
    infer_op_output_shape_result,
    matmul_shape,
    matmul_shape_result,
    normalize_axis,
    normalize_axis_result,
    resolve_symbolic_bounds,
)
from ml_switcheroo_types.shapes.inference import ShapeTransferFn as ShapeTransferFn
from ml_switcheroo_types.shapes.inference import _check_contracting_dims as _check_contracting_dims
from ml_switcheroo_types.shapes.inference import _concrete_numel as _concrete_numel
from ml_switcheroo_types.shapes.inference import _dim_add as _dim_add
from ml_switcheroo_types.shapes.inference import _dim_mul as _dim_mul
from ml_switcheroo_types.shapes.inference import _empty_dtype_rules_map as _empty_dtype_rules_map
from ml_switcheroo_types.shapes.inference import _extract_int_axes_attr as _extract_int_axes_attr
from ml_switcheroo_types.shapes.inference import _product_dimensions as _product_dimensions
from ml_switcheroo_types.shapes.inference import _resolve_reshape_dim_entry as _resolve_reshape_dim_entry
from ml_switcheroo_types.shapes.inference import _sliced_axis_length as _sliced_axis_length
from ml_switcheroo_types.shapes.inference import _transfer_binary as _transfer_binary
from ml_switcheroo_types.shapes.inference import _transfer_broadcast_in_dim as _transfer_broadcast_in_dim
from ml_switcheroo_types.shapes.inference import _transfer_concat as _transfer_concat
from ml_switcheroo_types.shapes.inference import _transfer_dot_general as _transfer_dot_general
from ml_switcheroo_types.shapes.inference import _transfer_flatten as _transfer_flatten
from ml_switcheroo_types.shapes.inference import _transfer_gated_activation as _transfer_gated_activation
from ml_switcheroo_types.shapes.inference import _transfer_gemm as _transfer_gemm
from ml_switcheroo_types.shapes.inference import _transfer_matmul as _transfer_matmul
from ml_switcheroo_types.shapes.inference import _transfer_reshape as _transfer_reshape
from ml_switcheroo_types.shapes.inference import _transfer_rope as _transfer_rope
from ml_switcheroo_types.shapes.inference import _transfer_shape as _transfer_shape
from ml_switcheroo_types.shapes.inference import _transfer_slice as _transfer_slice
from ml_switcheroo_types.shapes.inference import _transfer_split as _transfer_split
from ml_switcheroo_types.shapes.inference import _transfer_squeeze as _transfer_squeeze
from ml_switcheroo_types.shapes.inference import _transfer_take_along_axis as _transfer_take_along_axis
from ml_switcheroo_types.shapes.inference import _transfer_transpose as _transfer_transpose
from ml_switcheroo_types.shapes.inference import _transfer_unary as _transfer_unary
from ml_switcheroo_types.shapes.inference import _transfer_unsqueeze as _transfer_unsqueeze
from ml_switcheroo_types.shapes.inference import _witness as _witness

__all__ = [
    "DEFAULT_SHAPE_RULE_REGISTRY",
    "DIMENSION_EQ",
    "DIMENSION_SEMIRING",
    "DTYPE_TRANSFER_REGISTRY",
    "DTypeTransferContext",
    "DTypeTransferFn",
    "SHAPE_RULE_REGISTRY_MONOID",
    "SHAPE_TRANSFER_REGISTRY",
    "SHAPE_TRANSFER_WITNESSES",
    "ShapeInferenceRuleRegistry",
    "ShapeNodeProtocol",
    "ShapeTracker",
    "ShapeTransferContext",
    "ShapeTransferWitness",
    "SupportsDirectShapeProtocol",
    "SupportsShapeMetadataProtocol",
    "SupportsShapeNodesProtocol",
    "TelemetryValueType",
    "broadcast_dimension",
    "broadcast_dimension_result",
    "broadcast_shapes",
    "broadcast_shapes_result",
    "infer_node_shapes",
    "infer_op_output_dtype",
    "infer_op_output_dtype_result",
    "infer_op_output_shape",
    "infer_op_output_shape_result",
    "matmul_shape",
    "matmul_shape_result",
    "normalize_axis",
    "normalize_axis_result",
    "resolve_symbolic_bounds",
]
