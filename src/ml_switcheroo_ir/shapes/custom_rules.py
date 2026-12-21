"""Transformer, CNN, state, and XLA/HLO shape and dtype transfer rules for ml_switcheroo_ir."""

from __future__ import annotations

from ml_switcheroo_types.shapes.custom_rules import _ONNX_ELEM_TYPE_MAP as _ONNX_ELEM_TYPE_MAP
from ml_switcheroo_types.shapes.custom_rules import (
    DTypeTransferContext,
    DTypeTransferFn,
    dtype_bool,
    dtype_cast_or_first,
    dtype_full_like,
    dtype_int64,
    dtype_preferred_or_first,
    dtype_preserve_first,
    make_dot_general_transfer,
    make_gated_activation_transfer,
    make_rope_transfer,
    make_take_along_axis_transfer,
    transfer_attention,
    transfer_conv_general_dilated,
    transfer_full_like,
    transfer_reduce_window,
)
from ml_switcheroo_types.shapes.custom_rules import _compute_symbolic_windowed_dim as _compute_symbolic_windowed_dim
from ml_switcheroo_types.shapes.custom_rules import _compute_windowed_dim as _compute_windowed_dim
from ml_switcheroo_types.shapes.custom_rules import _ConvDimNumbers as _ConvDimNumbers
from ml_switcheroo_types.shapes.custom_rules import _extract_dot_axis_list as _extract_dot_axis_list
from ml_switcheroo_types.shapes.custom_rules import _lookup_attr_with_config as _lookup_attr_with_config
from ml_switcheroo_types.shapes.custom_rules import _normalize_single_axis_checked as _normalize_single_axis_checked
from ml_switcheroo_types.shapes.custom_rules import _parse_conv_dimension_numbers as _parse_conv_dimension_numbers
from ml_switcheroo_types.shapes.custom_rules import _parse_dot_dimension_numbers as _parse_dot_dimension_numbers
from ml_switcheroo_types.shapes.custom_rules import _parse_int_seq_attr as _parse_int_seq_attr
from ml_switcheroo_types.shapes.custom_rules import _parse_padding_spec as _parse_padding_spec
from ml_switcheroo_types.shapes.custom_rules import _parse_single_layout_spec as _parse_single_layout_spec
from ml_switcheroo_types.shapes.custom_rules import _parse_stablehlo_conv_dict as _parse_stablehlo_conv_dict
from ml_switcheroo_types.shapes.custom_rules import _resolve_attr_dtype as _resolve_attr_dtype
from ml_switcheroo_types.shapes.custom_rules import _resolve_conv_groups_and_batch as _resolve_conv_groups_and_batch
from ml_switcheroo_types.shapes.custom_rules import _validate_gqa_heads as _validate_gqa_heads
from ml_switcheroo_types.shapes.custom_rules import _validate_rope_head_dim as _validate_rope_head_dim
from ml_switcheroo_types.shapes.custom_rules import _WindowAxisParams as _WindowAxisParams

__all__ = [
    "DTypeTransferContext",
    "DTypeTransferFn",
    "dtype_bool",
    "dtype_cast_or_first",
    "dtype_full_like",
    "dtype_int64",
    "dtype_preferred_or_first",
    "dtype_preserve_first",
    "make_dot_general_transfer",
    "make_gated_activation_transfer",
    "make_rope_transfer",
    "make_take_along_axis_transfer",
    "transfer_attention",
    "transfer_conv_general_dilated",
    "transfer_full_like",
    "transfer_reduce_window",
]
