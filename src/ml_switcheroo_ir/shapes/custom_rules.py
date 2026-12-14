"""Transformer, CNN, state, and XLA/HLO shape and dtype transfer rules for ml_switcheroo_ir."""

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping, Sequence

import typing_extensions

from ml_switcheroo_ir.identifiers import is_non_bool_int
from ml_switcheroo_ir.shapes.ast import (
    DimensionType,
    ShapeType,
    SymBinaryOp,
    SymConst,
    SymNode,
)
from ml_switcheroo_ir.shapes.parser import SymbolicSolver
from ml_switcheroo_ir.shapes.tracker import (
    ShapeMismatchError,
    SymbolicConstraintTracker,
)

if typing.TYPE_CHECKING:
    from ml_switcheroo_ir.shapes.inference import ShapeTransferContext
    from ml_switcheroo_ir.types import AttributeValue, DType


class DTypeTransferContext(typing.NamedTuple):
    """Structured evaluation context passed to operator output dtype transfer rules.

    Attributes:
        node_id (str): Graph node identifier for diagnostics.
        input_dtypes (tuple[DType | None, ...]): Resolved upstream operand element types.
        attributes (Mapping[str, AttributeValue]): Operator attributes dictionary.
    """

    node_id: str
    input_dtypes: tuple[DType | None, ...]
    attributes: Mapping[str, AttributeValue]


DTypeTransferFn: typing_extensions.TypeAlias = Callable[
    [DTypeTransferContext],
    typing.Optional["DType"],
]


def _lookup_attr_with_config(
    attrs: Mapping[str, AttributeValue],
    key: str,
    default: AttributeValue = None,
) -> AttributeValue:
    """Resolve ``key`` from ``attrs`` or an optional nested ``attrs['config']`` mapping.

    Args:
        attrs (Mapping[str, AttributeValue]): Node attributes mapping.
        key (str): Attribute key to retrieve.
        default (AttributeValue): Fallback value if absent or ``None``.

    Returns:
        AttributeValue: Resolved attribute value or ``default``.
    """
    direct = attrs.get(key)
    if direct is not None:
        return direct
    cfg = attrs.get("config")
    if isinstance(cfg, Mapping):
        nested = cfg.get(key)
        if nested is not None:
            return nested
    return default


_ONNX_ELEM_TYPE_MAP: typing.Final[Mapping[int, str]] = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    14: "complex64",
    15: "complex128",
    16: "bfloat16",
}


def _resolve_attr_dtype(
    attrs: Mapping[str, AttributeValue],
    keys: Sequence[str],
) -> DType | None:
    """Extract and normalize the first explicit ``DType`` found under ``keys``.

    Args:
        attrs (Mapping[str, AttributeValue]): Node attributes mapping.
        keys (Sequence[str]): Ordered candidate attribute keys.

    Returns:
        DType | None: Normalized ``DType`` if explicitly configured, else ``None``.

    Raises:
        ValueError: If an explicit string attribute cannot be parsed into a canonical ``DType``.
    """
    from ml_switcheroo_ir.types import DType, normalize_optional_dtype

    for key in keys:
        raw = _lookup_attr_with_config(attrs, key)
        if isinstance(raw, DType):
            return raw
        if is_non_bool_int(raw):
            mapped_name = _ONNX_ELEM_TYPE_MAP.get(int(raw))
            if mapped_name is not None:
                return DType.from_str(mapped_name)
        elif isinstance(raw, str):
            return normalize_optional_dtype(raw.split(".")[-1])
    return None


def dtype_preserve_first(ctx: DTypeTransferContext) -> DType | None:
    """Propagate the first operand ``DType`` unchanged.

    Args:
        ctx (DTypeTransferContext): DType transfer evaluation context.

    Returns:
        DType | None: First operand ``DType`` or ``None``.
    """
    return ctx.input_dtypes[0] if ctx.input_dtypes else None


def dtype_bool(ctx: DTypeTransferContext) -> DType:
    """Return ``DType.bool`` for logical and comparison operators.

    Args:
        ctx (DTypeTransferContext): DType transfer evaluation context.

    Returns:
        DType: ``DType.bool``.
    """
    from ml_switcheroo_ir.types import DType

    _ = ctx
    return DType.bool


def dtype_int64(ctx: DTypeTransferContext) -> DType:
    """Return ``DType.int64`` for shape/index query operators.

    Args:
        ctx (DTypeTransferContext): DType transfer evaluation context.

    Returns:
        DType: ``DType.int64``.
    """
    from ml_switcheroo_ir.types import DType

    _ = ctx
    return DType.int64


def dtype_cast_or_first(ctx: DTypeTransferContext) -> DType | None:
    """Resolve ``to`` or ``dtype`` attribute override, falling back to first operand ``DType``.

    Args:
        ctx (DTypeTransferContext): DType transfer evaluation context.

    Returns:
        DType | None: Target cast ``DType`` or first operand ``DType``.
    """
    explicit = _resolve_attr_dtype(ctx.attributes, ("to", "dtype"))
    return explicit if explicit is not None else dtype_preserve_first(ctx)


def dtype_preferred_or_first(ctx: DTypeTransferContext) -> DType | None:
    """Resolve ``preferred_element_type`` or ``dtype`` override, else first operand ``DType``.

    Args:
        ctx (DTypeTransferContext): DType transfer evaluation context.

    Returns:
        DType | None: Preferred accumulation/output ``DType`` or first operand ``DType``.
    """
    explicit = _resolve_attr_dtype(ctx.attributes, ("preferred_element_type", "dtype"))
    return explicit if explicit is not None else dtype_preserve_first(ctx)


def dtype_full_like(ctx: DTypeTransferContext) -> DType | None:
    """Resolve ``FullLike`` output ``DType`` from ``dtype`` attribute or first operand ``DType``.

    Args:
        ctx (DTypeTransferContext): DType transfer evaluation context.

    Returns:
        DType | None: Output ``DType`` or ``None``.
    """
    explicit = _resolve_attr_dtype(ctx.attributes, ("dtype",))
    return explicit if explicit is not None else dtype_preserve_first(ctx)


def _validate_gqa_heads(node_id: str, attrs: Mapping[str, AttributeValue]) -> None:
    """Verify that ``num_heads`` is a positive integer multiple of ``num_kv_heads`` when present.

    Args:
        node_id (str): Node identifier for error diagnostics.
        attrs (Mapping[str, AttributeValue]): Operator attributes dictionary.

    Raises:
        ShapeMismatchError: If ``num_heads`` or ``num_kv_heads`` is non-positive or indivisible.
    """
    nh = attrs.get("num_heads")
    nkv = attrs.get("num_kv_heads")
    if is_non_bool_int(nh) and is_non_bool_int(nkv):
        nh_i, nkv_i = int(nh), int(nkv)
        if nh_i <= 0 or nkv_i <= 0 or nh_i % nkv_i != 0:
            raise ShapeMismatchError(
                f"Attention num_heads ({nh_i}) must be a positive multiple of "
                f"num_kv_heads ({nkv_i}) in node '{node_id}'."
            )


def transfer_attention(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer output shape for ``GroupedQueryAttention``, ``MultiHeadAttention``, and SDPA variants.

    Preserves leading query batch/head/sequence dimensions and projects the final dimension
    to ``V.shape[-1]`` while verifying ``Q``/``K`` head-dimension compatibility and GQA head ratios.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Inferred attention output shape or ``None``.

    Raises:
        ShapeMismatchError: On GQA head ratio error, Q/K/V rank mismatch, or Q/K head_dim mismatch.
    """
    if not ctx.input_shapes or ctx.input_shapes[0] is None:
        return None
    _validate_gqa_heads(ctx.node_id, ctx.attributes)
    q_shape = ctx.input_shapes[0]
    if len(ctx.input_shapes) >= 3 and ctx.input_shapes[1] is not None and ctx.input_shapes[2] is not None:
        k_shape, v_shape = ctx.input_shapes[1], ctx.input_shapes[2]
        if len(q_shape) != len(k_shape) or len(q_shape) != len(v_shape):
            raise ShapeMismatchError(
                f"Attention rank mismatch across Q={q_shape}, K={k_shape}, V={v_shape} in node '{ctx.node_id}'."
            )
        if len(q_shape) >= 2:
            if not SymbolicSolver.is_consistent(q_shape[-1], k_shape[-1]):
                raise ShapeMismatchError(
                    f"Attention query/key head_dim mismatch: {q_shape[-1]} vs {k_shape[-1]} in node '{ctx.node_id}'."
                )
            return (*q_shape[:-1], v_shape[-1])
    return tuple(q_shape)


def _normalize_single_axis_checked(axis: int, rank: int) -> int:
    """Normalize a signed axis index into ``[0, rank)`` with bounds validation.

    Args:
        axis (int): Signed axis index.
        rank (int): Tensor rank.

    Returns:
        int: Normalized 0-indexed axis.

    Raises:
        ValueError: If ``axis`` lies outside ``[-rank, rank)``.
    """
    if axis < -rank or axis >= rank:
        raise ValueError(f"Axis {axis} is out of bounds for tensor of rank {rank}.")
    return axis + rank if axis < 0 else axis


def make_gated_activation_transfer(
    broadcast_fn: Callable[[ShapeType, ShapeType, SymbolicConstraintTracker | None], tuple[DimensionType, ...]],
) -> Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]:
    """Construct shape transfer rule for 1-input (concatenated) or 2-input (split) ``GeGLU``/``SwiGLU``.

    Args:
        broadcast_fn (Callable[[ShapeType, ShapeType, SymbolicConstraintTracker | None], tuple[DimensionType, ...]]):
            Binary shape broadcasting helper.

    Returns:
        Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]: Gated activation shape transfer rule.
    """

    def _transfer_gated(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
        """Infer output shape for monolithic 1-input or split 2-input gated activations.

        Args:
            ctx (ShapeTransferContext): Shape transfer evaluation context.

        Returns:
            tuple[DimensionType, ...] | None: Output shape tuple or ``None``.

        Raises:
            ShapeMismatchError: If 1-input operand is scalar or has an odd concrete gated dimension.
        """
        if not ctx.input_shapes or ctx.input_shapes[0] is None:
            return None
        if len(ctx.input_shapes) >= 2 and ctx.input_shapes[1] is not None:
            return broadcast_fn(ctx.input_shapes[0], ctx.input_shapes[1], ctx.tracker)
        x_shape = ctx.input_shapes[0]
        if len(x_shape) == 0:
            raise ShapeMismatchError(f"Gated activation requires rank >= 1 tensor in node '{ctx.node_id}'.")
        raw_dim = ctx.attributes.get("dim", -1)
        dim_idx = int(raw_dim) if is_non_bool_int(raw_dim) else -1
        norm_ax = _normalize_single_axis_checked(dim_idx, len(x_shape))
        axis_dim = x_shape[norm_ax]
        halved: DimensionType
        if is_non_bool_int(axis_dim):
            val = int(axis_dim)
            if val % 2 != 0:
                raise ShapeMismatchError(
                    f"Monolithic gated activation axis {norm_ax} size {val} must be even in node '{ctx.node_id}'."
                )
            halved = val // 2
        else:
            halved = SymBinaryOp("//", SymNode.to_node(axis_dim), SymConst(2)).simplify()
        out = list(x_shape)
        out[norm_ax] = halved
        return tuple(out)

    return _transfer_gated


def _validate_rope_head_dim(
    node_id: str,
    rot_dim: DimensionType,
    head_dim_raw: AttributeValue,
) -> None:
    """Validate rotary embedding dimension parity and optional partial ``head_dim`` bound.

    Args:
        node_id (str): Node identifier for diagnostics.
        rot_dim (DimensionType): Target rotary axis dimension.
        head_dim_raw (AttributeValue): Optional ``head_dim`` attribute.

    Raises:
        ShapeMismatchError: If ``head_dim`` or concrete ``rot_dim`` is invalid or odd.
    """
    if is_non_bool_int(head_dim_raw):
        hd = int(head_dim_raw)
        if hd <= 0 or hd % 2 != 0:
            raise ShapeMismatchError(f"RoPE head_dim must be a positive even integer, got {hd} in node '{node_id}'.")
        if is_non_bool_int(rot_dim) and hd > int(rot_dim):
            raise ShapeMismatchError(
                f"RoPE head_dim {hd} exceeds target rotary axis size {rot_dim} in node '{node_id}'."
            )
    elif is_non_bool_int(rot_dim) and int(rot_dim) % 2 != 0:
        raise ShapeMismatchError(f"RoPE rotary axis size {rot_dim} must be even in node '{node_id}'.")


def make_rope_transfer(
    broadcast_fn: Callable[[ShapeType, ShapeType, SymbolicConstraintTracker | None], tuple[DimensionType, ...]],
) -> Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]:
    """Construct shape transfer rule supporting both 1-input ``RoPE(X)`` and 3-input ``RoPE(X, cos, sin)``.

    Args:
        broadcast_fn (Callable[[ShapeType, ShapeType, SymbolicConstraintTracker | None], tuple[DimensionType, ...]]):
            Binary shape broadcasting helper used to validate ``(cos, sin)`` compatibility.

    Returns:
        Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]: RoPE shape transfer rule.
    """

    def _transfer_rope(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
        """Infer output shape for 1-input parametric or 3-input precomputed ``RoPE``.

        Args:
            ctx (ShapeTransferContext): Shape transfer evaluation context.

        Returns:
            tuple[DimensionType, ...] | None: Preserved ``X`` shape or ``None``.

        Raises:
            ShapeMismatchError: If ``X`` is scalar, arity is 2, rotary dimension is invalid,
                or ``cos``/``sin`` tables are incompatible.
        """
        if not ctx.input_shapes or ctx.input_shapes[0] is None:
            return None
        if len(ctx.input_shapes) == 2:
            raise ShapeMismatchError(
                f"RoPE expects 1 input (X) or 3 inputs (X, cos, sin), got 2 in node '{ctx.node_id}'."
            )
        x_shape = ctx.input_shapes[0]
        if len(x_shape) == 0:
            raise ShapeMismatchError(f"RoPE requires rank >= 1 input tensor in node '{ctx.node_id}'.")
        raw_dim = ctx.attributes.get("dim", -1)
        dim_idx = int(raw_dim) if is_non_bool_int(raw_dim) else -1
        norm_ax = _normalize_single_axis_checked(dim_idx, len(x_shape))
        _validate_rope_head_dim(ctx.node_id, x_shape[norm_ax], ctx.attributes.get("head_dim"))
        if len(ctx.input_shapes) >= 3 and ctx.input_shapes[1] is not None and ctx.input_shapes[2] is not None:
            _ = broadcast_fn(ctx.input_shapes[1], ctx.input_shapes[2], ctx.tracker)
        return tuple(x_shape)

    return _transfer_rope


class _WindowAxisParams(typing.NamedTuple):
    """Per-axis sliding window parameters shared by ``ConvGeneralDilated`` and ``ReduceWindow``.

    Attributes:
        in_dim (DimensionType): Input spatial dimension size.
        win_dim (DimensionType): Kernel/window extent along this axis.
        stride (int): Window step stride.
        base_dilation (int): Input/base dilation factor.
        win_dilation (int): Kernel/window dilation factor.
        pad_mode (str | None): ``'VALID'``, ``'SAME'``, or ``None`` when explicit padding is used.
        pad_total (int): Sum of low and high explicit padding along this axis.
    """

    in_dim: DimensionType
    win_dim: DimensionType
    stride: int
    base_dilation: int
    win_dilation: int
    pad_mode: str | None
    pad_total: int


def _compute_symbolic_windowed_dim(params: _WindowAxisParams, eff_win: SymNode) -> DimensionType:
    """Compute symbolic sliding-window output dimension expression when input or kernel is symbolic.

    Args:
        params (_WindowAxisParams): Per-axis window parameters.
        eff_win (SymNode): Effective dilated window size expression.

    Returns:
        DimensionType: Simplified symbolic dimension node.
    """
    sym_in = SymNode.to_node(params.in_dim)
    eff_in = (
        sym_in
        if params.base_dilation == 1
        else SymBinaryOp(
            "+",
            SymBinaryOp("*", SymBinaryOp("-", sym_in, SymConst(1)), SymConst(params.base_dilation)),
            SymConst(1),
        ).simplify()
    )
    if params.pad_mode == "SAME":
        num = SymBinaryOp("+", eff_in, SymConst(params.stride - 1)).simplify()
        return num if params.stride == 1 else SymBinaryOp("//", num, SymConst(params.stride)).simplify()
    padded = SymBinaryOp("+", eff_in, SymConst(params.pad_total)).simplify()
    span = SymBinaryOp("-", padded, eff_win).simplify()
    div_expr = span if params.stride == 1 else SymBinaryOp("//", span, SymConst(params.stride)).simplify()
    return SymBinaryOp("+", div_expr, SymConst(1)).simplify()


def _compute_windowed_dim(node_id: str, params: _WindowAxisParams) -> DimensionType:
    """Compute XLA sliding-window output dimension for concrete or symbolic spatial sizes.

    Args:
        node_id (str): Node identifier for error reporting.
        params (_WindowAxisParams): Per-axis sliding window parameters.

    Returns:
        DimensionType: Concrete ``int`` or simplified ``SymNode`` output dimension.

    Raises:
        ValueError: If stride, dilation, or concrete window extent is non-positive.
        ShapeMismatchError: If concrete effective window size exceeds padded input extent.
    """
    if params.stride <= 0 or params.base_dilation <= 0 or params.win_dilation <= 0:
        raise ValueError(f"Window stride and dilations must be positive in node '{node_id}'.")
    if is_non_bool_int(params.win_dim):
        w_int = int(params.win_dim)
        if w_int <= 0:
            raise ValueError(f"Window dimension must be positive, got {w_int} in node '{node_id}'.")
        eff_win_int = (w_int - 1) * params.win_dilation + 1
        if is_non_bool_int(params.in_dim):
            d_int = int(params.in_dim)
            eff_in_int = 0 if d_int <= 0 else (d_int - 1) * params.base_dilation + 1
            if params.pad_mode == "SAME":
                return (eff_in_int + params.stride - 1) // params.stride
            padded_int = eff_in_int + params.pad_total
            if padded_int < eff_win_int:
                raise ShapeMismatchError(
                    f"Effective window size {eff_win_int} exceeds padded dimension {padded_int} in node '{node_id}'."
                )
            return (padded_int - eff_win_int) // params.stride + 1
        return _compute_symbolic_windowed_dim(params, SymConst(eff_win_int))

    sym_w = SymNode.to_node(params.win_dim)
    eff_win_sym = (
        sym_w
        if params.win_dilation == 1
        else SymBinaryOp(
            "+",
            SymBinaryOp("*", SymBinaryOp("-", sym_w, SymConst(1)), SymConst(params.win_dilation)),
            SymConst(1),
        ).simplify()
    )
    return _compute_symbolic_windowed_dim(params, eff_win_sym)


def _parse_int_seq_attr(
    node_id: str,
    raw: AttributeValue,
    expected_len: int,
    default_val: int,
    label: str,
) -> tuple[int, ...]:
    """Parse an optional integer or integer sequence attribute of length ``expected_len``.

    Args:
        node_id (str): Node identifier for diagnostics.
        raw (AttributeValue): Raw attribute value (``None``, scalar ``int``, or sequence of ``int``).
        expected_len (int): Required sequence length.
        default_val (int): Default value repeated when ``raw is None``.
        label (str): Attribute name for error messages.

    Returns:
        tuple[int, ...]: Validated integer tuple of length ``expected_len``.

    Raises:
        ShapeMismatchError: If sequence length mismatches ``expected_len``.
        ValueError: If attribute type or element type is invalid.
    """
    if raw is None:
        return (default_val,) * expected_len
    if is_non_bool_int(raw):
        return (int(raw),) * expected_len
    if isinstance(raw, (list, tuple)):
        if len(raw) != expected_len:
            raise ShapeMismatchError(
                f"{label} length {len(raw)} mismatches expected length {expected_len} in node '{node_id}'."
            )
        if not all(is_non_bool_int(x) for x in raw):
            raise ValueError(f"{label} must contain only integers in node '{node_id}'.")
        return tuple(int(x) for x in raw if is_non_bool_int(x))
    raise ValueError(f"Invalid {label} attribute {raw!r} in node '{node_id}'.")


def _parse_padding_spec(
    node_id: str,
    padding: AttributeValue,
    num_axes: int,
) -> tuple[str | None, tuple[int, ...]]:
    """Parse ``'VALID'``, ``'SAME'``, or explicit ``[(low, high), ...]`` padding specification.

    Args:
        node_id (str): Node identifier for diagnostics.
        padding (AttributeValue): Raw ``padding`` attribute.
        num_axes (int): Number of spatial/windowed dimensions.

    Returns:
        tuple[str | None, tuple[int, ...]]: ``(pad_mode, per_axis_pad_totals)``.

    Raises:
        ShapeMismatchError: If explicit padding list length mismatches ``num_axes``.
        ValueError: If padding mode string or explicit pair entry is malformed.
    """
    if padding is None:
        return "VALID", (0,) * num_axes
    if isinstance(padding, str):
        up = padding.upper()
        if up == "VALID":
            return "VALID", (0,) * num_axes
        if up in ("SAME", "SAME_UPPER", "SAME_LOWER"):
            return "SAME", (0,) * num_axes
        raise ValueError(f"Unsupported padding mode {padding!r} in node '{node_id}'.")
    if isinstance(padding, (list, tuple)):
        if len(padding) != num_axes:
            raise ShapeMismatchError(
                f"Explicit padding length {len(padding)} mismatches rank {num_axes} in node '{node_id}'."
            )
        totals: list[int] = []
        for pair in padding:
            if not (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and is_non_bool_int(pair[0])
                and is_non_bool_int(pair[1])
            ):
                raise ValueError(f"Invalid padding pair {pair!r} in node '{node_id}'.")
            totals.append(int(pair[0]) + int(pair[1]))
        return None, tuple(totals)
    raise ValueError(f"Invalid padding attribute {padding!r} in node '{node_id}'.")


class _ConvDimNumbers(typing.NamedTuple):
    """Canonicalized axis positions for ``ConvGeneralDilated`` input, kernel, and output layouts.

    Attributes:
        lhs_batch (int): Input batch axis index.
        lhs_feat (int): Input channel/feature axis index.
        lhs_spatial (tuple[int, ...]): Input spatial axis indices.
        rhs_out (int): Kernel output-channel axis index.
        rhs_in (int): Kernel input-channel axis index.
        rhs_spatial (tuple[int, ...]): Kernel spatial axis indices.
        out_batch (int): Output batch axis index.
        out_feat (int): Output channel/feature axis index.
        out_spatial (tuple[int, ...]): Output spatial axis indices.
    """

    lhs_batch: int
    lhs_feat: int
    lhs_spatial: tuple[int, ...]
    rhs_out: int
    rhs_in: int
    rhs_spatial: tuple[int, ...]
    out_batch: int
    out_feat: int
    out_spatial: tuple[int, ...]


def _parse_single_layout_spec(
    node_id: str,
    spec: AttributeValue,
    rank: int,
    first_tag: str,
    second_tag: str,
) -> tuple[int, int, tuple[int, ...]]:
    """Parse one layout spec string (e.g. ``'NHWC'``, ``'HWIO'``) or JAX axis permutation tuple.

    Args:
        node_id (str): Node identifier for diagnostics.
        spec (AttributeValue): Layout string or integer permutation sequence.
        rank (int): Expected tensor rank.
        first_tag (str): Batch/out-feature tag character (``'N'`` or ``'O'``).
        second_tag (str): Feature/in-feature tag character (``'C'`` or ``'I'``).

    Returns:
        tuple[int, int, tuple[int, ...]]: ``(first_axis, second_axis, spatial_axes)``.

    Raises:
        ValueError: If ``spec`` is not a valid layout string or full rank permutation.
    """
    if isinstance(spec, str):
        up = spec.upper()
        if len(up) != rank or len(set(up)) != rank or first_tag not in up or second_tag not in up:
            raise ValueError(f"Invalid convolution layout spec {spec!r} for rank {rank} in node '{node_id}'.")
        spatial = tuple(idx for idx, ch in enumerate(up) if ch not in (first_tag, second_tag))
        return up.index(first_tag), up.index(second_tag), spatial
    if isinstance(spec, (list, tuple)) and len(spec) == rank and all(is_non_bool_int(x) for x in spec):
        axes = tuple(int(x) for x in spec if is_non_bool_int(x))
        if set(axes) == set(range(rank)):
            return axes[0], axes[1], axes[2:]
    raise ValueError(f"Invalid convolution dimension spec {spec!r} for rank {rank} in node '{node_id}'.")


def _parse_stablehlo_conv_dict(
    node_id: str,
    dn_map: Mapping[str, AttributeValue],
    rank: int,
) -> _ConvDimNumbers:
    """Parse StableHLO-style or ``lhs_spec``/``rhs_spec``/``out_spec`` dict ``dimension_numbers``.

    Args:
        node_id (str): Node identifier for diagnostics.
        dn_map (Mapping[str, AttributeValue]): Dimension numbers dictionary.
        rank (int): Expected operand rank.

    Returns:
        _ConvDimNumbers: Canonicalized axis layout indices.

    Raises:
        ValueError: If required keys are missing or axes do not form valid permutations.
    """
    if "lhs_spec" in dn_map and "rhs_spec" in dn_map and "out_spec" in dn_map:
        lb, lf, ls = _parse_single_layout_spec(node_id, dn_map["lhs_spec"], rank, "N", "C")
        ro, ri, rs = _parse_single_layout_spec(node_id, dn_map["rhs_spec"], rank, "O", "I")
        ob, of, os = _parse_single_layout_spec(node_id, dn_map["out_spec"], rank, "N", "C")
        return _ConvDimNumbers(lb, lf, ls, ro, ri, rs, ob, of, os)

    num_spatial = rank - 2
    ib = dn_map.get("input_batch_dimension")
    ic = dn_map.get("input_feature_dimension")
    ko = dn_map.get("kernel_output_feature_dimension")
    ki = dn_map.get("kernel_input_feature_dimension")
    ob_raw = dn_map.get("output_batch_dimension")
    oc_raw = dn_map.get("output_feature_dimension")
    if not (
        is_non_bool_int(ib)
        and is_non_bool_int(ic)
        and is_non_bool_int(ko)
        and is_non_bool_int(ki)
        and is_non_bool_int(ob_raw)
        and is_non_bool_int(oc_raw)
    ):
        raise ValueError(f"Incomplete StableHLO convolution dimension_numbers in node '{node_id}'.")
    isp = _parse_int_seq_attr(node_id, dn_map.get("input_spatial_dimensions"), num_spatial, -1, "input_spatial")
    ksp = _parse_int_seq_attr(node_id, dn_map.get("kernel_spatial_dimensions"), num_spatial, -1, "kernel_spatial")
    osp = _parse_int_seq_attr(node_id, dn_map.get("output_spatial_dimensions"), num_spatial, -1, "output_spatial")
    lb_t = _parse_single_layout_spec(node_id, (int(ib), int(ic), *isp), rank, "N", "C")
    rh_t = _parse_single_layout_spec(node_id, (int(ko), int(ki), *ksp), rank, "O", "I")
    ou_t = _parse_single_layout_spec(node_id, (int(ob_raw), int(oc_raw), *osp), rank, "N", "C")
    return _ConvDimNumbers(lb_t[0], lb_t[1], lb_t[2], rh_t[0], rh_t[1], rh_t[2], ou_t[0], ou_t[1], ou_t[2])


def _parse_conv_dimension_numbers(
    node_id: str,
    raw_dn: AttributeValue,
    rank: int,
) -> _ConvDimNumbers:
    """Resolve ``ConvGeneralDilated`` ``dimension_numbers`` across default, tuple, or dict forms.

    Args:
        node_id (str): Node identifier for diagnostics.
        raw_dn (AttributeValue): Raw ``dimension_numbers`` attribute value.
        rank (int): Operand rank (>= 3).

    Returns:
        _ConvDimNumbers: Canonicalized axis layout indices.

    Raises:
        ValueError: If ``raw_dn`` is malformed.
    """
    if raw_dn is None:
        sp = tuple(range(2, rank))
        return _ConvDimNumbers(0, 1, sp, 0, 1, sp, 0, 1, sp)
    if isinstance(raw_dn, (list, tuple)) and len(raw_dn) == 3:
        lb, lf, ls = _parse_single_layout_spec(node_id, raw_dn[0], rank, "N", "C")
        ro, ri, rs = _parse_single_layout_spec(node_id, raw_dn[1], rank, "O", "I")
        ob, of, os = _parse_single_layout_spec(node_id, raw_dn[2], rank, "N", "C")
        return _ConvDimNumbers(lb, lf, ls, ro, ri, rs, ob, of, os)
    if isinstance(raw_dn, Mapping):
        return _parse_stablehlo_conv_dict(node_id, raw_dn, rank)
    raise ValueError(f"Unsupported ConvGeneralDilated dimension_numbers {raw_dn!r} in node '{node_id}'.")


def _resolve_conv_groups_and_batch(
    node_id: str,
    batch_dim: DimensionType,
    in_feat_dim: DimensionType,
    ker_in_dim: DimensionType,
    ker_out_dim: DimensionType,
    fg_raw: AttributeValue,
    bg_raw: AttributeValue,
) -> DimensionType:
    """Validate ``feature_group_count`` and ``batch_group_count`` and return output batch dimension.

    Args:
        node_id (str): Node identifier for diagnostics.
        batch_dim (DimensionType): Input batch dimension.
        in_feat_dim (DimensionType): Input channel dimension.
        ker_in_dim (DimensionType): Kernel input-channel dimension.
        ker_out_dim (DimensionType): Kernel output-channel dimension.
        fg_raw (AttributeValue): Raw ``feature_group_count`` attribute.
        bg_raw (AttributeValue): Raw ``batch_group_count`` attribute.

    Returns:
        DimensionType: Resulting output batch dimension ``batch_dim // batch_group_count``.

    Raises:
        ValueError: If ``feature_group_count`` or ``batch_group_count`` is not a positive integer.
        ShapeMismatchError: If channel or batch group divisibility invariants fail.
    """
    if not is_non_bool_int(fg_raw) or not is_non_bool_int(bg_raw) or int(fg_raw) <= 0 or int(bg_raw) <= 0:
        raise ValueError(f"feature_group_count and batch_group_count must be positive ints in node '{node_id}'.")
    fg, bg = int(fg_raw), int(bg_raw)
    if fg > 1 and bg > 1:
        raise ValueError(
            f"At most one of feature_group_count ({fg}) and batch_group_count ({bg}) may exceed 1 in node '{node_id}'."
        )
    if is_non_bool_int(in_feat_dim) and is_non_bool_int(ker_in_dim) and int(in_feat_dim) != int(ker_in_dim) * fg:
        raise ShapeMismatchError(
            f"ConvGeneralDilated input channels {in_feat_dim} != kernel_in {ker_in_dim} * "
            f"feature_group_count {fg} in node '{node_id}'."
        )
    group_divisor = fg if fg > 1 else bg
    if group_divisor > 1 and is_non_bool_int(ker_out_dim) and int(ker_out_dim) % group_divisor != 0:
        raise ShapeMismatchError(
            f"ConvGeneralDilated output channels {ker_out_dim} not divisible by group count "
            f"{group_divisor} in node '{node_id}'."
        )
    if bg == 1:
        return batch_dim
    if is_non_bool_int(batch_dim):
        if int(batch_dim) % bg != 0:
            raise ShapeMismatchError(
                f"ConvGeneralDilated batch size {batch_dim} not divisible by batch_group_count {bg} "
                f"in node '{node_id}'."
            )
        return int(batch_dim) // bg
    return SymBinaryOp("//", SymNode.to_node(batch_dim), SymConst(bg)).simplify()


def transfer_conv_general_dilated(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer output shape for ``ConvGeneralDilated`` across ``NCHW``, ``NHWC``, and arbitrary layouts.

    Respects ``dimension_numbers`` (default ``NCHW``/``OIHW``, string triples like
    ``('NHWC', 'HWIO', 'NHWC')``, integer permutation triples, or StableHLO dicts),
    ``window_strides``, ``padding`` (``'VALID'``, ``'SAME'``, or explicit pairs),
    ``lhs_dilation``, ``rhs_dilation``, ``feature_group_count``, and ``batch_group_count``.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Inferred output shape in ``out_spec`` layout or ``None``.

    Raises:
        ShapeMismatchError: On rank mismatch, channel/group mismatch, or invalid window geometry.
        ValueError: On malformed layout or dilation/stride/padding attributes.
    """
    if len(ctx.input_shapes) < 2 or ctx.input_shapes[0] is None or ctx.input_shapes[1] is None:
        return None
    lhs_shape, rhs_shape = ctx.input_shapes[0], ctx.input_shapes[1]
    rank = len(lhs_shape)
    if rank < 3 or len(rhs_shape) != rank:
        raise ShapeMismatchError(
            f"ConvGeneralDilated requires matching rank >= 3 operands, got lhs={lhs_shape}, "
            f"rhs={rhs_shape} in node '{ctx.node_id}'."
        )
    num_spatial = rank - 2
    attrs = ctx.attributes
    dn = _parse_conv_dimension_numbers(ctx.node_id, _lookup_attr_with_config(attrs, "dimension_numbers"), rank)
    out_batch_dim = _resolve_conv_groups_and_batch(
        ctx.node_id,
        lhs_shape[dn.lhs_batch],
        lhs_shape[dn.lhs_feat],
        rhs_shape[dn.rhs_in],
        rhs_shape[dn.rhs_out],
        _lookup_attr_with_config(attrs, "feature_group_count", 1),
        _lookup_attr_with_config(attrs, "batch_group_count", 1),
    )
    strides = _parse_int_seq_attr(
        ctx.node_id, _lookup_attr_with_config(attrs, "window_strides"), num_spatial, 1, "window_strides"
    )
    lhs_dil = _parse_int_seq_attr(
        ctx.node_id, _lookup_attr_with_config(attrs, "lhs_dilation"), num_spatial, 1, "lhs_dilation"
    )
    rhs_dil = _parse_int_seq_attr(
        ctx.node_id, _lookup_attr_with_config(attrs, "rhs_dilation"), num_spatial, 1, "rhs_dilation"
    )
    pad_mode, pad_totals = _parse_padding_spec(ctx.node_id, _lookup_attr_with_config(attrs, "padding"), num_spatial)

    out_dims: list[DimensionType] = [0] * rank
    out_dims[dn.out_batch] = out_batch_dim
    out_dims[dn.out_feat] = rhs_shape[dn.rhs_out]
    for idx in range(num_spatial):
        out_dims[dn.out_spatial[idx]] = _compute_windowed_dim(
            ctx.node_id,
            _WindowAxisParams(
                in_dim=lhs_shape[dn.lhs_spatial[idx]],
                win_dim=rhs_shape[dn.rhs_spatial[idx]],
                stride=strides[idx],
                base_dilation=lhs_dil[idx],
                win_dilation=rhs_dil[idx],
                pad_mode=pad_mode,
                pad_total=pad_totals[idx],
            ),
        )
    return tuple(out_dims)


def transfer_reduce_window(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer output shape for N-D XLA ``ReduceWindow`` pooling/reduction operations.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Inferred output tensor shape or ``None``.

    Raises:
        ShapeMismatchError: On ``window_dimensions`` rank mismatch or undersized padded operand.
        ValueError: On malformed window, stride, dilation, or padding attributes.
    """
    if not ctx.input_shapes or ctx.input_shapes[0] is None:
        return None
    op_shape = ctx.input_shapes[0]
    rank = len(op_shape)
    win_raw = _lookup_attr_with_config(ctx.attributes, "window_dimensions")
    if win_raw is None:
        return None
    win_dims = _parse_int_seq_attr(ctx.node_id, win_raw, rank, 1, "window_dimensions")
    strides = _parse_int_seq_attr(
        ctx.node_id, _lookup_attr_with_config(ctx.attributes, "window_strides"), rank, 1, "window_strides"
    )
    base_dil = _parse_int_seq_attr(
        ctx.node_id, _lookup_attr_with_config(ctx.attributes, "base_dilation"), rank, 1, "base_dilation"
    )
    win_dil = _parse_int_seq_attr(
        ctx.node_id, _lookup_attr_with_config(ctx.attributes, "window_dilation"), rank, 1, "window_dilation"
    )
    pad_mode, pad_totals = _parse_padding_spec(ctx.node_id, _lookup_attr_with_config(ctx.attributes, "padding"), rank)
    return tuple(
        _compute_windowed_dim(
            ctx.node_id,
            _WindowAxisParams(
                in_dim=op_shape[idx],
                win_dim=win_dims[idx],
                stride=strides[idx],
                base_dilation=base_dil[idx],
                win_dilation=win_dil[idx],
                pad_mode=pad_mode,
                pad_total=pad_totals[idx],
            ),
        )
        for idx in range(rank)
    )


def _extract_dot_axis_list(node_id: str, raw: AttributeValue, rank: int, label: str) -> tuple[int, ...]:
    """Normalize a sequence of contracting or batch axes for ``DotGeneral``.

    Args:
        node_id (str): Node identifier for diagnostics.
        raw (AttributeValue): Sequence of signed integer axes (or ``None``).
        rank (int): Operand rank.
        label (str): Axis group label for diagnostics.

    Returns:
        tuple[int, ...]: Normalized unique 0-indexed axes.

    Raises:
        ValueError: If ``raw`` is not a valid sequence of distinct axes.
    """
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)) or not all(is_non_bool_int(x) for x in raw):
        raise ValueError(f"Invalid DotGeneral {label} axes {raw!r} in node '{node_id}'.")
    normed = tuple(_normalize_single_axis_checked(int(x), rank) for x in raw if is_non_bool_int(x))
    if len(set(normed)) != len(normed):
        raise ValueError(f"Duplicate axes in DotGeneral {label} {raw!r} in node '{node_id}'.")
    return normed


def _parse_dot_dimension_numbers(
    node_id: str,
    raw_dn: AttributeValue,
    lhs_rank: int,
    rhs_rank: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Parse JAX nested-tuple or StableHLO dict ``DotGeneral`` dimension numbers.

    Args:
        node_id (str): Node identifier for diagnostics.
        raw_dn (AttributeValue): Nested ``((lhs_c, rhs_c), (lhs_b, rhs_b))`` or dict specification.
        lhs_rank (int): Left operand rank.
        rhs_rank (int): Right operand rank.

    Returns:
        tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
            ``(lhs_contract, rhs_contract, lhs_batch, rhs_batch)``.

    Raises:
        ValueError: If ``raw_dn`` structure is invalid or batch/contracting axes overlap.
        ShapeMismatchError: If contracting or batch axis tuple lengths mismatch between lhs and rhs.
    """
    lhs_c_raw: AttributeValue
    rhs_c_raw: AttributeValue
    lhs_b_raw: AttributeValue
    rhs_b_raw: AttributeValue
    if (
        isinstance(raw_dn, (list, tuple))
        and len(raw_dn) == 2
        and isinstance(raw_dn[0], (list, tuple))
        and len(raw_dn[0]) == 2
        and isinstance(raw_dn[1], (list, tuple))
        and len(raw_dn[1]) == 2
    ):
        lhs_c_raw, rhs_c_raw = raw_dn[0][0], raw_dn[0][1]
        lhs_b_raw, rhs_b_raw = raw_dn[1][0], raw_dn[1][1]
    elif isinstance(raw_dn, Mapping):
        lhs_c_raw = raw_dn.get("lhs_contracting_dimensions", raw_dn.get("lhs_contract"))
        rhs_c_raw = raw_dn.get("rhs_contracting_dimensions", raw_dn.get("rhs_contract"))
        lhs_b_raw = raw_dn.get("lhs_batch_dimensions", raw_dn.get("lhs_batch"))
        rhs_b_raw = raw_dn.get("rhs_batch_dimensions", raw_dn.get("rhs_batch"))
    else:
        raise ValueError(f"Unsupported DotGeneral dimension_numbers {raw_dn!r} in node '{node_id}'.")

    lhs_c = _extract_dot_axis_list(node_id, lhs_c_raw, lhs_rank, "lhs_contracting")
    rhs_c = _extract_dot_axis_list(node_id, rhs_c_raw, rhs_rank, "rhs_contracting")
    lhs_b = _extract_dot_axis_list(node_id, lhs_b_raw, lhs_rank, "lhs_batch")
    rhs_b = _extract_dot_axis_list(node_id, rhs_b_raw, rhs_rank, "rhs_batch")
    if len(lhs_c) != len(rhs_c) or len(lhs_b) != len(rhs_b):
        raise ShapeMismatchError(f"DotGeneral mismatched contracting or batch axis counts in node '{node_id}'.")
    if set(lhs_c) & set(lhs_b) or set(rhs_c) & set(rhs_b):
        raise ValueError(f"DotGeneral batch and contracting axes must be disjoint in node '{node_id}'.")
    return lhs_c, rhs_c, lhs_b, rhs_b


def make_dot_general_transfer(
    matmul_fn: Callable[[ShapeType, ShapeType], tuple[DimensionType, ...]],
) -> Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]:
    """Construct ``DotGeneral`` shape transfer rule backed by ``matmul_fn`` when ``dimension_numbers`` is omitted.

    Args:
        matmul_fn (Callable[[ShapeType, ShapeType], tuple[DimensionType, ...]]): Standard matmul shape fallback.

    Returns:
        Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]: DotGeneral shape transfer rule.
    """

    def _transfer_dot_general(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
        """Infer output shape ``batch_dims + lhs_free_dims + rhs_free_dims`` for ``DotGeneral``.

        Args:
            ctx (ShapeTransferContext): Shape transfer evaluation context.

        Returns:
            tuple[DimensionType, ...] | None: Contracted output tensor shape or ``None``.

        Raises:
            ShapeMismatchError: If batch or contracting dimension extents disagree.
            ValueError: If ``dimension_numbers`` is malformed.
        """
        if len(ctx.input_shapes) < 2 or ctx.input_shapes[0] is None or ctx.input_shapes[1] is None:
            return None
        lhs_shape, rhs_shape = ctx.input_shapes[0], ctx.input_shapes[1]
        raw_dn = ctx.attributes.get("dimension_numbers")
        if raw_dn is None:
            raw_dn = ctx.attributes.get("dot_dimension_numbers")
        if raw_dn is None:
            return matmul_fn(lhs_shape, rhs_shape)
        lhs_c, rhs_c, lhs_b, rhs_b = _parse_dot_dimension_numbers(ctx.node_id, raw_dn, len(lhs_shape), len(rhs_shape))
        for lb_ax, rb_ax in zip(lhs_b, rhs_b):
            if not SymbolicSolver.is_consistent(lhs_shape[lb_ax], rhs_shape[rb_ax]):
                raise ShapeMismatchError(
                    f"DotGeneral batch dimension mismatch: {lhs_shape[lb_ax]} vs {rhs_shape[rb_ax]} "
                    f"in node '{ctx.node_id}'."
                )
        for lc_ax, rc_ax in zip(lhs_c, rhs_c):
            if not SymbolicSolver.is_consistent(lhs_shape[lc_ax], rhs_shape[rc_ax]):
                raise ShapeMismatchError(
                    f"DotGeneral contracting dimension mismatch: {lhs_shape[lc_ax]} vs {rhs_shape[rc_ax]} "
                    f"in node '{ctx.node_id}'."
                )
        lhs_bound = set(lhs_b) | set(lhs_c)
        rhs_bound = set(rhs_b) | set(rhs_c)
        batch_dims = tuple(lhs_shape[ax] for ax in lhs_b)
        lhs_free = tuple(lhs_shape[i] for i in range(len(lhs_shape)) if i not in lhs_bound)
        rhs_free = tuple(rhs_shape[j] for j in range(len(rhs_shape)) if j not in rhs_bound)
        return batch_dims + lhs_free + rhs_free

    return _transfer_dot_general


def make_take_along_axis_transfer(
    broadcast_dim_fn: Callable[[DimensionType, DimensionType, SymbolicConstraintTracker | None], DimensionType],
) -> Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]:
    """Construct ``TakeAlongAxis`` shape transfer rule supporting ``axis=None`` and integer ``axis``.

    Args:
        broadcast_dim_fn (Callable[[DimensionType, DimensionType, SymbolicConstraintTracker | None], DimensionType]):
            Per-dimension broadcast helper for non-gather axes.

    Returns:
        Callable[[ShapeTransferContext], tuple[DimensionType, ...] | None]: TakeAlongAxis shape transfer rule.
    """

    def _transfer_take_along_axis(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
        """Infer output shape for ``TakeAlongAxis(arr, indices, axis=...)``.

        Args:
            ctx (ShapeTransferContext): Shape transfer evaluation context.

        Returns:
            tuple[DimensionType, ...] | None: Gathered output tensor shape or ``None``.

        Raises:
            ShapeMismatchError: On rank mismatch or non-1D indices when ``axis=None``.
            TypeError: If ``axis`` is neither ``None`` nor a non-boolean integer.
        """
        if len(ctx.input_shapes) < 2 or ctx.input_shapes[0] is None or ctx.input_shapes[1] is None:
            return None
        arr_shape, idx_shape = ctx.input_shapes[0], ctx.input_shapes[1]
        axis_raw = ctx.attributes.get("axis")
        if axis_raw is None:
            if len(idx_shape) != 1:
                raise ShapeMismatchError(
                    f"TakeAlongAxis with axis=None requires 1D indices, got {idx_shape} in node '{ctx.node_id}'."
                )
            return tuple(idx_shape)
        if not is_non_bool_int(axis_raw):
            raise TypeError(f"Invalid TakeAlongAxis axis attribute {axis_raw!r} in node '{ctx.node_id}'.")
        if len(arr_shape) != len(idx_shape):
            raise ShapeMismatchError(
                f"TakeAlongAxis rank mismatch: arr={arr_shape} vs indices={idx_shape} in node '{ctx.node_id}'."
            )
        norm_ax = _normalize_single_axis_checked(int(axis_raw), len(arr_shape))
        out_dims: list[DimensionType] = []
        for idx in range(len(arr_shape)):
            if idx == norm_ax:
                out_dims.append(idx_shape[idx])
            else:
                out_dims.append(broadcast_dim_fn(arr_shape[idx], idx_shape[idx], ctx.tracker))
        return tuple(out_dims)

    return _transfer_take_along_axis


def transfer_full_like(ctx: ShapeTransferContext) -> tuple[DimensionType, ...] | None:
    """Infer output shape for ``FullLike`` preserving the reference first operand shape.

    Args:
        ctx (ShapeTransferContext): Shape transfer evaluation context.

    Returns:
        tuple[DimensionType, ...] | None: Reference operand shape or ``None``.
    """
    return ctx.input_shapes[0] if ctx.input_shapes and ctx.input_shapes[0] is not None else None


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
