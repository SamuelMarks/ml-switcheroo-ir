"""Type definitions for ml_switcheroo_ir."""

from __future__ import annotations

from ml_switcheroo_types.device import (
    DEVICE_EQ,
    DEVICE_HASH,
    DEVICE_ORD,
    DEVICE_PRETTY,
    DEVICE_STR_CODEC,
    Device,
    DeviceType,
    parse_device_spec,
)
from ml_switcheroo_types.types import _DTYPE_ALIASES as _DTYPE_ALIASES
from ml_switcheroo_types.types import _DTYPE_ITEMSIZE_MAP as _DTYPE_ITEMSIZE_MAP
from ml_switcheroo_types.types import _DTYPE_ONNX_MAP as _DTYPE_ONNX_MAP
from ml_switcheroo_types.types import _SIMPLE_TYPE_LABELS as _SIMPLE_TYPE_LABELS
from ml_switcheroo_types.types import (
    DTYPE_EQ,
    DTYPE_HASH,
    DTYPE_ORD,
    DTYPE_PRETTY,
    DTYPE_PYTHON_EMIT,
    DTYPE_STR_CODEC,
    TENSOR_SHAPE_EQ,
    TENSOR_SHAPE_HASH,
    TENSOR_SHAPE_MONOID,
    TENSOR_SHAPE_ORD,
    ArrayBufferProtocol,
    AttrBool,
    AttrBytes,
    AttrCompositeTerm,
    AttrDomainTerm,
    AttrDType,
    AttrFloat,
    AttributeValue,
    AttrInt,
    AttrMap,
    AttrModel,
    AttrNone,
    AttrProtocolLeaf,
    AttrScalarTerm,
    AttrSeq,
    AttrShape,
    AttrStr,
    AttrSymInt,
    AttrSymNode,
    AttrTensorSpec,
    AttrTerm,
    AutodiffSentinelProtocol,
    CustomRuleHandleProtocol,
    DeviceLikeProtocol,
    DimensionType,
    DimensionValue,
    DType,
    DTypeLikeProtocol,
    InitializerValue,
    JsonScalar,
    JsonValue,
    LoopOptionsProtocol,
    MeshLikeProtocol,
    ProtocolAttributeLeaf,
    QuantDType,
    ShapeMetadataType,
    SubgraphLikeProtocol,
    SymbolicDimProtocol,
    SymbolicIntWrapperProtocol,
    SymbolicNodeProtocol,
    TensorShape,
    TensorSpec,
    _validate_dimension_tuple,
    describe_value_type,
    embed_attribute_value,
    is_dynamic_dimension,
    is_symbolic_dimension,
    normalize_dimension_tuple,
    normalize_dtype,
    normalize_optional_dtype,
    parse_dtype_result,
    project_attribute_value,
    validate_dtype_for_op,
)
from ml_switcheroo_types.types import DescribeValueTarget as DescribeValueTarget
from ml_switcheroo_types.types import _AttributeValuePydanticAnnotation as _AttributeValuePydanticAnnotation
from ml_switcheroo_types.types import _embed_composite_term as _embed_composite_term
from ml_switcheroo_types.types import _embed_domain_term as _embed_domain_term
from ml_switcheroo_types.types import _embed_scalar_term as _embed_scalar_term
from ml_switcheroo_types.types import _encode_json_safe_attribute as _encode_json_safe_attribute
from ml_switcheroo_types.types import _encode_json_safe_initializer as _encode_json_safe_initializer
from ml_switcheroo_types.types import _encode_json_safe_ir_leaf as _encode_json_safe_ir_leaf
from ml_switcheroo_types.types import _encode_json_safe_protocol_leaf as _encode_json_safe_protocol_leaf
from ml_switcheroo_types.types import _InitializerValuePydanticAnnotation as _InitializerValuePydanticAnnotation
from ml_switcheroo_types.types import _is_valid_array_buffer as _is_valid_array_buffer
from ml_switcheroo_types.types import _is_valid_protocol_attribute_leaf as _is_valid_protocol_attribute_leaf
from ml_switcheroo_types.types import _project_domain_object_leaf as _project_domain_object_leaf
from ml_switcheroo_types.types import _project_scalar_or_domain_leaf as _project_scalar_or_domain_leaf
from ml_switcheroo_types.types import _serialize_attribute_pydantic as _serialize_attribute_pydantic
from ml_switcheroo_types.types import _serialize_initializer_pydantic as _serialize_initializer_pydantic
from ml_switcheroo_types.types import _validate_attribute_value as _validate_attribute_value
from ml_switcheroo_types.types import _validate_initializer_value as _validate_initializer_value
from ml_switcheroo_types.types import is_valid_device_protocol as is_valid_device_protocol
from ml_switcheroo_types.types import is_valid_loop_options_protocol as is_valid_loop_options_protocol

AttrScalar = AttrScalarTerm

__all__ = [
    "ArrayBufferProtocol",
    "AttrBool",
    "AttrBytes",
    "AttrCompositeTerm",
    "AttrDType",
    "AttrDomainTerm",
    "AttrFloat",
    "AttrInt",
    "AttrMap",
    "AttrModel",
    "AttrNone",
    "AttrProtocolLeaf",
    "AttrScalar",
    "AttrScalarTerm",
    "AttrSeq",
    "AttrShape",
    "AttrStr",
    "AttrSymInt",
    "AttrSymNode",
    "AttrTensorSpec",
    "AttrTerm",
    "AttributeValue",
    "AutodiffSentinelProtocol",
    "CustomRuleHandleProtocol",
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DEVICE_STR_CODEC",
    "DTYPE_EQ",
    "DTYPE_HASH",
    "DTYPE_ORD",
    "DTYPE_PRETTY",
    "DTYPE_PYTHON_EMIT",
    "DTYPE_STR_CODEC",
    "DType",
    "DTypeLikeProtocol",
    "Device",
    "DeviceLikeProtocol",
    "DeviceType",
    "DimensionType",
    "DimensionValue",
    "InitializerValue",
    "JsonScalar",
    "JsonValue",
    "LoopOptionsProtocol",
    "MeshLikeProtocol",
    "ProtocolAttributeLeaf",
    "QuantDType",
    "ShapeMetadataType",
    "SubgraphLikeProtocol",
    "SymbolicDimProtocol",
    "SymbolicIntWrapperProtocol",
    "SymbolicNodeProtocol",
    "TENSOR_SHAPE_EQ",
    "TENSOR_SHAPE_HASH",
    "TENSOR_SHAPE_MONOID",
    "TENSOR_SHAPE_ORD",
    "TensorShape",
    "TensorSpec",
    "_validate_dimension_tuple",
    "describe_value_type",
    "embed_attribute_value",
    "is_dynamic_dimension",
    "is_symbolic_dimension",
    "normalize_dimension_tuple",
    "normalize_dtype",
    "normalize_optional_dtype",
    "parse_device_spec",
    "parse_dtype_result",
    "project_attribute_value",
    "validate_dtype_for_op",
]
