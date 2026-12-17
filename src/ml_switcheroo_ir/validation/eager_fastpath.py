"""Zero-thaw and minimal-allocation validation fast-paths for 1-node eager IR micro-graphs."""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir.graph import (
    FrozenLogicalGraph,
    FrozenLogicalNode,
    LogicalGraph,
    LogicalNode,
)
from ml_switcheroo_ir.schema.base import OpSchema, normalize_attribute_type
from ml_switcheroo_ir.schema.canonical import ALLOWED_STRUCTURAL_BOUNDARY_ATTRS
from ml_switcheroo_ir.types import (
    AttributeValue,
    AttrNone,
    describe_value_type,
    embed_attribute_value,
)
from ml_switcheroo_ir.validation.core import (
    CORE_MLIR_DIALECTS,
    ValidationError,
    ValidationLevel,
)

if typing.TYPE_CHECKING:
    from ml_switcheroo_ir.validation.schema_validator import Validator

__all__ = [
    "can_use_single_node_frozen_fastpath",
    "can_use_single_node_logical_fastpath",
    "is_single_node_self_loop",
    "validate_single_node_frozen_fast",
    "validate_single_node_logical_fast",
]

_FASTPATH_EXCLUDED_DOMAINS: frozenset[str] = frozenset(
    {
        "amd_rdna",
        "rdna",
        "nvidia_sass",
        "sass",
        "webgpu_wgsl",
        "wgsl",
        "nvidia_ptx",
        "ptx",
        "quantization",
        "ml.switcheroo.quant",
        "ml.switcheroo.quantization",
        "ad",
        "ml.switcheroo.ad",
        "mlir",
    }
)

_PIPELINE_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "pipeline_stage",
        "recompute",
        "checkpoint",
    }
)

_CUSTOM_DOMAIN_LABELS: dict[str, str] = {
    "collective": "collective registry.",
    "ml.switcheroo.collective": "collective registry.",
    "state": "state registry.",
    "ml.switcheroo.state": "state registry.",
}


def is_single_node_self_loop(dict_key: str, node: LogicalNode) -> bool:
    """Return True in O(arity) if the sole node in a 1-node graph consumes one of its own outputs.

    Args:
        dict_key (str): Key under which ``node`` is stored in ``graph.nodes``.
        node (LogicalNode): Sole node in the graph.

    Returns:
        bool: True iff ``node`` has a self-loop dependency edge.
    """
    port_count = max(len(node.outputs), len(node.output_specs))
    for inp in node.inputs:
        if inp == dict_key or inp == node.id or inp in node.outputs:
            return True
        if ":" in inp:
            head, _, tail = inp.rpartition(":")
            if head in (dict_key, node.id) and tail.isdigit() and int(tail) < max(port_count, 1):
                return True
    return False


def _is_fastpath_eligible_domain_op(domain: str, op_type: str) -> bool:
    """Return True if ``(domain, op_type)`` uses standard ONNX or secondary catalog schema validation.

    Args:
        domain (str): Operator domain string.
        op_type (str): Operator mnemonic string.

    Returns:
        bool: True when eligible for the single-node eager fast-path.
    """
    if domain in _FASTPATH_EXCLUDED_DOMAINS or domain in CORE_MLIR_DIALECTS or domain.startswith("mlir."):
        return False
    return not op_type.startswith("quantization.") and op_type not in ("block_quantize", "dequantize_grouped_int4")


def can_use_single_node_logical_fastpath(graph: LogicalGraph, has_grounding: bool) -> bool:
    """Return True if a mutable 1-node ``LogicalGraph`` qualifies for minimal-allocation validation.

    Args:
        graph (LogicalGraph): Candidate computation graph.
        has_grounding (bool): Whether an active ``GroundingValidator`` is attached.

    Returns:
        bool: True when ``graph`` is a simple 1-node micro-graph without subgraphs/sharding/pipeline tags.
    """
    if has_grounding or len(graph.nodes) != 1 or graph.mesh is not None or graph.pipeline_topology is not None:
        return False
    node = next(iter(graph.nodes.values()))
    if node.subgraphs or node.sharding is not None or node.has_multiple_outputs:
        return False
    if not _is_fastpath_eligible_domain_op(node.domain, node.op_type):
        return False
    return not bool(_PIPELINE_ATTR_KEYS & node.attributes.keys())


def can_use_single_node_frozen_fastpath(fg: FrozenLogicalGraph, has_grounding: bool) -> bool:
    """Return True if a ``FrozenLogicalGraph`` qualifies for zero-thaw schema validation.

    Args:
        fg (FrozenLogicalGraph): Frozen acyclic graph snapshot.
        has_grounding (bool): Whether an active ``GroundingValidator`` is attached.

    Returns:
        bool: True when ``fg`` can be validated directly without thawing ``LogicalGraph`` or ``LogicalNode``.
    """
    if has_grounding or len(fg.nodes) != 1 or not isinstance(fg.mesh, AttrNone) or fg.pipeline_topology is not None:
        return False
    _, fnode = fg.nodes[0]
    if fnode.subgraphs or fnode.sharding is not None or len(fnode.outputs) > 1 or len(fnode.output_specs) > 1:
        return False
    if not _is_fastpath_eligible_domain_op(str(fnode.domain), str(fnode.op_type)):
        return False
    return not any(k in _PIPELINE_ATTR_KEYS for k, _ in fnode.attributes)


def _is_ssa_defined_in_single_node(
    name: str,
    dict_key: str,
    node_id: str,
    node_outputs: Sequence[str],
    has_port_zero: bool,
    graph_inputs: Sequence[str],
    initializer_keys: Sequence[str],
) -> bool:
    """Check in O(arity) whether ``name`` is defined in a 1-node graph scope.

    Args:
        name (str): Candidate SSA identifier.
        dict_key (str): Key in ``graph.nodes``.
        node_id (str): ``node.id`` string.
        node_outputs (Sequence[str]): Declared node output SSA names.
        has_port_zero (bool): Whether ``'{node_id}:0'`` is a valid port reference.
        graph_inputs (Sequence[str]): Graph-level input SSA names.
        initializer_keys (Sequence[str]): Graph-level initializer names.

    Returns:
        bool: True iff ``name`` resolves to a valid SSA value or node.
    """
    if name == dict_key or name in node_outputs or name in graph_inputs or name in initializer_keys:
        return True
    return has_port_zero and name == f"{node_id}:0"


def validate_single_node_logical_fast(
    validator: Validator,
    graph: LogicalGraph,
) -> list[ValidationError]:
    """Validate an eligible 1-node ``LogicalGraph`` without cloning, scope set allocation, or Kahn sorting.

    Args:
        validator (Validator): Active schema validator.
        graph (LogicalGraph): Eligible 1-node computation graph.

    Returns:
        list[ValidationError]: Level-filtered validation diagnostics identical to ``validate_graph``.
    """
    dict_key, node = next(iter(graph.nodes.items()))
    errors = list(validator.validate_node(node, mesh=None, populate_defaults=False))
    if dict_key != node.id:
        errors.append(
            ValidationError(
                node_id=dict_key,
                attribute="id",
                message=f"Graph nodes key '{dict_key}' does not match LogicalNode.id '{node.id}'.",
                level=ValidationLevel.ERROR,
            )
        )
    has_port_zero = bool(node.outputs or node.output_specs)
    init_keys = tuple(graph.initializers.keys())
    for inp in node.inputs:
        if not _is_ssa_defined_in_single_node(
            inp, dict_key, node.id, node.outputs, has_port_zero, graph.inputs, init_keys
        ):
            errors.append(
                ValidationError(
                    node_id=dict_key,
                    attribute="inputs",
                    message=f"Node input '{inp}' does not exist.",
                    level=ValidationLevel.ERROR,
                )
            )
    errors.extend(validator._validate_node_operand_arity(node))
    for out_name in graph.outputs:
        if not _is_ssa_defined_in_single_node(
            out_name, dict_key, node.id, node.outputs, has_port_zero, graph.inputs, init_keys
        ):
            errors.append(
                ValidationError(
                    node_id=graph.name,
                    attribute="outputs",
                    message=f"Graph output '{out_name}' does not resolve to any node, SSA output, or input.",
                    level=ValidationLevel.ERROR,
                )
            )
    if is_single_node_self_loop(dict_key, node):
        errors.append(
            ValidationError(
                node_id=graph.name,
                attribute="edges",
                message="Cycle detected in graph during topological sort.",
                level=ValidationLevel.ERROR,
            )
        )
    return validator._filter_by_level(errors)


def _lookup_frozen_node_schema(validator: Validator, domain: str, op_type: str) -> tuple[OpSchema | None, bool]:
    """Resolve ``OpSchema`` and secondary-domain presence for a ``(domain, op_type)`` pair.

    Args:
        validator (Validator): Active schema validator.
        domain (str): Operator domain string.
        op_type (str): Operator mnemonic string.

    Returns:
        tuple[OpSchema | None, bool]: ``(resolved_schema, domain_recognized)``.
    """
    if domain == "ai.onnx":
        s = validator.registry.get(op_type)
        return s, True
    reg_s = validator.registry.get(op_type)
    if reg_s is not None and reg_s.domain == domain:
        return reg_s, True
    sec_lookup = validator._resolve_secondary_lookup(domain)
    if sec_lookup is not None:
        return sec_lookup(op_type), True
    return reg_s, domain in ("ai.custom", "custom") or reg_s is not None


def _validate_frozen_schema_attrs(
    validator: Validator,
    fnode: FrozenLogicalNode,
    schema: OpSchema,
) -> list[ValidationError]:
    """Validate required attributes and canonical ``AttributeType`` values on ``fnode``.

    Args:
        validator (Validator): Active schema validator.
        fnode (FrozenLogicalNode): Frozen node to inspect.
        schema (OpSchema): Resolved operator schema.

    Returns:
        list[ValidationError]: Attribute validation errors and warnings.
    """
    from ml_switcheroo_ir.validation.schema_validator import check_attribute_type_value

    node_id = str(fnode.id)
    op_type = str(fnode.op_type)
    errors: list[ValidationError] = []
    attrs_map: Mapping[str, AttributeValue] = {k: embed_attribute_value(v) for k, v in fnode.attributes}

    for attr_name, attr_schema in schema.attributes.items():
        if attr_schema.required and attr_name not in attrs_map:
            errors.append(
                ValidationError(
                    node_id=node_id,
                    attribute=attr_name,
                    message=f"Required attribute '{attr_name}' is missing.",
                    level=ValidationLevel.ERROR,
                )
            )
    for key, value in attrs_map.items():
        if key not in schema.attributes:
            lvl = ValidationLevel.ERROR if validator.level == ValidationLevel.STRICT else ValidationLevel.WARNING
            errors.append(
                ValidationError(
                    node_id=node_id,
                    attribute=key,
                    message=f"Attribute '{key}' is not recognized for '{op_type}'.",
                    level=lvl,
                )
            )
            continue
        attr_spec = schema.attributes[key]
        canonical_type = normalize_attribute_type(attr_spec.type)
        if value is None and not attr_spec.required and attr_spec.default is None:
            continue
        if not check_attribute_type_value(canonical_type, value):
            errors.append(
                ValidationError(
                    node_id=node_id,
                    attribute=key,
                    message=(
                        f"Attribute '{key}' has invalid type. Expected {canonical_type.value}, "
                        f"got {describe_value_type(value)}."
                    ),
                    level=ValidationLevel.ERROR,
                )
            )
    return errors


def _validate_frozen_kind_and_attrs(
    validator: Validator,
    fnode: FrozenLogicalNode,
    schema: OpSchema | None,
    domain_recognized: bool,
) -> list[ValidationError]:
    """Validate kind, required attributes, attribute types, and strict shape_metadata on ``fnode``.

    Args:
        validator (Validator): Active schema validator.
        fnode (FrozenLogicalNode): Sole frozen node in the graph.
        schema (OpSchema | None): Resolved operator schema if found.
        domain_recognized (bool): Whether ``fnode.domain`` maps to a known catalog.

    Returns:
        list[ValidationError]: Node-level validation diagnostics.
    """
    node_id = str(fnode.id)
    op_type = str(fnode.op_type)
    domain = str(fnode.domain)
    errors: list[ValidationError] = []

    if op_type in ("Input", "Output"):
        for attr_key, _ in fnode.attributes:
            if attr_key not in ALLOWED_STRUCTURAL_BOUNDARY_ATTRS:
                errors.append(
                    ValidationError(
                        node_id=node_id,
                        attribute=attr_key,
                        message=f"Attribute '{attr_key}' is not recognized for structural '{op_type}'.",
                        level=ValidationLevel.ERROR,
                    )
                )
    else:
        if not domain_recognized:
            errors.append(
                ValidationError(
                    node_id=node_id,
                    attribute="domain",
                    message=f"Unrecognized domain '{domain}'.",
                    level=ValidationLevel.ERROR,
                )
            )
        elif schema is None and domain not in ("ai.custom", "custom"):
            lvl = (
                ValidationLevel.WARNING
                if domain == "ml.switcheroo.custom" and validator.level != ValidationLevel.STRICT
                else ValidationLevel.ERROR
            )
            target_desc = _CUSTOM_DOMAIN_LABELS.get(domain, f"domain '{domain}'.")
            errors.append(
                ValidationError(
                    node_id=node_id,
                    attribute="kind",
                    message=f"Operator '{op_type}' not found in {target_desc}",
                    level=lvl,
                )
            )

    if schema is not None:
        errors.extend(_validate_frozen_schema_attrs(validator, fnode, schema))

    if validator.level == ValidationLevel.STRICT and fnode.shape_metadata is None:
        errors.append(
            ValidationError(
                node_id=node_id,
                attribute="shape_metadata",
                message=f"Node '{node_id}' missing required shape_metadata in STRICT validation mode.",
                level=ValidationLevel.ERROR,
            )
        )
    return errors


def _validate_frozen_arity(
    fnode: FrozenLogicalNode,
    schema: OpSchema | None,
    variadic_ops: frozenset[str],
    optional_min_inputs: Mapping[str, int],
) -> list[ValidationError]:
    """Validate positional operand arity directly on a ``FrozenLogicalNode``.

    Args:
        fnode (FrozenLogicalNode): Frozen node to check.
        schema (OpSchema | None): Resolved operator schema.
        variadic_ops (frozenset[str]): Variadic operator mnemonics.
        optional_min_inputs (Mapping[str, int]): Default minimum input counts for trailing-optional ops.

    Returns:
        list[ValidationError]: Arity violation errors if any.
    """
    op_type = str(fnode.op_type)
    if not fnode.inputs or op_type in ("Input", "Output") or op_type in variadic_ops:
        return []
    if schema is None or (not schema.inputs and schema.max_inputs is None):
        return []
    max_arity = schema.max_inputs if schema.max_inputs is not None else len(schema.inputs)
    min_arity = (
        schema.min_inputs
        if schema.min_inputs is not None
        else min(optional_min_inputs.get(op_type, max_arity), max_arity)
    )
    got = len(fnode.inputs)
    if got < min_arity:
        return [
            ValidationError(
                node_id=str(fnode.id),
                attribute="inputs",
                message=f"Operator '{op_type}' expects at least {min_arity} positional input(s), got {got}.",
                level=ValidationLevel.ERROR,
            )
        ]
    if got > max_arity:
        return [
            ValidationError(
                node_id=str(fnode.id),
                attribute="inputs",
                message=f"Operator '{op_type}' accepts at most {max_arity} positional input(s), got {got}.",
                level=ValidationLevel.ERROR,
            )
        ]
    return []


def validate_single_node_frozen_fast(
    validator: Validator,
    fg: FrozenLogicalGraph,
) -> list[ValidationError]:
    """Validate an eligible 1-node ``FrozenLogicalGraph`` with zero Pydantic ``LogicalGraph``/``LogicalNode`` thawing.

    Args:
        validator (Validator): Active schema validator.
        fg (FrozenLogicalGraph): Eligible 1-node frozen acyclic graph.

    Returns:
        list[ValidationError]: Level-filtered validation diagnostics identical to ``validate_graph(thaw_graph(fg))``.
    """
    from ml_switcheroo_ir.validation.schema_validator import (
        _OPTIONAL_TRAILING_MIN_INPUTS,
        _VARIADIC_OPERAND_OPS,
    )

    raw_key, fnode = fg.nodes[0]
    dict_key = str(raw_key)
    node_id = str(fnode.id)
    schema, domain_recognized = _lookup_frozen_node_schema(validator, str(fnode.domain), str(fnode.op_type))
    errors = _validate_frozen_kind_and_attrs(validator, fnode, schema, domain_recognized)

    if dict_key != node_id:
        errors.append(
            ValidationError(
                node_id=dict_key,
                attribute="id",
                message=f"Graph nodes key '{dict_key}' does not match LogicalNode.id '{node_id}'.",
                level=ValidationLevel.ERROR,
            )
        )

    out_strs = tuple(str(o) for o in fnode.outputs)
    has_port_zero = bool(fnode.outputs or fnode.output_specs)
    init_keys = tuple(k for k, _ in fg.initializers)

    for inp in fnode.inputs:
        if not _is_ssa_defined_in_single_node(inp, dict_key, node_id, out_strs, has_port_zero, fg.inputs, init_keys):
            errors.append(
                ValidationError(
                    node_id=dict_key,
                    attribute="inputs",
                    message=f"Node input '{inp}' does not exist.",
                    level=ValidationLevel.ERROR,
                )
            )

    errors.extend(_validate_frozen_arity(fnode, schema, _VARIADIC_OPERAND_OPS, _OPTIONAL_TRAILING_MIN_INPUTS))

    for out_name in fg.outputs:
        if not _is_ssa_defined_in_single_node(
            out_name, dict_key, node_id, out_strs, has_port_zero, fg.inputs, init_keys
        ):
            errors.append(
                ValidationError(
                    node_id=fg.name,
                    attribute="outputs",
                    message=f"Graph output '{out_name}' does not resolve to any node, SSA output, or input.",
                    level=ValidationLevel.ERROR,
                )
            )

    return validator._filter_by_level(errors)
