"""Pure canonical ``(DialectDomain, OpName)`` operator family classification and lookup."""

from __future__ import annotations

import typing
from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType

import typing_extensions

if typing.TYPE_CHECKING:
    from ml_switcheroo_ir.errors import IrDomainError
from ml_switcheroo_ir.identifiers import (
    DialectDomain,
    IdentifierKind,
    IdentifierParseError,
    OpName,
)
from ml_switcheroo_ir.schema.custom_ops import (
    COLLECTIVE_OPS_REGISTRY,
    CUSTOM_OPS_REGISTRY,
    QUANTIZATION_OPS_REGISTRY,
    STATE_OPS_REGISTRY,
)
from ml_switcheroo_ir.schema.framework_registries import (
    CHEX_REGISTRY,
    OPTAX_REGISTRY,
)
from ml_switcheroo_ir.schema.onnx_registry import ONNX_REGISTRY
from ml_switcheroo_ir.typeclasses.outcome import Err, Ok, Result

__all__ = [
    "ALLOWED_STRUCTURAL_BOUNDARY_ATTRS",
    "COMMON_FRONTEND_TO_ONNX_OP_ALIASES",
    "CanonicalOpFamily",
    "STRUCTURAL_BOUNDARY_DOMAINS",
    "canonical_family_domain",
    "canonicalize_common_op_alias",
    "is_structural_boundary_op",
    "resolve_canonical_op_domain",
]


class CanonicalOpFamily(str, Enum):
    """Closed algebraic enumeration of canonical Tier-0 IR operator catalog families.

    Attributes:
        STRUCTURAL (CanonicalOpFamily): Graph boundary pseudo-ops (``'Input'``, ``'Output'``).
        ONNX (CanonicalOpFamily): Standard ONNX core operators (``'ai.onnx'``).
        CUSTOM (CanonicalOpFamily): Transformer, CNN, and XLA/HLO custom primitives (``'ml.switcheroo.custom'``).
        STATE (CanonicalOpFamily): Stateful variable and optimizer buffer mutations (``'ml.switcheroo.state'``).
        CHEX (CanonicalOpFamily): Side-effecting tensor/PyTree assertions (``'chex'``).
        OPTAX (CanonicalOpFamily): Stateless functional optimizer/schedule primitives (``'optax'``).
        COLLECTIVE (CanonicalOpFamily): Distributed SPMD collective communication ops (``'collective'``).
        QUANTIZATION (CanonicalOpFamily): Block and grouped integer/FP quantization ops (``'quantization'``).
        AUTODIFF (CanonicalOpFamily): Symbolic autodiff tangent sentinels (``'ml.switcheroo.ad'``).
    """

    STRUCTURAL = "structural"
    ONNX = "onnx"
    CUSTOM = "custom"
    STATE = "state"
    CHEX = "chex"
    OPTAX = "optax"
    COLLECTIVE = "collective"
    QUANTIZATION = "quantization"
    AUTODIFF = "autodiff"


_STRUCTURAL_OPS: frozenset[str] = frozenset({"Input", "Output"})
_AUTODIFF_SENTINEL_OPS: frozenset[str] = frozenset({"ZeroTangent", "NoTangent"})

STRUCTURAL_BOUNDARY_DOMAINS: frozenset[str] = frozenset({"", "onnx", "ai.onnx", "abstract"})
ALLOWED_STRUCTURAL_BOUNDARY_ATTRS: frozenset[str] = frozenset(
    {
        "shape",
        "dtype",
        "name",
        "index",
        "pipeline_stage",
        "stage_id",
        "pipeline_boundary",
        "activation_checkpoint",
        "recompute",
        "checkpoint",
    }
)

COMMON_FRONTEND_TO_ONNX_OP_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "Permute": "Transpose",
        "Multiply": "Mul",
        "Subtract": "Sub",
        "Divide": "Div",
        "TrueDivide": "Div",
        "Negative": "Neg",
        "Concatenate": "Concat",
        "Power": "Pow",
        "LessEqual": "LessOrEqual",
        "GreaterEqual": "GreaterOrEqual",
        "Maximum": "Max",
        "Minimum": "Min",
        "ExpandDims": "Unsqueeze",
    }
)


def is_structural_boundary_op(op_type: str, domain: str = "ai.onnx") -> bool:
    """Return True iff ``(domain, op_type)`` denotes a canonical structural graph boundary pseudo-node.

    Args:
        op_type (str): Operator mnemonic on the candidate ``LogicalNode``.
        domain (str): Dialect domain namespace on the candidate ``LogicalNode``.

    Returns:
        bool: True when ``op_type`` is ``'Input'`` or ``'Output'`` within a structural boundary domain.
    """
    return op_type in _STRUCTURAL_OPS and domain in STRUCTURAL_BOUNDARY_DOMAINS


def canonicalize_common_op_alias(op_type: str) -> str:
    """Map common frontend and autodiff operator aliases to their canonical ONNX mnemonics.

    Operators not present in ``COMMON_FRONTEND_TO_ONNX_OP_ALIASES`` are returned unchanged.

    Args:
        op_type (str): Candidate operator mnemonic (e.g. ``'Permute'``, ``'Multiply'``).

    Returns:
        str: Canonical ONNX operator mnemonic (e.g. ``'Transpose'``, ``'Mul'``) or ``op_type``.
    """
    return COMMON_FRONTEND_TO_ONNX_OP_ALIASES.get(op_type, op_type)


_DOMAIN_ALIAS_TO_FAMILY: dict[str, CanonicalOpFamily] = {
    "ai.onnx": CanonicalOpFamily.ONNX,
    "onnx": CanonicalOpFamily.ONNX,
    "ml.switcheroo.custom": CanonicalOpFamily.CUSTOM,
    "ml.switcheroo.state": CanonicalOpFamily.STATE,
    "state": CanonicalOpFamily.STATE,
    "chex": CanonicalOpFamily.CHEX,
    "ml.switcheroo.chex": CanonicalOpFamily.CHEX,
    "optax": CanonicalOpFamily.OPTAX,
    "ml.switcheroo.optax": CanonicalOpFamily.OPTAX,
    "collective": CanonicalOpFamily.COLLECTIVE,
    "ml.switcheroo.collective": CanonicalOpFamily.COLLECTIVE,
    "quantization": CanonicalOpFamily.QUANTIZATION,
    "ml.switcheroo.quant": CanonicalOpFamily.QUANTIZATION,
    "ml.switcheroo.quantization": CanonicalOpFamily.QUANTIZATION,
    "ml.switcheroo.ad": CanonicalOpFamily.AUTODIFF,
    "ad": CanonicalOpFamily.AUTODIFF,
}

_PROBE_ORDER: tuple[CanonicalOpFamily, ...] = (
    CanonicalOpFamily.STRUCTURAL,
    CanonicalOpFamily.AUTODIFF,
    CanonicalOpFamily.ONNX,
    CanonicalOpFamily.COLLECTIVE,
    CanonicalOpFamily.QUANTIZATION,
    CanonicalOpFamily.CUSTOM,
    CanonicalOpFamily.STATE,
    CanonicalOpFamily.CHEX,
    CanonicalOpFamily.OPTAX,
)


def _non_core_family_domain(
    family: typing_extensions.Literal[
        CanonicalOpFamily.CHEX,
        CanonicalOpFamily.OPTAX,
        CanonicalOpFamily.COLLECTIVE,
        CanonicalOpFamily.QUANTIZATION,
        CanonicalOpFamily.AUTODIFF,
    ],
) -> DialectDomain:
    """Fold secondary ``CanonicalOpFamily`` variants to their canonical ``DialectDomain``.

    Args:
        family: Secondary operator family enum variant.

    Returns:
        DialectDomain: Canonical dialect namespace string.
    """
    dom: DialectDomain
    if family is CanonicalOpFamily.CHEX:
        dom = DialectDomain("chex")
    elif family is CanonicalOpFamily.OPTAX:
        dom = DialectDomain("optax")
    elif family is CanonicalOpFamily.COLLECTIVE:
        dom = DialectDomain("collective")
    elif family is CanonicalOpFamily.QUANTIZATION:
        dom = DialectDomain("quantization")
    elif family is CanonicalOpFamily.AUTODIFF:
        dom = DialectDomain("ml.switcheroo.ad")
    else:
        typing_extensions.assert_never(family)
    return dom


def canonical_family_domain(family: CanonicalOpFamily) -> DialectDomain:
    """Exhaustively map any ``CanonicalOpFamily`` member to its canonical ``DialectDomain``.

    Args:
        family (CanonicalOpFamily): Closed operator catalog family variant.

    Returns:
        DialectDomain: Canonical IR domain namespace for ``family``.
    """
    dom: DialectDomain
    if family is CanonicalOpFamily.STRUCTURAL:
        dom = DialectDomain("ai.onnx")
    elif family is CanonicalOpFamily.ONNX:
        dom = DialectDomain("ai.onnx")
    elif family is CanonicalOpFamily.CUSTOM:
        dom = DialectDomain("ml.switcheroo.custom")
    elif family is CanonicalOpFamily.STATE:
        dom = DialectDomain("ml.switcheroo.state")
    else:
        dom = _non_core_family_domain(family)
    return dom


def _lookup_in_non_core_family(
    family: typing_extensions.Literal[
        CanonicalOpFamily.CHEX,
        CanonicalOpFamily.OPTAX,
        CanonicalOpFamily.COLLECTIVE,
        CanonicalOpFamily.QUANTIZATION,
        CanonicalOpFamily.AUTODIFF,
    ],
    op_name: str,
) -> OpName | None:
    """Resolve ``op_name`` within a secondary ``CanonicalOpFamily`` catalog with ``assert_never`` safety.

    Args:
        family: Secondary operator family enum variant.
        op_name (str): Candidate operator mnemonic or alias.

    Returns:
        OpName | None: Canonical ``OpName`` if registered in ``family``, else ``None``.
    """
    found: OpName | None = None
    if family is CanonicalOpFamily.CHEX:
        s = CHEX_REGISTRY.get(op_name)
        found = OpName(s.name) if s is not None else None
    elif family is CanonicalOpFamily.OPTAX:
        s = OPTAX_REGISTRY.get(op_name)
        found = OpName(s.name) if s is not None else None
    elif family is CanonicalOpFamily.COLLECTIVE:
        s = COLLECTIVE_OPS_REGISTRY.get(op_name)
        found = OpName(s.name) if s is not None else None
    elif family is CanonicalOpFamily.QUANTIZATION:
        s = QUANTIZATION_OPS_REGISTRY.get(op_name)
        found = OpName(s.name) if s is not None else None
    elif family is CanonicalOpFamily.AUTODIFF:
        found = OpName(op_name) if op_name in _AUTODIFF_SENTINEL_OPS else None
    else:
        typing_extensions.assert_never(family)
    return found


def _lookup_in_family(family: CanonicalOpFamily, op_name: str) -> OpName | None:
    """Resolve ``op_name`` within ``family`` using an exhaustive ``assert_never`` fold.

    Args:
        family (CanonicalOpFamily): Target operator catalog family.
        op_name (str): Candidate operator mnemonic or alias.

    Returns:
        OpName | None: Canonical ``OpName`` if registered in ``family``, else ``None``.
    """
    found: OpName | None = None
    if family is CanonicalOpFamily.STRUCTURAL:
        found = OpName(op_name) if op_name in _STRUCTURAL_OPS else None
    elif family is CanonicalOpFamily.ONNX:
        s = ONNX_REGISTRY.get(op_name)
        found = OpName(s.name) if s is not None else None
    elif family is CanonicalOpFamily.CUSTOM:
        s = CUSTOM_OPS_REGISTRY.get(op_name)
        found = OpName(s.name) if s is not None and s.domain == "ml.switcheroo.custom" else None
    elif family is CanonicalOpFamily.STATE:
        s = STATE_OPS_REGISTRY.get(op_name)
        found = OpName(s.name) if s is not None else None
    else:
        found = _lookup_in_non_core_family(family, op_name)
    return found


def _resolve_qualified_op(raw: str, dom_part: str, op_part: str) -> Result[IrDomainError, tuple[DialectDomain, OpName]]:
    """Validate an explicit ``'domain::op'`` string against canonical IR operator families.

    Args:
        raw (str): Original input string for diagnostics.
        dom_part (str): Explicit domain prefix before ``'::'``.
        op_part (str): Operator mnemonic after ``'::'``.

    Returns:
        Result[IrDomainError, tuple[DialectDomain, OpName]]: Canonical ``(domain, op_name)`` or ``Err``.
    """
    if not dom_part or not op_part:
        return Err(
            IdentifierParseError(
                kind=IdentifierKind.OP_NAME,
                raw_value=raw,
                reason="Qualified operator must have non-empty 'domain::op' components.",
            )
        )
    if dom_part in ("ai.onnx", "onnx") and op_part in _STRUCTURAL_OPS:
        return Ok((canonical_family_domain(CanonicalOpFamily.STRUCTURAL), OpName(op_part)))
    family = _DOMAIN_ALIAS_TO_FAMILY.get(dom_part)
    if family is None:
        return Err(
            IdentifierParseError(
                kind=IdentifierKind.DIALECT_DOMAIN,
                raw_value=dom_part,
                reason=f"Unrecognized canonical dialect domain '{dom_part}'.",
            )
        )
    resolved_op = _lookup_in_family(family, op_part)
    if resolved_op is None:
        return Err(
            IdentifierParseError(
                kind=IdentifierKind.OP_NAME,
                raw_value=raw,
                reason=f"Operator '{op_part}' is not registered in canonical domain '{dom_part}'.",
            )
        )
    return Ok((canonical_family_domain(family), resolved_op))


def resolve_canonical_op_domain(
    op_type: str,
) -> Result[IrDomainError, tuple[DialectDomain, OpName]]:
    """Deterministically resolve an operator mnemonic (or ``'domain::op'``) to ``(DialectDomain, OpName)``.

    Searches the disjoint canonical Tier-0 catalogs (ONNX ``'ai.onnx'``, custom/HLO
    ``'ml.switcheroo.custom'``, state ``'ml.switcheroo.state'``, assertions ``'chex'``,
    optimizer updates ``'optax'``, collectives ``'collective'``, quantization ``'quantization'``,
    and autodiff sentinels ``'ml.switcheroo.ad'``) via exhaustive ``assert_never`` folds without guesswork.

    Args:
        op_type (str): Operator mnemonic, registered secondary alias, or ``'domain::op'`` string.

    Returns:
        Result[IrDomainError, tuple[DialectDomain, OpName]]:
            ``Ok((canonical_domain, canonical_op_name))`` or ``Err(IdentifierParseError)``.
    """
    cleaned = op_type.strip()
    if not cleaned:
        return Err(
            IdentifierParseError(
                kind=IdentifierKind.OP_NAME,
                raw_value=op_type,
                reason="Operator name must be a non-empty, non-whitespace string.",
            )
        )
    if "::" in cleaned:
        dom_part, op_part = cleaned.split("::", 1)
        return _resolve_qualified_op(op_type, dom_part.strip(), op_part.strip())

    for family in _PROBE_ORDER:
        resolved_op = _lookup_in_family(family, cleaned)
        if resolved_op is not None:
            return Ok((canonical_family_domain(family), resolved_op))

    return Err(
        IdentifierParseError(
            kind=IdentifierKind.OP_NAME,
            raw_value=op_type,
            reason=f"Unrecognized operator '{cleaned}' across canonical IR catalogs.",
        )
    )
