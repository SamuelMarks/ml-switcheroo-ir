"""Closed algebraic IrDomainError sum type and exhaustive diagnostics formatting."""

from __future__ import annotations

from ml_switcheroo_types.errors import (
    IR_DOMAIN_ERROR_EQ,
    IR_DOMAIN_ERROR_PRETTY,
    GraphCycleDiagnosticError,
    GroundingAuditBatchError,
    IdentifierKind,
    IdentifierParseError,
    IrBoundaryException,
    IrCodecDecodeError,
    IrDomainError,
    SchemaValidationBatchError,
    ShapeUnificationError,
    ShardingValidationBatchError,
    TranslationIsoError,
    format_ir_domain_error,
    to_boundary_exception,
)
from ml_switcheroo_types.errors import _render_grounding_item as _render_grounding_item

__all__ = [
    "GraphCycleDiagnosticError",
    "GroundingAuditBatchError",
    "IR_DOMAIN_ERROR_EQ",
    "IR_DOMAIN_ERROR_PRETTY",
    "IdentifierKind",
    "IdentifierParseError",
    "IrBoundaryException",
    "IrCodecDecodeError",
    "IrDomainError",
    "SchemaValidationBatchError",
    "ShapeUnificationError",
    "ShardingValidationBatchError",
    "TranslationIsoError",
    "format_ir_domain_error",
    "to_boundary_exception",
]
