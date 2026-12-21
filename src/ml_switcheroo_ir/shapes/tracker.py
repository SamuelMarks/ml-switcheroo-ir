"""Disjoint-set constraint tracking, affine equation solving, and dimension unification."""

from __future__ import annotations

from ml_switcheroo_types.shapes.tracker import DimensionBound, ShapeMismatchError, SymbolicConstraintTracker
from ml_switcheroo_types.shapes.tracker import _eval_poly_with_knowns as _eval_poly_with_knowns
from ml_switcheroo_types.shapes.tracker import _safe_parse_dim_node as _safe_parse_dim_node
from ml_switcheroo_types.shapes.tracker import _substitute_symnode as _substitute_symnode
from ml_switcheroo_types.shapes.tracker import substitute_sym_expr as substitute_sym_expr

__all__ = [
    "DimensionBound",
    "ShapeMismatchError",
    "SymbolicConstraintTracker",
]
