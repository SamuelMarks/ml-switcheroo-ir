"""First-order recursion scheme witnesses (EndoRewrite and RecursiveFold) without Higher-Kinded Types."""

from __future__ import annotations

from ml_switcheroo_types.typeclasses.fold import EndoRewrite, RecursiveFold
from ml_switcheroo_types.typeclasses.fold import _AccT as _AccT
from ml_switcheroo_types.typeclasses.fold import _NodeT as _NodeT

__all__ = [
    "EndoRewrite",
    "RecursiveFold",
]
