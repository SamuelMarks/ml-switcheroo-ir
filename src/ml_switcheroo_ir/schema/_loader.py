"""Typed catalog loader bridge delegating operator schema discovery to `ml_ecosystem_snapshots.catalogs`."""

from __future__ import annotations

from pathlib import Path

from ml_ecosystem_snapshots.catalogs import (
    get_op_catalog_path as _snapshots_get_op_catalog_path,
)
from ml_ecosystem_snapshots.catalogs import (
    load_op_schema_catalog as _snapshots_load_op_schema_catalog,
)
from ml_ecosystem_snapshots.catalogs import (
    load_raw_op_catalog_json as _snapshots_load_raw_op_catalog_json,
)
from ml_switcheroo_types.op_schema import OpSchema
from ml_switcheroo_types.typeclasses.outcome import Ok
from ml_switcheroo_types.types import JsonValue


def resolve_snapshot_catalog_path(dialect_or_filename: str) -> Path | None:
    """Resolve the bundled `*_ops.json` catalog path inside `ml_ecosystem_snapshots.catalogs`.

    Args:
        dialect_or_filename (str): Dialect stem (e.g. ``'wgsl'``) or filename (e.g. ``'wgsl_ops.json'``).

    Returns:
        Path | None: Existing filesystem ``Path`` if found in ``ml_ecosystem_snapshots.catalogs``, else ``None``.
    """
    res = _snapshots_get_op_catalog_path(dialect_or_filename)
    return res.value if isinstance(res, Ok) else None


def load_snapshot_raw_op_catalog(dialect_or_filename: str) -> dict[str, JsonValue] | None:
    """Load the raw JSON dictionary for a bundled `*_ops.json` catalog from `ml_ecosystem_snapshots.catalogs`.

    Args:
        dialect_or_filename (str): Dialect stem or `<stem>_ops.json` filename.

    Returns:
        dict[str, JsonValue] | None: Raw JSON dictionary when available, else ``None``.
    """
    res = _snapshots_load_raw_op_catalog_json(dialect_or_filename)
    return res.value if isinstance(res, Ok) else None


def load_snapshot_op_schema_catalog(dialect_or_filename: str) -> dict[str, OpSchema]:
    """Load validated `OpSchema` definitions for a dialect from `ml_ecosystem_snapshots.catalogs`.

    Args:
        dialect_or_filename (str): Dialect stem or `<stem>_ops.json` filename.

    Returns:
        dict[str, OpSchema]: Mapping from canonical operator names to ``OpSchema`` objects (empty on miss).
    """
    res = _snapshots_load_op_schema_catalog(dialect_or_filename)
    return res.value if isinstance(res, Ok) else {}


__all__ = [
    "load_snapshot_op_schema_catalog",
    "load_snapshot_raw_op_catalog",
    "resolve_snapshot_catalog_path",
]
