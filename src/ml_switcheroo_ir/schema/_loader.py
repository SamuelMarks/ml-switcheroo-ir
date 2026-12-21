"""Typed catalog loader bridge delegating operator schema discovery to `ml_ecosystem_snapshots`."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path

from ml_ecosystem_snapshots.catalogs import (
    get_op_catalog_path as _raw_get_op_catalog_path,
)
from ml_ecosystem_snapshots.catalogs import (
    load_op_schema_catalog as _raw_load_op_schema_catalog,
)
from ml_ecosystem_snapshots.catalogs import (
    load_raw_op_catalog_json as _raw_load_raw_op_catalog_json,
)
from ml_switcheroo_types.op_schema import OpSchema
from ml_switcheroo_types.typeclasses.outcome import Ok, Result
from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_ir.schema.base import _convert_onnx_snapshot_to_catalog_dict
from ml_switcheroo_ir.schema.catalogs import get_catalog_path

_snapshots_get_op_catalog_path: Callable[[str], Result[str, Path]] = _raw_get_op_catalog_path
_snapshots_load_raw_op_catalog_json: Callable[[str], Result[str, dict[str, JsonValue]]] = _raw_load_raw_op_catalog_json
_snapshots_load_op_schema_catalog: Callable[[str], Result[str, dict[str, OpSchema]]] = _raw_load_op_schema_catalog


def _normalize_dialect_stem(dialect_or_filename: str) -> str:
    """Normalize a dialect identifier or ``*_ops.json`` filename to a safe lowercase catalog stem.

    Args:
        dialect_or_filename (str): Dialect stem (e.g. ``'wgsl'``) or filename (e.g. ``'wgsl_ops.json'``).

    Returns:
        str: Canonical lowercase stem, or ``''`` when empty or containing path-traversal characters.
    """
    cleaned = dialect_or_filename.strip().lower().replace("-", "_")
    if cleaned.endswith(".json"):
        cleaned = cleaned[:-5]
    if cleaned.endswith("_ops"):
        cleaned = cleaned[:-4]
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return ""
    return cleaned


def resolve_snapshot_catalog_path(dialect_or_filename: str) -> Path | None:
    """Resolve the catalog or snapshot JSON path inside ``ml_ecosystem_snapshots``.

    Checks ``ml_ecosystem_snapshots.catalogs`` first and falls back to bundled
    exhaustive or versioned framework snapshots via ``get_catalog_path`` when
    standalone ``catalogs/*_ops.json`` files are absent from the installed wheel.

    Args:
        dialect_or_filename (str): Dialect stem (e.g. ``'wgsl'``) or filename (e.g. ``'wgsl_ops.json'``).

    Returns:
        Path | None: Existing filesystem ``Path`` if found in ``ml_ecosystem_snapshots``, else ``None``.
    """
    res = _snapshots_get_op_catalog_path(dialect_or_filename)
    if isinstance(res, Ok):
        return res.value
    stem = _normalize_dialect_stem(dialect_or_filename)
    if not stem:
        return None
    candidate = get_catalog_path(f"{stem}_ops.json")
    return candidate if candidate.is_file() else None


def load_snapshot_raw_op_catalog(dialect_or_filename: str) -> dict[str, JsonValue] | None:
    """Load the raw JSON dictionary for a dialect catalog or snapshot from ``ml_ecosystem_snapshots``.

    Args:
        dialect_or_filename (str): Dialect stem or ``<stem>_ops.json`` filename.

    Returns:
        dict[str, JsonValue] | None: Raw JSON dictionary when available, else ``None``.
    """
    res = _snapshots_load_raw_op_catalog_json(dialect_or_filename)
    if isinstance(res, Ok):
        return res.value
    resolved = resolve_snapshot_catalog_path(dialect_or_filename)
    if resolved is None:
        return None
    parsed: JsonValue = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        return None
    if _normalize_dialect_stem(dialect_or_filename) == "onnx" and "categories" in parsed:
        return _convert_onnx_snapshot_to_catalog_dict(parsed)
    return parsed


def _named_dialect_registry_map() -> Mapping[str, Mapping[str, OpSchema]]:
    """Return all 21 canonical dialect schema registries keyed by normalized dialect stem.

    Returns:
        Mapping[str, Mapping[str, OpSchema]]: Mapping from normalized dialect stem to its ``SchemaRegistry``.
    """
    from ml_switcheroo_ir.cli import _get_named_registries

    return dict(_get_named_registries())


def load_snapshot_op_schema_catalog(dialect_or_filename: str) -> dict[str, OpSchema]:
    """Load validated ``OpSchema`` definitions for a dialect from ``ml_ecosystem_snapshots`` or canonical registries.

    Args:
        dialect_or_filename (str): Dialect stem or ``<stem>_ops.json`` filename.

    Returns:
        dict[str, OpSchema]: Mapping from canonical operator names to ``OpSchema`` objects (empty on miss).
    """
    res = _snapshots_load_op_schema_catalog(dialect_or_filename)
    if isinstance(res, Ok):
        return res.value
    stem = _normalize_dialect_stem(dialect_or_filename)
    matched = _named_dialect_registry_map().get(stem)
    return dict(matched) if matched is not None else {}


__all__ = [
    "load_snapshot_op_schema_catalog",
    "load_snapshot_raw_op_catalog",
    "resolve_snapshot_catalog_path",
]
