"""Core operator schema models, canonical attribute types, and snapshot-backed catalog loaders."""

from __future__ import annotations

import ast
import importlib.resources
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ml_switcheroo_types.op_schema import (
    OP_SCHEMA_EQ,
    OP_SCHEMA_MERGE_SEMIGROUP,
    REGISTRY_LOCK,
    AttributeType,
    CustomAttributeSchema,
    CustomOpSchema,
    DialectCatalogWitness,
    LazyMetadataMap,
    OpAttribute,
    OpSchema,
    OpSchemaConfig,
    OpSchemaKwargs,
    RawOpAttributeSpec,
    RawOpSchemaSpec,
    SchemaRegistry,
    build_isa_primitive_schemas,
    describe_attribute_type,
    normalize_attribute_type,
    override_registry,
    parse_op_schema_catalog_dict,
    parse_op_schema_entry,
)
from ml_switcheroo_types.types import JsonValue

from ml_switcheroo_ir.snapshots import find_schema_file

_RAW_ONNX_ATTR_TYPE_MAP: dict[str, str] = {
    "int": AttributeType.INT.value,
    "integer": AttributeType.INT.value,
    "float": AttributeType.FLOAT.value,
    "string": AttributeType.STR.value,
    "str": AttributeType.STR.value,
    "bool": AttributeType.BOOL.value,
    "boolean": AttributeType.BOOL.value,
    "ints": AttributeType.LIST_INT.value,
    "list[int]": AttributeType.LIST_INT.value,
    "list of ints": AttributeType.LIST_INT.value,
    "floats": AttributeType.LIST_FLOAT.value,
    "list[float]": AttributeType.LIST_FLOAT.value,
    "list of floats": AttributeType.LIST_FLOAT.value,
    "strings": AttributeType.LIST_STR.value,
    "list[str]": AttributeType.LIST_STR.value,
    "list of strings": AttributeType.LIST_STR.value,
    "tensor": AttributeType.TENSOR.value,
    "sparse_tensor": AttributeType.TENSOR.value,
    "tensors": AttributeType.LIST.value,
    "sparse_tensors": AttributeType.LIST.value,
    "graph": AttributeType.GRAPH.value,
    "graphs": AttributeType.LIST.value,
    "type": AttributeType.DTYPE.value,
    "type_proto": AttributeType.DTYPE.value,
    "type_protos": AttributeType.LIST.value,
}

_PROTO_FLOAT_RE = re.compile(r"\bf:\s*(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
_PROTO_REPEATED_INTS_RE = re.compile(r"\bints:\s*(-?\d+)")
_PROTO_REPEATED_FLOATS_RE = re.compile(r"\bfloats:\s*(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
_PROTO_REPEATED_STRINGS_RE = re.compile(r'\bstrings:\s*"([^"]*)"')


def _map_onnx_snapshot_attr_type(raw_type: str) -> str:
    """Map an ONNX snapshot attribute type descriptor to a canonical ``AttributeType`` value.

    Args:
        raw_type (str): Raw ONNX attribute type string.

    Returns:
        str: Canonical ``AttributeType`` string value.
    """
    cleaned = raw_type.strip().rsplit(".", 1)[-1]
    mapped = _RAW_ONNX_ATTR_TYPE_MAP.get(cleaned.lower())
    if mapped is not None:
        return mapped
    try:
        return normalize_attribute_type(cleaned).value
    except ValueError:
        return AttributeType.ANY.value


def _parse_repeated_onnx_proto_default(raw: str) -> JsonValue:
    """Extract repeated ``ints``, ``floats``, or ``strings`` fields from ONNX AttributeProto text.

    Args:
        raw (str): Raw protobuf text default representation.

    Returns:
        JsonValue: Parsed repeated list if matched, else ``None``.
    """
    ints_m = _PROTO_REPEATED_INTS_RE.findall(raw)
    if ints_m:
        return [int(v) for v in ints_m]
    floats_m = _PROTO_REPEATED_FLOATS_RE.findall(raw)
    if floats_m:
        return [float(v) for v in floats_m]
    strs_m = _PROTO_REPEATED_STRINGS_RE.findall(raw)
    return list(strs_m) if strs_m else None


def _parse_scalar_onnx_proto_default(raw: str) -> JsonValue:
    """Parse a scalar ONNX AttributeProto text or literal default representation.

    Args:
        raw (str): Non-empty protobuf text or Python literal string.

    Returns:
        JsonValue: Parsed Python scalar, list, dict, or original string.
    """
    m_i = re.search(r"\bi:\s*(-?\d+)", raw)
    if m_i:
        return int(m_i.group(1))
    m_f = _PROTO_FLOAT_RE.search(raw)
    if m_f:
        return float(m_f.group(1))
    m_s = re.search(r'\bs:\s*"([^"]*)"', raw)
    if m_s:
        return m_s.group(1)
    result: JsonValue = raw
    try:
        parsed: JsonValue = ast.literal_eval(raw)
        if parsed is None or isinstance(parsed, (int, float, str, bool, list, dict)):
            result = parsed
    except (ValueError, SyntaxError):
        pass
    return result


def _parse_onnx_snapshot_default(raw: JsonValue) -> JsonValue:
    """Parse an ONNX AttributeProto default representation into a JSON-compatible scalar or list.

    Args:
        raw (JsonValue): Raw default value from ONNX snapshot metadata.

    Returns:
        JsonValue: Normalized Python scalar, list, dict, or ``None``.
    """
    if not isinstance(raw, str):
        return raw
    if not raw or raw == "None":
        return None
    repeated = _parse_repeated_onnx_proto_default(raw)
    if repeated is not None:
        return repeated
    return _parse_scalar_onnx_proto_default(raw)


def _extract_named_port_list(raw_ports: JsonValue) -> list[JsonValue]:
    """Extract non-empty ``name`` strings from an ONNX snapshot ``operands`` or ``returns`` sequence.

    Args:
        raw_ports (JsonValue): Raw operand or return list from snapshot item.

    Returns:
        list[JsonValue]: Ordered list of port names.
    """
    if not isinstance(raw_ports, Sequence) or isinstance(raw_ports, (str, bytes)):
        return []
    return [str(entry["name"]) for entry in raw_ports if isinstance(entry, Mapping) and entry.get("name")]


def _convert_single_onnx_snapshot_item(item: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Convert a single ONNX snapshot operator record into a catalog entry dictionary.

    Args:
        item (Mapping[str, JsonValue]): Raw snapshot operator dictionary.

    Returns:
        dict[str, JsonValue]: Normalized operator catalog entry dictionary.
    """
    meta = item.get("domain_metadata")
    domain = "ai.onnx"
    version = 1
    if isinstance(meta, Mapping):
        raw_dom = meta.get("domain")
        if isinstance(raw_dom, str) and raw_dom:
            domain = raw_dom
        raw_ver = meta.get("upstream_version") or item.get("version")
        if isinstance(raw_ver, (int, str)) and str(raw_ver).isdigit():
            version = int(raw_ver)
    attrs_out: dict[str, JsonValue] = {}
    raw_attrs = item.get("attributes")
    if isinstance(raw_attrs, Mapping):
        for a_name, a_spec in raw_attrs.items():
            if isinstance(a_spec, Mapping):
                attrs_out[str(a_name)] = {
                    "type": _map_onnx_snapshot_attr_type(str(a_spec.get("type", "Any"))),
                    "required": bool(a_spec.get("required", False)),
                    "default": _parse_onnx_snapshot_default(a_spec.get("default")),
                }
    return {
        "domain": domain,
        "version": version,
        "attributes": attrs_out,
        "inputs": _extract_named_port_list(item.get("operands")),
        "outputs": _extract_named_port_list(item.get("returns")),
    }


def _convert_onnx_snapshot_to_catalog_dict(data: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Project an ``ml_ecosystem_snapshots`` ``onnx_v*.json`` envelope into an ONNX catalog dictionary.

    Args:
        data (Mapping[str, JsonValue]): Parsed ``onnx_v*.json`` snapshot envelope.

    Returns:
        dict[str, JsonValue]: Keyed ONNX operator schema dictionary.
    """
    catalog: dict[str, JsonValue] = {}
    categories = data.get("categories")
    if not isinstance(categories, Mapping):
        return catalog
    for items in categories.values():
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            for item in items:
                if isinstance(item, Mapping):
                    op_name = str(item.get("name") or "").strip()
                    if op_name:
                        catalog[op_name] = _convert_single_onnx_snapshot_item(item)
    return catalog


def _onnx_snapshot_version_key(path: Path) -> tuple[tuple[int, ...], str]:
    """Build a semantic-version sort key for bundled ``onnx_v*.json`` snapshot files.

    Args:
        path (Path): Snapshot file path.

    Returns:
        tuple[tuple[int, ...], str]: Numeric version tuple paired with filename tie-breaker.
    """
    return (tuple(int(tok) for tok in re.findall(r"\d+", path.stem)), path.name)


def load_bundled_catalog_json(filename: str) -> dict[str, JsonValue] | None:
    """Load a snapshot-backed JSON catalog from ``ml_ecosystem_snapshots`` ``catalogs/`` or ``snapshots/``.

    When ``onnx_ops.json`` is requested and only versioned ``snapshots/onnx_v*.json``
    manifests are bundled in ``ml_ecosystem_snapshots``, projects the latest ONNX
    snapshot envelope into the canonical catalog dictionary format.

    Args:
        filename (str): Catalog JSON filename (e.g. ``'onnx_ops.json'``).

    Returns:
        dict[str, JsonValue] | None: Normalized JSON catalog dictionary if available, else ``None``.
    """
    try:
        pkg_files = importlib.resources.files("ml_ecosystem_snapshots")
        with importlib.resources.as_file(pkg_files) as pkg_dir:
            for subdir in ("catalogs", "snapshots"):
                direct_path = pkg_dir / subdir / filename
                if direct_path.is_file():
                    with open(direct_path, encoding="utf-8") as f:
                        loaded = json.load(f)
                    return loaded if isinstance(loaded, dict) else None
            if filename == "onnx_ops.json":
                onnx_snaps = sorted(
                    (p for p in (pkg_dir / "snapshots").glob("onnx_v*.json") if p.is_file()),
                    key=_onnx_snapshot_version_key,
                )
                if onnx_snaps:
                    with open(onnx_snaps[-1], encoding="utf-8") as f:
                        snap_loaded = json.load(f)
                    return (
                        _convert_onnx_snapshot_to_catalog_dict(snap_loaded) if isinstance(snap_loaded, dict) else None
                    )
            return None
    except (ModuleNotFoundError, FileNotFoundError, OSError, ValueError):
        return None


_populate_catalog_entries = parse_op_schema_catalog_dict


def load_op_schema_catalog(
    filename: str,
    domain_default: str,
    json_path: Path | str | None = None,
    find_file_fn: Callable[[str, Path | str | None], Path | None] | None = None,
    attr_type_default: AttributeType | str = AttributeType.STR,
    on_entry: Callable[[Mapping[str, JsonValue]], None] | None = None,
) -> dict[str, OpSchema]:
    """Load operator schemas from an external snapshot override file or ``ml_ecosystem_snapshots``.

    Args:
        filename (str): Name of the JSON catalog file.
        domain_default (str): Default domain identifier for loaded operations.
        json_path (Path | str | None): Explicit path override for the JSON catalog.
        find_file_fn (Callable[[str, Path | str | None], Path | None] | None): File resolution function override.
        attr_type_default (AttributeType | str): Default attribute type when unspecified.
        on_entry (Callable[[Mapping[str, JsonValue]], None] | None): Optional callback invoked per raw op_data entry.

    Returns:
        dict[str, OpSchema]: Mapping from operator names to parsed OpSchema definitions.
    """
    finder = find_schema_file if find_file_fn is None else find_file_fn
    target = finder(filename, json_path)
    if target is not None and target.exists():
        with open(target, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, Mapping):
            return parse_op_schema_catalog_dict(data, domain_default, attr_type_default, on_entry)
        return {}

    if json_path is None:
        bundled = load_bundled_catalog_json(filename)
        if bundled is not None:
            return parse_op_schema_catalog_dict(bundled, domain_default, attr_type_default, on_entry)
    return {}


__all__ = [
    "AttributeType",
    "CustomAttributeSchema",
    "CustomOpSchema",
    "DialectCatalogWitness",
    "LazyMetadataMap",
    "OP_SCHEMA_EQ",
    "OP_SCHEMA_MERGE_SEMIGROUP",
    "OpAttribute",
    "OpSchema",
    "OpSchemaConfig",
    "OpSchemaKwargs",
    "REGISTRY_LOCK",
    "RawOpAttributeSpec",
    "RawOpSchemaSpec",
    "SchemaRegistry",
    "_populate_catalog_entries",
    "build_isa_primitive_schemas",
    "describe_attribute_type",
    "load_bundled_catalog_json",
    "load_op_schema_catalog",
    "normalize_attribute_type",
    "override_registry",
    "parse_op_schema_catalog_dict",
    "parse_op_schema_entry",
]
