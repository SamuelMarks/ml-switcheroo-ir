"""StableHLO operator schemas for ml_switcheroo_ir hydrated from ml_ecosystem_snapshots."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ml_switcheroo_types.op_schema import parse_stablehlo_exhaustive_operations

from ml_switcheroo_ir.schema.base import (
    REGISTRY_LOCK,
    OpSchema,
    SchemaRegistry,
    load_op_schema_catalog,
)
from ml_switcheroo_ir.snapshots import find_schema_file

_logger = logging.getLogger(__name__)


def _load_stablehlo_schemas(json_path: Path | str | None = None) -> None:
    """Load StableHLO schemas from an explicit override or ``ml_ecosystem_snapshots`` ``stablehlo_exhaustive.json``.

    Args:
        json_path (Path | str | None): Explicit path override for ``stablehlo_ops.json``.
    """
    with REGISTRY_LOCK:
        loaded: dict[str, OpSchema] = {}
        try:
            loaded = load_op_schema_catalog(
                "stablehlo_ops.json",
                domain_default="stablehlo",
                json_path=json_path,
                find_file_fn=find_schema_file,
            )
        except OSError as exc:
            _logger.debug("Could not read stablehlo_ops.json: %s", exc)
            loaded = {}
        if loaded:
            STABLEHLO_REGISTRY.update(loaded)
        elif json_path is None:
            try:
                from ml_ecosystem_snapshots.frameworks import (
                    __file__ as fw_file,
                )

                pkg_exhaustive = Path(fw_file).parent / "stablehlo_exhaustive.json"
                exhaustive_path = (
                    pkg_exhaustive if pkg_exhaustive.exists() else find_schema_file("stablehlo_exhaustive.json")
                )
                if exhaustive_path is not None and exhaustive_path.exists():
                    with open(exhaustive_path, encoding="utf-8") as f:
                        data = json.load(f)
                    STABLEHLO_REGISTRY.update(parse_stablehlo_exhaustive_operations(data.get("operations", [])))
            except (ImportError, SyntaxError, AttributeError, ValueError, OSError) as exc:
                _logger.debug("Fallback StableHLO schema loading skipped: %s", exc)


STABLEHLO_REGISTRY: SchemaRegistry = SchemaRegistry("STABLEHLO_REGISTRY", loader=_load_stablehlo_schemas)

__all__ = [
    "STABLEHLO_REGISTRY",
    "parse_stablehlo_exhaustive_operations",
]
