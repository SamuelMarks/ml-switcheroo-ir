"""Catalog path resolution delegating directly to `ml_ecosystem_snapshots` catalogs and snapshots."""

from __future__ import annotations

from pathlib import Path

from ml_switcheroo_ir.snapshots import get_effective_snapshot_dir

__all__ = [
    "get_catalog_path",
]

_CATALOG_STEM_ALIASES: dict[str, str] = {
    "collective": "nccl",
    "odl": "array_api",
    "orbax": "orbax_checkpoint",
    "ptx": "nvidia_ptx",
    "rdna": "amd_rdna",
    "sass": "nvidia_sass",
    "wasm": "wasm_simd",
}


def get_catalog_path(filename: str) -> Path:
    """Resolve the filesystem path for a catalog or snapshot JSON inside ``ml_ecosystem_snapshots``.

    Args:
        filename (str): Catalog or snapshot JSON filename (e.g. ``'wgsl_ops.json'``).

    Returns:
        Path: Resolved filesystem ``Path`` inside the active ``ml_ecosystem_snapshots`` directory.
    """
    snap_dir = Path(get_effective_snapshot_dir())
    pkg_root = snap_dir.parent
    for direct in (
        pkg_root / "catalogs" / filename,
        snap_dir / filename,
        pkg_root / filename,
        pkg_root / "frameworks" / filename,
    ):
        if direct.is_file():
            return direct

    if filename.endswith("_ops.json"):
        raw_stem = filename[:-9]
        stem = _CATALOG_STEM_ALIASES.get(raw_stem, raw_stem)
        exhaustive = pkg_root / "frameworks" / f"{stem}_exhaustive.json"
        if exhaustive.is_file():
            return exhaustive
        candidates = [
            p
            for p in sorted(snap_dir.glob(f"{stem}_v*.json"))
            if not (stem == "onnx" and p.name.startswith("onnxruntime"))
        ]
        if candidates:
            return candidates[-1]

    return snap_dir / filename
