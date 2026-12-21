"""Wave 02 verification tests for zero-JSON invariants, snapshot catalog bridges, and Tier-0 deduplication."""

from __future__ import annotations

from pathlib import Path

import ml_switcheroo_types as sw_types
from ml_ecosystem_snapshots.frameworks.ir import IR_EXPORTED_SYMBOLS

from ml_switcheroo_ir import __all__ as ir_public_all
from ml_switcheroo_ir import __version__ as ir_version
from ml_switcheroo_ir import compliance as ir_compliance
from ml_switcheroo_ir import distributed as ir_distributed
from ml_switcheroo_ir import identifiers as ir_identifiers
from ml_switcheroo_ir import phases as ir_phases
from ml_switcheroo_ir import proofs as ir_proofs
from ml_switcheroo_ir import protocols as ir_protocols
from ml_switcheroo_ir import translation as ir_translation
from ml_switcheroo_ir import typeclasses as ir_typeclasses
from ml_switcheroo_ir import types as ir_types
from ml_switcheroo_ir.schema import _loader as schema_loader
from ml_switcheroo_ir.schema import canonical as ir_canonical
from ml_switcheroo_ir.schema import ghost as ir_ghost
from ml_switcheroo_ir.schema import mlir_registry as ir_mlir_registry
from ml_switcheroo_ir.schema import op_schema as ir_op_schema
from ml_switcheroo_ir.snapshots import (
    hydrate_snapshot_symbol,
    lookup_dialect_catalog_path,
    lookup_dialect_op_catalog,
)


def test_wave02_zero_json_and_zero_data_yaml_in_repo() -> None:
    """Verify zero `.json`, `.yaml`, or `.yml` data files exist anywhere in `src/`, `tests/`, or `scripts/`."""
    repo_root = Path(__file__).resolve().parent.parent
    forbidden_files: list[str] = []
    for subdir in ("src", "tests", "scripts"):
        base = repo_root / subdir
        for candidate in base.rglob("*"):
            if not candidate.is_file():
                continue
            name_lower = candidate.name.lower()
            if ".json" in name_lower or name_lower.endswith(".yaml") or name_lower.endswith(".yml"):
                forbidden_files.append(str(candidate.relative_to(repo_root)))
    assert forbidden_files == []


def test_wave02_ir_exported_symbols_parity() -> None:
    """Verify strict 1-to-1 parity between `ml_switcheroo_ir.__all__` and `IR_EXPORTED_SYMBOLS`."""
    exported_public = tuple(sorted(sym for sym in ir_public_all if not sym.startswith("_")))
    assert exported_public == tuple(sorted(IR_EXPORTED_SYMBOLS))
    assert ir_version == "0.0.12"


def test_wave02_snapshot_catalog_loader_and_hydration(tmp_path: Path) -> None:
    """Verify `schema._loader` and `snapshots` catalog lookup and `GhostInspector` hydration bridges.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    from unittest import mock

    from ml_switcheroo_types.op_schema import OpSchema
    from ml_switcheroo_types.typeclasses.outcome import Err, Ok

    wgsl_path = schema_loader.resolve_snapshot_catalog_path("wgsl")
    assert wgsl_path is not None and wgsl_path.is_file()
    assert schema_loader.resolve_snapshot_catalog_path("") is None
    assert schema_loader.resolve_snapshot_catalog_path("../traversal") is None
    assert schema_loader.resolve_snapshot_catalog_path("nonexistent_dialect_xyz") is None

    raw_wgsl = schema_loader.load_snapshot_raw_op_catalog("wgsl_ops.json")
    assert raw_wgsl is not None and len(raw_wgsl) > 0
    raw_onnx = schema_loader.load_snapshot_raw_op_catalog("onnx_ops.json")
    assert raw_onnx is not None and "Add" in raw_onnx
    assert schema_loader.load_snapshot_raw_op_catalog("nonexistent_dialect_xyz") is None

    wgsl_schemas = schema_loader.load_snapshot_op_schema_catalog("wgsl")
    assert len(wgsl_schemas) == 11
    assert schema_loader.load_snapshot_op_schema_catalog("nonexistent_dialect_xyz") == {}

    # Explicitly exercise both Ok delegation and Err wheel-fallback branches across environments
    dummy_file = tmp_path / "dummy_catalog.txt"
    dummy_file.write_text('{"ops": []}', encoding="utf-8")
    dummy_schema = OpSchema(name="DummyOp", domain="wgsl")
    miss_err: Err[str] = Err("catalog_not_found")
    with (
        mock.patch("ml_switcheroo_ir.schema._loader._snapshots_get_op_catalog_path", return_value=Ok(dummy_file)),
        mock.patch(
            "ml_switcheroo_ir.schema._loader._snapshots_load_raw_op_catalog_json",
            return_value=Ok({"ops": []}),
        ),
        mock.patch(
            "ml_switcheroo_ir.schema._loader._snapshots_load_op_schema_catalog",
            return_value=Ok({"DummyOp": dummy_schema}),
        ),
    ):
        assert schema_loader.resolve_snapshot_catalog_path("wgsl") == dummy_file
        assert schema_loader.load_snapshot_raw_op_catalog("wgsl") == {"ops": []}
        assert schema_loader.load_snapshot_op_schema_catalog("wgsl") == {"DummyOp": dummy_schema}

    list_file = tmp_path / "list_payload.txt"
    list_file.write_text("[1, 2, 3]", encoding="utf-8")
    onnx_env_file = tmp_path / "onnx_env_payload.txt"
    onnx_env_file.write_text(
        '{"categories": {"ops": [{"name": "Add", "operands": [{"name": "A"}], "returns": [{"name": "C"}]}]}}',
        encoding="utf-8",
    )
    with (
        mock.patch("ml_switcheroo_ir.schema._loader._snapshots_get_op_catalog_path", return_value=miss_err),
        mock.patch("ml_switcheroo_ir.schema._loader._snapshots_load_raw_op_catalog_json", return_value=miss_err),
        mock.patch("ml_switcheroo_ir.schema._loader._snapshots_load_op_schema_catalog", return_value=miss_err),
    ):
        fb_wgsl = schema_loader.resolve_snapshot_catalog_path("wgsl")
        assert fb_wgsl is not None and fb_wgsl.is_file()
        fb_raw_wgsl = schema_loader.load_snapshot_raw_op_catalog("wgsl_ops.json")
        assert fb_raw_wgsl is not None and len(fb_raw_wgsl) > 0
        fb_raw_onnx = schema_loader.load_snapshot_raw_op_catalog("onnx_ops.json")
        assert fb_raw_onnx is not None and "Add" in fb_raw_onnx
        assert "atomicExchange" in schema_loader.load_snapshot_op_schema_catalog("wgsl")
        with mock.patch("ml_switcheroo_ir.schema._loader.resolve_snapshot_catalog_path", return_value=onnx_env_file):
            env_onnx = schema_loader.load_snapshot_raw_op_catalog("onnx_ops.json")
            assert env_onnx is not None and "Add" in env_onnx
        with mock.patch("ml_switcheroo_ir.schema._loader.resolve_snapshot_catalog_path", return_value=list_file):
            assert schema_loader.load_snapshot_raw_op_catalog("wgsl") is None

    assert lookup_dialect_catalog_path("onnx_ops.json") is not None
    assert lookup_dialect_catalog_path("nonexistent_dialect_xyz") is None
    onnx_ops = lookup_dialect_op_catalog("onnx")
    assert "Add" in onnx_ops
    assert lookup_dialect_op_catalog("nonexistent_dialect_xyz") == {}

    hydrated = hydrate_snapshot_symbol(
        {
            "name": "relu",
            "api_path": "torch.nn.functional.relu",
            "kind": "function",
            "params": [{"name": "input", "kind": "POSITIONAL_OR_KEYWORD"}],
        }
    )
    assert hydrated is not None and hydrated.name == "relu"
    assert hydrate_snapshot_symbol({"invalid_unknown_field_xyz": 123}) is None


def test_wave02_tier0_core_and_distributed_identity() -> None:
    """Verify core Tier-2 typeclasses, identifiers, phases, types, and distributed models re-export Tier-0."""
    assert ir_typeclasses.FLOAT_EQ is sw_types.FLOAT_EQ
    assert ir_typeclasses.FLOAT_ORD is sw_types.FLOAT_ORD
    assert ir_typeclasses.FLOAT_HASH is sw_types.FLOAT_HASH
    assert ir_typeclasses.UTF8_BYTES_STR_CODEC is sw_types.UTF8_BYTES_STR_CODEC
    assert ir_typeclasses.tuple_eq is sw_types.tuple_eq
    assert ir_typeclasses.tuple_ord is sw_types.tuple_ord

    assert ir_identifiers.FrameworkId is sw_types.FrameworkId
    assert ir_identifiers.ApiPath is sw_types.ApiPath
    assert ir_identifiers.CanonicalAxisIndex is sw_types.CanonicalAxisIndex
    assert ir_identifiers.ValidatedShape is sw_types.ValidatedShape
    assert ir_identifiers.VALIDATED_SHAPE_MONOID is sw_types.VALIDATED_SHAPE_MONOID

    assert ir_phases.AcyclicSortedPhase is sw_types.AcyclicSortedPhase
    assert ir_phases.FullyVerifiedPhase is sw_types.FullyVerifiedPhase
    assert ir_phases.FullyCertifiedSnapshotPhase is sw_types.FullyCertifiedSnapshotPhase
    assert ir_proofs.FullyCertifiedSnapshotPhase is sw_types.FullyCertifiedSnapshotPhase

    assert ir_types.DType is sw_types.DType
    assert ir_types.Device is sw_types.Device
    assert ir_types.DeviceType is sw_types.DeviceType
    assert ir_types.QuantDType is sw_types.QuantDType
    assert ir_types.TensorShape is sw_types.TensorShape
    assert ir_types.TensorSpec is sw_types.TensorSpec

    assert ir_distributed.PartitionSpec is sw_types.PartitionSpec
    assert ir_distributed.LogicalMesh is sw_types.LogicalMesh
    assert ir_distributed.PipelineTopologyConfig is sw_types.PipelineTopologyConfig
    assert ir_distributed.WebRTCSignalingTopology is sw_types.WebRTCSignalingTopology
    assert ir_distributed.CommunicationVolumeReport is sw_types.CommunicationVolumeReport
    assert ir_distributed.COMMUNICATION_VOLUME_MONOID is sw_types.COMMUNICATION_VOLUME_MONOID


def test_wave02_tier0_schema_compliance_and_translation_identity() -> None:
    """Verify Tier-2 schema, protocol, compliance, and translation modules re-export Tier-0 by `is` identity."""
    assert ir_ghost.ExtendedGhostRef is sw_types.ExtendedGhostRef
    assert ir_ghost.SnapshotEnvelope is sw_types.SnapshotEnvelope
    assert ir_op_schema.OpSchema is sw_types.OpSchema
    assert ir_op_schema.OP_SCHEMA_EQ is sw_types.OP_SCHEMA_EQ
    assert ir_op_schema.OP_SCHEMA_MERGE_SEMIGROUP is sw_types.OP_SCHEMA_MERGE_SEMIGROUP
    assert ir_canonical.CanonicalOpFamily is sw_types.CanonicalOpFamily
    assert ir_canonical.canonical_family_domain is sw_types.canonical_family_domain
    assert ir_mlir_registry.CORE_MLIR_DIALECT_NAMES is sw_types.CORE_MLIR_DIALECT_NAMES
    assert "arith" in ir_mlir_registry.build_core_mlir_dialects()
    assert ir_mlir_registry.resolve_mlir_op_schema("mlir.arith", "arith.addf") is not None

    assert ir_protocols.TensorLikeProtocol is sw_types.TensorLikeProtocol
    assert ir_protocols.PermutableTensorProtocol is sw_types.PermutableTensorProtocol
    assert ir_compliance.FileComplianceStats is sw_types.FileComplianceResult
    assert ir_compliance.FILE_COMPLIANCE_MONOID is sw_types.FILE_COMPLIANCE_MONOID
    assert ir_compliance.ComplianceScoreReport is sw_types.ComplianceScoreReport
    assert ir_compliance.NamespaceAlignmentRule is sw_types.NamespaceAlignmentRule
    assert ir_compliance.score_ir_classes is sw_types.score_ir_classes
    assert ir_compliance.score_fw_adapters is sw_types.score_fw_adapters

    assert ir_translation.OperationTranslationSpec is sw_types.OperationTranslationSpec
    assert ir_translation.TranslationMap is sw_types.TranslationMap
    assert ir_translation.TRANSLATION_MAP_EQ is sw_types.TRANSLATION_MAP_EQ
    assert ir_translation.PermutedWeightDescriptor is sw_types.PermutedWeightDescriptor
    assert ir_translation.SplitQKVSliceDescriptor is sw_types.SplitQKVSliceDescriptor
    assert ir_translation.MergedQKVWeightDescriptor is sw_types.MergedQKVWeightDescriptor


def test_wave02_onnx_snapshot_converter_and_stablehlo_fallback_branches() -> None:
    """Cover ONNX snapshot proto default parser branches and StableHLO missing-exhaustive fallback."""
    from unittest import mock

    from ml_switcheroo_ir.schema import stablehlo
    from ml_switcheroo_ir.schema.base import (
        _convert_single_onnx_snapshot_item,
        _parse_onnx_snapshot_default,
        _parse_scalar_onnx_proto_default,
    )

    assert _parse_onnx_snapshot_default("ints: 1\nints: 2") == [1, 2]
    assert _parse_scalar_onnx_proto_default("f: 3.25") == 3.25
    assert _parse_scalar_onnx_proto_default('s: "hello"') == "hello"
    converted = _convert_single_onnx_snapshot_item(
        {
            "domain_metadata": {"domain": "ai.onnx.ml", "upstream_version": "4"},
            "operands": [{"name": "X"}],
            "returns": [{"name": "Y"}],
        }
    )
    assert converted["domain"] == "ai.onnx.ml"
    assert converted["version"] == 4
    assert converted["inputs"] == ["X"]
    assert converted["outputs"] == ["Y"]

    with (
        mock.patch("ml_switcheroo_ir.schema.stablehlo.load_op_schema_catalog", return_value={}),
        mock.patch("ml_switcheroo_ir.schema.stablehlo.find_schema_file", return_value=None),
        mock.patch("pathlib.Path.exists", return_value=False),
    ):
        stablehlo._load_stablehlo_schemas()
