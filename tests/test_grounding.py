"""Comprehensive tests for GroundingValidator and multi-dialect snapshot audits."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef
from ml_switcheroo_ir.schema.onnx_registry import OpSchema
from ml_switcheroo_ir.snapshots import get_effective_snapshot_dir
from ml_switcheroo_ir.validator import (
    GroundingValidator,
    Validator,
)


def test_validator_stablehlo_custom_registry_and_dict_attr() -> None:
    """Test custom stablehlo registry and dict attribute type checking."""
    fake_hlo = {
        "custom_hlo": OpSchema(
            name="custom_hlo",
            domain="stablehlo",
            version=1,
            attributes={},
            inputs=[],
            outputs=[],
        )
    }
    v_custom = Validator(stablehlo_registry=fake_hlo)
    node = LogicalNode(id="n1", op_type="custom_hlo", domain="stablehlo")
    assert not v_custom.validate_kind(node)
    assert v_custom._get_schema(node) is fake_hlo["custom_hlo"]

    # Fallback to default stablehlo registry
    v_default = Validator()
    dot_node_bad_dict = LogicalNode(
        id="dot_bad",
        op_type="dot_general",
        domain="stablehlo",
        inputs=["lhs", "rhs"],
        attributes={"dot_dimension_numbers": "not_a_dict"},
    )
    errors = v_default.validate_attribute_types(dot_node_bad_dict)
    assert len(errors) == 1
    assert "Expected dict" in errors[0].message


def test_grounding_validator_edge_branches(tmp_path: Path) -> None:
    """Test GroundingValidator branch conditions.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    # Non-existent file path
    gv_bad_path = GroundingValidator(snapshot_manifest=str(tmp_path / "non_existent.json"))
    assert gv_bad_path.grounded_symbols == {}

    # None manifest
    gv_none = GroundingValidator(snapshot_manifest=None)
    assert gv_none.grounded_symbols == {}

    # Default if none when directory exists
    default_dir = tmp_path / "default_snaps"
    default_dir.mkdir()
    (default_dir / "sample.json").write_text(json.dumps({"test_op": {"name": "test_op"}}), encoding="utf-8")
    with patch("ml_switcheroo_ir.validator.DEFAULT_SNAPSHOT_DIR", str(default_dir)):
        gv_default = GroundingValidator(snapshot_manifest=None, use_default_if_none=True)
        assert len(gv_default.grounded_symbols) > 0

    # Default if none when directory does not exist
    with patch(
        "ml_switcheroo_ir.validator.DEFAULT_SNAPSHOT_DIR",
        str(tmp_path / "non_existent_snaps"),
    ):
        gv_no_default = GroundingValidator(snapshot_manifest=None, use_default_if_none=True)
        assert len(gv_no_default.grounded_symbols) == 0

    # Manifest with flat dict where value is non-dict
    manifest_mixed = {
        "meta": "not_a_dict",
        "valid_op": {
            "name": "valid_op",
            "params": ["not_a_dict_param", {"name": "arg1"}],
            "attributes": {"attr1": {}},
        },
    }
    gv_mixed = GroundingValidator(snapshot_manifest=manifest_mixed)
    assert "valid_op" in gv_mixed.grounded_symbols

    # Node with attributes matching known params
    node_good = LogicalNode(
        id="n_good",
        op_type="valid_op",
        domain="test",
        attributes={"arg1": 10, "attr1": "value"},
    )
    assert not gv_mixed.validate_grounding(node_good)

    # Matched symbol with empty params and attributes
    manifest_empty_params = {
        "op_no_params": {
            "name": "op_no_params",
        }
    }
    gv_empty_params = GroundingValidator(snapshot_manifest=manifest_empty_params)
    node_no_params = LogicalNode(
        id="n_np",
        op_type="op_no_params",
        domain="test",
        attributes={"any_attr": 42},
    )
    assert not gv_empty_params.validate_grounding(node_no_params)

    # Empty graph audit
    empty_graph = LogicalGraph(nodes={})
    report = gv_mixed.audit_graph(empty_graph)
    assert report.total_nodes == 0
    assert report.hallucination_score == 0.0

    # Categorized manifest with items missing api_path and name or non-dict items
    cat_manifest = {
        "categories": {
            "cat1": [
                "not_a_dict",
                {"other_key": "val"},
                {"name": "only_name"},
            ],
            "cat2": {
                "sub_dict_item": {"name": "sub_dict_name"},
                "invalid_sub": "not_a_dict",
            },
            "cat3": "not_a_list",
        }
    }
    gv_cat = GroundingValidator(snapshot_manifest=cat_manifest)
    assert "only_name" in gv_cat.grounded_symbols
    assert "sub_dict_name" in gv_cat.grounded_symbols

    # Top-level list in non-categorized dict
    manifest_top_list = {
        "ops_list": [{"name": "list_op_name"}, "not_a_dict"],
    }
    gv_top_list = GroundingValidator(snapshot_manifest=manifest_top_list)
    assert "list_op_name" in gv_top_list.grounded_symbols


def test_compute_levenshtein() -> None:
    """Test compute_levenshtein edit distance calculations and edge cases."""
    from ml_switcheroo_ir.validator import compute_levenshtein

    assert compute_levenshtein("", "") == 0
    assert compute_levenshtein("a", "abc") == 2
    assert compute_levenshtein("abc", "") == 3
    assert compute_levenshtein("kitten", "sitting") == 3
    assert compute_levenshtein("same", "same") == 0


def test_grounding_validator_list_manifest() -> None:
    """Test GroundingValidator ingesting top-level list manifests and unnamed attribute/operand entries."""
    from ml_switcheroo_ir.validation.grounding import SnapshotManifestType

    list_manifest: SnapshotManifestType = [
        {
            "name": "dot_general",
            "api_path": "stablehlo.dot_general",
            "params": [{"name": "lhs"}, {"name": "rhs"}],
            "attributes": [
                {"name": "dot_dimension_numbers", "type": "dict"},
                "plain_attr_str",
            ],
            "operands": [
                {"name": "lhs_op"},
                "plain_op_str",
                123,
            ],
        },
        {"mnemonic": "V_ADD_F32", "api_path": "amd_rdna.v_add_f32"},
        "invalid_non_dict_entry",
    ]

    gv_list = GroundingValidator(snapshot_manifest=list_manifest)
    assert "stablehlo.dot_general" in gv_list.grounded_symbols
    assert "dot_general" in gv_list.grounded_symbols
    assert "V_ADD_F32" in gv_list.grounded_symbols

    valid_hlo_node = LogicalNode(
        id="hlo1",
        op_type="dot_general",
        domain="stablehlo",
        attributes={
            "dot_dimension_numbers": {},
            "plain_attr_str": "test",
            "lhs_op": "in1",
            "plain_op_str": "in2",
        },
    )
    assert not gv_list.validate_grounding(valid_hlo_node)

    unnamed_manifest = [
        {
            "name": "unnamed_op",
            "attributes": [{"no_name_field": 1}],
            "operands": [{"no_name_field": 2}],
        }
    ]
    gv_unnamed = GroundingValidator(snapshot_manifest=unnamed_manifest)
    node_unnamed = LogicalNode(id="u1", op_type="unnamed_op", domain="test")
    assert not gv_unnamed.validate_grounding(node_unnamed)


def test_grounding_validator_directory_and_audit_graph(tmp_path: Path) -> None:
    """Test GroundingValidator ingesting gzip files, directories, and audit_graph_grounding.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    import gzip
    import json

    from ml_switcheroo_ir.validator import audit_graph_grounding

    snap_dir = tmp_path / "snapshots_dir"
    snap_dir.mkdir()

    json_file = snap_dir / "ops1.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump([{"name": "op_plain", "api_path": "dial.op_plain"}], f)

    gz_file = snap_dir / "ops2.json.gz"
    with gzip.open(gz_file, "wt", encoding="utf-8") as f:
        json.dump([{"name": "op_gz", "api_path": "dial.op_gz"}], f)

    bad_file = snap_dir / "corrupt.json"
    with open(bad_file, "w", encoding="utf-8") as f:
        f.write("not valid json")

    bad_gz = snap_dir / "corrupt.json.gz"
    bad_gz.write_bytes(b"not valid gzip data")

    ignored_file = snap_dir / "ignored.txt"
    ignored_file.write_text("should be ignored", encoding="utf-8")

    gv_dir = GroundingValidator(snapshot_manifest=str(snap_dir))
    assert "dial.op_plain" in gv_dir.grounded_symbols
    assert "dial.op_gz" in gv_dir.grounded_symbols

    gv_inst = GroundingValidator(use_default_if_none=False)
    gv_inst._ingest_manifest_target(12345)
    assert gv_inst.grounded_symbols == {}
    gv_inst._load_snapshot_data("not_list_or_dict")

    manifest_collection = [
        str(json_file),
        {"custom_target": {"name": "custom_target"}},
    ]
    gv_coll = GroundingValidator(snapshot_manifest=manifest_collection)
    assert "dial.op_plain" in gv_coll.grounded_symbols
    assert "custom_target" in gv_coll.grounded_symbols

    test_graph = LogicalGraph(nodes={"p1": LogicalNode(id="p1", op_type="op_plain", domain="dial")})
    rep_dir = audit_graph_grounding(test_graph, snapshots_path=str(snap_dir))
    assert rep_dir.grounded_count == 1

    rep_list = audit_graph_grounding(
        test_graph,
        snapshots_path=[{"name": "op_plain", "api_path": "dial.op_plain"}],
    )
    assert rep_list.total_nodes == 1

    with patch("ml_switcheroo_ir.validator.DEFAULT_SNAPSHOT_DIR", str(snap_dir)):
        rep_default_dir = audit_graph_grounding(test_graph, snapshots_path=None)
        assert rep_default_dir.grounded_count == 1

    with patch(
        "ml_switcheroo_ir.validator.DEFAULT_SNAPSHOT_DIR",
        str(tmp_path / "non_existing_dir"),
    ):
        rep_no_dir = audit_graph_grounding(test_graph, snapshots_path=None)
        assert rep_no_dir.grounded_count == 0


def test_grounding_validator_fuzzy_suggestions() -> None:
    """Test fuzzy typo suggestions for hallucinated operators and attributes."""
    from ml_switcheroo_ir.validation.grounding import SnapshotManifestType

    snapshot: SnapshotManifestType = {
        "stablehlo.dot_general": {
            "name": "dot_general",
            "api_path": "stablehlo.dot_general",
            "params": [{"name": "lhs"}, {"name": "rhs"}],
            "attributes": {"window_strides": {}},
        },
        "arith.addf": {
            "name": "addf",
            "api_path": "arith.addf",
            "params": [{"name": "lhs"}, {"name": "rhs"}],
        },
    }
    gv = GroundingValidator(snapshot_manifest=snapshot)

    # 1. Known synonym: stablehlo matmul -> dot_general
    node_syn = LogicalNode(id="n1", op_type="matmul", domain="stablehlo")
    errors_syn = gv.validate_grounding(node_syn)
    assert len(errors_syn) == 1
    assert "Did you mean 'stablehlo.dot_general'?" in errors_syn[0].message
    assert errors_syn[0].suggested_fix == "stablehlo.dot_general"

    # 2. Domain prefix fuzzy match: stablehlo.dot_genral -> dot_general
    node_fuzzy_domain = LogicalNode(id="n2", op_type="dot_genral", domain="stablehlo")
    errors_fuzzy_domain = gv.validate_grounding(node_fuzzy_domain)
    assert len(errors_fuzzy_domain) == 1
    assert "Did you mean 'stablehlo.dot_general'?" in errors_fuzzy_domain[0].message
    assert errors_fuzzy_domain[0].suggested_fix == "stablehlo.dot_general"

    # 3. Global fuzzy match: addff -> addf / arith.addf (domain without prefix match)
    node_fuzzy_global = LogicalNode(id="n3", op_type="addff", domain="other")
    errors_fuzzy_global = gv.validate_grounding(node_fuzzy_global)
    assert len(errors_fuzzy_global) == 1
    assert (
        "Did you mean 'addf'?" in errors_fuzzy_global[0].message
        or "Did you mean 'arith.addf'?" in errors_fuzzy_global[0].message
    )
    assert errors_fuzzy_global[0].suggested_fix in ("addf", "arith.addf")

    # 3b. Empty domain fuzzy match
    node_fuzzy_empty_dom = LogicalNode(id="n3b", op_type="addff", domain="")
    errors_fuzzy_empty = gv.validate_grounding(node_fuzzy_empty_dom)
    assert len(errors_fuzzy_empty) == 1
    assert (
        "Did you mean 'addf'?" in errors_fuzzy_empty[0].message
        or "Did you mean 'arith.addf'?" in errors_fuzzy_empty[0].message
    )
    assert errors_fuzzy_empty[0].suggested_fix in ("addf", "arith.addf")

    # 4. Far distance hallucination (> 3 edit distance): no suggestion
    node_far = LogicalNode(id="n4", op_type="completely_unknown_super_long_op", domain="other")
    errors_far = gv.validate_grounding(node_far)
    assert len(errors_far) == 1
    assert "Did you mean" not in errors_far[0].message
    assert errors_far[0].suggested_fix is None

    # 5. Fuzzy attribute match: window_stride -> window_strides
    node_bad_attr_fuzzy = LogicalNode(
        id="n5",
        op_type="dot_general",
        domain="stablehlo",
        attributes={"window_stride": [1, 1]},
    )
    errors_bad_attr_fuzzy = gv.validate_grounding(node_bad_attr_fuzzy)
    assert len(errors_bad_attr_fuzzy) == 1
    assert "Did you mean 'window_strides'?" in errors_bad_attr_fuzzy[0].message
    assert errors_bad_attr_fuzzy[0].suggested_fix == "window_strides"

    # 6. Attribute far distance hallucination (> 3 edit distance): no suggestion
    node_bad_attr_far = LogicalNode(
        id="n6",
        op_type="dot_general",
        domain="stablehlo",
        attributes={"completely_unknown_attr": 42},
    )
    errors_bad_attr_far = gv.validate_grounding(node_bad_attr_far)
    assert len(errors_bad_attr_far) == 1
    assert "Did you mean" not in errors_bad_attr_far[0].message
    assert errors_bad_attr_far[0].suggested_fix is None


def test_grounding_validator_accepted_kwargs() -> None:
    """Test GroundingValidator properly grounds accepted_kwargs and rejects hallucinated kwargs."""
    manifest = {
        "categories": {
            "layers": [
                {
                    "name": "CustomLayer",
                    "api_path": "torch.nn.CustomLayer",
                    "accepted_kwargs": [
                        "valid_kw1",
                        {"name": "valid_kw2"},
                        {"no_name": 123},
                        12345,
                    ],
                }
            ]
        }
    }
    gv = GroundingValidator(snapshot_manifest=manifest)

    # Valid kwargs should have 0 errors
    valid_node = LogicalNode(
        id="n_valid",
        op_type="CustomLayer",
        domain="torch.nn",
        attributes={"valid_kw1": True, "valid_kw2": 128},
    )
    assert gv.validate_grounding(valid_node) == []

    # Hallucinated kwarg should trigger error
    bad_node = LogicalNode(
        id="n_bad",
        op_type="CustomLayer",
        domain="torch.nn",
        attributes={"hallucinated_kwarg": 999},
    )
    errs = gv.validate_grounding(bad_node)
    assert len(errs) == 1
    assert "Ungrounded attribute 'hallucinated_kwarg'" in errs[0].message


def test_grounding_against_ml_ecosystem_snapshots_golden(tmp_path: Path) -> None:
    """Verify GroundingValidator against real ml-ecosystem-snapshots datasets or synthesized golden fixture.

    Args:
        tmp_path (Path): Temporary path fixture for generating test snapshots.
    """
    from ml_switcheroo_ir.validator import DEFAULT_SNAPSHOT_DIR

    snapshots_dir = Path(DEFAULT_SNAPSHOT_DIR)
    stablehlo_files = sorted(snapshots_dir.glob("stablehlo*.json"))

    if stablehlo_files:
        stablehlo_file = stablehlo_files[-1]
    else:
        stablehlo_file = tmp_path / "stablehlo_v1.0.0.json"
        stablehlo_file.write_text(
            json.dumps(
                {
                    "categories": {
                        "ops": [
                            {
                                "name": "dot_general",
                                "api_path": "stablehlo.dot_general",
                                "attributes": [{"name": "dot_dimension_numbers"}],
                            },
                            {
                                "name": "convolution",
                                "api_path": "stablehlo.convolution",
                                "attributes": [],
                            },
                            {
                                "name": "reduce",
                                "api_path": "stablehlo.reduce",
                                "attributes": [],
                            },
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )

    gv = GroundingValidator(snapshot_manifest=str(stablehlo_file))
    assert "stablehlo.dot_general" in gv.grounded_symbols
    assert "stablehlo.convolution" in gv.grounded_symbols
    assert "stablehlo.reduce" in gv.grounded_symbols

    # Audit a valid StableHLO node
    valid_node = LogicalNode(
        id="dot1",
        op_type="dot_general",
        domain="stablehlo",
        attributes={"dot_dimension_numbers": {}},
    )
    assert not gv.validate_grounding(valid_node)

    # Validate that loading snapshot directory loads symbols
    gv_all = GroundingValidator(snapshot_manifest=str(stablehlo_file.parent))
    assert len(gv_all.grounded_symbols) >= 3


def test_grounding_against_dumped_ir_snapshot(tmp_path: Path) -> None:
    """Verify GroundingValidator against locally dumped snapshot manifest.

    Args:
        tmp_path (Path): Temporary path fixture for generating test snapshot.
    """
    from ml_switcheroo_ir.cli import main as cli_main

    ir_file = tmp_path / "ir_v0.0.4.json"
    cli_main(["dump-snapshot", "--output", str(ir_file)])
    assert ir_file.exists()

    gv_ir = GroundingValidator(snapshot_manifest=str(ir_file))
    assert "ai.onnx.Relu" in gv_ir.grounded_symbols
    assert "ml.switcheroo.custom.RMSNorm" in gv_ir.grounded_symbols

    node_good = LogicalNode(
        id="n_good",
        op_type="RMSNorm",
        domain="ml.switcheroo.custom",
    )
    assert not gv_ir.validate_grounding(node_good)


def test_grounding_against_ml_ecosystem_snapshots_golden_fallback(
    tmp_path: Path,
) -> None:
    """Verify SnapshotEnvelope operations, instructions, categories, and nested subgraphs against live snapshots.

    Args:
        tmp_path (Path): Temporary path fixture.
    """
    from ml_switcheroo_ir.snapshots import get_default_snapshots_dir
    from ml_switcheroo_ir.validator import DiagnosticSeverity, GroundingDiagnostic, GroundingReport

    empty_snap_dir = tmp_path / "empty_snaps"
    empty_snap_dir.mkdir(parents=True, exist_ok=True)
    with patch("ml_switcheroo_ir.validator.DEFAULT_SNAPSHOT_DIR", str(empty_snap_dir)):
        test_grounding_against_ml_ecosystem_snapshots_golden(tmp_path)

    envelope_path = tmp_path / "combined_envelope.json"
    envelope_path.write_text(
        json.dumps(
            {
                "schema_version": "0.0.6",
                "target": "hybrid_ir",
                "categories": {"array": [{"name": "add", "api_path": "array_api.add"}]},
                "operations": [{"name": "dot_general", "api_path": "stablehlo.dot_general"}],
                "instructions": [{"mnemonic": "FFMA", "api_path": "nvidia_sass.inst.FFMA"}],
            }
        ),
        encoding="utf-8",
    )
    gv = GroundingValidator(snapshot_manifest=str(envelope_path))
    nested = LogicalGraph(
        name="NestedSubgraph",
        nodes={
            "dot": LogicalNode(id="dot", op_type="dot_general", domain="stablehlo"),
            "bad": LogicalNode(id="bad", op_type="nonexistent_op", domain="stablehlo"),
        },
        outputs=["dot"],
    )
    root = LogicalGraph(
        name="RootEnvelopeGraph",
        nodes={
            "arr_add": LogicalNode(id="arr_add", op_type="add", domain="array_api", subgraphs={"region": nested}),
            "sass_fma": LogicalNode(id="sass_fma", op_type="FFMA", domain="nvidia_sass"),
        },
        outputs=["sass_fma"],
    )
    report = gv.audit_graph(root)
    assert isinstance(report, GroundingReport)
    assert report.total_nodes == 4
    assert report.grounded_count == 3
    assert report.ungrounded_count == 1
    assert not report.is_grounded
    assert report.has_errors

    diag = GroundingDiagnostic(field="op_type", message="ungrounded", severity=DiagnosticSeverity.ERROR, node_id="bad")
    assert diag.attribute == "op_type"
    assert diag.level.name == "ERROR"

    from ml_switcheroo_ir.validator import ValidationError, ValidationLevel

    warn_only_rep = GroundingReport(
        is_grounded=True,
        target="graph",
        symbol="WarnOnly",
        diagnostics=[ValidationError(node_id="n", attribute="a", message="warn", level=ValidationLevel.WARNING)],
    )
    assert not warn_only_rep.has_errors
    warn_only_rep.add_diagnostic("f1", "err1", DiagnosticSeverity.ERROR)
    warn_only_rep.add_diagnostic("f2", "err2", DiagnosticSeverity.ERROR)
    assert warn_only_rep.ungrounded_count == 1

    live_dir = get_default_snapshots_dir()
    assert live_dir != ""
    live_shlo_files = sorted(Path(live_dir).glob("stablehlo_v*.json"))
    assert live_shlo_files
    gv_live = GroundingValidator(snapshot_manifest=str(live_shlo_files[-1]))
    live_report = gv_live.audit_graph(
        LogicalGraph(
            name="LiveStableHLO",
            nodes={"add0": LogicalNode(id="add0", op_type="add", domain="stablehlo")},
            outputs=["add0"],
        )
    )
    assert live_report.is_grounded
    assert live_report.ungrounded_count == 0


def test_snapshots_dir_resolution_env_and_siblings(tmp_path: Path) -> None:
    """Test get_default_snapshots_dir resolution branches for env vars, cache, and sibling directories.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    from ml_switcheroo_ir.validator import get_default_snapshots_dir

    env_eco_dir = tmp_path / "env_eco_snapshots"
    env_eco_dir.mkdir()
    with patch.dict(os.environ, {"ML_ECOSYSTEM_SNAPSHOTS_DIR": str(env_eco_dir)}):
        assert get_default_snapshots_dir() == str(env_eco_dir)

    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", return_value=None),
    ):
        with (
            patch(
                "os.path.isdir",
                side_effect=lambda d: "ml-ecosystem-snapshots" in str(d) and "ml_ecosystem_snapshots" in str(d),
            ),
            patch("os.listdir", return_value=["snapshot.json"]),
        ):
            assert "ml_ecosystem_snapshots" in get_default_snapshots_dir()

    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", return_value=None),
        patch(
            "os.path.isdir",
            side_effect=lambda d: (
                ".cache/ml_ecosystem_snapshots" in str(d) or (".cache" in str(d) and "ml_ecosystem_snapshots" in str(d))
            ),
        ),
        patch("os.listdir", return_value=["snapshot.json"]),
    ):
        assert ".cache" in get_default_snapshots_dir()

    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", return_value=None),
        patch("os.path.isdir", side_effect=lambda d: "fixtures" in str(d)),
        patch("os.listdir", return_value=["snapshot.json"]),
    ):
        assert "fixtures" in get_default_snapshots_dir()


def test_snapshots_dir_resolution_packages_and_manifest_formats(tmp_path: Path) -> None:
    """Test get_default_snapshots_dir package spec discovery and GroundingValidator custom manifest formats.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    from ml_switcheroo_ir.validator import get_default_snapshots_dir

    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", return_value=None),
        patch("os.path.isdir", return_value=False),
    ):
        assert "ml-ecosystem-snapshots" in get_default_snapshots_dir()

    spec_no_origin = MagicMock()
    spec_no_origin.origin = None
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", return_value=spec_no_origin),
        patch("os.path.isdir", return_value=False),
    ):
        assert "ml-ecosystem-snapshots" in get_default_snapshots_dir()

    fake_spec = MagicMock()
    fake_spec.origin = str(tmp_path / "nonexistent" / "__init__.py")
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", return_value=fake_spec),
        patch("os.path.isdir", return_value=False),
    ):
        assert "ml-ecosystem-snapshots" in get_default_snapshots_dir()

    pkg_empty = tmp_path / "fake_pkg_empty"
    pkg_empty_snaps = pkg_empty / "snapshots"
    pkg_empty_snaps.mkdir(parents=True)
    (pkg_empty_snaps / "readme.txt").write_text("not json", encoding="utf-8")
    spec_empty = MagicMock()
    spec_empty.origin = str(pkg_empty / "__init__.py")
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", return_value=spec_empty),
        patch("os.path.isdir", return_value=False),
    ):
        assert "ml-ecosystem-snapshots" in get_default_snapshots_dir()

    pkg_valid_json = tmp_path / "fake_pkg_json"
    pkg_json_snaps = pkg_valid_json / "snapshots"
    pkg_json_snaps.mkdir(parents=True)
    (pkg_json_snaps / "manifest.json").write_text("{}", encoding="utf-8")
    spec_json = MagicMock()
    spec_json.origin = str(pkg_valid_json / "__init__.py")
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("os.path.isdir", side_effect=lambda d: str(d) == str(pkg_json_snaps)),
        patch("importlib.util.find_spec", return_value=spec_json),
    ):
        assert get_default_snapshots_dir() == os.path.abspath(str(pkg_json_snaps))

    pkg_valid_gz = tmp_path / "fake_pkg_gz"
    pkg_gz_snaps = pkg_valid_gz / "snapshots"
    pkg_gz_snaps.mkdir(parents=True)
    (pkg_gz_snaps / "manifest.json.gz").write_bytes(b"")
    spec_gz = MagicMock()
    spec_gz.origin = str(pkg_valid_gz / "__init__.py")
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("os.path.isdir", side_effect=lambda d: str(d) == str(pkg_gz_snaps)),
        patch("importlib.util.find_spec", return_value=spec_gz),
    ):
        assert get_default_snapshots_dir() == os.path.abspath(str(pkg_gz_snaps))

    with (
        patch.dict(os.environ, {}, clear=True),
        patch("importlib.util.find_spec", side_effect=ValueError("spec error")),
        patch("os.path.isdir", return_value=False),
    ):
        assert "ml-ecosystem-snapshots" in get_default_snapshots_dir()

    manifest_data = {
        "_parameter_translations": {"matmul": {"roles": {"lhs": {"torch": ["input"]}}}},
        "operations": [{"name": "hlo_op_1", "params": []}],
        "custom_category": [{"name": "custom_list_op", "params": []}],
        "rms_norm": {"torch": ["torch.nn.RMSNorm"]},
    }
    gv = GroundingValidator(snapshot_manifest=manifest_data)
    assert "matmul" in gv.parameter_translations
    assert "hlo_op_1" in gv.grounded_symbols
    assert "custom_list_op" in gv.grounded_symbols
    assert "rms_norm" in gv.concept_map
    assert "rms_norm" in gv.grounded_symbols


def test_grounding_validator_snapshots_dir_and_multi_target(tmp_path: Path) -> None:
    """Test GroundingValidator with snapshots_dir parameter and multi-target GroundingEngine delegation.

    Args:
        tmp_path (Path): Temporary directory fixture.
    """
    fixtures_dir = Path(get_effective_snapshot_dir())
    gv_dir = GroundingValidator(snapshots_dir=str(fixtures_dir))
    assert len(gv_dir.grounded_symbols) > 0

    # Test engine delegation when symbol is not in local grounded_symbols
    fake_engine = MagicMock()
    fake_engine._discover_target_files.return_value = ["/path/snap.json"]
    fake_ref = MagicMock()
    fake_ref.model_dump.return_value = {
        "name": "fake_op",
        "api_path": "custom_target.fake_op",
        "params": [{"name": "x"}],
    }
    fake_engine.get_symbol.return_value = fake_ref
    fake_engine.suggest_closest_symbol.return_value = "fake_op"

    gv_mock = GroundingValidator()
    gv_mock._engine = fake_engine

    node = LogicalNode(id="n1", op_type="fake_op", domain="custom_target", attributes={"x": 1})
    errs = gv_mock.validate_grounding(node)
    assert not errs

    # Test suggestion delegation from engine
    fake_engine.get_symbol.return_value = None
    node_typo = LogicalNode(id="n2", op_type="fake_o", domain="custom_target")
    errs_typo = gv_mock.validate_grounding(node_typo)
    assert len(errs_typo) == 1
    assert "fake_op" in errs_typo[0].message

    # Test suggest_closest_symbol returning None from engine
    fake_engine.suggest_closest_symbol.return_value = None
    assert gv_mock._find_best_symbol_match("completely_unknown", "custom_target") is None

    # Test engine without _discover_target_files attribute
    class _BrokenEngine:
        """Engine implementing GroundingEngineProtocol without _discover_target_files."""

        def get_symbol(self, target: str, symbol: str) -> ExtendedGhostRef | None:
            """Raise RuntimeError to exercise fallback handling.

            Args:
                target (str): Target domain.
                symbol (str): Symbol name.

            Returns:
                ExtendedGhostRef | None: Never returns.

            Raises:
                RuntimeError: Always raised to exercise fallback handling.
            """
            raise RuntimeError(f"broken get_symbol for {target}.{symbol}")

        def suggest_closest_symbol(self, target: str, symbol: str, max_distance: int = 3) -> str | None:
            """Raise RuntimeError to exercise fallback handling.

            Args:
                target (str): Target domain.
                symbol (str): Symbol name.
                max_distance (int): Max distance.

            Returns:
                str | None: Never returns.

            Raises:
                RuntimeError: Always raised to exercise fallback handling.
            """
            raise RuntimeError(f"broken suggest for {target}.{symbol} ({max_distance})")

    gv_no_disc = GroundingValidator()
    gv_no_disc._engine = _BrokenEngine()
    assert gv_no_disc._find_best_symbol_match("unknown_op", "unknown_dom") is None
    assert gv_no_disc._find_best_symbol_match("unknown_op", "") is None
    node_no_disc = LogicalNode(id="n3", op_type="unknown_op", domain="unknown_dom")
    assert len(gv_no_disc.validate_grounding(node_no_disc)) == 1

    # Test aliases and overloads registration/extraction in v0.0.6 snapshot records
    v6_manifest = {
        "categories": {
            "array": [
                {
                    "name": "overloaded_op",
                    "api_path": "fw.overloaded_op",
                    "aliases": ["fw.alias_op", "", "fw.overloaded_op"],
                    "params": [{"name": "base_param"}],
                    "overloads": [
                        {"params": [{"name": "ov_param_1"}, {"name": "ov_param_2"}]},
                        "not_a_dict",
                    ],
                }
            ]
        }
    }
    gv_v6 = GroundingValidator(snapshot_manifest=v6_manifest)
    assert "fw.alias_op" in gv_v6.grounded_symbols
    ov_node = LogicalNode(
        id="n_ov",
        op_type="alias_op",
        domain="fw",
        attributes={"base_param": 1, "ov_param_2": 2},
    )
    assert gv_v6.validate_grounding(ov_node) == []

    # SnapshotEnvelope with categories={} plus operations/instructions and nested subgraphs
    env_manifest = {
        "categories": {},
        "operations": [{"name": "stablehlo.add", "api_path": "stablehlo.add"}, "ignored_str"],
        "instructions": [{"mnemonic": "FADD", "api_path": "sass.FADD"}],
    }
    gv_env = GroundingValidator(snapshot_manifest=env_manifest)
    assert "stablehlo.add" in gv_env.grounded_symbols
    assert "FADD" in gv_env.grounded_symbols

    sub_graph = LogicalGraph(
        name="InnerSub",
        nodes={
            "inner_ok": LogicalNode(id="inner_ok", op_type="add", domain="stablehlo"),
            "inner_bad": LogicalNode(id="inner_bad", op_type="hallucinated_op", domain="stablehlo"),
        },
    )
    outer_graph = LogicalGraph(
        name="Outer",
        nodes={
            "outer_if": LogicalNode(
                id="outer_if",
                op_type="FADD",
                domain="sass",
                subgraphs={"body": sub_graph, "meta": "scalar"},
            )
        },
    )
    audit_rep = gv_env.audit_graph(outer_graph)
    assert audit_rep.total_nodes == 3
    assert audit_rep.grounded_count == 2
    assert audit_rep.ungrounded_count == 1
