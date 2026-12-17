"""Tests for v0.0.11 structural boundary grounding, canonical op aliases, and ProvenGraph round-trip ordering."""

from __future__ import annotations

from ml_switcheroo_ir import (
    ALLOWED_STRUCTURAL_BOUNDARY_ATTRS,
    COMMON_FRONTEND_TO_ONNX_OP_ALIASES,
    STRUCTURAL_BOUNDARY_DOMAINS,
    DType,
    Err,
    FullyVerifiedPhase,
    LogicalGraph,
    LogicalNode,
    Ok,
    ProvenGraph,
    TensorSpec,
    canonicalize_common_op_alias,
    freeze_graph,
    graph_from_json_result,
    is_structural_boundary_op,
    prove_fully_verified,
)
from ml_switcheroo_ir.schema.onnx_registry import ONNX_REGISTRY
from ml_switcheroo_ir.validation.eager_fastpath import validate_single_node_frozen_fast
from ml_switcheroo_ir.validation.grounding import GroundingValidator, audit_graph_grounding
from ml_switcheroo_ir.validation.schema_validator import Validator


def test_structural_boundary_predicate_and_grounding() -> None:
    """Verify structural Input/Output grounding, attribute validation, and domain restrictions."""
    for dom in STRUCTURAL_BOUNDARY_DOMAINS:
        assert is_structural_boundary_op("Input", dom)
        assert is_structural_boundary_op("Output", dom)
    assert not is_structural_boundary_op("Input", "stablehlo")
    assert not is_structural_boundary_op("Relu", "ai.onnx")

    x_in = LogicalNode(
        id="z_input",
        op_type="Input",
        domain="ai.onnx",
        outputs=["z_input"],
        attributes={"shape": [2, 4], "dtype": "float32", "name": "z_input", "index": 0},
        shape_metadata=(2, 4),
        dtype=DType.float32,
    )
    relu_node = LogicalNode(
        id="m_relu",
        op_type="Relu",
        domain="ai.onnx",
        inputs=["z_input"],
        outputs=["m_relu"],
        shape_metadata=(2, 4),
        dtype=DType.float32,
    )
    y_out = LogicalNode(
        id="a_output",
        op_type="Output",
        domain="ai.onnx",
        inputs=["m_relu"],
        outputs=["a_output"],
        attributes={"name": "a_output", "index": 0},
        shape_metadata=(2, 4),
        dtype=DType.float32,
    )
    graph = LogicalGraph(
        name="StructuralBoundaryGraph",
        inputs=["z_input"],
        input_specs={"z_input": TensorSpec(shape=(2, 4), dtype=DType.float32)},
        nodes={"a_output": y_out, "m_relu": relu_node, "z_input": x_in},
        outputs=["a_output"],
    )

    gv = GroundingValidator(use_default_if_none=False)
    gv._supplement_canonical_ir_catalogs()
    assert gv.validate_grounding(x_in) == []
    assert gv.validate_grounding(y_out) == []

    report = gv.audit_graph(graph)
    assert report.is_grounded
    assert report.hallucination_score == 0.0
    assert report.grounded_count == 3

    proven_res = prove_fully_verified(graph)
    assert isinstance(proven_res, Ok)
    proven: ProvenGraph[FullyVerifiedPhase] = proven_res.value
    assert list(proven.thaw().nodes.keys()) == ["z_input", "m_relu", "a_output"]

    # Hallucinated close-typo and far attributes on structural Input
    bad_close_in = LogicalNode(
        id="bad_close",
        op_type="Input",
        domain="ai.onnx",
        attributes={"shap": [2, 4]},
    )
    close_errs = gv.validate_grounding(bad_close_in)
    assert len(close_errs) == 1
    assert close_errs[0].suggested_fix == "shape"

    bad_far_in = LogicalNode(
        id="bad_far",
        op_type="Output",
        domain="onnx",
        attributes={"completely_unrecognized_structural_key": 1},
    )
    far_errs = gv.validate_grounding(bad_far_in)
    assert len(far_errs) == 1
    assert far_errs[0].suggested_fix is None
    assert "shape" in ALLOWED_STRUCTURAL_BOUNDARY_ATTRS

    # Validator & eager frozen fast-path reject unrecognized structural attributes
    validator = Validator()
    assert validator.validate_node(x_in) == []
    schema_errs = validator.validate_node(bad_far_in)
    assert len(schema_errs) == 1
    assert schema_errs[0].attribute == "completely_unrecognized_structural_key"

    fast_ok_graph = LogicalGraph(
        name="FastInputOk",
        nodes={
            "x": LogicalNode(
                id="x",
                op_type="Input",
                domain="ai.onnx",
                outputs=["x"],
                attributes={"shape": [2, 4]},
                shape_metadata=(2, 4),
            )
        },
        outputs=["x"],
    )
    assert validate_single_node_frozen_fast(validator, freeze_graph(fast_ok_graph)) == []

    fast_bad_graph = LogicalGraph(
        name="FastInputBad",
        nodes={
            "x": LogicalNode(
                id="x",
                op_type="Input",
                domain="ai.onnx",
                outputs=["x"],
                attributes={"bogus_attr": 99},
                shape_metadata=(2, 4),
            )
        },
        outputs=["x"],
    )
    fast_errs = validate_single_node_frozen_fast(validator, freeze_graph(fast_bad_graph))
    assert len(fast_errs) == 1
    assert fast_errs[0].attribute == "bogus_attr"

    # Non-structural domain Input is rejected by GroundingValidator
    non_struct_in = LogicalNode(id="hlo_in", op_type="Input", domain="stablehlo")
    non_struct_report = audit_graph_grounding(LogicalGraph(nodes={"hlo_in": non_struct_in}), snapshots_path=[])
    assert not non_struct_report.is_grounded
    assert non_struct_report.hallucination_score == 1.0


def test_canonical_op_aliases_and_synonym_suggestions() -> None:
    """Verify COMMON_FRONTEND_TO_ONNX_OP_ALIASES maps idempotently to grounded ONNX ops with synonym hints."""
    gv = GroundingValidator(use_default_if_none=False)
    gv._supplement_canonical_ir_catalogs()

    for alias, target in COMMON_FRONTEND_TO_ONNX_OP_ALIASES.items():
        assert canonicalize_common_op_alias(alias) == target
        assert canonicalize_common_op_alias(target) == target
        assert target in ONNX_REGISTRY

        for dom in ("ai.onnx", "onnx"):
            leaked_node = LogicalNode(id="leaked", op_type=alias, domain=dom)
            errs = gv.validate_grounding(leaked_node)
            assert len(errs) == 1
            assert errs[0].suggested_fix == target

    assert canonicalize_common_op_alias("ConvGeneralDilated") == "ConvGeneralDilated"


def test_proven_graph_json_roundtrip_and_ordered_freeze() -> None:
    """Verify ProvenGraph.to_json round-trip topological stability and partial ordered_node_ids freeze."""
    z_in = LogicalNode(
        id="z_in",
        op_type="Input",
        domain="ai.onnx",
        outputs=["z_in"],
        shape_metadata=(4,),
        dtype=DType.float32,
    )
    a_abs = LogicalNode(
        id="a_abs",
        op_type="Abs",
        domain="ai.onnx",
        inputs=["z_in"],
        outputs=["a_abs"],
        shape_metadata=(4,),
        dtype=DType.float32,
    )
    g = LogicalGraph(
        name="RoundTripOrder",
        inputs=["z_in"],
        input_specs={"z_in": TensorSpec(shape=(4,), dtype=DType.float32)},
        nodes={"a_abs": a_abs, "z_in": z_in},
        outputs=["a_abs"],
    )

    partial_frozen = freeze_graph(g, ordered_node_ids=["z_in", "z_in", "nonexistent_id"])
    assert tuple(str(nid) for nid, _ in partial_frozen.nodes) == ("z_in", "a_abs")

    first_proven_res = prove_fully_verified(g)
    assert isinstance(first_proven_res, Ok)
    json_payload = first_proven_res.value.to_json(indent=2)

    decoded_res = graph_from_json_result(json_payload)
    assert not isinstance(decoded_res, Err)
    second_proven_res = prove_fully_verified(decoded_res.value)
    assert isinstance(second_proven_res, Ok)
    assert list(second_proven_res.value.thaw().nodes.keys()) == ["z_in", "a_abs"]
    assert second_proven_res.value.to_json(indent=2) == json_payload
