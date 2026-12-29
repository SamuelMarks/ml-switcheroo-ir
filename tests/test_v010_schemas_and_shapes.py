"""Comprehensive unit and property tests for v0.0.10 schemas, shapes, DCE assertions, and eager fast-paths."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ml_switcheroo_ir import (
    CHEX_REGISTRY,
    DEFAULT_SHAPE_RULE_REGISTRY,
    DTYPE_TRANSFER_REGISTRY,
    OPTAX_REGISTRY,
    SHAPE_RULE_REGISTRY_MONOID,
    AcyclicAndSchemaPhase,
    CanonicalOpFamily,
    DType,
    DTypeTransferContext,
    Err,
    FrozenLogicalGraph,
    FrozenLogicalNode,
    IdentifierParseError,
    Invalid,
    LogicalGraph,
    LogicalMesh,
    LogicalNode,
    Ok,
    OpName,
    OpSchemaConfig,
    ProvenGraph,
    ShapeInferenceRuleRegistry,
    ShapeMismatchError,
    ShapeTransferWitness,
    SymInt,
    TensorShape,
    TensorSpec,
    Valid,
    canonical_family_domain,
    eliminate_common_subexpressions,
    eliminate_dead_nodes,
    freeze_graph,
    infer_op_output_dtype,
    infer_op_output_dtype_result,
    infer_op_output_shape,
    infer_op_output_shape_result,
    propagate_shapes_and_constants,
    prove_acyclic_sorted,
    prove_grounded,
    prove_schema_valid,
    resolve_canonical_op_domain,
    upgrade_to_schema_valid,
)
from ml_switcheroo_ir.identifiers import DialectDomain, NodeId, NonBoolInt, NonNegativeInt
from ml_switcheroo_ir.schema.base import AttributeType, OpAttribute, OpSchema, parse_op_schema_entry
from ml_switcheroo_ir.schema.custom_ops import (
    _CANONICAL_CUSTOM_OPS,
    _CANONICAL_STATE_OPS,
    COLLECTIVE_OPS_REGISTRY,
    CUSTOM_OPS_REGISTRY,
    QUANTIZATION_OPS_REGISTRY,
    STATE_OPS_REGISTRY,
)
from ml_switcheroo_ir.validation.eager_fastpath import (
    can_use_single_node_frozen_fastpath,
    can_use_single_node_logical_fastpath,
    validate_single_node_frozen_fast,
)
from ml_switcheroo_ir.validator import GroundingValidator, ValidationLevel, Validator
from scripts.verify_grounding import (
    _check_domain_op_against_snapshot,
    _check_single_attention_op,
    _glob_snapshots,
    _resolve_snapshot_file,
    verify_translation_grounding,
)
from tests.conftest import seal_hypothesis_test


def test_op_schema_arity_and_side_effects_parsing() -> None:
    """Verify OpSchemaConfig, keyword overrides, and JSON parsing for min/max_inputs and has_side_effects."""
    cfg = OpSchemaConfig(min_inputs=1, max_inputs=3, has_side_effects=True, aliases=("r_alias",))
    s_from_cfg = OpSchema(name="TestCfgOp", domain="ml.switcheroo.custom", inputs=["a", "b", "c"], config=cfg)
    assert s_from_cfg.min_inputs == 1
    assert s_from_cfg.max_inputs == 3
    assert s_from_cfg.has_side_effects is True
    assert s_from_cfg.aliases == ("r_alias",)

    s_override = OpSchema(
        name="TestOverrideOp",
        domain="ml.switcheroo.custom",
        config=cfg,
        min_inputs=2,
        max_inputs=4,
        has_side_effects=False,
    )
    assert s_override.min_inputs == 2
    assert s_override.max_inputs == 4
    assert s_override.has_side_effects is False

    parsed = parse_op_schema_entry(
        {
            "name": "JsonBoundedOp",
            "domain": "ml.switcheroo.custom",
            "inputs": ["x", "y"],
            "outputs": ["z"],
            "min_inputs": 1,
            "max_inputs": 2,
            "has_side_effects": True,
        },
        domain_default="ml.switcheroo.custom",
    )
    assert parsed.min_inputs == 1
    assert parsed.max_inputs == 2
    assert parsed.has_side_effects is True


def test_workstream1_custom_catalog_parity_and_validation() -> None:
    """Verify every v0.0.10 custom operator schema matches between custom_ops.json and custom_ops.py."""
    fallback_by_name = {s.name: s for s in _CANONICAL_CUSTOM_OPS}
    new_ops = (
        "GroupedQueryAttention",
        "MultiHeadAttention",
        "Silu",
        "GeGLU",
        "RoPE",
        "ConvGeneralDilated",
        "ReduceWindow",
        "DotGeneral",
        "BroadcastInDim",
        "TakeAlongAxis",
        "FullLike",
    )
    for name in new_ops:
        assert name in CUSTOM_OPS_REGISTRY
        reg_s = CUSTOM_OPS_REGISTRY[name]
        py_s = fallback_by_name[name]
        assert reg_s.domain == "ml.switcheroo.custom"
        assert reg_s.min_inputs == py_s.min_inputs
        assert reg_s.max_inputs == py_s.max_inputs
        assert set(reg_s.attributes.keys()) == set(py_s.attributes.keys())
        assert reg_s.aliases == py_s.aliases

    g_rope_1 = LogicalGraph(
        name="EagerStep",
        inputs=["x"],
        nodes={
            "op_0": LogicalNode(
                id="op_0",
                op_type="RoPE",
                domain="ml.switcheroo.custom",
                inputs=["x"],
                outputs=["y"],
                attributes={"head_dim": 64, "theta": 500000.0, "traditional": True, "offset": 4},
            )
        },
        outputs=["y"],
    )
    assert isinstance(prove_schema_valid(g_rope_1), Valid)

    g_rope_3 = LogicalGraph(
        name="EagerStep",
        inputs=["x", "cos", "sin"],
        nodes={
            "op_0": LogicalNode(
                id="op_0",
                op_type="RoPE",
                domain="ml.switcheroo.custom",
                inputs=["x", "cos", "sin"],
                outputs=["y"],
            )
        },
        outputs=["y"],
    )
    assert isinstance(prove_schema_valid(g_rope_3), Valid)

    g_rope_4 = LogicalGraph(
        name="EagerStep",
        inputs=["x", "cos", "sin", "extra"],
        nodes={
            "op_0": LogicalNode(
                id="op_0",
                op_type="RoPE",
                domain="ml.switcheroo.custom",
                inputs=["x", "cos", "sin", "extra"],
                outputs=["y"],
            )
        },
        outputs=["y"],
    )
    assert isinstance(prove_schema_valid(g_rope_4), Invalid)

    for op_name, attrs in (
        (
            "GroupedQueryAttention",
            {"num_heads": 8, "num_kv_heads": 2, "scale": None, "causal": True, "soft_cap": 50.0},
        ),
        (
            "MultiHeadAttention",
            {"num_heads": 8, "scale": 0.125, "causal": True, "normalize_qk": True},
        ),
    ):
        g3 = LogicalGraph(
            name="EagerStep",
            inputs=["q", "k", "v"],
            nodes={
                "op_0": LogicalNode(
                    id="op_0",
                    op_type=op_name,
                    domain="ml.switcheroo.custom",
                    inputs=["q", "k", "v"],
                    outputs=["out"],
                    attributes=attrs,
                )
            },
            outputs=["out"],
        )
        assert isinstance(prove_schema_valid(g3), Valid)

        g2_bad = LogicalGraph(
            name="EagerStep",
            inputs=["q", "k"],
            nodes={
                "op_0": LogicalNode(
                    id="op_0",
                    op_type=op_name,
                    domain="ml.switcheroo.custom",
                    inputs=["q", "k"],
                    outputs=["out"],
                )
            },
            outputs=["out"],
        )
        assert isinstance(prove_schema_valid(g2_bad), Invalid)


def test_workstream2_state_chex_optax_and_dce_preservation() -> None:
    """Verify state, chex, and optax schemas plus DCE/CSE side-effect preservation for chex assertions."""
    state_fallback = {s.name: s for s in _CANONICAL_STATE_OPS}
    state_ops = ("ReadVariable", "AssignVariable", "ScatterUpdate", "Assign", "AssignAdd", "AssignSub", "ApplyAdam")
    for state_op in state_ops:
        assert state_op in STATE_OPS_REGISTRY
        assert STATE_OPS_REGISTRY[state_op].min_inputs == state_fallback[state_op].min_inputs
        assert STATE_OPS_REGISTRY[state_op].max_inputs == state_fallback[state_op].max_inputs

    for chex_op in ("AssertAllFinite", "AssertRank", "AssertShape", "AssertEqualShape"):
        assert chex_op in CHEX_REGISTRY
        assert CHEX_REGISTRY[chex_op].has_side_effects is True

    for optax_op in ("AdamUpdate", "SgdUpdate"):
        assert optax_op in OPTAX_REGISTRY

    graph = LogicalGraph(
        name="TracedTrainingStep",
        inputs=["p", "m", "v", "g"],
        nodes={
            "pure_live": LogicalNode(id="pure_live", op_type="Silu", domain="ml.switcheroo.custom", inputs=["p"]),
            "pure_dead": LogicalNode(id="pure_dead", op_type="Silu", domain="ml.switcheroo.custom", inputs=["p"]),
            "opt_pure_dead": LogicalNode(
                id="opt_pure_dead",
                op_type="SgdUpdate",
                domain="ml.switcheroo.optax",
                inputs=["p", "g"],
                attributes={"learning_rate": 0.01},
            ),
            "chk_finite": LogicalNode(
                id="chk_finite",
                op_type="AssertAllFinite",
                domain="chex",
                inputs=["pure_live"],
            ),
            "chk_rank": LogicalNode(
                id="chk_rank",
                op_type="AssertRank",
                domain="ml.switcheroo.chex",
                inputs=["g"],
                attributes={"expected_ranks": 2},
            ),
            "chk_shape": LogicalNode(
                id="chk_shape",
                op_type="AssertShape",
                domain="chex",
                inputs=["p"],
                attributes={"expected_shapes": [4, 8]},
            ),
            "chk_eq": LogicalNode(
                id="chk_eq",
                op_type="AssertEqualShape",
                domain="ai.onnx",
                inputs=["p", "g"],
                attributes={"dims": [0, 1]},
            ),
            "chk_custom_chex": LogicalNode(
                id="chk_custom_chex",
                op_type="CustomChexAssert",
                domain="ml.switcheroo.chex",
                inputs=["g"],
            ),
            "adam_step": LogicalNode(
                id="adam_step",
                op_type="ApplyAdam",
                domain="ml.switcheroo.state",
                inputs=["p", "m", "v", "g"],
                attributes={"lr": 1e-3},
            ),
        },
        outputs=["pure_live"],
    )

    cleaned = eliminate_dead_nodes(graph)
    assert "pure_dead" not in cleaned.nodes
    assert "opt_pure_dead" not in cleaned.nodes
    for kept in ("pure_live", "chk_finite", "chk_rank", "chk_shape", "chk_eq", "chk_custom_chex", "adam_step"):
        assert kept in cleaned.nodes

    dup_chex_graph = LogicalGraph(
        name="DupChex",
        inputs=["x"],
        nodes={
            "a1": LogicalNode(id="a1", op_type="AssertAllFinite", domain="chex", inputs=["x"]),
            "a2": LogicalNode(id="a2", op_type="AssertAllFinite", domain="chex", inputs=["x"]),
        },
        outputs=["a1"],
    )
    after_cse = eliminate_common_subexpressions(dup_chex_graph)
    assert "a1" in after_cse.nodes and "a2" in after_cse.nodes

    opt_graph = LogicalGraph(
        name="StatelessOpt",
        inputs=["p", "g", "mu", "nu"],
        nodes={
            "adam_u": LogicalNode(
                id="adam_u",
                op_type="AdamUpdate",
                domain="optax",
                inputs=["p", "g", "mu", "nu"],
                outputs=["upd"],
                attributes={"learning_rate": 1e-3, "b1": 0.9, "b2": 0.999, "eps": 1e-8},
            ),
            "sgd_u": LogicalNode(
                id="sgd_u",
                op_type="SgdUpdate",
                domain="ml.switcheroo.optax",
                inputs=["p", "upd"],
                outputs=["upd2"],
                attributes={"learning_rate": 1e-2, "momentum": 0.9, "nesterov": True},
            ),
        },
        outputs=["upd2"],
    )
    assert isinstance(prove_schema_valid(opt_graph), Valid)


def test_dtype_rules_and_registry_monoid() -> None:
    """Verify output DType inference rules, registry extensions, and monoid laws."""
    assert infer_op_output_dtype("Silu", [DType.bfloat16]) == DType.bfloat16
    assert infer_op_output_dtype("Silu", []) is None
    assert infer_op_output_dtype("Equal", [DType.float32, DType.float32]) == DType.bool
    assert infer_op_output_dtype("Shape", [DType.float16]) == DType.int64
    assert infer_op_output_dtype("Cast", [DType.float32], {"to": "float16"}) == DType.float16
    assert infer_op_output_dtype("Cast", [DType.float32], {}) == DType.float32
    assert infer_op_output_dtype("FullLike", [DType.float32], {"dtype": DType.int32}) == DType.int32
    assert infer_op_output_dtype("FullLike", [DType.float32], {}) == DType.float32
    conv_pref = infer_op_output_dtype(
        "ConvGeneralDilated",
        [DType.float16, DType.float16],
        {"preferred_element_type": "float32"},
    )
    assert conv_pref == DType.float32
    conv_cfg_pref = infer_op_output_dtype(
        "ConvGeneralDilated",
        [DType.float16, DType.float16],
        {"config": {"preferred_element_type": "bfloat16"}},
    )
    assert conv_cfg_pref == DType.bfloat16
    conv_non_map = infer_op_output_dtype(
        "ConvGeneralDilated",
        [DType.float16, DType.float16],
        {"config": "non_map"},
    )
    assert conv_non_map == DType.float16
    conv_empty_cfg = infer_op_output_dtype(
        "ConvGeneralDilated",
        [DType.float16, DType.float16],
        {"config": {"unrelated": 1}},
    )
    assert conv_empty_cfg == DType.float16
    assert infer_op_output_dtype("DotGeneral", [DType.float16, DType.float16], {}) == DType.float16
    assert infer_op_output_dtype("UnknownCustomOp", [DType.float32]) is None

    ok_res = infer_op_output_dtype_result("FullLike", [DType.float32], {"dtype": "bfloat16"})
    assert isinstance(ok_res, Ok) and ok_res.value == DType.bfloat16
    err_res = infer_op_output_dtype_result("FullLike", [DType.float32], {"dtype": "not_a_dtype"})
    assert isinstance(err_res, Err)

    witness = ShapeTransferWitness(
        op_names=(OpName("MyTypedOp"),),
        min_arity=NonNegativeInt(NonBoolInt(1)),
        transfer_fn=lambda ctx: ctx.input_shapes[0] if ctx.input_shapes else None,
        dtype_fn=lambda ctx: DType.float64 if not ctx.attributes.get("bad") else DType.from_str("invalid_dt"),
    )
    assert isinstance(witness.infer_dtype_result(DTypeTransferContext("n0", (DType.float32,), {})), Ok)
    assert isinstance(witness.infer_dtype_result(DTypeTransferContext("n0", (DType.float32,), {"bad": True})), Err)

    reg_a = ShapeInferenceRuleRegistry.empty().with_rule("Op1", lambda _c: (1,))
    assert infer_op_output_dtype("Op1", [DType.int16], registry=reg_a) == DType.int16
    reg_a2 = reg_a.with_rule("Op1", lambda _c: (2,))
    assert infer_op_output_shape("Op1", [(4,)], registry=reg_a2) == (2,)
    reg_b = reg_a2.with_rule("Op1", lambda _c: (3,), dtype_fn=lambda _c: DType.bool).extend(witness)
    assert infer_op_output_dtype("Op1", [DType.int16], registry=reg_b) == DType.bool
    assert infer_op_output_dtype("MyTypedOp", [DType.int16], registry=reg_b) == DType.float64

    combined = SHAPE_RULE_REGISTRY_MONOID.combine(DEFAULT_SHAPE_RULE_REGISTRY, reg_b)
    assert "ConvGeneralDilated" in combined and "ConvGeneralDilated" in DTYPE_TRANSFER_REGISTRY
    assert combined.lookup_dtype("Op1") is not None


def test_attention_gated_activation_and_rope_shape_rules() -> None:
    """Verify shape rules and error branches for attention, GeGLU/SwiGLU, and 1-/3-input RoPE."""
    assert infer_op_output_shape("GroupedQueryAttention", []) is None
    assert infer_op_output_shape("GroupedQueryAttention", [None, (2, 2, 8, 64), (2, 2, 8, 64)]) is None
    assert infer_op_output_shape("GroupedQueryAttention", [(2, 8, 16, 64), None, None]) == (2, 8, 16, 64)
    assert infer_op_output_shape(
        "GroupedQueryAttention",
        [(2, 8, 16, 64), (2, 2, 16, 64), (2, 2, 16, 32)],
        {"num_heads": 8, "num_kv_heads": 2},
    ) == (2, 8, 16, 32)
    assert infer_op_output_shape("MultiHeadAttention", [(64,), (64,), (64,)]) == (64,)
    with pytest.raises(ShapeMismatchError, match="num_heads"):
        infer_op_output_shape(
            "GroupedQueryAttention",
            [(2, 8, 16, 64), (2, 3, 16, 64), (2, 3, 16, 64)],
            {"num_heads": 8, "num_kv_heads": 3},
        )
    with pytest.raises(ShapeMismatchError, match="rank mismatch"):
        infer_op_output_shape("MultiHeadAttention", [(2, 8, 16, 64), (8, 16, 64), (2, 8, 16, 64)])
    with pytest.raises(ShapeMismatchError, match="head_dim mismatch"):
        infer_op_output_shape("MultiHeadAttention", [(2, 8, 16, 64), (2, 8, 16, 32), (2, 8, 16, 64)])

    assert infer_op_output_shape("Silu", [(2, 16, 128)]) == (2, 16, 128)
    assert infer_op_output_shape("GeGLU", []) is None
    assert infer_op_output_shape("GeGLU", [(2, 16, 256)], {"dim": -1}) == (2, 16, 128)
    assert infer_op_output_shape("GeGLU", [(2, 16, 128), (1, 16, 128)]) == (2, 16, 128)
    sym_geglu = infer_op_output_shape("SwiGLU", [(2, SymInt("D"))], {"dim": "fallback"})
    assert sym_geglu is not None and len(sym_geglu) == 2
    with pytest.raises(ShapeMismatchError, match="rank >= 1"):
        infer_op_output_shape("GeGLU", [()])
    with pytest.raises(ShapeMismatchError, match="must be even"):
        infer_op_output_shape("GeGLU", [(2, 15)])
    with pytest.raises(ValueError, match="out of bounds"):
        infer_op_output_shape("GeGLU", [(2, 16)], {"dim": 5})

    assert infer_op_output_shape("RoPE", []) is None
    assert infer_op_output_shape("RoPE", [(2, 16, 8, 64)], {"theta": 10000.0}) == (2, 16, 8, 64)
    assert infer_op_output_shape("RoPE", [(2, 16, 8, 64)], {"head_dim": 32}) == (2, 16, 8, 64)
    assert infer_op_output_shape("RoPE", [(2, SymInt("D"))], {"head_dim": 32}) == (2, SymInt("D"))
    assert infer_op_output_shape("RoPE", [(2, SymInt("D"))]) == (2, SymInt("D"))
    assert infer_op_output_shape("RoPE", [(2, 16, 8, 64), (1, 16, 1, 64), (1, 16, 1, 64)]) == (2, 16, 8, 64)
    assert infer_op_output_shape("RoPE", [(2, 16, 8, 64), None, None]) == (2, 16, 8, 64)
    with pytest.raises(ShapeMismatchError, match="1 input .* or 3 inputs"):
        infer_op_output_shape("RoPE", [(2, 64), (2, 64)])
    with pytest.raises(ShapeMismatchError, match="rank >= 1"):
        infer_op_output_shape("RoPE", [()])
    with pytest.raises(ShapeMismatchError, match="positive even"):
        infer_op_output_shape("RoPE", [(2, 64)], {"head_dim": 31})
    with pytest.raises(ShapeMismatchError, match="exceeds target"):
        infer_op_output_shape("RoPE", [(2, 32)], {"head_dim": 64})
    with pytest.raises(ShapeMismatchError, match="must be even"):
        infer_op_output_shape("RoPE", [(2, 33)])
    with pytest.raises(ShapeMismatchError, match="Incompatible dimensions"):
        infer_op_output_shape("RoPE", [(2, 16, 64), (1, 16, 64), (1, 15, 64)])


def test_conv_general_dilated_nchw_nhwc_layouts() -> None:
    """Verify ConvGeneralDilated shape inference across NCHW, NHWC, tuples, dicts, groups, and symbolic dims."""
    assert infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8)]) is None
    assert infer_op_output_shape(
        "ConvGeneralDilated",
        [(2, 3, 32, 32), (16, 3, 3, 3)],
        {"window_strides": [2, 2], "padding": "SAME"},
    ) == (2, 16, 16, 16)
    assert infer_op_output_shape(
        "ConvGeneralDilated",
        [(2, 32, 32, 3), (3, 3, 3, 16)],
        {"dimension_numbers": ("NHWC", "HWIO", "NHWC"), "window_strides": [2, 2], "padding": "VALID"},
    ) == (2, 15, 15, 16)
    assert infer_op_output_shape(
        "ConvGeneralDilated",
        [(2, 28, 28, 4), (8, 3, 3, 2)],
        {
            "dimension_numbers": ("NHWC", "OHWI", "NHWC"),
            "padding": [(2, 2), (2, 2)],
            "rhs_dilation": [2, 2],
            "feature_group_count": 2,
        },
    ) == (2, 28, 28, 8)
    assert infer_op_output_shape(
        "ConvGeneralDilated",
        [(4, 16, 16, 3), (3, 3, 3, 12)],
        {"dimension_numbers": ((0, 3, 1, 2), (3, 2, 0, 1), (0, 3, 1, 2)), "window_strides": 1, "padding": None},
    ) == (4, 14, 14, 12)
    assert infer_op_output_shape(
        "ConvGeneralDilated",
        [(4, 3, 10, 10), (8, 3, 3, 3)],
        {
            "dimension_numbers": {"lhs_spec": "NCHW", "rhs_spec": "OIHW", "out_spec": "NHWC"},
            "batch_group_count": 2,
        },
    ) == (2, 8, 8, 8)
    assert infer_op_output_shape(
        "ConvGeneralDilated",
        [(2, 16, 16, 3), (3, 3, 3, 8)],
        {
            "dimension_numbers": {
                "input_batch_dimension": 0,
                "input_feature_dimension": 3,
                "input_spatial_dimensions": [1, 2],
                "kernel_input_feature_dimension": 2,
                "kernel_output_feature_dimension": 3,
                "kernel_spatial_dimensions": [0, 1],
                "output_batch_dimension": 0,
                "output_feature_dimension": 3,
                "output_spatial_dimensions": [1, 2],
            },
            "padding": "SAME_UPPER",
        },
    ) == (2, 16, 16, 8)
    sym_conv = infer_op_output_shape(
        "ConvGeneralDilated",
        [(SymInt("B"), 3, SymInt("H"), 0), (6, 3, SymInt("KH"), 1)],
        {
            "lhs_dilation": [2, 1],
            "rhs_dilation": [2, 1],
            "window_strides": [2, 1],
            "padding": "SAME",
            "batch_group_count": 2,
        },
    )
    assert sym_conv is not None and sym_conv[1] == 6 and sym_conv[3] == 0
    sym_same = infer_op_output_shape(
        "ConvGeneralDilated",
        [(2, 3, SymInt("H"), SymInt("W")), (4, 3, 3, 3)],
        {"padding": "SAME", "window_strides": [1, 2]},
    )
    assert sym_same is not None and len(sym_same) == 4
    sym_valid_s1 = infer_op_output_shape(
        "ConvGeneralDilated",
        [(2, 3, SymInt("H")), (4, 3, SymInt("K"))],
        {"padding": "VALID", "window_strides": [1]},
    )
    assert sym_valid_s1 is not None and len(sym_valid_s1) == 3


def test_conv_general_dilated_error_branches() -> None:
    """Verify ConvGeneralDilated validation error branches for layouts, groups, padding, and dilations."""
    with pytest.raises(ShapeMismatchError, match="rank >= 3"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3), (2, 3)])
    with pytest.raises(ValueError, match="Invalid convolution layout spec"):
        infer_op_output_shape(
            "ConvGeneralDilated",
            [(2, 3, 8, 8), (4, 3, 3, 3)],
            {"dimension_numbers": ("BAD", "OIHW", "NCHW")},
        )
    with pytest.raises(ValueError, match="Invalid convolution dimension spec"):
        infer_op_output_shape(
            "ConvGeneralDilated",
            [(2, 3, 8, 8), (4, 3, 3, 3)],
            {"dimension_numbers": ((0, 1, 2, 2), (0, 1, 2, 3), (0, 1, 2, 3))},
        )
    with pytest.raises(ValueError, match="Invalid convolution dimension spec"):
        infer_op_output_shape(
            "ConvGeneralDilated",
            [(2, 3, 8, 8), (4, 3, 3, 3)],
            {"dimension_numbers": (123, (0, 1, 2, 3), (0, 1, 2, 3))},
        )
    with pytest.raises(ValueError, match="Incomplete StableHLO"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"dimension_numbers": {"only": 1}})
    with pytest.raises(ValueError, match="Unsupported ConvGeneralDilated dimension_numbers"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"dimension_numbers": 42})
    with pytest.raises(ValueError, match="positive ints"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"feature_group_count": 0})
    with pytest.raises(ValueError, match="At most one"):
        infer_op_output_shape(
            "ConvGeneralDilated",
            [(4, 4, 8, 8), (4, 2, 3, 3)],
            {"feature_group_count": 2, "batch_group_count": 2},
        )
    with pytest.raises(ShapeMismatchError, match="input channels"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 5, 8, 8), (4, 3, 3, 3)])
    with pytest.raises(ShapeMismatchError, match="output channels"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 4, 8, 8), (3, 2, 3, 3)], {"feature_group_count": 2})
    with pytest.raises(ShapeMismatchError, match="batch size"):
        infer_op_output_shape("ConvGeneralDilated", [(3, 4, 8, 8), (4, 4, 3, 3)], {"batch_group_count": 2})
    with pytest.raises(ShapeMismatchError, match="window_strides length"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"window_strides": [1]})
    with pytest.raises(ValueError, match="only integers"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"window_strides": [True, 1]})
    with pytest.raises(ValueError, match="Invalid window_strides"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"window_strides": "bad"})
    with pytest.raises(ValueError, match="Unsupported padding mode"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"padding": "CAUSAL_BAD"})
    with pytest.raises(ShapeMismatchError, match="Explicit padding length"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"padding": [(1, 1)]})
    with pytest.raises(ValueError, match="Invalid padding pair"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"padding": [(1,), (1, 1)]})
    with pytest.raises(ValueError, match="Invalid padding attribute"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"padding": 123})
    with pytest.raises(ValueError, match="stride and dilations must be positive"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 3, 3)], {"window_strides": [0, 1]})
    with pytest.raises(ValueError, match="Window dimension must be positive"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 8, 8), (4, 3, 0, 3)])
    with pytest.raises(ShapeMismatchError, match="exceeds padded dimension"):
        infer_op_output_shape("ConvGeneralDilated", [(2, 3, 2, 2), (4, 3, 5, 5)], {"padding": "VALID"})


@seal_hypothesis_test
@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    dims=st.tuples(
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=4),
        st.integers(min_value=1, max_value=6),
        st.integers(min_value=5, max_value=20),
        st.integers(min_value=5, max_value=20),
    ),
    kernel=st.tuples(st.integers(min_value=1, max_value=4), st.integers(min_value=1, max_value=4)),
    strides=st.tuples(st.integers(min_value=1, max_value=3), st.integers(min_value=1, max_value=3)),
    pad=st.sampled_from(["VALID", "SAME"]),
)
def test_property_conv_nchw_nhwc_isomorphism(
    dims: tuple[int, int, int, int, int],
    kernel: tuple[int, int],
    strides: tuple[int, int],
    pad: str,
) -> None:
    """Property test: NCHW/OIHW and NHWC/HWIO ConvGeneralDilated infer isomorphic spatial output shapes.

    Args:
        dims (tuple[int, int, int, int, int]): ``(batch, c_in, c_out, h, w)`` dimensions.
        kernel (tuple[int, int]): ``(kh, kw)`` kernel spatial extents.
        strides (tuple[int, int]): ``(sh, sw)`` spatial strides.
        pad (str): Padding mode ('VALID' or 'SAME').
    """
    batch, c_in, c_out, h, w = dims
    kh, kw = kernel
    sh, sw = strides
    nchw_out = infer_op_output_shape(
        "ConvGeneralDilated",
        [(batch, c_in, h, w), (c_out, c_in, kh, kw)],
        {"dimension_numbers": ("NCHW", "OIHW", "NCHW"), "window_strides": [sh, sw], "padding": pad},
    )
    nhwc_out = infer_op_output_shape(
        "ConvGeneralDilated",
        [(batch, h, w, c_in), (kh, kw, c_in, c_out)],
        {"dimension_numbers": ("NHWC", "HWIO", "NHWC"), "window_strides": [sh, sw], "padding": pad},
    )
    assert nchw_out is not None and nhwc_out is not None
    assert (nchw_out[0], nchw_out[2], nchw_out[3], nchw_out[1]) == nhwc_out


def test_reduce_window_dot_general_take_along_axis_and_broadcast() -> None:
    """Verify ReduceWindow, DotGeneral, TakeAlongAxis, BroadcastInDim, and FullLike shape rules."""
    assert infer_op_output_shape("ReduceWindow", []) is None
    assert infer_op_output_shape("ReduceWindow", [(2, 8, 8, 3)], {}) is None
    assert infer_op_output_shape(
        "ReduceWindow",
        [(2, 8, 8, 3)],
        {"window_dimensions": [1, 2, 2, 1], "window_strides": [1, 2, 2, 1], "padding": "VALID"},
    ) == (2, 4, 4, 3)

    assert infer_op_output_shape("DotGeneral", [(2, 4)]) is None
    assert infer_op_output_shape("DotGeneral", [(2, 3, 4), (2, 4, 5)], {}) == (2, 3, 5)
    assert infer_op_output_shape(
        "DotGeneral",
        [(2, 3, 4, 5), (2, 6, 5, 4)],
        {"dimension_numbers": (((2, 3), (3, 2)), ((0,), (0,)))},
    ) == (2, 3, 6)
    assert infer_op_output_shape(
        "DotGeneral",
        [(3, 4), (4, 5)],
        {"dot_dimension_numbers": {"lhs_contracting_dimensions": [1], "rhs_contracting_dimensions": [0]}},
    ) == (3, 5)
    with pytest.raises(ValueError, match="Unsupported DotGeneral"):
        infer_op_output_shape("DotGeneral", [(3, 4), (4, 5)], {"dimension_numbers": "bad"})
    with pytest.raises(ValueError, match="Invalid DotGeneral"):
        infer_op_output_shape("DotGeneral", [(3, 4), (4, 5)], {"dimension_numbers": ((("x",), (0,)), ((), ()))})
    with pytest.raises(ValueError, match="Duplicate axes"):
        infer_op_output_shape("DotGeneral", [(4, 4), (4, 4)], {"dimension_numbers": (((0, 0), (0, 1)), ((), ()))})
    with pytest.raises(ShapeMismatchError, match="mismatched contracting"):
        infer_op_output_shape("DotGeneral", [(3, 4), (4, 5)], {"dimension_numbers": (((0, 1), (0,)), ((), ()))})
    with pytest.raises(ValueError, match="disjoint"):
        infer_op_output_shape("DotGeneral", [(4, 4), (4, 4)], {"dimension_numbers": (((0,), (0,)), ((0,), (0,)))})
    with pytest.raises(ShapeMismatchError, match="batch dimension mismatch"):
        infer_op_output_shape("DotGeneral", [(2, 3, 4), (5, 4, 6)], {"dimension_numbers": (((2,), (1,)), ((0,), (0,)))})
    with pytest.raises(ShapeMismatchError, match="contracting dimension mismatch"):
        infer_op_output_shape("DotGeneral", [(2, 3, 4), (2, 7, 6)], {"dimension_numbers": (((2,), (1,)), ((0,), (0,)))})

    assert infer_op_output_shape("TakeAlongAxis", [(2, 4)]) is None
    assert infer_op_output_shape("TakeAlongAxis", [(2, 4, 8), (2, 4, 1)], {"axis": -1}) == (2, 4, 1)
    assert infer_op_output_shape("TakeAlongAxis", [(2, 1, 8), (1, 4, 3)], {"axis": 2}) == (2, 4, 3)
    assert infer_op_output_shape("TakeAlongAxis", [(2, 4), (5,)], {"axis": None}) == (5,)
    with pytest.raises(ShapeMismatchError, match="1D indices"):
        infer_op_output_shape("TakeAlongAxis", [(2, 4), (2, 2)], {"axis": None})
    with pytest.raises(TypeError, match="Invalid TakeAlongAxis axis"):
        infer_op_output_shape("TakeAlongAxis", [(2, 4), (2, 1)], {"axis": True})
    with pytest.raises(ShapeMismatchError, match="rank mismatch"):
        infer_op_output_shape("TakeAlongAxis", [(2, 4, 8), (2, 4)], {"axis": 1})

    assert infer_op_output_shape("BroadcastInDim", []) is None
    assert infer_op_output_shape("BroadcastInDim", [(4,)], {}) is None
    assert infer_op_output_shape(
        "BroadcastInDim",
        [(1, 8)],
        {"shape": [2, 4, 8, True], "broadcast_dimensions": [0, 2]},
    ) == (2, 4, 8, "True")
    with pytest.raises(ShapeMismatchError, match="broadcast_dimensions length"):
        infer_op_output_shape("BroadcastInDim", [(4, 8)], {"shape": [2, 4, 8], "broadcast_dimensions": [1]})
    with pytest.raises(ShapeMismatchError, match="invalid target axis"):
        infer_op_output_shape("BroadcastInDim", [(4,)], {"shape": [2, 4], "broadcast_dimensions": [5]})
    assert isinstance(infer_op_output_shape_result("FullLike", [(3, 5)]), Ok)
    assert infer_op_output_shape("FullLike", []) is None


def test_propagate_shapes_and_constants_dtype_propagation() -> None:
    """Verify propagate_shapes_and_constants dtype resolution across ports, input_specs, and initializers."""
    prop_graph = LogicalGraph(
        name="DTypeProp",
        inputs=["ext_x"],
        input_specs={"ext_x": TensorSpec(shape=TensorShape((2, 8)), dtype=DType.float16)},
        initializers={
            "init_floats": [1.0, 2.0],
            "init_non_const": {"bad": 1},
        },
        nodes={
            "in_node": LogicalNode(id="in_node", op_type="Input"),
            "ext_x": LogicalNode(id="ext_x", op_type="Input"),
            "multi_typed": LogicalNode(
                id="multi_typed",
                op_type="RMSNormBackward",
                domain="ml.switcheroo.custom",
                inputs=["ext_x", "init_floats", "init_floats"],
                outputs=["gx", "gw"],
                output_specs=[
                    TensorSpec(shape=TensorShape((2, 8)), dtype=DType.float16),
                    TensorSpec(shape=TensorShape((8,)), dtype=DType.float32),
                ],
                dtype=DType.float16,
            ),
            "multi_fallback": LogicalNode(
                id="multi_fallback",
                op_type="RMSNormBackward",
                domain="ml.switcheroo.custom",
                inputs=["ext_x", "ext_x", "ext_x"],
                outputs=["gx2", "gw2"],
                dtype=DType.bfloat16,
            ),
            "use_idx_spec": LogicalNode(
                id="use_idx_spec",
                op_type="Silu",
                domain="ml.switcheroo.custom",
                inputs=["multi_typed:1"],
            ),
            "use_idx_fb": LogicalNode(
                id="use_idx_fb",
                op_type="Silu",
                domain="ml.switcheroo.custom",
                inputs=["multi_fallback:0"],
            ),
            "use_named_spec": LogicalNode(
                id="use_named_spec",
                op_type="Silu",
                domain="ml.switcheroo.custom",
                inputs=["gw"],
            ),
            "use_named_fb": LogicalNode(
                id="use_named_fb",
                op_type="Silu",
                domain="ml.switcheroo.custom",
                inputs=["gx2"],
            ),
            "use_ext_input": LogicalNode(
                id="use_ext_input",
                op_type="Silu",
                domain="ml.switcheroo.custom",
                inputs=["unlisted_in"],
            ),
            "use_init_floats": LogicalNode(
                id="use_init_floats",
                op_type="Silu",
                domain="ml.switcheroo.custom",
                inputs=["init_floats"],
            ),
            "use_init_non_const": LogicalNode(
                id="use_init_non_const",
                op_type="FullLike",
                domain="ml.switcheroo.custom",
                inputs=["init_non_const"],
                attributes={"dtype": "int32"},
            ),
        },
        outputs=["use_idx_spec"],
    )
    prop_graph.input_specs["unlisted_in"] = TensorSpec(shape=TensorShape((2, 8)), dtype=DType.float64)
    evaluated = propagate_shapes_and_constants(prop_graph)
    assert evaluated.nodes["ext_x"].dtype == DType.float16
    assert evaluated.nodes["in_node"].dtype is None
    assert evaluated.nodes["use_idx_spec"].dtype == DType.float32
    assert evaluated.nodes["use_idx_fb"].dtype == DType.bfloat16
    assert evaluated.nodes["use_named_spec"].dtype == DType.float32
    assert evaluated.nodes["use_named_fb"].dtype == DType.bfloat16
    assert evaluated.nodes["use_ext_input"].dtype == DType.float64
    assert evaluated.nodes["use_init_floats"].dtype == DType.float32
    assert evaluated.nodes["use_init_non_const"].dtype == DType.int32


def test_resolve_canonical_op_domain_exhaustiveness() -> None:
    """Verify resolve_canonical_op_domain across all 9 CanonicalOpFamily variants, aliases, and errors."""
    for fam in CanonicalOpFamily:
        dom = canonical_family_domain(fam)
        assert len(dom) > 0

    expected_cases = (
        ("Input", "ai.onnx", "Input"),
        ("Output", "ai.onnx", "Output"),
        ("ai.onnx::Input", "ai.onnx", "Input"),
        ("Add", "ai.onnx", "Add"),
        ("onnx::MatMul", "ai.onnx", "MatMul"),
        ("GroupedQueryAttention", "ml.switcheroo.custom", "GroupedQueryAttention"),
        ("SiLU", "ml.switcheroo.custom", "Silu"),
        ("Rope", "ml.switcheroo.custom", "RoPE"),
        ("RmsNorm", "ml.switcheroo.custom", "RMSNorm"),
        ("Gelu", "ai.onnx", "Gelu"),
        ("gelu", "ml.switcheroo.custom", "GELU"),
        ("SwiGLU", "ai.onnx", "SwiGLU"),
        ("GeGLU", "ai.onnx", "GeGLU"),
        ("swiglu", "ml.switcheroo.custom", "SwiGLU"),
        ("geglu", "ml.switcheroo.custom", "GeGLU"),
        ("conv_general_dilated", "ml.switcheroo.custom", "ConvGeneralDilated"),
        ("ml.switcheroo.custom::FullLike", "ml.switcheroo.custom", "FullLike"),
        ("Assign", "ml.switcheroo.state", "Assign"),
        ("state::ApplyAdam", "ml.switcheroo.state", "ApplyAdam"),
        ("AssertAllFinite", "chex", "AssertAllFinite"),
        ("assert_tree_all_finite", "chex", "AssertAllFinite"),
        ("ml.switcheroo.chex::AssertShape", "chex", "AssertShape"),
        ("AdamUpdate", "optax", "AdamUpdate"),
        ("sgd_update", "optax", "SgdUpdate"),
        ("optax::SgdUpdate", "optax", "SgdUpdate"),
        ("all_reduce", "collective", "collective.all_reduce"),
        ("collective::all_gather", "collective", "collective.all_gather"),
        ("block_quantize", "quantization", "quantization.block_quantize"),
        ("quantization::dequantize_grouped_int4", "quantization", "quantization.dequantize_grouped_int4"),
        ("ZeroTangent", "ml.switcheroo.ad", "ZeroTangent"),
        ("ad::NoTangent", "ml.switcheroo.ad", "NoTangent"),
    )
    for query, exp_dom, exp_op in expected_cases:
        res = resolve_canonical_op_domain(query)
        assert isinstance(res, Ok), f"Expected Ok for {query}, got {res}"
        assert res.value == (exp_dom, exp_op)

    for bad_query in ("", "   ", "::Add", "ai.onnx::", "unknown_dom::Add", "chex::MatMul", "BogusHallucinatedOp"):
        bad_res = resolve_canonical_op_domain(bad_query)
        assert isinstance(bad_res, Err)
        assert isinstance(bad_res.error, IdentifierParseError)


def test_eager_micro_graph_fastpaths_and_parity() -> None:
    """Verify 0/1-node prove_acyclic_sorted, zero-thaw upgrade_to_schema_valid, and validate_graph_applicative."""
    empty_res = prove_acyclic_sorted(LogicalGraph(name="EmptyStep"))
    assert isinstance(empty_res, Ok) and empty_res.value.ordered_node_ids == ()

    eager_g = LogicalGraph(
        name="EagerStep",
        inputs=["q", "k", "v"],
        initializers={"mask": [1, 1]},
        nodes={
            "op_0": LogicalNode(
                id="op_0",
                op_type="GroupedQueryAttention",
                domain="ml.switcheroo.custom",
                inputs=["q", "k", "v", "mask"],
                outputs=["attn_out"],
                shape_metadata=(2, 8, 16, 64),
                attributes={"num_heads": 8, "num_kv_heads": 2, "scale": None},
            )
        },
        outputs=["attn_out", "op_0:0"],
    )
    acyclic_ok = prove_acyclic_sorted(eager_g)
    assert isinstance(acyclic_ok, Ok)
    upgraded = upgrade_to_schema_valid(acyclic_ok.value, validator=Validator(strict=True))
    assert isinstance(upgraded, Valid)
    proven_both: ProvenGraph[AcyclicAndSchemaPhase] = upgraded.value
    assert proven_both.ordered_node_ids == (NodeId("op_0"),)

    assert isinstance(Validator(strict=True).validate_graph_applicative(eager_g), Valid)
    assert isinstance(Validator().validate_graph_applicative(eager_g, populate_defaults=True), Valid)

    for loop_inp in ("op_0", "y", "op_0:0"):
        loop_node = LogicalNode(
            id="op_0",
            op_type="Silu",
            domain="ml.switcheroo.custom",
            inputs=[loop_inp],
            outputs=["y"],
        )
        loop_g = LogicalGraph(name="EagerStep", nodes={"op_0": loop_node}, outputs=["y"])
        assert isinstance(prove_acyclic_sorted(loop_g), Err)
        assert isinstance(Validator().validate_graph_applicative(loop_g), Invalid)

    ext_node = LogicalNode(
        id="op_0",
        op_type="Silu",
        domain="ml.switcheroo.custom",
        inputs=["other:0"],
        outputs=["y"],
    )
    ext_colon_g = LogicalGraph(name="EagerStep", nodes={"op_0": ext_node}, outputs=["y"])
    ext_acyclic = prove_acyclic_sorted(ext_colon_g)
    assert isinstance(ext_acyclic, Ok)
    assert isinstance(upgrade_to_schema_valid(ext_acyclic.value), Invalid)
    assert isinstance(Validator().validate_graph_applicative(ext_colon_g), Invalid)


def test_eager_frozen_fastpath_diagnostics_and_exclusions() -> None:
    """Verify frozen fast-path error branches and eligibility exclusions."""
    bad_g = LogicalGraph(
        name="EagerStep",
        inputs=["x", "s", "b"],
        nodes={
            "wrong_key": LogicalNode(
                id="wrong_key",
                op_type="GroupNorm",
                domain="ml.switcheroo.custom",
                inputs=["x", "s", "b"],
                outputs=["y"],
                attributes={"epsilon": "not_float", "bogus_attr": 1},
            )
        },
        outputs=["missing_out"],
    )
    bad_g.nodes["wrong_key"].id = "actual_id"
    assert len(Validator(strict=True).validate_graph(bad_g)) >= 6
    bad_frozen = freeze_graph(bad_g)
    assert len(validate_single_node_frozen_fast(Validator(strict=True), bad_frozen)) >= 6
    assert len(validate_single_node_frozen_fast(Validator(), bad_frozen)) >= 5
    _ = (FrozenLogicalGraph, FrozenLogicalNode, DialectDomain("ai.onnx"))

    for op_t, dom, inps, should_err in (
        ("Input", "ai.onnx", [], False),
        ("Concat", "ai.onnx", ["a", "b", "c"], False),
        ("Gemm", "ai.onnx", ["a"], True),
        ("ReadVariable", "ml.switcheroo.state", ["unexpected"], False),
        ("GroupedQueryAttention", "ml.switcheroo.custom", ["q", "k"], True),
        ("Silu", "ml.switcheroo.custom", ["a", "b"], True),
        ("UnknownCustomWarn", "ml.switcheroo.custom", ["a"], False),
        ("UnknownStateErr", "ml.switcheroo.state", ["a"], True),
        ("UnknownDomOp", "totally.unknown.domain", ["a"], True),
        ("CustomPassOp", "ai.custom", ["a"], False),
    ):
        extra_attrs: dict[str, int | str] = {}
        if op_t == "ReadVariable":
            extra_attrs = {"variable_name": "v"}
        elif op_t == "Concat":
            extra_attrs = {"axis": 0}
        g_case = LogicalGraph(
            name="EagerStep",
            inputs=["a", "b", "c", "q", "k", "unexpected"],
            nodes={
                "n0": LogicalNode(
                    id="n0",
                    op_type=op_t,
                    domain=dom,
                    inputs=inps,
                    attributes=extra_attrs,
                )
            },
        )
        f_errs = [
            e
            for e in validate_single_node_frozen_fast(Validator(), freeze_graph(g_case))
            if e.level == ValidationLevel.ERROR
        ]
        assert bool(f_errs) is should_err

    custom_reg_val = Validator(registry={"CustomDomOp": OpSchema("CustomDomOp", "my.dom", 1, {}, ["x"], ["y"])})
    fg_custom_dom = freeze_graph(
        LogicalGraph(
            name="EagerStep",
            inputs=["x"],
            nodes={"n0": LogicalNode(id="n0", op_type="CustomDomOp", domain="my.dom", inputs=["x"])},
        )
    )
    assert validate_single_node_frozen_fast(custom_reg_val, fg_custom_dom) == []

    mesh = LogicalMesh(shape={"dp": 2})
    g_mesh = LogicalGraph(name="M", mesh=mesh, nodes={"n0": LogicalNode(id="n0", op_type="Relu")})
    assert not can_use_single_node_logical_fastpath(g_mesh, False)
    assert not can_use_single_node_frozen_fastpath(freeze_graph(g_mesh), False)

    g_multi = LogicalGraph(name="Multi", nodes={"n0": LogicalNode(id="n0", op_type="Split", outputs=["a", "b"])})
    assert not can_use_single_node_logical_fastpath(g_multi, False)
    assert not can_use_single_node_frozen_fastpath(freeze_graph(g_multi), False)

    g_mlir = LogicalGraph(name="Mlir", nodes={"n0": LogicalNode(id="n0", op_type="addi", domain="mlir.arith")})
    assert not can_use_single_node_logical_fastpath(g_mlir, False)
    assert not can_use_single_node_frozen_fastpath(freeze_graph(g_mlir), False)

    g_qop = LogicalGraph(
        name="QuantOp",
        nodes={"n0": LogicalNode(id="n0", op_type="block_quantize", domain="ml.switcheroo.custom")},
    )
    assert not can_use_single_node_logical_fastpath(g_qop, False)
    assert not can_use_single_node_frozen_fastpath(freeze_graph(g_qop), False)

    g_pipe = LogicalGraph(
        name="Pipe",
        nodes={"n0": LogicalNode(id="n0", op_type="Relu", attributes={"pipeline_stage": 0})},
    )
    assert not can_use_single_node_logical_fastpath(g_pipe, False)
    assert not can_use_single_node_frozen_fastpath(freeze_graph(g_pipe), False)
    assert isinstance(upgrade_to_schema_valid(Ok(ProvenGraph.mint(g_pipe)).value), Valid)


def test_grounding_validator_zero_hallucination_across_all_v010_catalogs() -> None:
    """Audit every catalog entry in custom_ops, state_ops, chex_ops, and optax_ops against ../ml-ecosystem-snapshots."""
    eco_dir = Path("../ml-ecosystem-snapshots")
    snap_target = str(eco_dir) if eco_dir.is_dir() else None
    gv = GroundingValidator(snapshots_dir=snap_target, use_default_if_none=True)
    if not gv.grounded_symbols:
        gv = GroundingValidator(snapshot_manifest={"target": "ml-switcheroo-ir", "categories": {}})

    nodes: dict[str, LogicalNode] = {}
    idx = 0
    for reg in (
        CUSTOM_OPS_REGISTRY,
        STATE_OPS_REGISTRY,
        CHEX_REGISTRY,
        OPTAX_REGISTRY,
        COLLECTIVE_OPS_REGISTRY,
        QUANTIZATION_OPS_REGISTRY,
    ):
        for op_name, schema in reg.items():
            nid = f"n_{idx}"
            idx += 1
            sample_attrs = {ak: av.default for ak, av in schema.attributes.items() if av.default is not None}
            nodes[nid] = LogicalNode(
                id=nid,
                op_type=op_name,
                domain=schema.domain,
                attributes=sample_attrs,
            )
    nodes["chex_alias"] = LogicalNode(id="chex_alias", op_type="AssertAllFinite", domain="ml.switcheroo.chex")
    nodes["rope_param"] = LogicalNode(
        id="rope_param",
        op_type="RoPE",
        domain="ml.switcheroo.custom",
        attributes={"head_dim": 64, "theta": 10000.0, "traditional": False, "offset": 0},
    )

    catalog_graph = LogicalGraph(name="AllV010CatalogOps", nodes=nodes)
    report = gv.audit_graph(catalog_graph)
    assert report.is_grounded is True, f"Ungrounded diagnostics: {report.diagnostics}"
    assert report.ungrounded_count == 0
    assert report.hallucination_score == 0.0

    if eco_dir.is_dir():
        assert isinstance(prove_grounded(catalog_graph, snapshots_path=str(eco_dir)), Valid)

    bad_gqa = LogicalNode(
        id="bad_gqa",
        op_type="GroupedQueryAttention",
        domain="ml.switcheroo.custom",
        attributes={"num_headz": 8},
    )
    gqa_errs = gv.validate_grounding(bad_gqa)
    assert len(gqa_errs) == 1
    assert gqa_errs[0].suggested_fix == "num_heads"

    gv_ir_target = GroundingValidator(snapshot_manifest={"target": "ml-switcheroo-ir", "operations": []})
    assert "ml.switcheroo.custom.GroupedQueryAttention" in gv_ir_target.grounded_symbols
    assert "chex.AssertAllFinite" in gv_ir_target.grounded_symbols
    assert "ml.switcheroo.state.ApplyAdam" in gv_ir_target.grounded_symbols


def test_verify_grounding_script_cache_fallback_and_helpers(tmp_path: Path) -> None:
    """Exercise verify_grounding.py ecosystem cache fallback, RoPE attrs, and PascalCase chex mapping.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    from ml_switcheroo_ir.shapes import infer_op_output_dtype, infer_op_output_dtype_result

    assert infer_op_output_dtype("Cast", [DType.float32], {"to": 7}) == DType.int64
    assert infer_op_output_dtype("Cast", [DType.float32], {"to": 999}) == DType.float32
    assert isinstance(infer_op_output_dtype_result("Cast", [DType.float32], {"to": "not_a_dtype"}), Err)
    assert infer_op_output_dtype("Cast", [DType.float32], {"to": "torch.bfloat16"}) == DType.bfloat16

    fake_repo = tmp_path / "ml-ecosystem-snapshots"
    fake_eco = fake_repo / "snapshots"
    fake_eco.mkdir(parents=True)
    fake_cache = tmp_path / "fake_home"
    cache_snaps = fake_cache / ".cache" / "ml_ecosystem_snapshots"
    cache_snaps.mkdir(parents=True)
    (cache_snaps / "chex_v0.1.json").write_text("{}", encoding="utf-8")
    (cache_snaps / "concept_map.json").write_text('{"_parameter_translations": {}}', encoding="utf-8")
    with patch("pathlib.Path.home", return_value=fake_cache):
        assert _glob_snapshots(fake_eco, "chex_*.json") == []
        (fake_repo / "pyproject.toml").write_text("[project]\nname='ml-ecosystem-snapshots'\n", encoding="utf-8")
        assert len(_glob_snapshots(fake_eco, "chex_*.json")) == 1
        assert _resolve_snapshot_file(fake_eco, "concept_map.json").is_file()
        assert not _resolve_snapshot_file(fake_eco, "missing_file.json").is_file()
        assert verify_translation_grounding(fake_eco) == []

    no_cache_home = tmp_path / "empty_home"
    no_cache_home.mkdir()
    with patch("pathlib.Path.home", return_value=no_cache_home):
        assert _glob_snapshots(fake_eco, "chex_*.json") == []
        assert not _resolve_snapshot_file(fake_eco, "concept_map.json").is_file()

    rope_errs = _check_single_attention_op(
        "RoPE",
        CUSTOM_OPS_REGISTRY["RoPE"],
        {"RoPE": {"params": [{"name": "X"}, {"name": "cos"}, {"name": "sin"}, {"name": "dim"}], "kwargs": ["dim"]}},
        "flash_attention.json",
    )
    assert rope_errs == []

    chex_errs = _check_domain_op_against_snapshot(
        "AssertAllFinite",
        CHEX_REGISTRY["AssertAllFinite"],
        "chex",
        "Chex",
        {"chex.assert_tree_all_finite": {"params": [{"name": "tree_like"}]}},
        "chex.json",
    )
    assert chex_errs == []
    attr = OpAttribute(name="preferred_element_type", type=AttributeType.DTYPE, required=False, default=None)
    assert attr.type is AttributeType.DTYPE


def test_packaging_hatch_requirements_and_singular_ci_workflow() -> None:
    """Verify dynamic Hatch version, externalized requirements-*.txt, and singular ci.yml tag wheel release."""
    from ml_switcheroo_ir import __version__

    repo_root = Path(__file__).resolve().parent.parent
    init_text = (repo_root / "src" / "ml_switcheroo_ir" / "__init__.py").read_text(encoding="utf-8")
    assert f'__version__ = "{__version__}"' in init_text

    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert "hatch-requirements-txt" in pyproject_text
    assert 'dynamic = ["version", "dependencies", "optional-dependencies"]' in pyproject_text
    assert 'path = "src/ml_switcheroo_ir/__init__.py"' in pyproject_text
    assert f'version = "{__version__}"' not in pyproject_text
    assert "[project.optional-dependencies]" not in pyproject_text
    assert "[tool.hatch.metadata.hooks.requirements_txt.optional-dependencies]" in pyproject_text
    assert 'dev = ["requirements-dev.txt"]' in pyproject_text
    assert 'test = ["requirements-test.txt"]' in pyproject_text

    import re

    seen_packages: list[str] = []
    for req_file in ("requirements.txt", "requirements-dev.txt", "requirements-test.txt"):
        req_path = repo_root / req_file
        assert req_path.is_file()
        raw_lines = [line.strip() for line in req_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(raw_lines) >= 2
        pkg_lines = [line for line in raw_lines if not line.startswith(("#", "-"))]
        seen_packages.extend(
            re.split(r"[<>=!~@\s\[]", line, maxsplit=1)[0].lower().replace("_", "-") for line in pkg_lines
        )
    assert len(seen_packages) == len(set(seen_packages))
    assert "-r requirements-test.txt" in (repo_root / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()

    workflows_dir = repo_root / ".github" / "workflows"
    workflow_files = sorted(p.name for p in workflows_dir.glob("*.yml")) + sorted(
        p.name for p in workflows_dir.glob("*.yaml")
    )
    assert workflow_files == ["ci.yml"]
    ci_text = (workflows_dir / "ci.yml").read_text(encoding="utf-8")
    assert "- 'v*'" in ci_text
    assert "startsWith(github.ref, 'refs/tags/v')" in ci_text
    assert "softprops/action-gh-release" in ci_text
    assert "*-py3-none-any.whl" in ci_text


def test_snapshot_metadata_and_registry_generator_edge_branches(tmp_path: Path) -> None:
    """Cover short/missing snapshot docstrings, ir_v0.0.6.json lookup, and generate_registry ONNX snapshot overlay.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
    """
    import json
    from unittest.mock import MagicMock

    from ml_switcheroo_ir.compliance import _lookup_snapshot_api_metadata
    from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef
    from scripts.generate_registry import extract_grounded_onnx_catalog
    from scripts.verify_grounding import verify_ir_snapshot_grounding

    fake_engine_cls = MagicMock()
    fake_engine_inst = MagicMock()
    fake_engine_cls.return_value = fake_engine_inst
    fake_engine_mod = MagicMock(GroundingEngine=fake_engine_cls)
    fake_grounding_pkg = MagicMock(engine=fake_engine_mod)
    fake_eco_pkg = MagicMock(grounding=fake_grounding_pkg)

    short_ref = ExtendedGhostRef(
        name="short_fn",
        api_path="pkg.short_fn",
        kind="function",
        params=[],
        docstring="Short docstring.",
    )
    with patch.dict(
        "sys.modules",
        {
            "ml_ecosystem_snapshots": fake_eco_pkg,
            "ml_ecosystem_snapshots.grounding": fake_grounding_pkg,
            "ml_ecosystem_snapshots.grounding.engine": fake_engine_mod,
        },
    ):
        fake_engine_inst.get_symbol.return_value = None
        assert _lookup_snapshot_api_metadata("pkg", "pkg.missing", "missing") == (
            "Unknown",
            "No docstring available.",
        )
        fake_engine_inst.get_symbol.return_value = short_ref
        assert _lookup_snapshot_api_metadata("pkg", "pkg.short_fn", "short_fn") == ("()", "Short docstring.")

    ir_dir = tmp_path / "ir_snaps"
    ir_dir.mkdir()
    (ir_dir / "ir_v0.0.6.json").write_text(
        json.dumps({"categories": {"classes": [], "functions": []}}),
        encoding="utf-8",
    )
    assert verify_ir_snapshot_grounding(ir_dir) == []

    onnx_dir = tmp_path / "onnx_snaps"
    onnx_dir.mkdir()
    (onnx_dir / "onnx_v1.json").write_text(
        json.dumps(
            {
                "categories": {
                    "ops": [
                        {
                            "name": "Add",
                            "domain_metadata": {"domain": "ai.onnx", "upstream_version": 21},
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    merged = extract_grounded_onnx_catalog(onnx_dir)
    assert "Add" in merged


def test_ecosystem_snapshots_v010_onnx_array_api_and_shapes() -> None:
    """Verify ONNX 1.24.0 protobuf defaults, Array API 2025.12 schemas, and ONNX 1.24.0 shape/dtype rules."""
    from ml_switcheroo_ir.schema import ARRAY_API_REGISTRY, ONNX_REGISTRY, STABLEHLO_REGISTRY
    from ml_switcheroo_ir.schema.onnx_registry import _parse_onnx_proto_default
    from ml_switcheroo_ir.validation.core import KNOWN_SYNONYMS

    assert len(ONNX_REGISTRY) == 230
    assert len(STABLEHLO_REGISTRY) == 118
    assert "InferenceSession" not in ONNX_REGISTRY
    assert ONNX_REGISTRY["BatchNormalization"].attributes["epsilon"].default == 1e-05
    assert ONNX_REGISTRY["MeanVarianceNormalization"].attributes["axes"].default == [0, 2, 3]
    assert ONNX_REGISTRY["RNN"].attributes["activations"].default == ["Tanh", "Tanh"]

    assert _parse_onnx_proto_default(42) == 42
    assert _parse_onnx_proto_default("i: -3") == -3
    assert _parse_onnx_proto_default("f: 1e-05") == 1e-05
    assert _parse_onnx_proto_default('s: "SAME_UPPER"') == "SAME_UPPER"
    assert _parse_onnx_proto_default("ints: 0\nints: 2\nints: 3") == [0, 2, 3]
    assert _parse_onnx_proto_default("floats: 0.5\nfloats: 1e-05") == [0.5, 1e-05]
    assert _parse_onnx_proto_default('strings: "Tanh"\nstrings: "Relu"') == ["Tanh", "Relu"]
    assert _parse_onnx_proto_default("raw_literal") == "raw_literal"

    assert ARRAY_API_REGISTRY["mean"].inputs == ["a"]
    assert ARRAY_API_REGISTRY["sum"].inputs == ["a"]
    assert ("axis" in ARRAY_API_REGISTRY["mean"].attributes) and ("keepdims" in ARRAY_API_REGISTRY["mean"].attributes)
    assert KNOWN_SYNONYMS[("jax", "scaled_dot_product_attention")] == "jax.nn.dot_product_attention"

    for unary_op in ("Expm1", "Log1p", "LogCumSumExp", "CumProd", "Celu", "Erf"):
        assert infer_op_output_shape(unary_op, [(4, 8)]) == (4, 8)
        assert infer_op_output_dtype(unary_op, [DType.float16]) == DType.float16

    assert infer_op_output_shape("BitCast", [(2, 4)], {"to": "uint32"}) == (2, 4)
    assert infer_op_output_dtype("BitCast", [DType.float32], {"to": "uint32"}) == DType.uint32
    assert infer_op_output_shape("Attention", [(2, 8, 16, 64), (2, 4, 16, 64), (2, 4, 16, 64)]) == (2, 8, 16, 64)


def test_tier0_types_identity_and_cross_repo_ground_proven_graph() -> None:
    """Verify cross-repo type identity with ml_switcheroo_types and ProvenGraph.as_grounded() interoperability."""
    import ml_switcheroo_types as sw_types
    from ml_ecosystem_snapshots.grounding import ground_proven_graph
    from ml_ecosystem_snapshots.proofs import prove_envelope_valid, upgrade_to_hydrated

    import ml_switcheroo_ir as sw_ir
    from ml_switcheroo_ir import LogicalEdge, LogicalGraph, LogicalNode, Ok, Valid, prove_acyclic_sorted
    from ml_switcheroo_ir.schema import GhostRef, OpSchema

    assert sw_ir.DType is sw_types.DType
    assert sw_ir.TensorShape is sw_types.TensorShape
    assert sw_ir.TensorSpec is sw_types.TensorSpec
    assert GhostRef is sw_types.GhostRef
    assert OpSchema is sw_types.OpSchema
    assert sw_ir.Ok is sw_types.Ok
    assert sw_ir.GroundingReport is sw_types.GroundingReport

    env = sw_types.SnapshotEnvelope(
        target="onnx",
        version="1.24.0",
        categories={
            "operations": [
                sw_types.ExtendedGhostRef(
                    name="Relu",
                    api_path="onnx.Relu",
                    kind="function",
                    params=[sw_types.ExtendedGhostParam(name="X", kind=sw_types.ParameterKind.POSITIONAL_ONLY)],
                )
            ]
        },
    )
    env_ok = prove_envelope_valid(env)
    assert isinstance(env_ok, Valid)
    hyd_ok = upgrade_to_hydrated(env_ok.value)
    assert isinstance(hyd_ok, Valid)

    g = LogicalGraph(
        name="relu_g",
        nodes=[LogicalNode(id="x", op_type="Input"), LogicalNode(id="r", op_type="Relu", domain="ai.onnx")],
        edges=[LogicalEdge(source="x", target="r")],
    )
    pg_ok = prove_acyclic_sorted(g)
    assert isinstance(pg_ok, Ok)
    grounded = pg_ok.value.as_grounded()
    assert grounded.ordered_node_ids == pg_ok.value.ordered_node_ids
    grounded_res = ground_proven_graph(pg_ok.value, hyd_ok.value)
    assert isinstance(grounded_res, Valid)


def test_zero_json_snapshot_catalog_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover all branches in schema/base.py and schema/catalogs.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    import json
    from unittest import mock

    from ml_switcheroo_ir.schema import get_catalog_path
    from ml_switcheroo_ir.schema.base import (
        AttributeType,
        _convert_onnx_snapshot_to_catalog_dict,
        _convert_single_onnx_snapshot_item,
        _extract_named_port_list,
        _map_onnx_snapshot_attr_type,
        _parse_onnx_snapshot_default,
        _parse_repeated_onnx_proto_default,
        _parse_scalar_onnx_proto_default,
        load_bundled_catalog_json,
        load_op_schema_catalog,
    )

    assert _map_onnx_snapshot_attr_type("List[int]") == AttributeType.LIST_INT.value
    assert _map_onnx_snapshot_attr_type("totally_unknown_attr_type") == AttributeType.ANY.value
    assert _parse_repeated_onnx_proto_default("floats: 1.5\nfloats: 2.5") == [1.5, 2.5]
    assert _parse_scalar_onnx_proto_default("[1, 2]") == [1, 2]
    assert _parse_scalar_onnx_proto_default("(1, 2)") == "(1, 2)"
    assert _parse_scalar_onnx_proto_default("object()") == "object()"
    assert _parse_scalar_onnx_proto_default("unclosed(") == "unclosed("
    assert _parse_onnx_snapshot_default(99) == 99
    assert _parse_onnx_snapshot_default("") is None
    assert _extract_named_port_list("not_a_list") == []
    assert (
        _convert_single_onnx_snapshot_item(
            {
                "domain_metadata": {"domain": "", "upstream_version": "non_digit"},
                "attributes": {"a": "not_a_dict", "b": {"type": "int", "default": "i: 3"}},
            }
        )["version"]
        == 1
    )
    assert _convert_single_onnx_snapshot_item({"domain_metadata": "none", "attributes": "none"})["domain"] == "ai.onnx"
    assert _convert_onnx_snapshot_to_catalog_dict({"categories": "bad"}) == {}
    edge_cat = _convert_onnx_snapshot_to_catalog_dict(
        {"categories": {"bad_seq": "str", "ops": ["not_map", {"name": ""}, {"name": "OkOp"}]}}
    )
    assert "OkOp" in edge_cat

    fake_pkg = tmp_path / "fake_eco_pkg"
    (fake_pkg / "snapshots").mkdir(parents=True)
    (fake_pkg / "frameworks").mkdir(parents=True)
    with mock.patch("importlib.resources.files", return_value=fake_pkg):
        assert load_bundled_catalog_json("onnx_ops.json") is None
        assert load_bundled_catalog_json("custom_direct.json") is None
        (fake_pkg / "snapshots" / "custom_direct.json").write_text(
            json.dumps({"ops": [{"name": "DirectBundledOp"}]}),
            encoding="utf-8",
        )
        assert load_bundled_catalog_json("custom_direct.json") is not None
        (fake_pkg / "snapshots" / "onnx_v1.24.0.json").write_text(
            json.dumps(
                {"categories": {"ops": [{"name": "Add", "operands": [{"name": "A"}], "returns": [{"name": "C"}]}]}}
            ),
            encoding="utf-8",
        )
        bundled_proj_onnx = load_bundled_catalog_json("onnx_ops.json")
        assert bundled_proj_onnx is not None and "Add" in bundled_proj_onnx
        with mock.patch("ml_switcheroo_ir.schema.base.find_schema_file", return_value=None):
            loaded_direct = load_op_schema_catalog("custom_direct.json", "ai.custom")
            assert "DirectBundledOp" in loaded_direct

    assert get_catalog_path("concept_map.json").is_file()
    assert get_catalog_path("custom_ops.json").name == "custom_ops.json"
    assert get_catalog_path("stablehlo_ops.json").name in ("stablehlo_ops.json", "stablehlo_exhaustive.json")
    assert not get_catalog_path("nonexistent_ops.json").is_file()
    assert not get_catalog_path("nonexistent.json").is_file()
    (fake_pkg / "frameworks" / "stablehlo_exhaustive.json").write_text("{}", encoding="utf-8")
    (fake_pkg / "snapshots" / "onnxruntime_v1.20.0.json").write_text("{}", encoding="utf-8")
    (fake_pkg / "snapshots" / "onnx_v1.24.0.json").write_text("{}", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr("ml_switcheroo_ir.schema.catalogs.get_effective_snapshot_dir", lambda: str(fake_pkg / "snapshots"))
        assert not get_catalog_path("custom_ops.json").is_file()
        assert get_catalog_path("stablehlo_ops.json").name == "stablehlo_exhaustive.json"
        assert get_catalog_path("onnx_ops.json").name == "onnx_v1.24.0.json"


def test_zero_json_ast_resolver_and_onnx_supplement_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover custom_ops overrides, cli.py/verify_grounding.py AST locators, and supplemented ONNX ops.

    Args:
        tmp_path (Path): Pytest temporary directory fixture.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    import importlib.util
    import json
    from unittest import mock

    from ml_switcheroo_ir.cli import _locate_cli_package_root, _resolve_package_symbol_ast
    from ml_switcheroo_ir.schema import ONNX_REGISTRY, OpSchema, custom_ops, override_registry
    from scripts.verify_grounding import (
        _locate_package_module_file,
        _resolve_package_src_root,
        verify_onnx_grounding,
    )

    ov_json = tmp_path / "ov_ops.json"
    ov_json.write_text(json.dumps({"ops": [{"name": "OvOp"}]}), encoding="utf-8")
    with override_registry(custom_ops.COLLECTIVE_OPS_REGISTRY, clear=True):
        custom_ops._load_collective_schemas(json_path=ov_json)
        assert "OvOp" in custom_ops.COLLECTIVE_OPS_REGISTRY
    with override_registry(custom_ops.QUANTIZATION_OPS_REGISTRY, clear=True):
        custom_ops._load_quantization_schemas(json_path=ov_json)
        assert "OvOp" in custom_ops.QUANTIZATION_OPS_REGISTRY
    with override_registry(custom_ops.CUSTOM_OPS_REGISTRY, clear=True):
        custom_ops._load_custom_schemas(json_path=ov_json)
        assert "OvOp" in custom_ops.CUSTOM_OPS_REGISTRY

    assert _locate_cli_package_root("unknown_pkg") is None
    assert _resolve_package_symbol_ast("unknown_pkg.mod", "Sym") is None
    assert _resolve_package_symbol_ast("ml_switcheroo_types.types", "TensorSpec") is not None
    assert _resolve_package_src_root("unknown_pkg") is None
    assert _locate_package_module_file("unknown_pkg.mod") is None
    with monkeypatch.context() as mp:
        mp.setattr(importlib.util, "find_spec", lambda _name: None)
        assert _locate_cli_package_root("ml_switcheroo_types") is None
        assert _resolve_package_src_root("ml_switcheroo_types") is None

    partial_dir = tmp_path / "ml-ecosystem-snapshots" / "snapshots"
    partial_dir.mkdir(parents=True)
    partial_payload = {
        "categories": {
            "ops": [
                {
                    "name": "Add",
                    "operands": [{"name": "A"}, {"name": "B"}],
                    "returns": [{"name": "C"}],
                }
            ]
        }
    }
    (partial_dir / "onnx_v1.0.json").write_text(json.dumps(partial_payload), encoding="utf-8")
    override_ops = {
        "Add": OpSchema("Add", "ai.onnx", inputs=["A", "B"], outputs=["C"]),
        "Relu": OpSchema("Relu", "ai.onnx", version=14, inputs=["X"], outputs=["Y"]),
    }
    relu_defs = {"Relu": {"domain": "ai.onnx", "version": 14, "inputs": ["X"], "outputs": ["Y"], "attributes": {}}}
    with (
        override_registry(ONNX_REGISTRY, override_ops, clear=True),
        mock.patch("scripts.generate_registry.extract_onnx_from_defs", return_value=relu_defs),
        mock.patch("scripts.verify_grounding._load_installed_package_onnx_specs", return_value={}),
    ):
        assert verify_onnx_grounding(partial_dir) == []
