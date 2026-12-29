"""Tests for AMD RDNA3 / GFX11 dual-issue VOPD pairing and register bank conflict validation."""

from __future__ import annotations

from ml_switcheroo_ir import LogicalNode
from ml_switcheroo_ir.validator import (
    RDNA_ISA_SEMANTICS,
    ValidationLevel,
    Validator,
    _extract_dst_vgpr,
    _extract_vgpr_indices,
    errors_from_validation,
    validate_isa_instruction_node,
    validate_rdna_waitcnt_sequence,
    validate_vopd_pairing,
)


def test_valid_vopd_instruction_pairing() -> None:
    """Verify that legal VOPD pairs without bank or destination conflicts pass validation."""
    opX = LogicalNode(
        id="inst_x",
        op_type="V_DUAL_FMAC_F32",
        domain="amd_rdna",
        attributes={
            "dst_vgpr": 2,
            "src_vgprs": [0, 1],  # Bank 0, Bank 1
        },
    )
    opY = LogicalNode(
        id="inst_y",
        op_type="V_DUAL_ADD_F32",
        domain="amd_rdna",
        attributes={
            "dst_vgpr": 3,
            "src_vgprs": [2, 3],  # Bank 2, Bank 3
        },
    )

    errors = validate_vopd_pairing(opX, opY)
    assert errors == []

    # Also test via Validator instance method
    v = Validator(level=ValidationLevel.STRICT)
    assert v.validate_vopd_pairing(opX, opY) == []


def test_vopd_identical_vgpr_same_bank_allowed() -> None:
    """Verify that identical VGPR reads across opX and opY on the same bank are legal."""
    opX = LogicalNode(
        id="inst_x",
        op_type="V_FMAC_F32",  # Mapped via RDNA_TO_VOPD_MAP
        domain="amd_rdna",
        attributes={
            "dst": "v10",
            "vgpr_operands": [0, 1],  # Bank 0, Bank 1
        },
    )
    opY = LogicalNode(
        id="inst_y",
        op_type="V_ADD_F32",  # Mapped via RDNA_TO_VOPD_MAP
        domain="amd_rdna",
        attributes={
            "dst": "v11",
            "vgpr_operands": [0, 2],  # Bank 0 (same v0!), Bank 2
        },
    )

    errors = validate_vopd_pairing(opX, opY)
    assert errors == []


def test_vopd_invalid_domain() -> None:
    """Verify error when instructions belong to a non-AMD domain."""
    opX = LogicalNode(
        id="inst_x",
        op_type="V_DUAL_FMAC_F32",
        domain="nvidia_sass",
    )
    opY = LogicalNode(
        id="inst_y",
        op_type="V_DUAL_ADD_F32",
        domain="ai.onnx",
    )

    errors = validate_vopd_pairing(opX, opY)
    assert len(errors) == 2
    assert any("opX domain must be 'amd_rdna'" in e.message for e in errors)
    assert any("opY domain must be 'amd_rdna'" in e.message for e in errors)


def test_vopd_unsupported_opcodes() -> None:
    """Verify error when instructions cannot be issued as VOPD opcodes."""
    opX = LogicalNode(
        id="inst_x",
        op_type="V_UNKNOWN_OP",
        domain="amd_rdna",
    )
    opY = LogicalNode(
        id="inst_y",
        op_type="V_DOT4_I32_I8",  # Not in VOPD opcode set
        domain="amd_rdna",
    )

    errors = validate_vopd_pairing(opX, opY)
    assert any("Opcode 'V_UNKNOWN_OP' is not a valid RDNA3 VOPD instruction." in e.message for e in errors)
    assert any("Opcode 'V_DOT4_I32_I8' is not a valid RDNA3 VOPD instruction." in e.message for e in errors)


def test_vopd_illegal_slot_assignment() -> None:
    """Verify that V_DUAL_CNDMASK_B32 cannot be issued in Slot Y and V_DUAL_DOT2ACC_F32_F16 cannot be in Slot X."""
    opX = LogicalNode(
        id="inst_x",
        op_type="V_DUAL_FMAC_F32",
        domain="amd_rdna",
        attributes={"dst": 0},
    )
    opY = LogicalNode(
        id="inst_y",
        op_type="V_DUAL_CNDMASK_B32",  # Only permitted in Slot X
        domain="amd_rdna",
        attributes={"dst": 1},
    )

    errors = validate_vopd_pairing(opX, opY)
    assert any("Opcode 'V_DUAL_CNDMASK_B32' cannot be issued in VOPD Slot Y." in e.message for e in errors)

    # Test Slot X restriction: V_DUAL_DOT2ACC_F32_F16 is only permitted in Slot Y
    opX_bad_slot = LogicalNode(
        id="inst_x_bad",
        op_type="V_DUAL_DOT2ACC_F32_F16",
        domain="amd_rdna",
        attributes={"dst": 0},
    )
    opY_good = LogicalNode(
        id="inst_y_good",
        op_type="V_DUAL_ADD_F32",
        domain="amd_rdna",
        attributes={"dst": 1},
    )
    errors_x = validate_vopd_pairing(opX_bad_slot, opY_good)
    assert any("Opcode 'V_DUAL_DOT2ACC_F32_F16' cannot be issued in VOPD Slot X." in e.message for e in errors_x)


def test_vopd_destination_register_conflict() -> None:
    """Verify that opX and opY cannot write to the same destination VGPR."""
    opX = LogicalNode(
        id="inst_x",
        op_type="V_DUAL_FMAC_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": 4},
        outputs=["v4"],
    )
    opY = LogicalNode(
        id="inst_y",
        op_type="V_DUAL_ADD_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": 4},
        outputs=["v4"],
    )

    errors = validate_vopd_pairing(opX, opY)
    assert any("VOPD destination conflict" in e.message for e in errors)


def test_vopd_register_bank_conflict() -> None:
    """Verify register bank conflict detection when different registers access the same bank."""
    # Bank 0 conflict: v0 (0 % 4 == 0) and v4 (4 % 4 == 0, 4 != 0)
    opX = LogicalNode(
        id="inst_x",
        op_type="V_DUAL_FMAC_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": 10, "src_vgprs": [0]},
    )
    opY = LogicalNode(
        id="inst_y",
        op_type="V_DUAL_ADD_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": 11, "src_vgprs": [4]},
    )

    errors = validate_vopd_pairing(opX, opY)
    assert any("VOPD register bank conflict on bank 0" in e.message for e in errors)


def test_extract_vgpr_helpers() -> None:
    """Verify VGPR index extraction from various attributes, inputs, and outputs."""
    # Test from inputs and outputs with string names
    node1 = LogicalNode(
        id="n1",
        op_type="V_ADD_F32",
        domain="amd_rdna",
        inputs=["v8", "vgpr9"],
        outputs=["v12"],
    )
    assert _extract_vgpr_indices(node1) == [8, 9]
    assert _extract_dst_vgpr(node1) == 12

    # Test with no vgpr information
    node2 = LogicalNode(
        id="n2",
        op_type="V_ADD_F32",
        domain="amd_rdna",
        inputs=["x", "y"],
        outputs=["z"],
    )
    assert _extract_vgpr_indices(node2) == []
    assert _extract_dst_vgpr(node2) is None

    # Test with string attributes
    node3 = LogicalNode(
        id="n3",
        op_type="V_ADD_F32",
        domain="amd_rdna",
        attributes={
            "vgpr_operands": ["vgpr5", 6],
            "src_vgprs": ["v7"],
            "dst_vgpr": "vgpr15",
        },
    )
    assert _extract_vgpr_indices(node3) == [5, 6, 7]
    assert _extract_dst_vgpr(node3) == 15

    # Test dst with no digits falling through to outputs
    node4 = LogicalNode(
        id="n4",
        op_type="V_ADD_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": "invalid_no_digit"},
        outputs=["v20"],
    )
    assert _extract_dst_vgpr(node4) == 20

    # Test that arbitrary SSA names containing digits (e.g. input_fp32) are not misparsed as VGPRs
    node5 = LogicalNode(
        id="n5",
        op_type="V_ADD_F32",
        domain="amd_rdna",
        inputs=["input_fp32", "layer2_out"],
        outputs=["output_fp16"],
        attributes={"src_vgprs": ["not_a_vgpr_99"]},
    )
    assert _extract_vgpr_indices(node5) == []
    assert _extract_dst_vgpr(node5) is None


def test_vopd_destination_parity_and_single_literal_constraints() -> None:
    """Verify GFX11 VOPD destination VGPR even/odd parity and single-literal bus validation."""
    op_even_1 = LogicalNode(
        id="x_even",
        op_type="V_DUAL_FMAC_F32",
        domain="amd_rdna",
        inputs=["v1", "0x3f800000"],
        attributes={"dst_vgpr": 2, "literal": [True, 1065353216]},
    )
    op_even_2 = LogicalNode(
        id="y_even",
        op_type="V_DUAL_ADD_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": 4, "imm": "0x40000000"},
    )
    errs = validate_vopd_pairing(op_even_1, op_even_2)
    assert any("destination parity conflict" in e.message for e in errs)
    assert any("single-literal violation" in e.message for e in errs)

    # Identical literal across both slots with opposite parity is legal
    op_shared_x = LogicalNode(
        id="sx",
        op_type="V_DUAL_ADD_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": 2, "literal": "0x3f800000"},
    )
    op_shared_y = LogicalNode(
        id="sy",
        op_type="V_DUAL_MUL_F32",
        domain="amd_rdna",
        attributes={"dst_vgpr": 3, "literal": "0x3f800000"},
    )
    assert validate_vopd_pairing(op_shared_x, op_shared_y) == []


def test_rdna_gfx11_gfx12_wmma_gates_and_waitcnt_hazards() -> None:
    """Verify GFX10/11/12 barrier & WMMA v1/v2 gates and VMEM/LGKM wait-counter sequence validation."""
    # 1. Empty / non-string gfx_arch is ignored
    base_node = LogicalNode(id="n0", op_type="V_ADD_F32", domain="amd_rdna", attributes={"gfx_arch": "   "})
    assert validate_isa_instruction_node(base_node, ValidationLevel.STRICT) == []

    # 2. GFX12 S_BARRIER removal + GFX12-only op rejection on GFX11 + GFX11+ WMMA/S_DELAY_ALU rejection on GFX10
    bad_barrier = LogicalNode(id="b1", op_type="S_BARRIER", domain="amd_rdna", attributes={"gfx_arch": "gfx1200"})
    assert any("removed" in e.message for e in validate_isa_instruction_node(bad_barrier, ValidationLevel.STRICT))

    bad_gfx12_on_11 = LogicalNode(
        id="b2", op_type="S_BARRIER_SIGNAL", domain="amd_rdna", attributes={"gfx_arch": "gfx1100"}
    )
    assert any(
        "GFX12/RDNA4" in e.message for e in validate_isa_instruction_node(bad_gfx12_on_11, ValidationLevel.STRICT)
    )

    bad_wmma_on_10 = LogicalNode(
        id="b3",
        op_type="V_WMMA_F32_16X16X16_F16",
        domain="amd_rdna",
        attributes={"gfx_arch": "gfx1030", "wmma_ab_vgprs": 8},
    )
    assert any("GFX11+" in e.message for e in validate_isa_instruction_node(bad_wmma_on_10, ValidationLevel.STRICT))

    # 3. WMMA v1 (8-VGPR on GFX11) vs WMMA v2 (4-VGPR on GFX12) slice validation + unknown gfx tag branch
    wmma_gfx11_bad = LogicalNode(
        id="w11_bad",
        op_type="V_WMMA_F32_16X16X16_F16",
        domain="amd_rdna",
        attributes={"gfx_arch": "gfx1100", "wmma_ab_vgprs": 4},
    )
    assert any(
        "expected 8 VGPRs" in e.message for e in validate_isa_instruction_node(wmma_gfx11_bad, ValidationLevel.STRICT)
    )

    wmma_gfx12_ok = LogicalNode(
        id="w12_ok",
        op_type="V_WMMA_F32_16X16X16_F16",
        domain="amd_rdna",
        attributes={"gfx_arch": "gfx1200", "wmma_ab_vgprs": 4},
    )
    assert validate_isa_instruction_node(wmma_gfx12_ok, ValidationLevel.STRICT) == []

    wmma_custom_arch = LogicalNode(
        id="w_custom",
        op_type="V_WMMA_F32_16X16X16_F16",
        domain="amd_rdna",
        attributes={"gfx_arch": "gfx942", "wmma_ab_vgprs": 4},
    )
    assert validate_isa_instruction_node(wmma_custom_arch, ValidationLevel.STRICT) == []

    # 4. VMEM & LGKM wait-counter sequence hazards and drains (monolithic S_WAITCNT and GFX12 split waits)
    foreign = LogicalNode(id="f0", op_type="FADD", domain="nvidia_sass")
    gload = LogicalNode(id="gl0", op_type="GLOBAL_LOAD_B32", domain="amd_rdna", attributes={"dst_vgpr": 2})
    sload = LogicalNode(
        id="sl0",
        op_type="S_LOAD_B64",
        domain="amd_rdna",
        outputs=["s4", "v99_ignored"],
        attributes={"dst_sgpr": 2},
    )
    partial_wait = LogicalNode(id="pw0", op_type="S_WAITCNT", domain="amd_rdna", attributes={"vmcnt": 1, "lgkmcnt": 1})
    consumer_unawaited = LogicalNode(
        id="c_bad",
        op_type="V_ADD_F32",
        domain="amd_rdna",
        inputs=["s4", "x_plain"],
        attributes={"src_vgprs": [2], "src_sgprs": [2]},
    )
    hazards = validate_rdna_waitcnt_sequence(
        [foreign, gload, sload, partial_wait, consumer_unawaited],
        level=ValidationLevel.STRICT,
    )
    assert len(hazards) == 3
    assert all(h.level == ValidationLevel.ERROR for h in hazards)

    # Full drains via S_WAITCNT (default 0) and GFX12 S_WAIT_LOADCNT / S_WAIT_KMCNT / S_WAIT_DSCNT
    wait_all = LogicalNode(id="w_all", op_type="S_WAITCNT", domain="amd_rdna")
    assert validate_rdna_waitcnt_sequence([gload, sload, wait_all, consumer_unawaited]) == []

    dsload = LogicalNode(id="dsl0", op_type="DS_LOAD_B32", domain="amd_rdna", outputs=["v6"])
    wait_load_nonzero = LogicalNode(id="wl_nz", op_type="S_WAIT_LOADCNT", domain="amd_rdna", attributes={"loadcnt": 1})
    wait_ds_nonzero = LogicalNode(id="wd_nz", op_type="S_WAIT_DSCNT", domain="amd_rdna", attributes={"dscnt": 1})
    wait_load_zero = LogicalNode(id="wl0", op_type="S_WAIT_LOADCNT", domain="amd_rdna")
    wait_km_zero = LogicalNode(id="wk0", op_type="S_WAIT_KMCNT", domain="amd_rdna")
    consumer_after_gfx12_waits = LogicalNode(
        id="c_ok",
        op_type="V_ADD_F32",
        domain="amd_rdna",
        inputs=["v2", "v6"],
    )
    seq_res = RDNA_ISA_SEMANTICS.validate_sequence(
        [gload, dsload, wait_load_nonzero, wait_ds_nonzero, wait_load_zero, wait_km_zero, consumer_after_gfx12_waits],
        ValidationLevel.WARNING,
    )
    assert errors_from_validation(seq_res) == []
