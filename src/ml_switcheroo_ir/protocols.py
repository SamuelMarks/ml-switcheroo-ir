"""Tier-1 structural protocols for zero-dependency compiler interoperability."""

from __future__ import annotations

from ml_switcheroo_types.protocols import (
    ArrayBufferProtocol,
    CustomRuleHandleProtocol,
    DeviceLikeProtocol,
    DTypeLikeProtocol,
    LoopOptionsProtocol,
    MeshLikeProtocol,
    PartialProtocol,
    PermutableTensorProtocol,
    ProvenSnapshotLikeProtocol,
    SerializationInfoProtocol,
    SplittableTensorProtocol,
    SubgraphLikeProtocol,
    SymbolicDimProtocol,
    SymbolicIntWrapperProtocol,
    SymbolicNodeProtocol,
    TensorLikeProtocol,
    TransposableTensorProtocol,
    WireSerializableProtocol,
    is_mock_with_attrs,
)
from ml_switcheroo_types.protocols import GraphLikeProtocol as GraphLikeProtocol
from ml_switcheroo_types.protocols import GraphNodeLikeProtocol as GraphNodeLikeProtocol
from ml_switcheroo_types.protocols import ProvenGraphLikeProtocol as ProvenGraphLikeProtocol
from ml_switcheroo_types.protocols import _ProofPhaseT_co as _ProofPhaseT_co

__all__ = [
    "ArrayBufferProtocol",
    "CustomRuleHandleProtocol",
    "DTypeLikeProtocol",
    "DeviceLikeProtocol",
    "LoopOptionsProtocol",
    "MeshLikeProtocol",
    "PartialProtocol",
    "PermutableTensorProtocol",
    "ProvenSnapshotLikeProtocol",
    "SerializationInfoProtocol",
    "SplittableTensorProtocol",
    "SubgraphLikeProtocol",
    "SymbolicDimProtocol",
    "SymbolicIntWrapperProtocol",
    "SymbolicNodeProtocol",
    "TensorLikeProtocol",
    "TransposableTensorProtocol",
    "WireSerializableProtocol",
    "is_mock_with_attrs",
]
