"""Closed total outcome ADTs: monadic Result (Either) and applicative error-accumulating Validation."""

from __future__ import annotations

from ml_switcheroo_types.typeclasses.outcome import _A as _A
from ml_switcheroo_types.typeclasses.outcome import _B as _B
from ml_switcheroo_types.typeclasses.outcome import _C as _C
from ml_switcheroo_types.typeclasses.outcome import _D as _D
from ml_switcheroo_types.typeclasses.outcome import _E as _E
from ml_switcheroo_types.typeclasses.outcome import _F as _F
from ml_switcheroo_types.typeclasses.outcome import _R as _R
from ml_switcheroo_types.typeclasses.outcome import (
    Err,
    Invalid,
    Ok,
    Result,
    Valid,
    Validation,
    and_then,
    ap_validation,
    collect_unit_validations,
    collect_unit_validations_ne,
    fold_result,
    fold_validation,
    from_error_sequence,
    invalid_one,
    map_err,
    map_result,
    map_validation,
    map_validation_err,
    partition_results,
    raise_on_err,
    result_to_validation,
    traverse_result,
    traverse_validation,
    traverse_validation_ne,
    validation_ne_to_tuple,
    validation_to_result,
    validation_tuple_to_ne,
    value_or,
    value_or_else,
    zip_validation2,
    zip_validation3,
)
from ml_switcheroo_types.typeclasses.outcome import _A_co as _A_co
from ml_switcheroo_types.typeclasses.outcome import _E_co as _E_co
from ml_switcheroo_types.typeclasses.outcome import _ExcT as _ExcT

__all__ = [
    "Err",
    "Invalid",
    "Ok",
    "Result",
    "Valid",
    "Validation",
    "and_then",
    "ap_validation",
    "collect_unit_validations",
    "collect_unit_validations_ne",
    "fold_result",
    "fold_validation",
    "from_error_sequence",
    "invalid_one",
    "map_err",
    "map_result",
    "map_validation",
    "map_validation_err",
    "partition_results",
    "raise_on_err",
    "result_to_validation",
    "traverse_result",
    "traverse_validation",
    "traverse_validation_ne",
    "validation_ne_to_tuple",
    "validation_to_result",
    "validation_tuple_to_ne",
    "value_or",
    "value_or_else",
    "zip_validation2",
    "zip_validation3",
]
