"""Empirical anti-hallucination grounding diagnostic, report, and validator models."""

from __future__ import annotations

import gzip
import json
import logging
import os
import typing
from collections.abc import Collection, Mapping, Sequence
from enum import Enum
from pathlib import Path

import pydantic
import typing_extensions

import ml_switcheroo_ir.snapshots as _snapshots
from ml_switcheroo_ir.graph import LogicalGraph, LogicalNode
from ml_switcheroo_ir.schema.canonical import (
    ALLOWED_STRUCTURAL_BOUNDARY_ATTRS,
    is_structural_boundary_op,
)
from ml_switcheroo_ir.schema.custom_ops import (
    COLLECTIVE_OPS_REGISTRY,
    CUSTOM_OPS_REGISTRY,
    QUANTIZATION_OPS_REGISTRY,
    STATE_OPS_REGISTRY,
)
from ml_switcheroo_ir.schema.framework_registries import (
    CHEX_REGISTRY,
    OPTAX_REGISTRY,
)
from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef
from ml_switcheroo_ir.schema.onnx_registry import ONNX_REGISTRY, OpSchema
from ml_switcheroo_ir.typeclasses.algebra import Monoid, tuple_monoid
from ml_switcheroo_ir.validation.core import (
    KNOWN_SYNONYMS,
    ValidationError,
    ValidationLevel,
    compute_levenshtein,
)
from ml_switcheroo_ir.validation.schema_validator import Validator

logger = logging.getLogger(__name__)

__all__ = [
    "DiagnosticSeverity",
    "GROUNDING_DIAGNOSTICS_MONOID",
    "GroundingAuditReport",
    "GroundingDiagnostic",
    "GroundingEngineProtocol",
    "GroundingReport",
    "GroundingValidator",
    "SnapshotManifestType",
    "SupportsModelDumpProtocol",
    "TargetFileDiscovererProtocol",
    "audit_graph_grounding",
]

SnapshotManifestNode: typing_extensions.TypeAlias = typing.Union[
    str,
    int,
    float,
    bool,
    None,
    Collection["SnapshotManifestNode"],
    Sequence["SnapshotManifestNode"],
    Mapping[str, "SnapshotManifestNode"],
]

SnapshotManifestType: typing_extensions.TypeAlias = typing.Union[
    Mapping[str, SnapshotManifestNode],
    Sequence[SnapshotManifestNode],
    str,
    None,
]


@typing.runtime_checkable
class SupportsModelDumpProtocol(typing.Protocol):
    """Runtime-checkable protocol for symbol references supporting model_dump()."""

    def model_dump(self) -> dict[str, SnapshotManifestNode]:
        """Serialize symbol reference into a dictionary.

        Returns:
            dict[str, SnapshotManifestNode]: Dictionary representation.
        """


@typing.runtime_checkable
class TargetFileDiscovererProtocol(typing.Protocol):
    """Runtime-checkable protocol for grounding engines supporting _discover_target_files()."""

    def _discover_target_files(self, target: str) -> Sequence[Path | str]:
        """Discover target snapshot files for a given domain/target.

        Args:
            target (str): Target framework or domain name.

        Returns:
            Sequence[Path | str]: Discovered target files.
        """


class GroundingEngineProtocol(typing.Protocol):
    """Protocol for external ml_ecosystem_snapshots GroundingEngine."""

    def get_symbol(self, target: str, symbol: str) -> ExtendedGhostRef | None:
        """Look up a grounded symbol in the given target.

        Args:
            target (str): Target framework or dialect.
            symbol (str): Symbol name.

        Returns:
            ExtendedGhostRef | None: Grounded symbol reference if found.
        """

    def suggest_closest_symbol(self, target: str, symbol: str, max_distance: int = 3) -> str | None:
        """Suggest the closest matching symbol name in the target.

        Args:
            target (str): Target framework or dialect.
            symbol (str): Ungrounded symbol name.
            max_distance (int): Maximum Levenshtein distance.

        Returns:
            str | None: Suggested symbol name if within distance.
        """


class DiagnosticSeverity(str, Enum):
    """Severity classification for grounding diagnostics.

    Attributes:
        INFO (DiagnosticSeverity): Informational grounding note.
        WARNING (DiagnosticSeverity): Non-fatal grounding discrepancy warning.
        ERROR (DiagnosticSeverity): Fatal ungrounded or invalid symbol error.
    """

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class GroundingDiagnostic(pydantic.BaseModel):
    """Specific diagnostic message emitted during symbol or operation verification.

    Attributes:
        field (str): The component, attribute, or operand evaluated.
        message (str): Human-readable diagnostic explanation.
        severity (DiagnosticSeverity): Severity level of the diagnostic.
        suggested_fix (str | None): Suggested replacement or typo correction.
        node_id (str): Optional graph node identifier associated with this diagnostic.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    field: str = pydantic.Field(description="The component, attribute, or operand evaluated.")
    message: str = pydantic.Field(description="Human-readable diagnostic explanation.")
    severity: DiagnosticSeverity = pydantic.Field(
        default=DiagnosticSeverity.ERROR,
        description="Severity level of the diagnostic.",
    )
    suggested_fix: str | None = pydantic.Field(
        default=None,
        description="Suggested replacement or typo correction.",
    )
    node_id: str = pydantic.Field(default="", description="Optional graph node ID.")

    @property
    def attribute(self) -> str:
        """Return ``field`` as an alias matching ``ValidationError.attribute``.

        Returns:
            str: Evaluated field or attribute name.
        """
        return self.field

    @property
    def level(self) -> ValidationLevel:
        """Map ``DiagnosticSeverity`` exhaustively to ``ValidationLevel``.

        Returns:
            ValidationLevel: Corresponding validation severity level.
        """
        mapped: ValidationLevel
        if self.severity is DiagnosticSeverity.ERROR:
            mapped = ValidationLevel.ERROR
        elif self.severity is DiagnosticSeverity.WARNING:
            mapped = ValidationLevel.WARNING
        elif self.severity is DiagnosticSeverity.INFO:
            mapped = ValidationLevel.WARNING
        else:
            typing_extensions.assert_never(self.severity)
        return mapped


GROUNDING_DIAGNOSTICS_MONOID: typing.Final[Monoid[tuple[GroundingDiagnostic | ValidationError, ...]]] = tuple_monoid()


class GroundingReport(pydantic.BaseModel):
    """Unified grounding report covering both single-symbol verification and full-graph audits.

    Attributes:
        is_grounded (bool): True if grounded without fatal errors.
        target (str): Target framework, dialect, ISA, or ``'graph'``.
        symbol (str): Queried symbol, mnemonic, or graph name.
        total_nodes (int): Total number of evaluated nodes (1 for single symbol).
        grounded_count (int): Number of grounded nodes.
        ungrounded_count (int): Number of ungrounded or hallucinated nodes.
        hallucination_score (float): Fraction of ungrounded nodes (0.0 to 1.0).
        diagnostics (list[GroundingDiagnostic | ValidationError]): Emitted diagnostics.
        matched_ref (ExtendedGhostRef | None): Resolved ground-truth reference object if discovered.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    is_grounded: bool = pydantic.Field(
        default=True,
        description="True if grounded without fatal errors.",
    )
    target: str = pydantic.Field(default="graph", description="Target framework, dialect, or ISA.")
    symbol: str = pydantic.Field(default="", description="Queried symbol, mnemonic, or graph name.")
    total_nodes: int = pydantic.Field(default=1, description="Total number of evaluated nodes.")
    grounded_count: int = pydantic.Field(default=1, description="Number of grounded nodes.")
    ungrounded_count: int = pydantic.Field(default=0, description="Number of ungrounded nodes.")
    hallucination_score: float = pydantic.Field(default=0.0, description="Fraction of ungrounded nodes.")
    diagnostics: list[GroundingDiagnostic | ValidationError] = pydantic.Field(
        default_factory=list,
        description="Collection of diagnostics produced during verification.",
    )
    matched_ref: ExtendedGhostRef | None = pydantic.Field(
        default=None,
        description="Resolved ground-truth reference object if discovered.",
    )

    @property
    def has_errors(self) -> bool:
        """Check if any diagnostics have ERROR severity.

        Returns:
            bool: True if any diagnostic is an ERROR, False otherwise.
        """
        for d in self.diagnostics:
            if isinstance(d, GroundingDiagnostic) and d.severity == DiagnosticSeverity.ERROR:
                return True
            if isinstance(d, ValidationError) and d.level == ValidationLevel.ERROR:
                return True
        return False

    def add_diagnostic(
        self,
        field: str,
        message: str,
        severity: DiagnosticSeverity = DiagnosticSeverity.ERROR,
        suggested_fix: str | None = None,
    ) -> None:
        """Append a new diagnostic message and update grounding metrics.

        Args:
            field (str): Component or attribute path.
            message (str): Human-readable error message.
            severity (DiagnosticSeverity): Severity level of the diagnostic.
            suggested_fix (str | None): Suggested correction or candidate symbol.
        """
        if severity == DiagnosticSeverity.ERROR:
            self.is_grounded = False
            if self.ungrounded_count == 0 and self.total_nodes == 1:
                self.grounded_count = 0
                self.ungrounded_count = 1
                self.hallucination_score = 1.0
        self.diagnostics.append(
            GroundingDiagnostic(
                field=field,
                message=message,
                severity=severity,
                suggested_fix=suggested_fix,
            )
        )


GroundingAuditReport = GroundingReport


class GroundingValidator(Validator):
    """Validator that audits graphs strictly against external ground-truth snapshot manifests."""

    def __init__(
        self,
        snapshot_manifest: SnapshotManifestType = None,
        snapshots_dir: str | None = None,
        registry: Mapping[str, OpSchema] | None = None,
        use_default_if_none: bool = False,
    ) -> None:
        """Initialize GroundingValidator with external snapshot file, directory, list, or dict.

        Args:
            snapshot_manifest (SnapshotManifestType): Snapshot dictionary,
                list of records, file path, directory path, or collection.
            snapshots_dir (str | None): Explicit path to snapshots directory.
            registry (Mapping[str, OpSchema] | None): Base operator registry.
            use_default_if_none (bool): If True and snapshot_manifest is None, load from DEFAULT_SNAPSHOT_DIR.
        """
        super().__init__(registry=registry)
        self.grounded_symbols: dict[str, dict[str, SnapshotManifestNode]] = {}
        self.concept_map: dict[str, dict[str, SnapshotManifestNode]] = {}
        self.parameter_translations: dict[str, SnapshotManifestNode] = {}
        self._engine: GroundingEngineProtocol | None = None

        target = snapshot_manifest if snapshot_manifest is not None else snapshots_dir
        default_dir = _snapshots.get_effective_snapshot_dir()

        try:
            from ml_ecosystem_snapshots.grounding.engine import GroundingEngine

            search_dirs: list[str] = []
            if isinstance(target, str) and os.path.isdir(target):
                search_dirs.append(target)
            if snapshots_dir and os.path.isdir(snapshots_dir) and snapshots_dir not in search_dirs:
                search_dirs.append(snapshots_dir)
            if os.path.isdir(default_dir) and default_dir not in search_dirs:
                search_dirs.append(default_dir)
            self._engine = GroundingEngine(base_dirs=search_dirs if search_dirs else None)
        except (ImportError, SyntaxError, AttributeError, ValueError, OSError, RuntimeError) as exc:
            logger.debug("Failed initializing GroundingEngine: %s", exc)
            self._engine = None

        if target is not None:
            self._ingest_manifest_target(target)
        elif use_default_if_none and os.path.isdir(default_dir):
            self._load_directory(default_dir)

    def _ingest_manifest_target(self, target: SnapshotManifestType | SnapshotManifestNode) -> None:
        """Ingest snapshot manifest from diverse target types.

        Args:
            target (SnapshotManifestType | SnapshotManifestNode): Directory path, file path, dict, or list.
        """
        if isinstance(target, str):
            if os.path.isdir(target):
                self._load_directory(target)
            elif os.path.isfile(target):
                self._load_file(target)
        elif isinstance(target, Mapping):
            self._load_snapshot_data(target)
        elif isinstance(target, list):
            if target and all(
                isinstance(item, str)
                or (isinstance(item, Mapping) and not ("api_path" in item or "name" in item or "mnemonic" in item))
                for item in target
            ):
                for item in target:
                    self._ingest_manifest_target(item)
            else:
                self._load_snapshot_data(target)

    def _load_file(self, filepath: str) -> None:
        """Load and parse a single snapshot file (.json or .json.gz).

        Args:
            filepath (str): Path to snapshot file.
        """
        try:
            if filepath.endswith(".gz"):
                with gzip.open(filepath, "rt", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                with open(filepath, encoding="utf-8") as f:
                    data = json.load(f)
            self._load_snapshot_data(data)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError, ValueError) as exc:
            logger.debug("Skipping invalid snapshot file %s: %s", filepath, exc)
            return

    def _load_directory(self, dirpath: str) -> None:
        """Recursively search and load all .json and .json.gz snapshot files in directory.

        Args:
            dirpath (str): Path to root directory.
        """
        for root, dirs, files in os.walk(dirpath):
            dirs.sort()
            for fname in sorted(files):
                if fname.endswith((".json", ".json.gz")):
                    self._load_file(os.path.join(root, fname))
        if "ml-ecosystem-snapshots" in dirpath or "ml_ecosystem_snapshots" in dirpath:
            self._supplement_canonical_ir_catalogs()

    def _supplement_canonical_ir_catalogs(self) -> None:
        """Register up-to-date canonical Tier-0 catalog schemas with exact operand/attribute sets."""
        catalog_domains: tuple[tuple[tuple[str, ...], Mapping[str, OpSchema]], ...] = (
            (("ml.switcheroo.custom",), CUSTOM_OPS_REGISTRY),
            (("ml.switcheroo.state", "state"), STATE_OPS_REGISTRY),
            (("chex", "ml.switcheroo.chex"), CHEX_REGISTRY),
            (("optax", "ml.switcheroo.optax"), OPTAX_REGISTRY),
            (("collective", "ml.switcheroo.collective"), COLLECTIVE_OPS_REGISTRY),
            (("quantization", "ml.switcheroo.quant", "ml.switcheroo.quantization"), QUANTIZATION_OPS_REGISTRY),
            (("ai.onnx", "onnx"), ONNX_REGISTRY),
        )
        for domains, reg in catalog_domains:
            for schema in reg.values():
                primary_dom = schema.domain
                api_path = (
                    f"{primary_dom}.{schema.name}" if not schema.name.startswith(f"{primary_dom}.") else schema.name
                )
                params_list: list[SnapshotManifestNode] = [{"name": inp} for inp in schema.inputs]
                attrs_list: list[SnapshotManifestNode] = [{"name": ak} for ak in schema.attributes]
                aliases_list: list[SnapshotManifestNode] = list(schema.aliases)
                rec: dict[str, SnapshotManifestNode] = {
                    "name": schema.name,
                    "api_path": api_path,
                    "params": params_list,
                    "attributes": attrs_list,
                    "aliases": aliases_list,
                }
                self._register_symbol_record(rec)
                for dom in domains:
                    self.grounded_symbols[f"{dom}.{schema.name}"] = rec
                    for alias in schema.aliases:
                        self.grounded_symbols[alias] = rec
                        self.grounded_symbols[f"{dom}.{alias}"] = rec

    def _register_symbol_record(self, item: Mapping[str, SnapshotManifestNode], default_key: str | None = None) -> None:
        """Register an individual symbol record under primary, alias, and short keys.

        Args:
            item (Mapping[str, SnapshotManifestNode]): Symbol definition record.
            default_key (str | None): Fallback key if neither api_path, name, nor mnemonic is present.
        """
        item_dict = {str(k): v for k, v in item.items()}
        api_path = item_dict.get("api_path")
        name = item_dict.get("name")
        mnemonic = item_dict.get("mnemonic")
        class_name = item_dict.get("class_name")

        keys = [str(k) for k in [api_path, name, mnemonic, class_name, default_key] if isinstance(k, str) and k]
        for k in keys:
            self.grounded_symbols[k] = item_dict

        aliases = item_dict.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str) and alias and alias not in self.grounded_symbols:
                    self.grounded_symbols[alias] = item_dict

        if isinstance(api_path, str) and "." in api_path:
            unqualified = api_path.split(".")[-1]
            if unqualified not in self.grounded_symbols:
                self.grounded_symbols[unqualified] = item_dict

    def _load_snapshot_categories(self, raw_cats: Mapping[str, SnapshotManifestNode]) -> None:
        """Register symbols from a ``categories`` mapping in a snapshot envelope.

        Args:
            raw_cats (Mapping[str, SnapshotManifestNode]): Categories dictionary.
        """
        for cat_list in raw_cats.values():
            if isinstance(cat_list, list):
                for item in cat_list:
                    if isinstance(item, Mapping):
                        self._register_symbol_record(item)
            elif isinstance(cat_list, Mapping):
                for item in cat_list.values():
                    if isinstance(item, Mapping):
                        self._register_symbol_record(item)

    def _load_snapshot_flat_entries(self, data: Mapping[str, SnapshotManifestNode]) -> None:
        """Register symbols and concept map entries from a flat snapshot dictionary.

        Args:
            data (Mapping[str, SnapshotManifestNode]): Flat snapshot dictionary.
        """
        known_fws = (
            "torch",
            "jax",
            "tensorflow",
            "tf",
            "stablehlo",
            "numpy",
            "chex",
            "grain",
            "orbax",
            "orbax_checkpoint",
            "optax",
        )
        for k, v in data.items():
            if k == "_parameter_translations":
                continue
            if isinstance(v, Mapping):
                v_dict = {str(vk): vv for vk, vv in v.items()}
                if any(fw in v_dict for fw in known_fws):
                    self.concept_map[str(k)] = v_dict
                self._register_symbol_record(v_dict, default_key=str(k))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, Mapping):
                        self._register_symbol_record(item)

    def _register_record_sequence(self, items: Sequence[SnapshotManifestNode]) -> None:
        """Register every mapping element inside ``items`` as a grounded symbol record.

        Args:
            items (Sequence[SnapshotManifestNode]): Sequence of candidate symbol dictionaries.
        """
        for item in items:
            if isinstance(item, Mapping):
                self._register_symbol_record(item)

    def _load_snapshot_data(
        self,
        data: Mapping[str, SnapshotManifestNode] | Sequence[SnapshotManifestNode],
    ) -> None:
        """Load snapshot entries from categorized, flat, or top-level list formats.

        Args:
            data (Mapping[str, SnapshotManifestNode] | Sequence[SnapshotManifestNode]): Parsed snapshot data.
        """
        if isinstance(data, list):
            self._register_record_sequence(data)
            return

        if isinstance(data, Mapping):
            raw_pt = data.get("_parameter_translations")
            if isinstance(raw_pt, Mapping):
                for pk, pv in raw_pt.items():
                    self.parameter_translations[str(pk)] = pv

            for list_key in ("operations", "instructions"):
                raw_list = data.get(list_key)
                if isinstance(raw_list, list):
                    self._register_record_sequence(raw_list)
                elif isinstance(raw_list, Mapping):
                    self._load_snapshot_flat_entries(raw_list)

            raw_cats = data.get("categories")
            if isinstance(raw_cats, Mapping):
                self._load_snapshot_categories(raw_cats)
            else:
                self._load_snapshot_flat_entries(data)

            if data.get("target") in ("ml-switcheroo-ir", "ir"):
                self._supplement_canonical_ir_catalogs()

    def _search_domain_prefixed_symbol(self, op_type: str, domain: str) -> str | None:
        """Search grounded symbols prefixed with ``domain.`` within edit distance 3.

        Args:
            op_type (str): Unqualified op type.
            domain (str): Operator domain.

        Returns:
            str | None: Best domain-prefixed match or None.
        """
        if not domain:
            return None
        domain_prefix = f"{domain}."
        full_candidate = f"{domain}.{op_type}"
        best_match: str | None = None
        best_dist = 4
        for sym in self.grounded_symbols:
            if not sym.startswith(domain_prefix):
                continue
            unqual = sym[len(domain_prefix) :]
            if abs(len(op_type) - len(unqual)) >= best_dist and abs(len(full_candidate) - len(sym)) >= best_dist:
                continue
            d = min(
                compute_levenshtein(op_type, unqual),
                compute_levenshtein(full_candidate, sym),
            )
            if d < best_dist:
                best_dist = d
                best_match = sym
        return best_match

    def _query_engine_symbol_suggestion(self, op_type: str, domain: str) -> str | None:
        """Query the external GroundingEngine for a closest symbol suggestion if available.

        Args:
            op_type (str): Ungrounded op type.
            domain (str): Operator domain.

        Returns:
            str | None: Suggested symbol or None.
        """
        if (
            self._engine is None
            or not domain
            or (
                isinstance(self._engine, TargetFileDiscovererProtocol)
                and not self._engine._discover_target_files(domain)
            )
        ):
            return None
        try:
            engine_cand = self._engine.suggest_closest_symbol(domain, op_type, max_distance=3)
            return engine_cand if engine_cand else None
        except (
            AttributeError,
            KeyError,
            ValueError,
            RuntimeError,
            TypeError,
        ) as exc:
            logger.debug("Failed symbol suggestion from engine: %s", exc)
            return None

    def _find_best_symbol_match(self, op_type: str, domain: str) -> str | None:
        """Find the closest matching symbol in the snapshot within an edit distance threshold.

        Args:
            op_type (str): The ungrounded operation type.
            domain (str): The operation domain.

        Returns:
            str | None: Closest matching symbol name, or None.
        """
        synonym = KNOWN_SYNONYMS.get((domain, op_type))
        if synonym and (synonym in self.grounded_symbols or synonym.split(".")[-1] in self.grounded_symbols):
            return synonym

        prefixed = self._search_domain_prefixed_symbol(op_type, domain)
        if prefixed is not None:
            return prefixed

        best_match: str | None = None
        best_dist = 4
        for sym in self.grounded_symbols:
            if abs(len(op_type) - len(sym)) >= best_dist:
                continue
            d = compute_levenshtein(op_type, sym)
            if d < best_dist:
                best_dist = d
                best_match = sym

        if best_match is not None:
            return best_match
        return self._query_engine_symbol_suggestion(op_type, domain)

    def _find_best_attr_match(self, attr_key: str, candidates: set[str]) -> str | None:
        """Find closest matching attribute or parameter name.

        Args:
            attr_key (str): Hallucinated attribute key.
            candidates (set[str]): Valid known attribute/parameter names.

        Returns:
            str | None: Closest candidate name if edit distance <= 3, else None.
        """
        best_match: str | None = None
        best_dist = 4
        for cand in candidates:
            if abs(len(attr_key) - len(cand)) >= best_dist:
                continue
            d = compute_levenshtein(attr_key, cand)
            if d < best_dist:
                best_dist = d
                best_match = cand
        return best_match

    def _resolve_grounded_symbol_record(self, node: LogicalNode) -> Mapping[str, SnapshotManifestNode] | None:
        """Look up a grounded symbol record in local symbols or the external GroundingEngine.

        Args:
            node (LogicalNode): Node to resolve.

        Returns:
            Mapping[str, SnapshotManifestNode] | None: Matched symbol dictionary or None.
        """
        full_path = f"{node.domain}.{node.op_type}"
        match: Mapping[str, SnapshotManifestNode] | None = self.grounded_symbols.get(
            full_path
        ) or self.grounded_symbols.get(node.op_type)
        if (
            match is None
            and self._engine is not None
            and node.domain
            and (
                not isinstance(self._engine, TargetFileDiscovererProtocol)
                or bool(self._engine._discover_target_files(node.domain))
            )
        ):
            try:
                ref = self._engine.get_symbol(node.domain, node.op_type)
                if ref is not None:
                    match = ref.model_dump()
            except (
                AttributeError,
                KeyError,
                ValueError,
                RuntimeError,
                TypeError,
            ) as exc:
                logger.debug("Failed symbol lookup from engine: %s", exc)
        return match

    @staticmethod
    def _extract_names_from_entry_list(entries: SnapshotManifestNode, target: set[str]) -> None:
        """Extract string names or ``item["name"]`` strings from a list of snapshot entries.

        Args:
            entries (SnapshotManifestNode): List of dicts or strings.
            target (set[str]): Destination set of known parameter names.
        """
        if not isinstance(entries, list):
            return
        for item in entries:
            if isinstance(item, str):
                target.add(item)
            elif isinstance(item, dict) and isinstance(item.get("name"), str):
                target.add(str(item["name"]))

    @classmethod
    def _extract_grounded_known_params(cls, match: Mapping[str, SnapshotManifestNode]) -> set[str]:
        """Extract all known parameter, attribute, operand, overload, and kwarg names from a symbol record.

        Args:
            match (Mapping[str, SnapshotManifestNode]): Grounded symbol dictionary.

        Returns:
            set[str]: Set of allowed attribute/parameter names.
        """
        known_params: set[str] = set()
        cls._extract_names_from_entry_list(match.get("params"), known_params)
        overloads = match.get("overloads")
        if isinstance(overloads, list):
            for ov in overloads:
                if isinstance(ov, dict):
                    cls._extract_names_from_entry_list(ov.get("params"), known_params)
        attrs = match.get("attributes")
        if isinstance(attrs, dict):
            known_params.update(str(k) for k in attrs.keys())
        else:
            cls._extract_names_from_entry_list(attrs, known_params)
        cls._extract_names_from_entry_list(match.get("operands"), known_params)
        cls._extract_names_from_entry_list(match.get("accepted_kwargs") or match.get("kwargs"), known_params)
        return known_params

    def _validate_known_attributes(
        self,
        node: LogicalNode,
        known_params: set[str],
    ) -> list[ValidationError]:
        """Validate ``node.attributes`` keys against ``known_params`` with Levenshtein hints.

        Args:
            node (LogicalNode): Target node whose attributes are audited.
            known_params (set[str]): Allowed attribute/parameter names for ``node``.

        Returns:
            list[ValidationError]: Diagnostic errors for any ungrounded attributes.
        """
        errors: list[ValidationError] = []
        for attr_key in node.attributes:
            if attr_key not in known_params:
                attr_suggestion = self._find_best_attr_match(attr_key, known_params)
                msg = (
                    f"Ungrounded attribute '{attr_key}' on '{node.op_type}'. "
                    f"Allowed attributes/params: {sorted(known_params)}."
                )
                if attr_suggestion:
                    msg += f" Did you mean '{attr_suggestion}'?"
                errors.append(
                    ValidationError(
                        node_id=node.id,
                        attribute=attr_key,
                        message=msg,
                        level=ValidationLevel.ERROR,
                        suggested_fix=attr_suggestion,
                    )
                )
        return errors

    def validate_grounding(self, node: LogicalNode) -> list[ValidationError]:
        """Check if node corresponds to a grounded symbol in the snapshot.

        Args:
            node (LogicalNode): The node to inspect.

        Returns:
            list[ValidationError]: Diagnostic errors if symbol is ungrounded.
        """
        if is_structural_boundary_op(node.op_type, node.domain):
            return self._validate_known_attributes(node, set(ALLOWED_STRUCTURAL_BOUNDARY_ATTRS))

        match = self._resolve_grounded_symbol_record(node)
        if match is None:
            suggestion = self._find_best_symbol_match(node.op_type, node.domain)
            msg = (
                f"Ungrounded symbol '{node.op_type}' in domain '{node.domain}'. Symbol not found in framework snapshot."
            )
            if suggestion:
                msg += f" Did you mean '{suggestion}'?"
            return [
                ValidationError(
                    node_id=node.id,
                    attribute="kind",
                    message=msg,
                    level=ValidationLevel.ERROR,
                    suggested_fix=suggestion,
                )
            ]

        known_params = self._extract_grounded_known_params(match)
        if not known_params:
            return []
        return self._validate_known_attributes(node, known_params)

    def audit_graph(self, graph: LogicalGraph) -> GroundingReport:
        """Audit an entire graph for anti-hallucination grounding against snapshots.

        Args:
            graph (LogicalGraph): Graph to audit.

        Returns:
            GroundingReport: Comprehensive unified grounding report.
        """
        diagnostics: list[GroundingDiagnostic | ValidationError] = []
        grounded_count = 0
        total_nodes = 0

        def _audit_recursive(cur_graph: LogicalGraph) -> None:
            """Recursively audit nodes in ``cur_graph`` and any nested ``LogicalGraph`` subgraphs.

            Args:
                cur_graph (LogicalGraph): Current graph scope to audit.
            """
            nonlocal grounded_count, total_nodes
            for node in cur_graph.nodes.values():
                total_nodes += 1
                node_errors = self.validate_grounding(node)
                if node_errors:
                    diagnostics.extend(node_errors)
                else:
                    grounded_count += 1
                for sub_val in node.subgraphs.values():
                    if isinstance(sub_val, LogicalGraph):
                        _audit_recursive(sub_val)

        _audit_recursive(graph)
        ungrounded_count = total_nodes - grounded_count
        score = (ungrounded_count / total_nodes) if total_nodes > 0 else 0.0

        return GroundingReport(
            is_grounded=(ungrounded_count == 0),
            target="graph",
            symbol=graph.name,
            total_nodes=total_nodes,
            grounded_count=grounded_count,
            ungrounded_count=ungrounded_count,
            hallucination_score=round(score, 4),
            diagnostics=diagnostics,
        )


def audit_graph_grounding(
    graph: LogicalGraph,
    snapshots_path: SnapshotManifestType = None,
) -> GroundingReport:
    """Audit a LogicalGraph against framework snapshots.

    Args:
        graph (LogicalGraph): Logical graph to audit.
        snapshots_path (SnapshotManifestType): Path to snapshot manifest,
            directory, or loaded dictionary/list.

    Returns:
        GroundingReport: Resulting unified grounding report.
    """
    default_dir = _snapshots.get_effective_snapshot_dir()
    resolved_path: SnapshotManifestType
    if snapshots_path is None and os.path.isdir(default_dir):
        resolved_path = default_dir
    else:
        resolved_path = snapshots_path
    validator = GroundingValidator(snapshot_manifest=resolved_path)
    return validator.audit_graph(graph)
