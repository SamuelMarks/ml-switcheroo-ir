# ml-switcheroo-ir

[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/SamuelMarks/ml-switcheroo-ir/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/ml-switcheroo-ir/actions)
[![Test Coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen.svg)](#)
[![Doc Coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen.svg)](#)

> The universal, minimal-dependency Intermediate Representation (IR), schema validator, and anti-hallucination grounding contract for the `ml-switcheroo` and `zero-*` compilation ecosystem.

`ml-switcheroo-ir` provides the core language-agnostic data structures, multi-dialect schema registries, and interface protocols used to represent, validate, and ground neural network architectures across deep learning frameworks and compiler backends.

---

## The $N \times M$ Translation Problem

Machine learning framework interoperability suffers from an $N \times M$ translation bottleneck: translating $N$ source frameworks (Flax, Keras, PyTorch, MLX, JAX, TensorFlow) directly to $M$ execution targets (WASM, WebGPU, StableHLO, MLIR, AMD RDNA, NVIDIA SASS) requires $N \times M$ bespoke point-to-point translators.

```mermaid
flowchart LR
    subgraph Frontends["Frontends (N)"]
        Flax["Flax"]
        Keras["Keras"]
        PyTorch["PyTorch"]
        MLX["MLX"]
        JAX["JAX"]
        TensorFlow["TensorFlow"]
    end

    IR["ml-switcheroo-ir<br/>(LogicalGraph)"]

    subgraph Backends["Backends (M)"]
        WASM["WASM"]
        WebGPU["WebGPU"]
        StableHLO["StableHLO"]
        MLIR["MLIR"]
        RDNA["AMD RDNA"]
        SASS["NVIDIA SASS"]
    end

    Flax --> IR
    Keras --> IR
    PyTorch --> IR
    MLX --> IR
    JAX --> IR
    TensorFlow --> IR

    IR --> WASM
    IR --> WebGPU
    IR --> StableHLO
    IR --> MLIR
    IR --> RDNA
    IR --> SASS
```

By decoupling ingestion from code generation through a canonical, strictly validated Intermediate Representation (`ml-switcheroo-ir`), the complexity collapses to $N + M$.

---

## Ecosystem Architecture & Taxonomy

`ml-switcheroo-ir` sits at **Tier 2** of the abstract machine compilation ecosystem, layered directly atop **Tier 0** (`ml-switcheroo-types`, pure Haskell-inspired algebraic types and typeclasses) and **Tier 1** (`ml-ecosystem-snapshots`, authoritative home of all framework/compiler/ISA JSON snapshots and `concept_map.json`), with zero tracked `.json` files in this repository:

| Ecosystem Tier | Description / Repositories |
| :--- | :--- |
| **Tier 0: Pure Algebraic Types** | `ml-switcheroo-types` (Typeclasses, ADTs, Ghost Protocol, `OpSchema`, Symbolic Shapes) |
| **Tier 1: Ground-Truth Snapshots** | `ml-ecosystem-snapshots` (Authoritative JSON Snapshots, `concept_map.json`, Anti-Hallucination) |
| **Tier 2: Logical Graph IR** | `ml-switcheroo-ir` (LogicalGraph, FrozenLogicalGraph, ProvenGraph, Rewrites, Grounding) |
| **Tier 3: Computational AD** | `ml-switcheroo-compiler` (AOT Tracing, Reverse-Mode AD) |
| **Source Transpilation** | `ml-switcheroo` (CST/AST Rewriting & Framework Adapters) |
| **Tiers 4-5: zero-* Frontends** | `zero-jax`, `zero-flax`, `zero-pytorch`, `zero-keras`, `zero-tensorflow`, `zero-mlx`, `zero-pax`, `zero-optax`, `zero-chex`, `zero-grain`, `zero-orbax` |
| **Tier 6: Proving Grounds** | `zero-zoo` (Golden Seed float-for-float verification) |

### Interoperating Repositories

- **[`SamuelMarks/ml-switcheroo-types`](https://github.com/SamuelMarks/ml-switcheroo-types)**: Tier-0 zero-internal-dependency pure algebraic type foundation (`Eq`, `Ord`, `Semigroup`, `Monoid`, `NonEmpty`, `Result`, `Validation`, `Codec`, `DType`, `TensorShape`, `TensorSpec`, `AttrTerm`, `GhostRef`, `OpSchema`, `IrDomainError`, symbolic shape algebra, and structural protocols) shared identically by `ml-ecosystem-snapshots` and `ml-switcheroo-ir`.

- **[`SamuelMarks/ml-switcheroo-ir`](https://github.com/SamuelMarks/ml-switcheroo-ir)** (this repo): Defines `LogicalNode`, `LogicalEdge`, `LogicalGraph`, deeply immutable `FrozenLogicalGraph`, covariant cumulative `ProvenGraph[FullyVerifiedPhase]`, explicit typeclass witnesses (`ml_switcheroo_ir.typeclasses`), closed `IrDomainError` ADTs (`ml_switcheroo_ir.errors`), `LogicalMesh`, distributed sharding (`PartitionSpec`, `PipelineTopologyConfig`, `WebRTCSignalingTopology`), symbolic shape algebra (`SymNode`, `SymInt`, `Polynomial`, `SymbolicSolver`, `ShapeTracker`, `ShapeInferenceRuleRegistry`), autodiff sentinels (`ZeroTangent`, `NoTangent`), multi-dialect operator registries (ONNX, StableHLO, MLIR, Modern Custom Ops, State/Collective/Quantization Ops, ODL, ATen, Array API, Chex, Grain, Orbax, Optax, WebGPU WGSL, NVIDIA PTX/SASS, AMD RDNA, Apple Metal, WASM SIMD, WebGL), native pure-IR & proof-preserving transformations (`CANONICAL_OPTIMIZE_PIPELINE`, `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`), `ParameterTranslationEngine`, and the `GroundingValidator`.
- **[`SamuelMarks/ml-switcheroo-compiler`](https://github.com/SamuelMarks/ml-switcheroo-compiler)**: The execution and tracing engine. Consumes `ml-switcheroo-ir` data structures, provides concurrent `TracerTape`, `ProxyTensor` tracking, reverse-mode automatic differentiation (`compiler.grad`), topological sorting, VJPs, and Dead Code Elimination (DCE).
- **[`SamuelMarks/ml-switcheroo`](https://github.com/SamuelMarks/ml-switcheroo)**: The high-level Python source-to-source framework transpiler and framework adapters that emit and ingest `ml-switcheroo-ir` graphs.
- **[`SamuelMarks/ml-ecosystem-snapshots`](https://github.com/SamuelMarks/ml-ecosystem-snapshots)**: The ground-truth reference database and Ghost Protocol generator, capturing exact module hierarchies, classes, fields, functions, function args (types, defaults), docstrings, and AST definitions from official framework distributions to eliminate compiler hallucinations.
- **`SamuelMarks/zero-*` Framework Family**: Pure-Python, minimal-dependency replicas of major machine learning frameworks:
  - **[`zero-jax`](https://github.com/SamuelMarks/zero-jax)**: Mimics `jnp`, `lax`, `jit`, `grad`, and `vmap` with PyTree flattening.
  - **[`zero-flax`](https://github.com/SamuelMarks/zero-flax)**: Neural network layers (`Dense`, `Conv`, `Attention`) and `nnx` state functionalization.
  - **[`zero-pytorch`](https://github.com/SamuelMarks/zero-pytorch)**, **[`zero-keras`](https://github.com/SamuelMarks/zero-keras)**, **[`zero-tensorflow`](https://github.com/SamuelMarks/zero-tensorflow)**, **[`zero-mlx`](https://github.com/SamuelMarks/zero-mlx)**, **[`zero-pax`](https://github.com/SamuelMarks/zero-pax)**: Stateful, object-oriented APIs dynamically lifted to functional IR graphs.
  - **[`zero-optax`](https://github.com/SamuelMarks/zero-optax)**, **[`zero-chex`](https://github.com/SamuelMarks/zero-chex)**, **[`zero-grain`](https://github.com/SamuelMarks/zero-grain)**, **[`zero-orbax`](https://github.com/SamuelMarks/zero-orbax)**: Optimization schedules, assertions, data pipelines, and checkpoint loading.
  - **[`zero-zoo`](https://github.com/SamuelMarks/zero-zoo)**: Cross-framework golden seed test suite verifying float-for-float equivalence across all frontends and backend targets.

---

## Key Features

- **Minimal External Dependencies & Tier-1 Structural Protocols:** Relies strictly on `pydantic` and `zstandard` at runtime (externalized in `requirements.txt`, `requirements-dev.txt`, and `requirements-test.txt` via `hatch-requirements-txt`), exposing `@typing.runtime_checkable` structural `Protocol` contracts (`DTypeLikeProtocol`, `DeviceLikeProtocol`, `SymbolicNodeProtocol`, `SymbolicIntWrapperProtocol` / `SymbolicDimProtocol`, `CustomRuleHandleProtocol`, `LoopOptionsProtocol`, `MeshLikeProtocol`, `ArrayBufferProtocol`, `SubgraphLikeProtocol` in `ml_switcheroo_ir.protocols`) alongside `IRGraph` / `IRNode` aliases, `LogicalNode.strides`, and `LogicalGraph` `annotations`, `metadata`, and `sorted_nodes`.
- **Algebraic Typeclass Witnesses, Closed ADTs & Cumulative Proof-Carrying IR (`v0.0.12`):** Explicit frozen typeclass witness dictionaries (`Eq`, `Ord`, `HashableWitness`, `Semigroup`, `Monoid`, `Semiring`, `Ring`, `BoundedLattice`, `NonEmpty`, `Codec`, `JsonCodec`, `Pretty`, `PythonExprEmit`, `EndoRewrite`, `RecursiveFold` in `ml_switcheroo_ir.typeclasses`), closed ADTs (`IrDomainError`, `SymExpr`, `AttrTerm`, `Result[E, A] = Ok | Err`, total non-empty Applicative `Validation[NonEmpty[E], A] = Valid | Invalid`) enforced with `typing_extensions.assert_never`, pure canonical domain lookup (`resolve_canonical_op_domain`), zero-cost domain identifiers (`NodeId`, `SsaValueName`, `DialectDomain`, `OpName`, `NonBoolInt`, `PortRef` in `ml_switcheroo_ir.identifiers`), deeply immutable `FrozenLogicalGraph` (`freeze_graph` / `thaw_graph`), proof-preserving passes (`AcyclicGraphPass`, `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`), extensible `ShapeInferenceRuleRegistry`, and covariant cumulative phantom phase witnesses (`ProvenGraph[FullyVerifiedPhase]` in `ml_switcheroo_ir.proofs`) with a zero-thaw 1-node eager validation fast-path.
- **Dual-Mode Graph Topology:** Unified graph representation supporting both implicit input wiring (`LogicalNode.inputs`) and immutable first-class directed edges (`LogicalGraph.edges: tuple[LogicalEdge, ...]`). Nodes are stored in a `NodeDict` keyed by `node.id` and can be accessed via dictionary lookup (`graph["node_id"]`), integer index (`graph.nodes[0]`), or `graph.iter_nodes()` / `graph.nodes_list`.
- **Multi-Output & SSA Value Support:** Accurate modeling of nodes that emit multiple SSA outputs (e.g., `Split`, `BatchNorm`, `custom_call`, or multi-result MLIR operations) via `LogicalNode.outputs` and `graph.get_output_producer()`.
- **Nested Subgraphs & Autodiff Sentinels:** Recursive hierarchical subgraphs in `LogicalNode.subgraphs` supporting control-flow constructs (`Loop`, `If`), custom autodiff (`bwd`, `jvp`), checkpointed computational regions, and first-class cotangent sentinels (`ZeroTangent`, `NoTangent` in domain `ml.switcheroo.ad`).
- **Symbolic Shape Algebra & Constraint Solving (`ml_switcheroo_ir.shapes`):** Expression ASTs (`SymVar`, `SymConst`, `SymBinaryOp`, `SymUnaryOp`, `SymPiecewise`, `SymInt`), multivariate polynomial canonicalization (`Polynomial`), algebraic constraint solving (`SymbolicSolver`, `SymbolicConstraintTracker`), NumPy-compliant symbolic broadcasting, and `ShapeTracker` propagation.
- **Distributed Sharding, Pipeline & WebRTC Topologies:** First-class tensor parallelism via `LogicalMesh`, `PartitionSpec`, and `LogicalAxis`; pipeline schedules and microbatch dependencies via `PipelineTopologyConfig`; browser/edge peer coordination via `WebRTCSignalingTopology`; SPMD sharding propagation validation, pipeline progression checks, and closed-form analytical communication cost estimation (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `P2P`).
- **Extensive Precision & Quantization Types (`DType`):** Standard floats and ints, sub-byte formats (`int4`, `uint4`, `int2`), modern FP8 types (`float8_e4m3fn`, `float8_e5m2`), complex numbers (`complex64`, `complex128`), and quantization invariant auditing.
- **Multi-Dialect Schema Registries:**
  - **ONNX Canonical Dialect (`ai.onnx`):** 230 grounded entries (canonical ONNX 1.24.0 operators in `ai.onnx` and `ai.onnx.ml`) hydrated directly from `ml-ecosystem-snapshots` (`v0.0.10`) with zero hallucinated attributes or parameters and zero tracked `.json` files in `ml-switcheroo-ir`.
  - **Modern Custom, State, Collective, Quantization & Autodiff Primitives:** Pre-registered schemas in `ml.switcheroo.custom` (`RMSNorm`, `RMSNormBackward`, `SwiGLU`, `RoPE`, `FlashAttention`, `PagedAttention`, `RaggedPagedAttention`, `VisionPatchEmbedding`, `LayerNorm`, `GroupNorm`, `GELU`, `EmbeddingLookup`, `ScaledDotProductAttention`), `ml.switcheroo.state` / `state` (`ReadVariable`, `AssignVariable`, `ScatterUpdate`), `collective` / `ml.switcheroo.collective` (`all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`), `quantization` / `ml.switcheroo.quant` (`block_quantize`, `dequantize_grouped_int4`), and `ml.switcheroo.ad` / `ad` (`ZeroTangent`, `NoTangent`).
  - **Framework & Universal Abstract Catalogs:** Universal Operation Definition Language (`ODL_CATALOG`, `get_abstract_op`), PyTorch ATen (`ATEN_REGISTRY`), Python Array API (`ARRAY_API_REGISTRY`), Chex (`CHEX_REGISTRY`), Grain (`GRAIN_REGISTRY`), Orbax (`ORBAX_REGISTRY`, `orbax` / `orbax.checkpoint`), and Optax (`OPTAX_REGISTRY`).
  - **StableHLO Dialect (`stablehlo`):** 118 grounded StableHLO 1.20.0 compiler operations with structured attribute schemas (`DotDimensionNumbersAttr`, `ConvDimensionNumbersAttr`, `GatherDimensionNumbersAttr`, `ScatterDimensionNumbersAttr`, `ComparisonDirectionAttr`, `PrecisionAttr`).
  - **Core MLIR Dialects:** Schema awareness and operand/attribute checking for `arith`, `math`, `tensor`, `linalg`, `scf`, and `func`.
  - **GPU Accelerator ISAs & Shader Dialects:** WebGPU WGSL (qualifiers, workgroup limits, 16-byte alignment/stride), AMD RDNA3 (GFX11 VOPD dual-issue pairing matrix), NVIDIA SASS (scoreboard latency hazard detection), NVIDIA PTX (`nvidia_ptx`), Apple Metal (`metal_msl`), WebAssembly SIMD (`wasm_simd`), and WebGL (`webgl`).
- **Native Pure-IR Graph Transformations:** Pure Python, framework-agnostic passes in `ml_switcheroo_ir.transforms`: Dead Code Elimination (DCE) preserving side-effects/mutating ops, Common Subexpression Elimination (CSE) via value-numbering attribute hashing, and Symbolic Shape Propagation/Constant Folding.
- **Zero-Hallucination Parameter & Weight Translation:** `ParameterTranslationEngine` maps parameters, attribute dictionaries, weight names (`translate_weight_name`), conv weight permutations (`permute_conv_weights`), and QKV projections (`split_qkv_weights`, `merge_qkv_weights`) across frameworks (`torch`, `jax`, `flax_nnx`, `keras3`, `mlx`, `tf`, `optax`, `orbax`, `chex`, `grain`, `onnx`, `stablehlo`, `numpy`) driven by `concept_map.json`.
- **High-Throughput Streaming & Compressed I/O:** Stream graphs directly to writable streams (`graph.to_stream(fp)`) and transparently read/write compressed files (`.gz` and `.zst`) without memory spikes.
- **Ghost Protocol v2 Integration:** Data models (`GhostRef`, `ExtendedGhostRef`, `GhostIsaRef`, `GhostMlirRef`, `GhostPythonRef`) bridging hardware instructions, MLIR traits, and framework snapshots.
- **Anti-Hallucination Grounding Validator:** `GroundingValidator` audits IR graphs against formal manifests from `ml-ecosystem-snapshots` (supporting `ML_ECOSYSTEM_SNAPSHOTS_DIR` and `ML_FRAMEWORK_SNAPSHOTS_DIR`), computing hallucination scores and surfacing typo suggestions.
- **JSON Schema, TypeScript & Python Code Generation:** Emits Draft 2020-12 conforming JSON Schemas (across 7 core models), TypeScript interfaces (`generate_typescript_definitions()`), and executable Python graph-builder source code (`export_to_python()`).
- **Static Compliance & Coverage Analysis:** Built-in CLI command to AST-scan downstream codebases and score compliance against IR interfaces and canonical dialects.

---

## Installation

```bash
pip install ml-switcheroo-ir
```

Or with `uv`:

```bash
uv add ml-switcheroo-ir
```

---

## Quick Start

### 1. Building a Logical Graph

```python
from ml_switcheroo_ir import (
    DType,
    LogicalGraph,
    LogicalMesh,
    LogicalNode,
    PartitionSpec,
    topological_sort,
)

# 1. Create a distributed device mesh
mesh = LogicalMesh(shape={"data": 4, "model": 2})

# 2. Define compute nodes with multi-dimensional sharding
input_node = LogicalNode(
    id="input_x",
    op_type="Input",
    domain="ai.onnx",
    attributes={"dtype": DType.float32.value},
    sharding=PartitionSpec(axes=("data", None)),
)

norm_node = LogicalNode(
    id="norm1",
    op_type="RMSNorm",
    domain="ml.switcheroo.custom",
    attributes={"eps": 1e-6},
    inputs=["input_x", "norm1_w"],
    outputs=["norm1_out"],
)

proj_node = LogicalNode(
    id="proj1",
    op_type="Gemm",
    domain="ai.onnx",
    attributes={"alpha": 1.0, "beta": 1.0, "transB": 1},
    inputs=["norm1_out", "proj1_w"],
    outputs=["proj1_out"],
    sharding=PartitionSpec(axes=(None, "model")),
)

# 3. Assemble and inspect the graph (nodes map node.id -> LogicalNode)
graph = LogicalGraph(
    name="TransformerBlock",
    nodes={"input_x": input_node, "norm1": norm_node, "proj1": proj_node},
    initializers={"norm1_w": [1.0, 1.0], "proj1_w": [[0.5, 0.5], [0.25, 0.25]]},
    outputs=["proj1_out"],
    mesh=mesh,
)

# 4. Topologically sort the computation graph
ordered_nodes = topological_sort(graph)
print([node.id for node in ordered_nodes])
# Output: ['input_x', 'norm1', 'proj1']

# 5. Access first-class edges derived from data flow
for edge in graph.edges:
    print(f"{edge.source} -> {edge.target}")
# Output:
# input_x -> norm1
# norm1_w -> norm1
# norm1_out -> proj1
# proj1_w -> proj1
```

### 2. Validating Against Operator Schemas

`Validator.validate*` methods are **side-effect-free by default** (`populate_defaults=False`): they never mutate `node.attributes` unless `populate_defaults=True` or `validator.populate_defaults(node)` is explicitly requested.

```python
from ml_switcheroo_ir import LogicalGraph, LogicalNode
from ml_switcheroo_ir.validator import Validator

# 1. Validate a single operator node against its canonical schema
attn_node = LogicalNode(
    id="attn",
    op_type="FlashAttention",
    domain="ml.switcheroo.custom",
    attributes={"causal": True, "scale": 0.125},
    inputs=["Q", "K", "V"],
    outputs=["attn_out"],
)

validator = Validator()
node_errors = validator.validate_node(attn_node)

if not node_errors:
    print("Node conforms perfectly to the canonical operator schema!")
else:
    for err in node_errors:
        print(f"[{err.level.value}] {err.node_id}: {err.message}")

# 2. Or validate an entire computational graph with its inputs and edges
q_node = LogicalNode(id="Q", op_type="Input")
k_node = LogicalNode(id="K", op_type="Input")
v_node = LogicalNode(id="V", op_type="Input")

graph = LogicalGraph(
    nodes={"Q": q_node, "K": k_node, "V": v_node, "attn": attn_node},
    outputs=["attn_out"],
)

graph_errors = validator.validate_graph(graph)
if not graph_errors:
    print("Graph conforms perfectly to the canonical operator schema!")
else:
    for err in graph_errors:
        print(f"[{err.level.value}] {err.node_id}: {err.message}")
```

### 3. Anti-Hallucination Grounding with `ml-ecosystem-snapshots`

```python
from ml_switcheroo_ir.validator import audit_graph_grounding

# Audit a model graph against official framework snapshots
report = audit_graph_grounding(graph, snapshots_path="path/to/snapshots.json")

print(f"Grounded: {report.grounded_count}/{report.total_nodes}")
print(f"Hallucination Score: {report.hallucination_score:.1%}")

for diagnostic in report.diagnostics:
    print(f"Diagnostic: {diagnostic.message}")
```

### 4. Deterministic JSON Serialization & Compressed Storage

```python
# Export to canonical JSON with sorted keys and explicit edge mappings
json_payload = graph.to_json(indent=2)

# Seamlessly deserialize from canonical JSON or streaming text/binary IO
restored_graph = LogicalGraph.from_json(json_payload)
assert len(restored_graph) == len(graph)

# High-throughput compressed disk I/O (gzip or zstandard)
graph.to_file("model.json.gz")
disk_graph = LogicalGraph.from_file("model.json.gz")
assert len(disk_graph) == len(graph)
```

### 5. Native Pure-IR Graph Transformations

```python
from ml_switcheroo_ir import (
    eliminate_common_subexpressions,
    eliminate_dead_nodes,
    propagate_shapes_and_constants,
)

# Eliminate dead nodes (preserving side-effecting operations like Print or custom_call)
clean_graph = eliminate_dead_nodes(graph)

# Eliminate identical redundant computations
deduped_graph = eliminate_common_subexpressions(clean_graph)

# Propagate static shapes and fold constant subgraphs
optimized_graph = propagate_shapes_and_constants(deduped_graph)
```

### 6. Zero-Hallucination Parameter & Weight Translation

```python
from ml_switcheroo_ir.translation import ParameterTranslationEngine

engine = ParameterTranslationEngine()

# Translate PyTorch normalization parameters to TensorFlow
tf_attrs = engine.translate_attributes(
    operation="normalization",
    attributes={"eps": 1e-5, "weight": 1.0},
    source_framework="torch",
    target_framework="tf",
)
assert tf_attrs == {"epsilon": 1e-5, "gamma": 1.0}

# Translate weight tensor names across frameworks (e.g., PyTorch -> Keras 3)
keras_weight = engine.translate_weight_name(
    layer_type="convolution",
    weight_name="weight",
    source_framework="torch",
    target_framework="keras3",
)
assert keras_weight == "kernel"
```

### 7. Total `Result` / Applicative `Validation` & Proof-Carrying `ProvenGraph`

```python
from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    CANONICAL_OPTIMIZE_PIPELINE,
    AcyclicAndSchemaPhase,
    Ok,
    ProvenGraph,
    Valid,
    prove_acyclic_sorted,
    upgrade_to_schema_valid,
)
from ml_switcheroo_ir.validator import Validator

# 1. Total lossless JSON Codec round-tripping without exceptions
decoded_res = LogicalGraph.from_json_result(graph.to_json())
assert isinstance(decoded_res, Ok)

# 2. Mint FrozenLogicalGraph-backed cumulative phantom phase witnesses
acyclic_res = prove_acyclic_sorted(decoded_res.value)
assert isinstance(acyclic_res, Ok)

optimized_acyclic = ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(acyclic_res.value)
cumulative_res = upgrade_to_schema_valid(optimized_acyclic)
assert isinstance(cumulative_res, Valid)
verified: ProvenGraph[AcyclicAndSchemaPhase] = cumulative_res.value

# 3. Or run non-empty Applicative schema validation & mutable fixpoint optimization
applicative_check = Validator().validate_graph_applicative(verified.thaw())
assert isinstance(applicative_check, Valid)
optimized = CANONICAL_OPTIMIZE_PIPELINE.apply(applicative_check.value.thaw())
```

---

## Developing Frontends and Backends

### Frontend Contract (`GraphFrontend`)

Frontends (e.g. in `ml-switcheroo` or `zero-pytorch`) implement the `GraphFrontend` protocol to translate source code into a `LogicalGraph`.

```python
from ml_switcheroo_ir import GraphFrontend, LogicalGraph, LogicalNode


class MyCustomFrontend(GraphFrontend):
    def parse_to_graph(self, code: str) -> LogicalGraph:
        # Ingest and map framework operations into canonical IR nodes
        node = LogicalNode(
            id="dense",
            op_type="Gemm",
            domain="ai.onnx",
            attributes={"transB": 1},
            inputs=["x"],
        )
        return LogicalGraph(nodes={"dense": node}, outputs=["dense"])
```

### Backend Contract (`CompilerBackend`)

Backends (e.g., WASM generator, WebGPU shader synthesizers, or MLIR lowering pipelines) implement `CompilerBackend` to consume a `LogicalGraph`.

```python
from ml_switcheroo_ir import CompilerBackend, LogicalGraph


class MyCompilerBackend(CompilerBackend[str]):
    def compile(self, graph: LogicalGraph) -> str:
        # Translate LogicalGraph into target execution payload
        instructions = []
        for node in graph.nodes_list:
            instructions.append(f"emit_{node.domain}_{node.op_type}({node.id})")
        return "\n".join(instructions)
```

---

## CLI Utilities

The package bundles the `ml-switcheroo-ir` command-line utility for CI/CD pipelines, verification, and developer tooling.

### 1. Schema Validation (`validate`)

Validates a serialized graph (`.json`, `.json.gz`, or `.json.zst`) against ONNX, StableHLO, MLIR, ISA, and custom operator registries without mutating node attributes:

```bash
ml-switcheroo-ir validate model.json
ml-switcheroo-ir validate model.json.zst --strict
```

Use `--strict` to treat warnings as errors, or `--custom-ops` to inject custom schemas:

```bash
ml-switcheroo-ir validate model.json --strict --custom-ops my_custom_ops.json
```

### 2. Snapshot Grounding Audit (`ground`)

Audits a graph (`.json`, `.json.gz`, or `.json.zst`) against ground-truth framework snapshots in `../ml-ecosystem-snapshots` to prevent hallucinations:

```bash
ml-switcheroo-ir ground model.json --snapshots-dir ../ml-ecosystem-snapshots
```

### 3. Framework Compliance Checking (`compliance`)

Performs static AST analysis on Python repositories (such as `ml-switcheroo` framework adapters or `zero-*` framework packages) to measure compliance against IR interfaces and operator coverage without importing the code:

```bash
# Measure compliance of a framework adapter
ml-switcheroo-ir compliance path/to/framework/adapter.py

# Output a markdown checklist of missing operations mapped to target definitions
ml-switcheroo-ir compliance path/to/zero_torch/ -m definitions/torch.json -v
```

### 4. Operator Discovery (`list-ops`)

Search the built-in operator registries:

```bash
# List all operators in the ai.onnx domain
ml-switcheroo-ir list-ops --domain ai.onnx

# Regex search for attention or convolution primitives
ml-switcheroo-ir list-ops --search "(Conv|Attention)"
```

### 5. Topological Sorting (`toposort`)

Validates graph acyclicity and prints nodes in deterministic execution order:

```bash
ml-switcheroo-ir toposort model.json
```

### 6. Backend Verification (`verify-backend`)

Ensures a backend class correctly implements the `CompilerBackend` interface:

```bash
ml-switcheroo-ir verify-backend src/my_backend.py CustomBackend
```

### 7. Ghost Snapshot Dump (`dump-snapshot`)

Exports all public package classes, functions, and all 21 built-in operator registries into a GhostRef v2 `SnapshotEnvelope` JSON file (`--output` / `-o`):

```bash
ml-switcheroo-ir dump-snapshot --output schemas_snapshot.json
```

### 8. Schema & TypeScript Export (`export-schema`)

Exports JSON Schema definitions (`--out-dir` / `-o`) and TypeScript interfaces (`--typescript` / `--ts`) for downstream consumers:

```bash
# Export JSON schemas
ml-switcheroo-ir export-schema --out-dir schemas/

# Export TypeScript definitions
ml-switcheroo-ir export-schema --typescript --ts-out types.ts
```

---

## Verification & Quality Standards

`ml-switcheroo-ir` is maintained under strict engineering standards:

- **100% Test Coverage:** Function, line, and branch coverage enforced via `pytest --cov --cov-branch --cov-fail-under=100` and `scripts/check_function_coverage.py`.
- **100% Documentation Coverage:** Every public class, method, function, parameter, and return value documented in Google style and verified via `interrogate --fail-under=100` and `scripts/check_docs.py`.
- **Strict Static Typing & Anti-Reflection:** Verified with `mypy --strict` (with `disallow_any_decorated = true`), `ruff`, and `scripts/lint_typing.py` (enforcing zero `Any`, `object`, `cast`, `# type: ignore`, `# noqa` or bare `assert` in `src/`, `if TYPE_CHECKING: ... else:` blocks, `getattr`/`setattr`, dunder attribute accesses, or dynamic code execution).
- **Minimal Runtime Dependencies:** Relies on a minimal set of core dependencies.

Run the test and verification suite locally:

```bash
# 1. Run tests with strict 100% function, line, and branch coverage
./run_test_coverage.sh

# 2. Verify 100% documentation coverage and granular AST docstring signatures
interrogate -vv -f 100 -M -i -c pyproject.toml src scripts tests
python3 scripts/check_docs.py src scripts tests

# 3. Verify formatting, linting, strict typing, and anti-reflection rules
ruff format --check .
ruff check .
python3 scripts/lint_typing.py
mypy --strict src tests scripts

# 4. Verify empirical snapshot grounding against ../ml-ecosystem-snapshots
python3 scripts/verify_grounding.py --strict --ecosystem-snapshots-dir ../ml-ecosystem-snapshots
```

---

## Architectural Documentation

For deeper details regarding graph design, AST traceback linking, and dialect mappings, consult:

- [ARCHITECTURE.md](ARCHITECTURE.md): Full ecosystem architecture and data flow sequences.
- [USAGE.md](USAGE.md): Comprehensive usage, API reference, distributed modeling, and developer recipes.
- [docs/DIALECT.md](docs/DIALECT.md): ONNX dialect mapping rules for frontends.

---

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
