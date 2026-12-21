**Current Repository Context:** You are viewing the unified architecture documentation from within the `ml-switcheroo-ir` repository.

# Abstract ML Machine Ecosystem Architecture

*Note: This architecture document is shared across all repositories in the `zero-*`, `ml-switcheroo-*`, and `ml-ecosystem-snapshots` ecosystem to provide comprehensive technical context on how the frameworks, compilers, and verification engines interoperate.*

---

## 1. The $N \times M$ Translation Problem

The Abstract ML Machine compiler ecosystem is designed to solve the classical $N \times M$ translation bottleneck in machine learning. In the absence of a canonical representation, supporting $N$ machine learning frameworks (Flax, Keras, PyTorch, MLX, JAX, TensorFlow) across $M$ execution targets (WASM, WebGPU, StableHLO, MLIR, AMD RDNA, NVIDIA SASS) requires $N \times M$ bespoke, point-to-point translators.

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

By decoupling ingestion from code generation through a strictly validated, language-agnostic Intermediate Representation (`ml-switcheroo-ir`), the complexity collapses to $N + M$.

This architecture establishes a source-to-source and source-to-binary compilation pipeline built with **minimal external runtime dependencies** (`pydantic` and `zstandard`, with `black` optional via `ml-switcheroo-ir[format]`).

---

## 2. Ecosystem Repository Taxonomy

The ecosystem enforces a strictly layered, hierarchical dependency DAG. Circular dependencies are strictly forbidden:
- **Tier 0 (`ml-switcheroo-types`)**: Zero-internal-dependency pure algebraic types, typeclasses, ADTs, Ghost Protocol schemas, `OpSchema`, and symbolic shape algebra (`pydantic` and `typing_extensions` only; zero `.json` files).
- **Tier 1 (`ml-ecosystem-snapshots`)**: Single authoritative home of all framework/compiler/ISA JSON snapshots and `concept_map.json`, depending strictly on `ml-switcheroo-types`.
- **Tier 2 (`ml-switcheroo-ir`)**: Logical graph IR (`LogicalGraph`, `FrozenLogicalGraph`, `ProvenGraph`), graph rewrites, and grounding engines depending cleanly on `ml-switcheroo-types` and `ml-ecosystem-snapshots` with zero tracked `.json` files.

```mermaid
graph TD
    subgraph Tier 0: Pure Algebraic Types
        TYPES[ml-switcheroo-types]
    end

    subgraph Tier 1: Ground-Truth Snapshots
        SNAPS[ml-ecosystem-snapshots]
    end

    subgraph Tier 2: Logical Graph IR
        IR[ml-switcheroo-ir]
    end

    subgraph Tier 2: Tracing & AD Engine
        COMP[ml-switcheroo-compiler]
    end

    subgraph Transpilation & Syntactic Adapters
        SW[ml-switcheroo]
    end

    subgraph Tier 3: Primary Frontends
        ZJ[zero-jax]
        ZP[zero-pytorch]
        ZK[zero-keras]
        ZM[zero-mlx]
        ZPX[zero-pax]
    end

    subgraph Tier 4: Ecosystem Libraries & Coupled Frontends
        ZT[zero-tensorflow]
        ZC[zero-chex]
        ZF[zero-flax]
        ZG[zero-grain]
        ZO[zero-optax]
        ZOB[zero-orbax]
    end

    subgraph Tier 5: Verification & Golden Seeds
        ZZ[zero-zoo]
    end

    SNAPS -->|Depends On Ghost & Typeclass Kernel| TYPES
    IR -->|Depends On| TYPES
    IR -->|Hydrates Snapshots From| SNAPS
    COMP -->|Depends On| IR
    SW -->|Depends On IR, Snapshots & Compiler| IR
    SW -->|Depends On| SNAPS
    SW -->|Depends On| COMP

    ZJ -->|Depends On| COMP
    ZP -->|Depends On| COMP
    ZK -->|Depends On| COMP
    ZM -->|Depends On| COMP
    ZPX -->|Depends On| COMP

    ZT -->|Depends On| ZK
    ZC -->|Depends On| ZJ
    ZF -->|Depends On| ZJ
    ZG -->|Depends On| ZJ
    ZO -->|Depends On| ZJ
    ZOB -->|Depends On| ZJ

    ZZ -.->|Tests Golden Equivalence| ZF
    ZZ -.->|Tests Golden Equivalence| ZP
    ZZ -.->|Tests Golden Equivalence| ZK
    ZZ -.->|Tests Golden Equivalence| ZJ
    ZZ -.->|Tests Golden Equivalence| ZT
    ZZ -.->|Tests Golden Equivalence| ZG
```

### Acyclic Release Pipeline

1. **Wave 00 (Tier 0 -- Sequential):** Release `ml-switcheroo-types` (`v0.0.2`) with zero internal ecosystem dependencies and zero `.json`/`.yaml` files.
2. **Wave 01 (Tier 1 -- Sequential):** Release `ml-ecosystem-snapshots` (`v0.0.11`), centralizing all framework/compiler/ISA JSON snapshots, ODL YAML specs, and all 21 `catalogs/*_ops.json` manifests on top of `ml-switcheroo-types==0.0.2`.
3. **Wave 02 (Tier 2 Graph IR -- Sequential):** Release `ml-switcheroo-ir` (`v0.0.12`) depending cleanly on `ml-switcheroo-types==0.0.2` and `ml-ecosystem-snapshots==0.0.11` with zero `.json` or data `.yaml` files.
4. **Wave 03 & Wave 04 (Tracing Compiler & Transpiler -- Sequential):** Release `ml-switcheroo-compiler` (`v0.0.7`) and `ml-switcheroo` (`v0.0.7`).
5. **Waves 05–10 (Frontends & Golden Verification):** Release `zero-{jax,pytorch,mlx,keras,pax}`, `zero-{tensorflow,chex,flax,grain,optax,orbax}`, and certify numerical + `ProvenGraph[FullyVerifiedPhase]` parity in `zero-zoo`.

### Component Breakdown

1. **`ml-switcheroo-types` (v0.0.2, Tier 0)**:
   The zero-internal-dependency pure algebraic kernel (`pydantic` and `typing_extensions` only; zero `.json`/`.yaml` files). Defines explicit frozen typeclass witnesses (`Eq`, `Ord`, `HashableWitness`, `Semigroup`, `Monoid`, `Semiring`, `Ring`, `BoundedLattice`, `NonEmpty`, `Codec`, `Pretty`, `EndoRewrite`, `RecursiveFold`), closed ADTs (`IrDomainError`, `SymExpr`, `AttrTerm`, `Result`, `Validation[NonEmpty[E], A]`), domain identifiers, `DType`/`Device`, `LogicalMesh`/`PartitionSpec`/pipeline & WebRTC topologies, Ghost Protocol v2 models, `OpSchema`/`SchemaRegistry`, symbolic shape algebra, and compliance/translation contracts.
2. **`ml-ecosystem-snapshots` (v0.0.11, Tier 1)**:
   The single authoritative ground-truth database depending strictly on Tier-0 `ml-switcheroo-types`. Centralizes all empirical framework/compiler/ISA JSON snapshots, ODL YAML catalogs, `concept_map.json`, and all 21 canonical `catalogs/*_ops.json` dialect manifests.
3. **`ml-switcheroo-ir` (v0.0.12, Tier 2)**:
   The zero-JSON proof-carrying computation graph intermediate representation depending on `ml-switcheroo-types` (`v0.0.2`) and `ml-ecosystem-snapshots` (`v0.0.11`). Defines `LogicalNode`, `LogicalEdge`, `LogicalGraph`, deeply immutable `FrozenLogicalGraph` (`freeze_graph` / `thaw_graph`), covariant cumulative `ProvenGraph[FullyVerifiedPhase]` phantom proofs, autodiff sentinels (`ZeroTangent`, `NoTangent`), 21 multi-dialect schema registries hydrated directly from `ml_ecosystem_snapshots.catalogs`, proof-preserving IR graph passes (`ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`), `ParameterTranslationEngine`, JSON Schema / TypeScript / Python code generation (`export.py`), and `GroundingValidator`, while preserving 100% backwards-compatible re-exports of Tier-0 symbols.
4. **`ml-switcheroo-compiler` (Tier 2)**:
   The computational execution engine. Features:
   - **`TracerTape`**: Thread-safe AOT tracing leveraging `threading.local`.
   - **`ProxyTensor`**: Overloaded Python math dunders capturing eager operations into computational tape records.
   - **AD Engine (`compiler.grad`)**: Reverse-mode automatic differentiation, topological sorting, gradient accumulation, and exact mathematical Vector-Jacobian Products (VJPs).
   - **Optimizations**: Static Shape Inference (matching NumPy broadcast rules), Dead Code Elimination (DCE), and Common Subexpression Elimination (CSE).
5. **`ml-switcheroo` (Transpilation Layer)**:
   The source-to-source Python CST/AST transformation and framework adapter layer. Rewrites concrete framework calls into canonical IR invocations or cross-compiles between framework syntaxes.
6. **`zero-*` Frontends (Tiers 3 & 4)**:
   Pure-Python, minimal-dependency implementations mirroring official APIs:
   - **`zero-jax`**: Functional array operations (`jnp`, `lax`, `jit`, `grad`, `vmap`) using PyTree flattening to route state into the compiler tape.
   - **`zero-flax`**: Neural network module abstraction (`Dense`, `Conv`, `Attention`) and `nnx` state functionalization.
   - **`zero-pytorch` / `zero-keras` / `zero-tensorflow` / `zero-mlx`**: Stateful object-oriented APIs dynamically lifted to functional graphs via the compiler's `lift_state` pass.
   - **`zero-optax` / `zero-chex` / `zero-grain` / `zero-orbax`**: Optimization schedules, test assertions, deterministic data loaders, and checkpoint persistence.
7. **`zero-zoo` (Tier 5)**:
   The verification proving ground. Houses identical model architectures (MLPs, ResNets, Micro-Transformers / NanoGPT) authored identically across all `zero-*` frontends. Headless CI executes deterministic training runs asserting `.allclose()` float-for-float equivalence ("Golden Seeds") across frontends and downstream compiled artifacts.

---

## 3. Deep Dive: `ml-switcheroo-ir` Core Architecture

`ml-switcheroo-ir` acts as the strict contract between ingestion frontends and synthesis backends. It is designed around modularity, mathematical rigor, and anti-hallucination validation.

All 21 dialect registries (`ai.onnx`, `stablehlo`, `mlir.*`, `ml.switcheroo.*`, framework catalogs, and GPU ISAs) and parameter concept mappings are empirically grounded against `ml-ecosystem-snapshots` (`v0.0.11`, verified strictly via `scripts/verify_grounding.py --strict`). Operator schema catalogs live exclusively inside `ml_ecosystem_snapshots.catalogs` (`*_ops.json`) and are lazily hydrated under `REGISTRY_LOCK` so `ml-switcheroo-ir` maintains **zero `.json` and zero data `.yaml` files** with zero import-time disk I/O.

```mermaid
classDiagram
    direction TB

    class LogicalMesh {
        +shape: dict[str, int]
        +webrtc_topology: WebRTCSignalingTopology | None
    }

    class LogicalGraph {
        +name: str
        +nodes: NodeDict
        +inputs: list[str]
        +input_specs: dict[str, TensorSpec]
        +outputs: list[str]
        +initializers: dict[str, InitializerValue]
        +attributes: dict[str, AttributeValue]
        +annotations: dict[str, AttributeValue]
        +metadata: dict[str, AttributeValue | LoopOptionsProtocol | None]
        +loop_options: dict[str, AttributeValue] | LoopOptionsProtocol | None
        +mesh: LogicalMesh | MeshLikeProtocol | AttributeValue
        +pipeline_topology: PipelineTopologyConfig | None
        +sorted_nodes: list[LogicalNode] | None
        +edges: tuple[LogicalEdge, ...]
        +nodes_list: list[LogicalNode]
        +iter_nodes() Iterator[LogicalNode]
        +from_json_result(payload) Result[CodecError, LogicalGraph]
    }

    class FrozenLogicalGraph {
        +name: str
        +nodes: tuple[tuple[NodeId, FrozenLogicalNode], ...]
        +edges: tuple[FrozenLogicalEdge, ...]
        +inputs: tuple[str, ...]
        +outputs: tuple[str, ...]
    }

    class ProvenGraph~PhaseT~ {
        +frozen_graph: FrozenLogicalGraph
        +ordered_node_ids: tuple[NodeId, ...]
        +ordered_nodes: tuple[LogicalNode, ...]
        +ordered_frozen_nodes: tuple[FrozenLogicalNode, ...]
        +thaw() LogicalGraph
    }

    class LogicalNode {
        +id: str
        +op_type: str
        +domain: str
        +version: int
        +attributes: dict[str, AttributeValue]
        +inputs: list[str]
        +outputs: VersionedOutputList
        +shape_metadata: tuple[DimensionType, ...] | None
        +dtype: DType | None
        +output_specs: list[TensorSpec]
        +sharding: PartitionSpec | str | dict[str, AttributeValue] | None
        +subgraphs: dict[str, LogicalGraph | AttributeValue]
        +device: str | DeviceLikeProtocol | None
        +stream: str | int | None
        +strides: tuple[int, ...] | None
        +source_ast_ref: str | int | None
    }

    class ZeroTangent {
        +op_type: "ZeroTangent"
        +domain: "ml.switcheroo.ad"
    }

    class NoTangent {
        +op_type: "NoTangent"
        +domain: "ml.switcheroo.ad"
    }

    class LogicalEdge {
        +source: str
        +target: str
        +source_idx: int | None
        +target_idx: int
        +value_name: str | None
    }

    LogicalGraph o-- LogicalMesh : mesh
    LogicalGraph *-- LogicalNode : nodes
    LogicalGraph *-- LogicalEdge : edges
    ProvenGraph *-- FrozenLogicalGraph : frozen_graph
    LogicalNode <|-- ZeroTangent
    LogicalNode <|-- NoTangent
```

### 3.1. Dual-Mode Topology, `NodeDict` Semantics, Autodiff Sentinels & Symbolic Shapes

`LogicalGraph` offers a dual-access pattern ensuring strict invariants and high-performance graph manipulation:
- **`NodeDict` Storage & Sequence Protocol**: Nodes are stored canonically in `NodeDict` (enforcing `key == node.id` on every insertion/update, including `setdefault`, `popitem`, and `|=`), providing $O(1)$ key lookups by ID alongside integer indexing (`graph.nodes[0]`), `graph.iter_nodes()`, and `.nodes_list` in deterministic insertion order.
- **Immutable Derived Edges**: Directed edges are derived dynamically via `.edges` as an immutable `tuple[LogicalEdge, ...]` (preventing silent mutation loss from `.append(...)`) and streamed lazily via `graph.iter_edges()`. Explicit wiring via `graph.add_edge(...)` validates target existence and synchronizes `source_idx` / `target_idx` into `target_node.inputs`.
- **Multi-Output & SSA Resolution**: Operations producing multiple output values (such as ONNX `Split`, `BatchNorm`, or MLIR multi-results) declare explicit SSA output names in `LogicalNode.outputs` (backed by `VersionedOutputList`, invalidating cached producer maps on any in-place mutation or reassignment across any node in the graph). Downstream nodes reference outputs by SSA name or `node_id:port`, and `LogicalGraph.get_output_producer(output_name)` resolves the producing node.
- **Nested Subgraphs & Autodiff Sentinels**: First-class support for hierarchical control flow (`body`, `then`, `else`), custom autodiff (`bwd`, `jvp`), activation checkpointing via `LogicalNode.subgraphs`, graph-level `attributes` and `loop_options`, and typed cotangent sentinels (`ZeroTangent`, `NoTangent` in domain `ml.switcheroo.ad`).
- **Symbolic Shape Algebra (`ml_switcheroo_ir.shapes`)**: First-class symbolic dimension expressions (`SymVar`, `SymConst`, `SymBinaryOp`, `SymUnaryOp`, `SymPiecewise`, `SymInt`), multivariate `Polynomial` canonicalization (including non-negative integer exponentiation `**`), algebraic affine constraint solving (`SymbolicSolver`, `SymbolicConstraintTracker`), recursive `parse_symbolic_expr` (`abs`, `min`, `max`), and pure `ShapeTracker` graph shape inference routed through the unified `SHAPE_TRANSFER_REGISTRY`.
- **High-Throughput $O(\text{max\_node\_size})$ Streaming & Compression**: Graphs support lossless tagged serialization (`bytes`, `SymNode`, `SymInt`, `DType`, `TensorShape`, `TensorSpec`, `ZeroTangent`, `NoTangent`, `attributes`, `loop_options`), streaming emission (`to_stream` iterating edges and initializers lazily in $O(\text{max\_node\_size})$ heap memory), and compressed disk I/O (`to_file`, `from_file` for `.json`, `.json.gz`, and `.json.zst`).

### 3.2. Distributed Sharding, Pipeline/WebRTC Topologies, Collective Semantics & Cost Modeling

Distributed deep learning architectures require explicit tensor partitioning and verifiable collective communication:
- **`LogicalMesh`, `PartitionSpec` & `WebRTCSignalingTopology`**: Defines multi-dimensional device clusters (e.g., `{"data": 4, "model": 2}`), maps tensor dimensions to named mesh axes or multi-axis tuples (e.g., `("data", None)` or `(("data", "model"),)`), and optionally configures browser/edge peer signaling topologies (`WebRTCSignalingTopology`, `WebRTCPeerConfig`, connectivity matrices, and buffer watermarks).
- **`PipelineTopologyConfig`**: Models microbatch splitting strategies (`MicrobatchSplittingConfig`), stage-to-device mappings (`MeshMappingConfig`), inter-stage transport protocols (`StageCommunicationConfig`), stage dependencies (`DependencyConfig`), and multi-phase schedules (`PipelineScheduleConfig`, `SchedulePhaseConfig` such as warmup/1F1B/cooldown).
- **SPMD Sharding Propagation Invariants (`validate_sharding_propagation`)**:
  - *Elementwise Operations*: Verifies that binary and unary elementwise operators strictly preserve sharding specifications across operands and results.
  - *Contraction & Matrix Multiplication*: Preserves non-contracting spatial axes and ensures contracting dimensions conform to parallel reduction rules.
  - *Reductions*: Verifies that reduced tensor axes transition from partitioned to replicated (`None`).
- **Pipeline Parallelism & Activation Checkpointing (`validate_pipeline_and_checkpointing`)**:
  - Validates sequential forward stage progression, reverse stage ordering in backward passes, and explicit Point-to-Point (P2P) communication boundary crossings.
  - Verifies activation checkpoint scopes (`recompute`, `offload`, `save`, `full`, or boolean flags on `activation_checkpoint` / `checkpoint_policy`).
- **Analytical Collective Communication Cost Modeling (`estimate_communication_volume`, `estimate_graph_communication_volume`)**:
  - Analytically calculates byte-level data transfer volumes for distributed collectives:
    - $\text{AllReduce}$: $2 \cdot \frac{N-1}{N} \cdot S$
    - $\text{AllGather}$: $\frac{N-1}{N} \cdot S$
    - $\text{ReduceScatter}$: $\frac{N-1}{N} \cdot S$
    - $\text{AllToAll}$: $\frac{N-1}{N} \cdot S$
    - $\text{P2P} / \text{Send} / \text{Recv}$: $S$

### 3.3. Quantization & Precision Model (`DType`)

The `DType` enumeration provides complete coverage for modern deep learning compute formats:
- **Standard Floating Point**: `float32`, `float16`, `bfloat16`, `float64`.
- **Modern FP8**: `float8_e4m3fn`, `float8_e4m3b11fnuz`, `float8_e5m2`, `fp8_e4m3fn`, `fp8_e4m3fnuz`, `fp8_e5m2`, `fp8_e5m2fnuz`.
- **Integer Precisions**: `int64`, `int32`, `int16`, `int8`, `uint64`, `uint32`, `uint16`, `uint8`.
- **Sub-Byte Formats**: `int4`, `uint4`, `int2`, `qint8`, `quint8`, `qint4`.
- **Complex & Logical**: `complex64`, `complex128`, `bool`, `string`, `object`.
- **Quantization Validation Invariants (`validate_quantization`)**: Audits `QuantizeLinear`, `DequantizeLinear`, `quantization.block_quantize`, and `quantization.dequantize_grouped_int4` primitives, verifying scale/zero-point tensor type compatibility, axis alignment, symmetric/asymmetric bounds, and sub-byte packing invariants.

### 3.4. Multi-Dialect Schema Registries

The IR incorporates built-in, minimal-dependency schema registries across deep learning, compiler, and hardware ISA levels:
1. **Canonical ONNX (`ai.onnx`)**:
   Contains 230 grounded entries (canonical ONNX 1.24.0 operators in `ai.onnx` and `ai.onnx.ml`) derived and verified against the official ONNX specification and upstream `ml-ecosystem-snapshots` (`v0.0.11`), with zero hallucinated parameters or attributes. Validates required/optional attributes, type constraints, and operand arities without requiring `onnx` at runtime.
2. **Modern Custom, State, Collective & Quantization Primitives**:
   - **Modern Neural (`ml.switcheroo.custom`)**: `RMSNorm`, `RMSNormBackward`, `SwiGLU`, `RoPE`, `FlashAttention`, `PagedAttention`, `RaggedPagedAttention`, `VisionPatchEmbedding`, `LayerNorm`, `GroupNorm`, `GELU`, `EmbeddingLookup`, and `ScaledDotProductAttention`.
   - **State Mutation (`ml.switcheroo.state`)**: `ReadVariable`, `AssignVariable`, and `ScatterUpdate`.
   - **Distributed Collectives (`collective`)**: `collective.all_reduce`, `collective.all_gather`, `collective.reduce_scatter`, and `collective.all_to_all`.
   - **Block & Grouped Quantization (`quantization`)**: `quantization.block_quantize` and `quantization.dequantize_grouped_int4`.
3. **Framework & Universal Abstract Catalogs**:
   - **Operation Definition Language (`ODL_CATALOG`, `odl`)**: Universal abstract math catalog (`add`, `subtract`, `multiply`, `divide`, `matmul`, `relu`, `gelu`, `silu`, `softmax`, `layer_norm`, `rms_norm`, `conv2d`, `scaled_dot_product_attention`) with cross-dialect mappings (`ODL_DIALECT_MAPPINGS`) and `get_abstract_op()`.
   - **PyTorch ATen (`ATEN_REGISTRY`, `aten`)**, **Python Array API (`ARRAY_API_REGISTRY`, `array_api`)**, **Chex (`CHEX_REGISTRY`, `chex`)**, **Grain (`GRAIN_REGISTRY`, `grain`)**, **Orbax (`ORBAX_REGISTRY`, `orbax` / `orbax.checkpoint`)**, and **Optax (`OPTAX_REGISTRY`, `optax`)**.
4. **Compiler Dialects**:
   - **`stablehlo`**: 118 canonical StableHLO 1.20.0 compiler operations (`dot_general`, `convolution`, `reduce`, `while`, `gather`, `scatter`, `custom_call`) with structured attribute schemas (`DotDimensionNumbersAttr`, `ConvDimensionNumbersAttr`, `GatherDimensionNumbersAttr`, `ScatterDimensionNumbersAttr`, `ComparisonDirectionAttr`, `PrecisionAttr`).
   - **Core MLIR**: Dialect validation for `arith`, `math`, `tensor`, `linalg`, `scf`, and `func`, verifying operand arities and structural separation between SSA operands and buildable attributes (e.g. `staticSizes` and `dynamicSizes` on `tensor.empty`).
5. **GPU Accelerator ISAs & Shader Dialects**:
   - **WebGPU WGSL (`webgpu_wgsl` / `wgsl`)**: Validates `@workgroup_size` dimension limits (1–3 positive integers), address space qualifiers (`storage, read`, `storage, read_write`, `uniform`, `workgroup`), uniform buffer 16-byte struct alignment and array stride constraints, compute builtins, and mutation tracking.
   - **AMD RDNA3 / GFX11 (`amd_rdna`)**: Validates wavefront size (32 vs 64), register classes (`VGPR`, `SGPR`, `AGPR`), instruction primitives, and **VOPD Dual-Issue instruction pairing rules (`validate_vopd_pairing`)** enforcing slot X and slot Y co-issuing constraints.
   - **NVIDIA SASS (`nvidia_sass`)**: Validates register classes (`GPR`, `PRED`, `ACCUM`), memory spaces (`global`, `shared`, `constant`, `local`), instruction stall count ($0..15$), yield flags (`Y`, `-`), barrier predicates/masks, and **SASS scoreboard latency hazard detection (`validate_sass_scoreboarding`)** to identify pipeline read-after-write and write-after-read hazards.
   - **Low-Level Target Registries**: NVIDIA PTX (`PTX_REGISTRY`, `nvidia_ptx`), Apple Metal (`METAL_REGISTRY`, `metal_msl`), WebAssembly SIMD (`WASM_REGISTRY`, `wasm_simd`), and WebGL (`WEBGL_REGISTRY`, `webgl`).

### 3.5. Anti-Hallucination Grounding, Ghost Protocol v2 & Parameter Translation

To ensure LLMs and automated compilers cannot generate phantom operators or illegal attributes, `ml-switcheroo-ir` integrates Ghost Protocol v2:
- **Data Models**: `GhostRef`, `ExtendedGhostRef`, `GhostPythonRef`, `GhostIsaRef`, `GhostMlirRef`, `GhostParam`, `ExtendedGhostParam`, `GhostResult`, `SnapshotEnvelope`.
- **Hardware & Compiler Semantics**: Models operand direction (`READ`, `WRITE`, `READ_WRITE`, `PREDICATE`), parameter roles (`OPERAND`, `ATTRIBUTE`, `RESULT`, `SUCCESSOR`, `REGION`), MLIR traits, and ISA register classes.
- **`GroundingValidator.audit_graph` & `audit_graph_grounding`**: Ingests ground-truth snapshot manifests from `ml-ecosystem-snapshots` / `ml-framework-snapshots` (26,918 empirical symbols across 73 snapshot files). Validates that every operation kind and attribute exists in the snapshot, computing a precise hallucination score ($0.0$ to $1.0$) and surfacing Levenshtein distance typo suggestions.
- **`ParameterTranslationEngine`**: Translates parameter names, keyword arguments, weight names, conv weight permutations, and QKV projections across frameworks (`torch`, `jax`, `flax_nnx`, `keras3`, `mlx`, `tf`, `optax`, `orbax`, `chex`, `grain`, `onnx`, `stablehlo`, `numpy`) based on empirical concept maps (`concept_map.json`). Enforces a strict zero-hallucinated-parameters policy: unmapped parameters raise exceptions unless explicit passthrough is enabled.

### 3.6. Pure-IR Graph Transformations & Optimizations

`ml-switcheroo-ir` contains native, framework-independent graph optimization passes in `ml_switcheroo_ir.transforms` sharing the single `SHAPE_TRANSFER_REGISTRY` with `ml_switcheroo_ir.shapes.inference`:
- **Dead Code Elimination (`eliminate_dead_nodes`)**: Backward breadth-first reachability from explicit graph outputs, preserving side-effecting/mutating operations (`Print`, `custom_call`, `storageStore`, `atomic*`, state ops), retaining outer SSA values captured inside live `node.subgraphs`, recursively pruning dead nodes inside nested subgraphs, pruning unreferenced `initializers`, and preserving `attributes` / `loop_options`.
- **Common Subexpression Elimination (`eliminate_common_subexpressions`)**: Value-numbering CSE keyed on `(domain, op_type, version, dtype, sharding, output_specs, canonical_inputs, attributes, subgraphs)`, canonicalizing commutative operands (`Add`, `Mul`, `And`, `Or`, `Equal`, `Max`, `Min`), preserving multi-output port indices (`source_idx`, `value_name`), and rewriting outer SSA captures in nested `subgraphs`.
- **Shape Propagation & Constant Folding (`propagate_shapes_and_constants`)**: Propagates concrete and symbolic dimensions across multi-output SSA ports, folds `Shape` on statically shaped inputs into `Constant(dtype=int64)`, evaluates pure constant `Add`/`Sub`/`Mul`/`Div`/`Neg`/`Cast`/`Concat`/`Slice` subgraphs across `Constant` nodes and `initializers`, and feeds folded constant `shape`/`axes`/`starts`/`ends`/`steps`/`split` tensors into downstream `Reshape`/`Squeeze`/`Unsqueeze`/`Slice`/`Split` inference.

### 3.7. Pure Static AST Compliance & Backend Auditing

The `compliance` and `verify-backend` engines scan Python repositories strictly via Python's `ast` module and snapshot manifests (`../ml-framework-snapshots`) without ever executing `exec_module` or `import_module` on target code:
- Returns pure, side-effect-free Pydantic `ComplianceReport` models (moving CLI rendering and exit codes strictly into `cli.py`).
- Evaluates 5 structural requirements (`0/5` through `5/5`) on `GraphFrontend` and `CompilerBackend` implementations (including qualified and generic subscripted base classes like `sw_ir.CompilerBackend[str]` and arbitrary valid parameter names).
- Scores framework adapter implementations and dialect coverage against canonical operator registries and generates markdown checklists of missing APIs.

### 3.8. Canonical Schema Export, TypeScript Definitions & Python Code Generation

`ml_switcheroo_ir.export` provides schema and code export tools for compiler and web playground integrations:
- **Draft 2020-12 JSON Schema**: `get_json_schema()` and `export_schemas()` emit formal Draft 2020-12 conforming schemas for `LogicalGraph`, `LogicalNode`, `SnapshotEnvelope`, `ZeroTangent`, `NoTangent`, `PipelineTopologyConfig`, and `WebRTCSignalingTopology`.
- **TypeScript Interface Generation**: `generate_typescript_definitions()` produces type-safe TypeScript interfaces mirroring `LogicalGraph`, `LogicalNode`, `LogicalMesh`, `TensorSpec`, `SymNode`, `SymInt`, `PipelineTopologyConfig`, `WebRTCSignalingTopology`, `ZeroTangent`, `NoTangent`, and `DType`.
- **Executable Python Code Export**: `export_to_python()` serializes any `LogicalGraph` (including symbolic shapes, autodiff sentinels, subgraphs, and distributed topologies) into formatted, self-contained Python source code.

### 3.9. CLI Tooling & Operational Workflows

The repository exposes a complete CLI (`ml-switcheroo-ir` / `python -m ml_switcheroo_ir`):
- `validate`: Validate graphs against operator schema registries and custom extensions.
- `ground`: Audit graphs against `ml-ecosystem-snapshots` manifests for hallucination scoring.
- `compliance`: Static AST compliance and dialect coverage scan of downstream codebases.
- `toposort`: Deterministic topological sorting and cycle detection of JSON graphs.
- `verify-backend`: Validate external classes against `CompilerBackend` interface requirements.
- `list-ops`: Discover and search registered operators across all 21 built-in registries.
- `dump-snapshot`: Dump public package symbols, methods, and all 21 operator registries to a GhostRef v2 `SnapshotEnvelope` JSON file.
- `export-schema`: Export Draft 2020-12 JSON schemas and TypeScript definitions.

### 3.10. Algebraic Typeclass Witnesses, Closed ADTs & Cumulative Proof-Carrying IR (`v0.0.12`)

To guarantee total, sound static typing (`mypy --strict`, zero `Any`, zero `cast`, zero reflection) across compiler passes and serialization boundaries, `ml-switcheroo-ir` layers an explicit GHC Core-style typeclass witness architecture:
- **Tier-1 Structural Interoperability Protocols (`ml_switcheroo_ir.protocols`) & Aliases**: Nine `@typing.runtime_checkable` `Protocol` classes (`DTypeLikeProtocol`, `DeviceLikeProtocol`, `SymbolicNodeProtocol`, `SymbolicIntWrapperProtocol` / `SymbolicDimProtocol`, `CustomRuleHandleProtocol`, `LoopOptionsProtocol`, `MeshLikeProtocol`, `ArrayBufferProtocol`, `SubgraphLikeProtocol`) allow downstream compiler and framework objects to flow into `LogicalGraph` (`annotations`, `metadata`, `sorted_nodes`, `mesh`, `loop_options` — aliased as `IRGraph`) and `LogicalNode` (`strides`, `device`, `sharding`, `dtype` — aliased as `IRNode`) with zero upward imports and strict `extra="forbid"` validation.
- **Explicit Typeclass Witness Dictionaries (`ml_switcheroo_ir.typeclasses`)**: Immutable `@dataclass(frozen=True)` records encoding `Eq[A]`, `Ord[A]`, `HashableWitness[A]`, `Semigroup[A]`, `Monoid[A]` (including `dict_monoid`, `product_monoid`, and `endo_monoid`), `Semiring[A]`, `Ring[A]` (`POLYNOMIAL_RING`, `DIMENSION_SEMIRING`), `BoundedLattice[A]` (`VALIDATION_LEVEL_LATTICE`), `NonEmpty[A]` (`nonempty_semigroup`), bidirectional `Codec[WireT, A]` / `JsonCodec[A]`, `Pretty[A]` (`LOGICAL_GRAPH_PRETTY`, `IR_DOMAIN_ERROR_PRETTY`), `PythonExprEmit[A]`, and first-order recursion schemes (`EndoRewrite[N]`, `RecursiveFold[N, R]`).
- **Closed Sum Types & Exhaustiveness (`assert_never`)**: Closed 8-variant `IrDomainError` (`errors.py`: `GraphCycleDiagnosticError`, `SchemaValidationBatchError`, `ShardingValidationBatchError`, `GroundingAuditBatchError`, `IrCodecDecodeError`, `ShapeUnificationError`, `IdentifierParseError`, `TranslationIsoError`, formatted via `format_ir_domain_error`), closed `SymExpr` (`SymConst | SymVar | SymBinaryOp | SymUnaryOp | SymPiecewise`), closed normal-form `AttrTerm` (`project_attribute_value` / `embed_attribute_value`), monadic `Result[E, A] = Ok[A] | Err[E]`, and total non-empty Applicative `Validation[NonEmpty[E], A] = Valid[A] | Invalid[NonEmpty[E]]` checked with `typing_extensions.assert_never`.
- **Zero-Cost Domain Vocabulary, Frozen IR & Cumulative Phantom Proofs (`identifiers.py`, `graph.py`, `proofs.py`)**: `NewType` aliases (`NodeId`, `SsaValueName`, `DialectDomain`, `OpName`, `MeshAxisName`, `NonBoolInt`, `NonNegativeInt`, `PositiveInt`), structured `PortRef`, deeply immutable `FrozenLogicalGraph` / `FrozenLogicalNode` / `FrozenLogicalEdge` (`freeze_graph` / `thaw_graph`, `FROZEN_LOGICAL_GRAPH_EQ`, `FROZEN_LOGICAL_GRAPH_HASH`), and covariant cumulative `ProvenGraph[PhaseT]` witnesses (`AcyclicSortedPhase`, `SchemaValidPhase`, `ShardingValidPhase`, `GroundedPhase`, `AcyclicAndSchemaPhase`, `AcyclicSchemaShardingPhase`, `FullyVerifiedPhase`) with phase-upgrade combinators (`upgrade_to_schema_valid`, `upgrade_to_sharding_valid`, `upgrade_to_fully_verified`, `prove_fully_verified`).
- **Unified Catalog, ISA, Shape & Transform Witnesses**: `ALL_DIALECT_CATALOG_WITNESSES` across all 21 operator registries, `HARDWARE_SEMANTICS_BY_DOMAIN` (`HardwareDialectSemantics` for RDNA, SASS, WGSL, PTX), extensible `ShapeInferenceRuleRegistry` (`DEFAULT_SHAPE_RULE_REGISTRY`, `SHAPE_RULE_REGISTRY_MONOID`), `PartialIso[A, B]` bidirectional weight/layout morphisms (`OIHW <-> HWIO <-> NCHW <-> NHWC` and QKV split/merge), `FILE_COMPLIANCE_MONOID`, `COMMUNICATION_VOLUME_MONOID`, structural graph recursion (`fold_logical_graph`, `rewrite_logical_graph_bottom_up`), and composable `GraphTransformPass` / proof-preserving `AcyclicGraphPass` pipelines (`CANONICAL_OPTIMIZE_PIPELINE`, `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`, `lift_acyclic_pass`).

---

## 4. Compilation Pipeline & End-to-End Data Flow

When user code executes across any `zero-*` frontend, computational graphs are traced, transformed, validated, and lowered through the unified pipeline:

```mermaid
sequenceDiagram
    participant User as zero-* Frontend API
    participant Compiler as ml-switcheroo-compiler
    participant IR as ml-switcheroo-ir
    participant Grounding as GroundingValidator
    participant Backend as Target Compiler Backend

    User->>Compiler: Execute math (e.g., zero_torch.add)
    activate Compiler
    Compiler->>Compiler: Intercept operations via ProxyTensor
    Compiler->>Compiler: Calculate broadcast shapes (NumPy rules)
    Compiler->>Compiler: Append operation to TracerTape
    Compiler-->>User: Return new ProxyTensor
    deactivate Compiler

    User->>Compiler: Trigger Compilation (.backward() or @jit)
    activate Compiler
    Compiler->>Compiler: Run compiler.grad() (Topological Sort & VJPs)
    Compiler->>Compiler: Apply Optimizations (DCE, CSE, Constant Folding)
    Compiler->>Compiler: Run lift_state() (Functionalize mutable parameters)
    Compiler->>IR: Construct LogicalGraph (Nodes, Edges, Mesh, Sharding)
    deactivate Compiler

    activate IR
    IR->>Grounding: Audit against ml-framework-snapshots
    activate Grounding
    Grounding-->>IR: GroundingReport (Hallucination Score = 0%)
    deactivate Grounding
    
    IR->>IR: Validator.validate_graph() (Schema & Dialect Checks)
    IR->>Backend: Provide Canonical JSON / LogicalGraph
    deactivate IR

    activate Backend
    Backend->>Backend: Allocate Static Memory Arenas
    Backend->>Backend: Synthesize Target Payload (WASM LEB128, WGSL, MLIR)
    Backend-->>User: Executable Compilation Artifact
    deactivate Backend
```

### Trace-to-AST Linking
To deliver actionable compiler errors and facilitate syntactic round-tripping, `ml-switcheroo-compiler` links trace operations to source Python syntax trees. Using frame introspection (`inspect.currentframe()`), every `LogicalNode` emitted into the IR records a `source_ast_ref` (`str | int | None`) capturing the source file path, line number, or AST node identifier.

---

## 5. Verification Gate & Quality Standards

Every repository across the ecosystem adheres to strict verification gates:

- **100% Test Coverage:** Function, branch, and statement coverage enforced on every commit (`pytest --cov --cov-branch --cov-fail-under=100` and `python scripts/check_function_coverage.py`).
- **100% Documentation Coverage:** Enforced via `interrogate --fail-under=100 src scripts tests` and `python scripts/check_docs.py src scripts tests`.
- **Strict Static Typing & Anti-Reflection:** Verified using `mypy --strict` (with `disallow_any_decorated = true`), `ruff`, and `scripts/lint_typing.py` enforcing zero `Any`, `object`, `cast`, `# type: ignore`, `# noqa` or bare `assert` in `src/`, `if TYPE_CHECKING: ... else:` blocks, `getattr`/`setattr`, dunder attribute accesses, or dynamic execution constructs.
- **Minimal Runtime Dependencies:** Relies on a minimal set of core dependencies.
- **Git Safety Protocol:** Under no circumstances is `git push` executed autonomously.
