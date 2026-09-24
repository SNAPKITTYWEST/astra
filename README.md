<p align="center">
  <img src="assets/astra-banner.svg" alt="ASTRA — SnapKitty Transformer" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-ff4fd8?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/JAX-NumPy-a78bfa?style=for-the-badge&logo=google&logoColor=white" alt="JAX">
  <img src="https://img.shields.io/badge/CUDA-cuBLAS-22d3ee?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/Ada-WORM%20%C2%B7%20PoW%20%C2%B7%20RSA-7c3aed?style=for-the-badge" alt="Ada">
  <img src="https://img.shields.io/badge/COBOL-Ledger-facc15?style=for-the-badge&logoColor=black" alt="COBOL">
  <img src="https://img.shields.io/badge/SAS-Audit-34d399?style=for-the-badge" alt="SAS">
  <img src="https://img.shields.io/badge/XML-XSD%20Schemas-fb923c?style=for-the-badge" alt="XML">
</p>

<h3 align="center">🐾 ASTRA — the SnapKitty Transformer 🤖</h3>

---

## 🌈 What's inside

| | Component | File(s) | What it does |
|---|---|---|---|
| 🧲 | **Tensor Extractor** | [`tensor_extractor.py`](tensor_extractor.py) | Recursively walks nested checkpoints and structures and pulls out every tensor with its path, shape, dtype, rank, size and role. |
| 🗂️ | **ASTRA Registry** | [`astra.py`](astra.py) | Parameter registry with diagnostics, validation, state init and a toy JAX forward pass. Exports a JSON manifest and an `.npz` parameter bundle. |
| ⚡ | **cuBLAS Attention** | [`attention_cublas.cu`](attention_cublas.cu) | Causal self-attention on the GPU. It has custom kernels for QKV projection, causal mask + scale, softmax, residual and RMSNorm, plus cuBLAS `Sgemm` for `QKᵀ` and `scores·V`. |
| 🔐 | **WORM · PoW · RSA** | [`worm-pow-rsa/`](worm-pow-rsa) | Append-only ledger stack: Ada crypto core, COBOL record handling, SAS audit jobs, XML/XSD schemas and Mustache report templates. |
| 🚀 | **ASTRA Runtime** | [`astra_runtime/`](astra_runtime) | C++20/CUDA runtime (CMake, sm_86): tensor parser and registry, operator graph, CUDA memory and dispatch, attention/MLP/normalization kernels, cuBLAS and cuBLASLt backends, resource discovery, validation, CUDA-Q bridge, tests and Alloy formal models. |
| 🧱 | **ASTRA Phase 1** | [`astra_phase1/`](astra_phase1) | Zero-dependency blocks: C11 recursive artifact discovery with built-in SHA-256 and a SafeTensors header parser (block 01), an x86-64 FASM FNV-1a byte scanner (block 02), and a C11 tensor registry with stride/contiguity/validation (block 03). |
| 🧩 | **ASTRA Phase 2** | [`astra_phase2/`](astra_phase2) | Zero-dependency C11 blocks: bounds-checked SafeTensors decoder with magic-byte format identification (04), operator graph with topological order and cycle detection (05), execution state machine load → validate → allocate → bind → execute → synchronize → verify → release (06), JSON manifest writer (07), and shape/stride/storage validation (08). |
| 🦀 | **astra-scan** | [`astra-scan/`](astra-scan) | Rust scanner that walks a directory and reads `.safetensors`, `.npz` and `.gguf` tensor headers plus `.cu`/`.cuh` kernels and cuBLAS calls. Outputs a BLAKE3-digested JSON manifest. |
| 🧭 | **Pipeline Spec** | [`specs/pipeline_block_state.json`](specs/pipeline_block_state.json) | Block-by-block state of the transformation pipeline, with its constraints and missing inputs. |
| 🧪 | **CUDA Source Mapping** | [`specs/cuda_source_mapping.json`](specs/cuda_source_mapping.json) | Static mapping of the attention kernel: buffers, kernels, cuBLAS GEMMs, execution graph and diagnostics. |

---

## 🔄 Pipeline

```mermaid
flowchart LR
    A[🧲 SOURCE_STATE]:::pink --> B[📦 TENSOR]:::violet
    B --> C[📏 NORMALIZATION]:::cyan
    C --> D[🧬 VECTORIZATION]:::yellow
    D --> E[✂️ PRUNING]:::green
    E --> F[🌡️ TEMPERATURE S·T]:::orange
    F --> G[🪐 SOLUTION MANIFOLD]:::pink
    G --> H[🧊 FOLD / FREEZE]:::violet
    H --> I[⚡ CUDA]:::cyan
    I --> J[⚛️ CUDA-Q]:::yellow

    classDef pink fill:#ff4fd8,stroke:#7c3aed,color:#fff
    classDef violet fill:#a78bfa,stroke:#4c1d95,color:#fff
    classDef cyan fill:#22d3ee,stroke:#0e7490,color:#083344
    classDef yellow fill:#facc15,stroke:#a16207,color:#422006
    classDef green fill:#34d399,stroke:#047857,color:#022c22
    classDef orange fill:#fb923c,stroke:#c2410c,color:#431407
```

**Constraints** (from the spec): vectorization runs before pruning. Pruning needs explicit criteria. Source semantics are preserved. Every transformation is tracked deterministically. Missing components are never invented.

> 🚧 **Status:** `BLOCKED_MISSING_SOURCE`. The pipeline blocks are defined, and they're waiting on a source checkpoint, a computation graph and the per-block definitions listed in the spec.

---

## 🚀 Quick start

```bash
pip install numpy jax
```

Run the built-in demo (a toy 8-token, 32-dim, 4-head forward pass):

```bash
python astra.py
```

Parse your own checkpoint:

```bash
python astra.py path/to/checkpoint --manifest astra-manifest.json --npz astra-parameters.npz
```

The output is JSON with the parameter count, unknowns, diagnostics, the output shape and every parameter path.

Build the attention kernel (needs the CUDA toolkit and an NVIDIA GPU):

```bash
nvcc -O3 -shared -Xcompiler -fPIC attention_cublas.cu -lcublas -o libastra_attention.so
```

The kernel is exposed as `extern "C" run_cublas_attention(...)`.

Build and run the Phase 1 C scanner (no dependencies):

```bash
gcc -std=c11 -O2 -o astra_p1 astra_phase1/astra_block01_core.c
./astra_p1 path/to/folder
```

Scan a folder of checkpoints and CUDA sources with the Rust scanner:

```bash
cd astra-scan
cargo run --release -- path/to/folder
```

---

## 🗺️ Repo map

```
astra/
├── 🧲 tensor_extractor.py
├── 🗂️ astra.py
├── ⚡ attention_cublas.cu
├── 🚀 astra_runtime/
│   ├── CMakeLists.txt
│   ├── include/    astra.hpp
│   ├── src/        parser · registry · graph · kernels · cuBLAS/cuBLASLt · discovery · validation
│   ├── tests/      tensor_parser · graph · cublas
│   └── alloy/      graph · invariants · model · tensor · execution
├── 🧱 astra_phase1/
│   ├── astra_block01_core.c
│   ├── astra_block02_x86_64.asm
│   └── astra_block03_registry.c
├── 🧩 astra_phase2/
│   ├── PHASE2_BLOCKS.txt
│   ├── astra_block04_tensor_formats.c
│   ├── astra_block05_graph.c
│   ├── astra_block06_execution.c
│   ├── astra_block07_manifest.c
│   └── astra_block08_validation.c
├── 🦀 astra-scan/
│   ├── Cargo.toml
│   └── src/main.rs
├── 🧭 specs/
│   ├── pipeline_block_state.json
│   └── cuda_source_mapping.json
├── 🔐 worm-pow-rsa/
│   ├── ada/        continuity · cryptographic_core · pow · rsa · sha256 · validation · worm
│   ├── cobol/      archival · ingestion · reconciliation · records
│   ├── sas/        audit · reconciliation · reports · validation
│   ├── xml/        configuration · interoperability · schema · worm-manifest
│   └── mustache/   audit · exceptions · interoperability · validation
└── 🎨 assets/
    └── astra-banner.svg
```

---

<p align="center">
  <b>🐾 Built by <a href="https://github.com/SNAPKITTYWEST">SNAPKITTYWEST</a> 🐾</b>
</p>
