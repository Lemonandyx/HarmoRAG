# HarmoRAG: Efficient Query-Adaptive Execution for RAG Serving

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/HarmoRAG.pdf)
[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776ab.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

HarmoRAG is a query-adaptive RAG serving system that coordinates vector
retrieval and LLM generation using runtime retrieval progress. It adapts
retrieval effort, incrementally constructs generation context, and carries
per-query progress across the retrieval-generation boundary.

**[Read the latest paper](paper/HarmoRAG.pdf)**

## Overview

HarmoRAG integrates three mechanisms:

- **Rank-aware early termination (RAET)** detects persistent convergence in
  evolving IVF rankings and avoids low-yield probing.
- **Speculative incremental augmentation (SIA)** begins with leading evidence,
  appends additional documents when needed, and preserves prefix-cache reuse.
- **Cross-stage continuous batching (CSCB)** admits and retires retrieval
  requests independently while coordinating their progress with generation.

The public artifact contains the current HarmoRAG interface, native progressive
IVF scanner, benchmark entry points, verification tests, and plotting programs
used by the paper. Large models, corpora, indexes, raw traces, and result tables
are intentionally excluded.

## Repository layout

| Path | Description |
|---|---|
| [`harmorag/`](harmorag/) | Compact Python API for configuration, retrieval, generation, and progressive execution |
| [`native/`](native/) | Native Faiss IVF scanner and global scan-permit limiter |
| [`benchmarks/`](benchmarks/) | Controlled HarmoRAG and component-ablation entry points |
| [`configs/`](configs/) | Example paper configuration with placeholder paths |
| [`figures/`](figures/) | Current plotting code for the paper figures |
| [`tests/`](tests/) | Pipeline, scanner, and asynchronous-generation tests |
| [`paper/HarmoRAG.pdf`](paper/HarmoRAG.pdf) | Latest paper manuscript |

## Requirements

- Linux x86-64
- Python 3.10--3.12
- CUDA-compatible NVIDIA GPU
- Faiss 1.8.0
- vLLM 0.11.2

The full paper evaluation uses GPU-hosted generation and an IVF-Flat retrieval
index. CPU-only Faiss is sufficient for interface checks, but not for reproducing
the complete serving experiments.

## Installation

```bash
git clone https://github.com/Lemonandyx/anonymous-12345.git
cd anonymous-12345

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[runtime,figures,test]'
```

Build the native scanner after Faiss is installed:

```bash
FAISS_LIBRARY=faiss_avx2 ./build_native_scanner.sh
```

If the installation provides `libfaiss.so` rather than the AVX2 library, use:

```bash
FAISS_LIBRARY=faiss ./build_native_scanner.sh
```

## Data and index preparation

HarmoRAG expects:

- an IVF-Flat index and its matching JSONL corpus;
- QA records containing `question` and `golden_answers`;
- corpus records containing `contents`;
- an E5-large-v2 query encoder and a generator model.

Queries encoded with E5-large-v2 must use the `query: ` prefix. Copy the example
configuration and replace each placeholder with a local path:

```bash
cp configs/paper_nq_llama3_8b.yaml configs/local_nq.yaml
```

The paper uses a Wikipedia passage corpus encoded with E5-large-v2 and a
shared IVF4096-Flat index. This repository does not redistribute third-party
datasets or model weights.

## Quick start

The public Python interface is deliberately small:

```python
from harmorag import Config, Dataset, ProgressiveAsyncPipeline

config = Config(config_file_path="configs/local_nq.yaml")
dataset = Dataset(config=config, dataset_path="/path/to/nq/test.jsonl")

result = ProgressiveAsyncPipeline(config).run(dataset)
result.save("output/nq_predictions.json")
```

For controlled serving experiments, inspect the benchmark options:

```bash
python benchmarks/benchmark_harmorag.py --help
```

A representative full-system invocation is:

```bash
python benchmarks/benchmark_harmorag.py \
  --group full \
  --arrival-model continuous_poisson \
  --num-requests 512 \
  --warmup 8 \
  --arrival-rate 4 \
  --seed 20260713 \
  --nprobe 128 \
  --topk 5 \
  --generator-model-path /path/to/Meta-Llama-3-8B-Instruct \
  --retriever-model-path /path/to/e5-large-v2 \
  --index-path /path/to/wiki18_e5_ivf4096_flat.index \
  --corpus-path /path/to/wiki18_21m_passages.jsonl \
  --data-dir /path/to/qa-datasets \
  --output output/nq_harmorag.json
```

Adjust the model paths, GPU assignment, arrival rate, `nprobe`, top-k, worker
count, and WRD parameters for the target machine. Use the same index, query
stream, resources, and generation policy when comparing systems.

## Reproducing plots

Paper plotting programs are organized by figure under [`figures/`](figures/).
Supply aggregated CSV, JSON, or XLSX inputs with the schema documented by each
script:

```bash
python figures/figure08_e2e_latency/plot.py --help
python figures/figure13_active_overlap/plot.py --help
python figures/plot_retrieval_latency.py --help
```

Generated PDF, SVG, PNG, and TIFF files should be written under `output/`,
which is ignored by Git. See [`figures/README.md`](figures/README.md) for the
artifact policy and expected directory layout.

## Verification

Run lightweight checks before launching large experiments:

```bash
python -m compileall -q harmorag benchmarks figures
pytest -q
```

The native scanner tests require a compatible compiled extension and local
Faiss installation. GPU integration tests additionally require the configured
models and CUDA runtime.

## Artifact scope

This release retains the interfaces required by the current HarmoRAG system.
Unused FlashRAG pipelines, hosted-model clients, Web UI components, sparse
retrievers, and example datasets have been removed to keep the artifact small.
Third-party code and runtime dependencies remain under their original licenses;
see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## License

HarmoRAG is released under the [MIT License](LICENSE).
