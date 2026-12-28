# silicon-neuron

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Native C++17 sparse spiking accumulator and quantized LIF inference library with flat C bindings for Python (`ctypes`), designed around CPU SIMD instruction sets (ARM NEON / x86 AVX2) and optional Apple Accelerate `cblas_sgemv`.

## Architecture Overview

`SpikingNetwork` implements two execution engines behind a single C/C++ API (`include/spiking_network_unified.h`):

1. **Float32 Hybrid Engine** (`use_quantized = false`)
   - Dispatches dynamically per layer based on active spike density (`15%` threshold):
     - **Sparse path (`< 15%` active):** inlined ARM NEON / AVX2 row-wise vector accumulation directly into membrane potentials.
     - **Dense path (`>= 15%` active, `!disable_blas`):** `cblas_sgemv` via Apple Accelerate on macOS; portable scalar loop on Linux.
   - `disable_blas = true` bypasses shared BLAS/AMX resources for contention-free multi-threaded execution.

2. **Quantized INT8/INT16 LIF Engine** (`use_quantized = true`)
   - `int8_t` synaptic weights and `int16_t` membrane potentials with soft reset and shift-based leak decay: `V = V - (V >> leak_shift)`.
   - Row-wise widening vector accumulation (`vmovl_s8` + `vaddq_s16` on NEON; `_mm256_cvtepi8_epi16` + `_mm256_add_epi16` on AVX2) with software prefetching on dense paths.
   - Includes `simd_dot_product_int8` (`vdotq_s32` when `__ARM_FEATURE_DOTPROD` is available; portable NEON/scalar fallback otherwise).

3. **Built-in Retinal Edge Filter** (`forward_raw`)
   - Self-contained `3x3` Sobel edge-magnitude filter with replicate boundary padding, converting raw grayscale images directly into active spike indices inside C++. Requires a square `input_size_` (`w * w == input_size_`).

4. **Zero-Copy Weight Sharing** (`share_weights_from`)
   - Worker threads own only lightweight activation buffers while sharing read-only weight arrays from a master instance. Validates matching quantization mode and layer dimensions before sharing.

> **Build note:** The default `Makefile` enables `-ffast-math`, which assumes finite floating-point inputs (`NaN`/`Inf` semantics are not preserved). Quantized `int16_t` membrane accumulation uses saturating arithmetic (`vqaddq_s16` / `_mm256_adds_epi16` / clamped fallback) to avoid silent wraparound.

## Build

Requires a C++17 compiler (`clang++` on macOS, `g++` on Linux) and `make`.

### macOS (arm64 / x86_64)

```bash
make all
```

Builds `libneuron_unified.dylib`, `benchmark_native`, and `validate_native` using `-mcpu=native` (arm64) and `-framework Accelerate`. Override with `ARCH_FLAGS` as needed.

### Linux (x86_64 / aarch64)

```bash
make all
```

Builds `libneuron_unified.so`, `benchmark_native`, and `validate_native` using `-march=native -pthread` without Accelerate.

### Clean

```bash
make clean
```

## CLI Usage

Both native binaries support standalone synthetic execution with no external datasets or weights.

### Latency Benchmark (`benchmark_native`)

```bash
# Standalone synthetic mode
./benchmark_native --synthetic --iters 50000

# External weights directory
./benchmark_native --data-dir /path/to/weights --iters 100000
```

Flags:
- `--synthetic`: use deterministic in-memory synthetic weights
- `--data-dir <path>`: load binary weights from `<path>`
- `--iters <N>`: timed forward iterations per sparsity level (default: `100000`)

### Multi-Threaded Validator (`validate_native`)

```bash
# Standalone synthetic parity and thread-scaling check
./validate_native --synthetic --samples 512 --passes 20

# External CIFAR-100 validation binary + weights
./validate_native --data-dir /path/to/weights --dataset /path/to/cifar100_val.bin
```

Flags:
- `--synthetic`: generate deterministic synthetic images/labels/weights and verify 1-thread vs multi-thread bit-exact parity
- `--data-dir <path>`: binary weights directory
- `--dataset <path>`: binary validation dataset (`cifar100_val.bin` format)
- `--samples <N>`: number of synthetic samples (default: `512`)
- `--passes <N>`: number of passes per sweep (default: `20` in synthetic mode, `100` in dataset mode)

## Testing & Parity Verification

Run the standalone unit tests (zero external datasets required):

```bash
python3 -m unittest discover -s tests -v
# or
pytest tests/test_synthetic_parity.py -v
```

`tests/test_synthetic_parity.py` loads the compiled shared library via `ctypes`, verifies Float32 and Quantized output potentials against PyTorch across both sparse and dense spike regimes (plus `forward_raw` Sobel edge filtering), and validates `CITATION.cff`.

Optional dataset helpers in `tests/` (see [`data/README.md`](data/README.md)):
- `tests/export_cifar100.py --data-dir <dir> --out-dir <dir>`
- `tests/validate_unified.py --lib <path> --data-dir <weights_dir> --dataset-dir <dir>` (also supports `--synthetic`)
- `tests/benchmark_sparsity_unified.py --lib <path> --data-dir <weights_dir> --dataset-dir <dir>`

## Benchmarks

All recorded measurements below were collected on **Apple M3 Mac Pro** (macOS, Apple Clang `17.0.0`, single-threaded PyTorch CPU baseline). Linux native measurements are **not measured**.

### Single-Image Latency (Batch Size = 1, Apple M3 Mac Pro)

| Workload / Config | Active Density | Float32 C++ | Quantized C++ (INT8/INT16) | PyTorch CPU (1T) |
|---|---:|---:|---:|---:|
| FashionMNIST (`784 -> 256 -> 10`) | 14.4% | 1.09 us | 0.84 us | 24.11 us |
| FashionMNIST (`784 -> 256 -> 10`) | 44.0% | N/A | 3.66 us | N/A |
| CIFAR-10 (`1024 -> 512 -> 10`) | 66.1% | 10.04 us | 18.28 us | 30.02 us |
| CIFAR-100 (`1024 -> 1024 -> 100`, pre-extracted spikes) | N/A | 21.49 us | 32.77 us | 42.18 us |
| CIFAR-100 (`1024 -> 1024 -> 100`, with C++ Sobel retina) | N/A | 24.37 us | 42.30 us | 62.27 us |
| Linux (x86_64 / aarch64) | N/A | not measured | not measured | not measured |

### Parity & Accuracy (10,000 validation images, Apple M3 Mac Pro)

| Dataset | Float32 Accuracy | Quantized Accuracy | Parity Match vs Reference |
|---|---:|---:|---:|
| FashionMNIST | 82.39% | 82.38% | 100.00% |
| CIFAR-10 | 26.13% | 25.84% | 100.00% |
| CIFAR-100 | 7.09% | 7.14% | 100.00% |

### Multi-Threaded Scaling (CIFAR-100, 1,000,000 inferences, 8 Threads, Apple M3 Mac Pro)

With `disable_blas = true` on multi-threaded Float32, dynamic atomic scheduling (`std::atomic<int>`), and shared read-only weights (`share_weights_from`):

| Engine (8 Threads) | Throughput (img/sec) | Speedup vs 1T | Parallel Efficiency |
|---|---:|---:|---:|
| Quantized INT8/INT16 | 128,672.7 | 5.30x | 66.3% |
| Float32 (local vector cores, BLAS disabled) | 77,202.6 | 2.31x | N/A |
| Linux (x86_64 / aarch64) | not measured | not measured | not measured |

## Citation

```bibtex
@software{elbadaoui2026siliconneuron,
  author       = {El Badaoui, Ahmed},
  title        = {silicon-neuron: Native C++ SIMD Sparse Spiking Accumulator Library},
  year         = {2026},
  license      = {Apache-2.0},
  url          = {https://github.com/ahmedexmor/silicon-neuron-tryouts},
  affiliation  = {LAVETE Lab, FST Settat, Universit{\'e} Hassan 1er}
}
```

See [`CITATION.cff`](CITATION.cff) for CFF 1.2.0 metadata.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
