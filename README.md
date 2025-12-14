# PERSPIRE

A distributed GPU-accelerated Sparse Matrix-Matrix Multiplication (SpGEMM) library for multi-GPU systems. PERSPIRE computes C = A × B for sparse matrices distributed across multiple GPUs using CUDA, MPI, and NVSHMEM.

## Requirements

- NVIDIA GPU with compute capability 8.0 (A100 or newer)
- CUDA Toolkit
- NVSHMEM (NVIDIA Shared Memory library)
- MPI implementation
- CMake 3.10+

## Building

### Using the build script

```bash
source scripts/env.sh
bash scripts/build.sh
```

### Manual build

```bash
mkdir build
cd build
cmake ..
make -j8
```

This produces:
- `build/main` - Main SpGEMM executable
- `build/cusparse_driver` - cuSPARSE baseline for comparison
- `build/libperspire.a` - Static library

## Running

### Environment Setup

Before running, load the NVSHMEM environment:

```bash
source scripts/env.sh
```

### Main SpGEMM Executable

```bash
# Single GPU
./build/main <matrix.mtx>

# Multi-GPU with MPI
mpirun -np <num_gpus> ./build/main <matrix.mtx>
```

The input must be a sparse matrix in Matrix Market (.mtx) format.

### cuSPARSE Baseline

For single-GPU performance comparison using cuSPARSE:

```bash
./build/cusparse_driver <matrix.mtx>
```

## Project Structure

```
perspire/
├── CMakeLists.txt          # Build configuration
├── scripts/
│   ├── build.sh            # Build script
│   └── env.sh              # Environment setup
├── src/
│   ├── main.cu             # Main executable
│   ├── spgemm.cu           # Core SpGEMM implementation
│   ├── spgemm_numeric_kernel.cu  # GPU kernel for numeric phase
│   └── cusparse_driver.cu  # cuSPARSE reference implementation
├── include/
│   ├── spgemm.cuh          # SpGEMM interface
│   ├── csr.cuh             # Distributed CSR matrix format
│   ├── coo.cuh             # COO matrix format
│   └── ...
├── distributed_mmio/       # Matrix Market I/O library (submodule)
├── ccutils/                # CUDA/MPI utilities (submodule)
└── matrices/               # Test matrices
```

## Algorithm Overview

PERSPIRE implements distributed SpGEMM using a task-based producer-consumer model:

1. **Symbolic Phase**: Calculate FLOPs per nonzero in A and determine output size
2. **Task Queue Generation**: Create tasks for each row in matrix A
3. **Numeric Phase**:
   - Fetch warps retrieve remote B matrix entries via NVSHMEM
   - Compute warps perform local sparse multiplication
   - Shared memory doorbells synchronize producers and consumers
4. **Merge Phase**: Sort and compact results into final CSR format

## Configuration

SpGEMM tuning parameters can be adjusted in `include/spgemm.cuh`:

```cpp
struct SpgemmOptions {
    static constexpr int nfetch_warps = 8;    // Fetch worker warps
    static constexpr int ncompute_warps = 8;  // Compute worker warps
    static constexpr int nblocks = 128;       // Thread blocks
};
```

To change the target GPU architecture, modify `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.
