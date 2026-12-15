# Parallel Cholesky Decomposition – Sequential vs OpenMP vs MPI vs CUDA

Cholesky decomposition (**A = L · Lᵀ**) implemented four ways and benchmarked on **100 real matrices from the SuiteSparse Matrix Collection** (n = 14 to 8,205, up to 514 MB).

Group assignment for **AMCS2103 Parallel & Distributed Computing**, Diploma in Computer Science, TAR UMT (Dec 2026).

![Speedup vs dataset size](graphs/2_speedup_vs_size.png)

## Results

Speedup = T<sub>sequential</sub> / T<sub>parallel</sub>, best setting per version (OpenMP/MPI: 1, 2, 4, 8 workers; CUDA: block size 64–512).

| Dataset | n | Size | Sequential | OpenMP | MPI | CUDA (kernel) | CUDA (incl. copy) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bcsstk05 | 153 | 0.18 MB | 0.0003 s | 0.48× | 0.84× | 0.10× | 0.09× |
| bcsstm19 | 817 | 5.1 MB | 0.052 s | 1.63× | 2.66× | 2.30× | 2.09× |
| bcsstk13 | 2,003 | 30.6 MB | 0.94 s | 3.08× | 7.07× | 9.71× | 8.56× |
| sts4098 | 4,098 | 128 MB | 9.26 s | 1.45× | 5.36× | 20.85× | 19.13× |
| aft01 | 8,205 | 514 MB | 79.1 s | 0.76× | 4.79× | **21.51×** | **20.57×** |

**Takeaways**
- **Small matrices (n < ~800): parallel is slower.** Thread start-up, message passing and GPU launch/copy cost more than the work itself.
- **CUDA wins on large matrices**, reaching about 21× faster than sequential, and stays above 19× even when the CPU↔GPU memory copy is included.
- **MPI** scales well up to mid-size matrices (up to about 7×). It is limited by one `MPI_Bcast` per column.
- **OpenMP** peaks around 3× and drops off for very large matrices, where the trailing-matrix update becomes memory-bandwidth bound.

Every benchmark run (about 1,700 runs) produced the **same checksum** as the sequential version, and the residual max|A − L·Lᵀ| is about 1e-12.

## Implementations

| File | Version | Approach |
|---|---|---|
| `Cholesky_Seq.c` | Sequential | Column-by-column (Cholesky–Crout) baseline |
| `Cholesky_OMP.cpp` | OpenMP | Right-looking algorithm; parallel column scaling plus trailing-submatrix update with `schedule(guided)` for the triangular workload |
| `Cholesky_MPI.c` | MPI | Distributed memory, **row-cyclic** distribution for load balance; the owner of row *j* computes the diagonal and broadcasts the row with `MPI_Bcast` |
| `cholesky_cuda.cu` | CUDA | Two kernels per column: `diag_kernel` (shared-memory **parallel reduction**, 256→128→…→1) and `column_kernel` (one thread per row); **column-major** storage for coalesced memory access; timed with CUDA events |
| `common.h` | Shared | Same matrix input (SuiteSparse `.mtx` reader or seeded SPD generator), checksum and residual check for every version |

**Benchmark scripts (Python):** `prepare_mtx.py` (unpack datasets and record expected checksums), `run_benchmark.py` (run each version over all datasets and check correctness), `plot_results.py` (graphs and `summary.txt`).

## How to Run (Windows)

Requirements: Visual Studio 2022 (MSVC), MS-MPI, CUDA Toolkit, Python 3 with matplotlib.

1. Download matrices from [SuiteSparse](https://sparse.tamu.edu) into a `datasets` folder. Filter used: rows/cols 10–8000, positive definite, real.
2. In the *x64 Native Tools Command Prompt*: `build_all.bat`. Note that `-arch=sm_89` in that file targets an RTX 40-series GPU, so change it to match yours.
3. Run everything: `run_all_mtx.bat`

Or run one matrix directly:
```
Cholesky_Seq.exe datasets\bcsstk13.mtx
Cholesky_OMP.exe datasets\bcsstk13.mtx 8
mpiexec -n 8 Cholesky_MPI.exe datasets\bcsstk13.mtx
cholesky_cuda.exe datasets\bcsstk13.mtx 128
```
Passing a number instead of a file (e.g. `Cholesky_Seq.exe 2000`) generates a random SPD matrix of that size.

## Team
- **Ray Khoo:** CUDA version
- **Wong Jun Fong:** OpenMP version
- **Teng You Jun:** MPI version

## More Graphs
| | |
|---|---|
| ![](graphs/1_time_vs_size.png) | ![](graphs/4_speedup_largest_size.png) |
| ![](graphs/3_omp_by_setting.png) | ![](graphs/3_mpi_by_setting.png) |
| ![](graphs/3_cuda_kernel_by_setting.png) | ![](graphs/3_cuda_total_by_setting.png) |
