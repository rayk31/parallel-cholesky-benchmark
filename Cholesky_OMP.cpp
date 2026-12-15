/*
 * Cholesky_OMP.cpp - OpenMP parallel version (right-looking Cholesky)
 *
 * Build (Visual Studio): add this file and common.h to the project,
 *     Project Properties -> C/C++ -> Language -> OpenMP Support: Yes (/openmp),
 *     build x64 Release.
 * Run:   Cholesky_OMP.exe <n> <threads>        e.g.  Cholesky_OMP.exe 2000 4
 *
 * Uses common.h so every group version factorises the same matrix
 * (generate_spd with DEFAULT_SEED) and prints a comparable checksum.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <omp.h>
#include "common.h"

// OpenMP Right-Looking Cholesky Decomposition (Shared-Memory Multi-Threading)
void choleskyOpenMP(const std::vector<double>& A, std::vector<double>& L, int N, int numThreads) {
    // Copy lower triangle of A into L
    std::fill(L.begin(), L.end(), 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j <= i; ++j)
            L[static_cast<size_t>(i) * N + j] = A[static_cast<size_t>(i) * N + j];

    omp_set_num_threads(numThreads);

    for (int k = 0; k < N; ++k) {
        double diag = L[static_cast<size_t>(k) * N + k];
        if (diag <= 0.0) {
            throw std::runtime_error("Matrix is not symmetric positive-definite (SPD).");
        }
        double l_kk = std::sqrt(diag);
        L[static_cast<size_t>(k) * N + k] = l_kk;

        // 1. Parallelize pivot column scaling: L[i][k] = L[i][k] / L[k][k]
        #pragma omp parallel for schedule(static) if(N - k > 64)
        for (int i = k + 1; i < N; ++i) {
            L[static_cast<size_t>(i) * N + k] /= l_kk;
        }

        // 2. Parallelize trailing submatrix rank-1 update with guided scheduling for triangular load
        #pragma omp parallel for schedule(guided) if(N - k > 32)
        for (int i = k + 1; i < N; ++i) {
            double l_ik = L[static_cast<size_t>(i) * N + k];
            for (int j = k + 1; j <= i; ++j) {
                L[static_cast<size_t>(i) * N + j] -= l_ik * L[static_cast<size_t>(j) * N + k];
            }
        }
    }
}

int main(int argc, char* argv[]) {
    // argv[1] = a .mtx file from SuiteSparse, or a size n
    int N = 0;
    int threads = (argc > 2) ? std::atoi(argv[2]) : omp_get_max_threads();
    double* Araw = get_matrix(argc > 1 ? argv[1] : "1000", &N);
    if (!Araw || threads <= 0) {
        std::printf("Usage: Cholesky_OMP.exe <file.mtx or n> <threads>\n");
        return 1;
    }

    // Same matrix as the sequential, MPI and CUDA versions
    std::vector<double> A(Araw, Araw + static_cast<size_t>(N) * N);
    std::free(Araw);
    std::vector<double> L(static_cast<size_t>(N) * N, 0.0);

    // Time only the decomposition
    double start = omp_get_wtime();
    try {
        choleskyOpenMP(A, L, N, threads);
    } catch (const std::exception& e) {
        std::printf("%s\n", e.what());
        return 1;
    }
    double elapsed = omp_get_wtime() - start;

    if (N <= 8) {
        print_corner("A", A.data(), N, N);
        print_corner("L", L.data(), N, N);
    }

    double chk = checksum(L.data(), N);
    std::printf("Version   : OpenMP (right-looking)\n");
    std::printf("Matrix    : %s\n", argc > 1 ? argv[1] : "1000");
    std::printf("n         : %d\n", N);
    std::printf("Threads   : %d  (processors available: %d)\n", threads, omp_get_num_procs());
    std::printf("Time (s)  : %.6f\n", elapsed);
    std::printf("Checksum  : %.10e\n", chk);
    std::printf("Residual  : %.3e  (max |A - L*L^T|, should be ~1e-12)\n",
                max_residual(A.data(), L.data(), N));

    // Machine-readable line for run_benchmark.py
    std::printf("RESULT,omp,%d,%d,%.6f,%.10e,1\n", N, threads, elapsed, chk);
    return 0;
}
