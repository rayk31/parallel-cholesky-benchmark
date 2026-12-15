/*
 * AMCS2103 Parallel and Distributed Computing - Group Assignment
 * Cholesky Decomposition (A = L * L^T) - SEQUENTIAL BASELINE
 *
 * Column-oriented (Cholesky-Crout) algorithm, no parallel directives.
 * For each column j:
 *   Step 1 (diagonal):        L[j][j] = sqrt( A[j][j] - sum_k L[j][k]^2 )
 *   Step 2 (below diagonal):  L[i][j] = ( A[i][j] - sum_k L[i][k]*L[j][k] ) / L[j][j]
 *
 * Uses common.h so the matrix, checksum and residual are the same as in the
 * OpenMP, MPI and CUDA versions.
 *
 * Compile (x64 Native Tools Command Prompt):  cl /O2 Cholesky_Seq.c
 * Run:                                        Cholesky_Seq.exe <file.mtx>  or  <n>
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "common.h"

/* Wall-clock time in seconds (C11 timespec_get, works on Windows and Linux) */
static double now_seconds(void)
{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Returns 0 on success, -1 if the matrix is not positive definite */
static int cholesky_seq(const double *A, double *L, int n)
{
    for (int j = 0; j < n; j++) {
        /* Step 1: diagonal element */
        double s = 0.0;
        for (int k = 0; k < j; k++)
            s += L[j * n + k] * L[j * n + k];
        double d = A[j * n + j] - s;
        if (d <= 0.0) return -1;
        L[j * n + j] = sqrt(d);

        /* Step 2: elements below the diagonal */
        for (int i = j + 1; i < n; i++) {
            double t = 0.0;
            for (int k = 0; k < j; k++)
                t += L[i * n + k] * L[j * n + k];
            L[i * n + j] = (A[i * n + j] - t) / L[j * n + j];
        }
    }
    return 0;
}

int main(int argc, char *argv[])
{
    /* argv[1] = a .mtx file from SuiteSparse, or a size n */
    int n = 0;
    double *A = get_matrix(argc > 1 ? argv[1] : "1000", &n);
    if (!A) return 1;
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    if (!L) { printf("Not enough memory for n = %d\n", n); return 1; }

    double start = now_seconds();
    if (cholesky_seq(A, L, n) != 0) {
        printf("Matrix is not positive definite.\n");
        return 1;
    }
    double elapsed = now_seconds() - start;

    if (n <= 8) {
        print_corner("A", A, n, n);
        print_corner("L", L, n, n);
    }

    double chk = checksum(L, n);
    printf("Version   : Sequential\n");
    printf("Matrix    : %s\n", argc > 1 ? argv[1] : "1000");
    printf("n         : %d\n", n);
    printf("Time (s)  : %.6f\n", elapsed);
    printf("Checksum  : %.10e\n", chk);
    printf("Residual  : %.3e  (max |A - L*L^T|, should be ~1e-12)\n", max_residual(A, L, n));

    /* Machine-readable line for run_benchmark.py */
    printf("RESULT,seq,%d,1,%.6f,%.10e,1\n", n, elapsed, chk);

    free(A);
    free(L);
    return 0;
}
