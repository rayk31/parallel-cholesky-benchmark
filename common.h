/*
 * common.h - shared by ALL versions (sequential, OpenMP, MPI, CUDA)
 *
 * Why this file matters for the assignment:
 *   "All sequential and parallel implementations must solve the SAME
 *    computational problem." Every teammate includes this file, so every
 *   version builds the exact same matrix from the same seed and checks
 *   its answer the same way.
 *
 * Cholesky decomposition:  A = L * L^T
 *   A : n x n symmetric positive definite (SPD) matrix  (input)
 *   L : n x n lower-triangular matrix                   (output)
 *
 * Matrices are stored as 1D arrays in row-major order:
 *   element (i, j) is  M[i * n + j]
 */
#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define DEFAULT_SEED 2103u   /* course code, so everyone uses the same seed */

/* ---------- Deterministic random numbers ----------
 * rand() can differ between compilers and platforms (Windows vs Linux,
 * gcc vs nvcc). This tiny generator gives identical numbers everywhere. */
static unsigned int lcg_state = 1u;

static void lcg_seed(unsigned int seed) { lcg_state = seed; }

static double lcg_rand(void)             /* returns a value in [0, 1] */
{
    lcg_state = lcg_state * 1103515245u + 12345u;
    return (double)((lcg_state >> 16) & 0x7FFF) / 32767.0;
}

/* ---------- Build an SPD matrix ----------
 * Cholesky only works on symmetric positive definite matrices.
 * A symmetric matrix whose diagonal is bigger than the sum of the other
 * values in its row ("diagonally dominant") is guaranteed to be SPD. */
static void generate_spd(double *A, int n, unsigned int seed)
{
    lcg_seed(seed);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++) {
            double v = lcg_rand();
            A[i * n + j] = v;          /* lower half */
            A[j * n + i] = v;          /* mirror: symmetric */
        }
    for (int i = 0; i < n; i++) {
        double rowsum = 0.0;
        for (int j = 0; j < n; j++)
            if (j != i) rowsum += fabs(A[i * n + j]);
        A[i * n + i] = rowsum + 1.0;   /* diagonally dominant */
    }
}

/* ---------- Checksum ----------
 * Sum of every value in L. Each version prints it: if the sequential,
 * OpenMP, MPI and CUDA checksums match, they produced the same result. */
static double checksum(const double *L, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++)
            s += L[i * n + j];
    return s;
}

/* ---------- Correctness check ----------
 * Rebuilds A from L * L^T and returns the largest error.
 * Checking every element costs O(n^3), so for big matrices we check
 * 2000 random elements instead. A tiny value (e.g. 1e-12) means correct. */
static double max_residual(const double *A, const double *L, int n)
{
    double worst = 0.0;
    long total = (long)n * (n + 1) / 2;
    int samples = (total <= 500000) ? -1 : 2000;   /* -1 = check all */

    if (samples < 0) {
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++) {
                double s = 0.0;
                for (int k = 0; k <= j; k++) s += L[i * n + k] * L[j * n + k];
                double err = fabs(s - A[i * n + j]);
                if (err > worst) worst = err;
            }
    } else {
        lcg_seed(12345u);
        for (int t = 0; t < samples; t++) {
            int i = (int)(lcg_rand() * (n - 1));
            int j = (int)(lcg_rand() * i);
            double s = 0.0;
            for (int k = 0; k <= j; k++) s += L[i * n + k] * L[j * n + k];
            double err = fabs(s - A[i * n + j]);
            if (err > worst) worst = err;
        }
    }
    return worst;
}

/* Print the top-left corner of a matrix (useful for small demos). */
static void print_corner(const char *name, const double *M, int n, int size)
{
    if (size > n) size = n;
    printf("%s (top-left %dx%d):\n", name, size, size);
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) printf("%9.4f ", M[i * n + j]);
        printf("\n");
    }
}

#ifdef _MSC_VER                 /* Visual Studio: allow fopen / fscanf */
#pragma warning(push)
#pragma warning(disable: 4996)
#endif

/* ---------- Read a matrix from the SuiteSparse Matrix Collection ----------
 * Matrix Market (.mtx) file, "coordinate real symmetric" (or general / array).
 * The file only stores the lower triangle of a symmetric matrix, so each
 * entry is copied to both (i, j) and (j, i). Returns a full n x n matrix in
 * row-major order (free it with free), or NULL if the file cannot be used. */
static double *read_mtx(const char *path, int *n_out)
{
    FILE *f = fopen(path, "r");
    if (!f) { printf("Cannot open %s\n", path); return NULL; }

    char line[1024];
    if (!fgets(line, sizeof line, f)) { fclose(f); return NULL; }
    int coordinate = strstr(line, "coordinate") != NULL;
    int symmetric  = strstr(line, "symmetric") != NULL;
    if (strstr(line, "complex") || strstr(line, "pattern")) {
        printf("%s: only real matrices are supported\n", path);
        fclose(f); return NULL;
    }

    do {                                        /* skip % comment lines */
        if (!fgets(line, sizeof line, f)) { fclose(f); return NULL; }
    } while (line[0] == '%');

    long rows = 0, cols = 0, nnz = 0;
    if (coordinate) sscanf(line, "%ld %ld %ld", &rows, &cols, &nnz);
    else            sscanf(line, "%ld %ld", &rows, &cols);
    if (rows <= 0 || rows != cols) {
        printf("%s: matrix must be square\n", path);
        fclose(f); return NULL;
    }

    int n = (int)rows;
    double *A = (double *)calloc((size_t)n * n, sizeof(double));
    if (!A) { printf("Not enough memory for n = %d\n", n); fclose(f); return NULL; }

    if (coordinate) {
        for (long e = 0; e < nnz; e++) {
            long i, j; double v;
            if (fscanf(f, "%ld %ld %lf", &i, &j, &v) != 3) break;
            i--; j--;                            /* file is 1-based */
            A[(size_t)i * n + j] = v;
            if (symmetric) A[(size_t)j * n + i] = v;
        }
    } else {                                    /* dense "array" format, by column */
        for (long j = 0; j < n; j++)
            for (long i = (symmetric ? j : 0); i < n; i++) {
                double v;
                if (fscanf(f, "%lf", &v) != 1) break;
                A[(size_t)i * n + j] = v;
                if (symmetric) A[(size_t)j * n + i] = v;
            }
    }
    fclose(f);
    *n_out = n;
    return A;
}

/* argv[1] can be a .mtx file (public dataset) or a number n (generated matrix).
 * Returns the full matrix A and sets *n_out. */
static double *get_matrix(const char *arg, int *n_out)
{
    size_t len = strlen(arg);
    if (len > 4 && strcmp(arg + len - 4, ".mtx") == 0)
        return read_mtx(arg, n_out);

    int n = atoi(arg);
    if (n <= 0) { printf("Bad matrix size: %s\n", arg); return NULL; }
    double *A = (double *)malloc((size_t)n * n * sizeof(double));
    if (!A) { printf("Not enough memory for n = %d\n", n); return NULL; }
    generate_spd(A, n, DEFAULT_SEED);
    *n_out = n;
    return A;
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#endif
