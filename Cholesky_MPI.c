/*
 * cholesky_mpi.c - MPI parallel version (individual work)
 *
 * Windows (Visual Studio + MS-MPI):  add this file and common.h to the
 *     project, build x64 Release, then in PowerShell:
 *         mpiexec -n 4 .\x64\Release\Cholesky_MPI.exe 2000
 * Linux:  mpicc -O2 cholesky_mpi.c -o cholesky_mpi -lm
 *         mpiexec -n 4 ./cholesky_mpi 2000
 *
 * Same algorithm as cholesky_seq.c (column by column). What changes:
 *
 * 1. DISTRIBUTED MEMORY: each MPI process has its own memory and cannot see
 *    the others' data. So the rows of A and L are shared out between the
 *    processes using a ROW-CYCLIC layout:
 *        row i belongs to process  i % size,  stored at local slot  i / size
 *    e.g. 4 processes: P0 gets rows 0,4,8,...  P1 gets rows 1,5,9,...
 *    Cyclic (not one big block per process) keeps the work balanced: later
 *    columns only have rows near the bottom left, and with cyclic every
 *    process still owns some of them.
 *
 * 2. For each column j:
 *    Step 1  the OWNER of row j computes the diagonal L[j][j]
 *            (it already has the whole of row j of L in its memory)
 *    Bcast   the owner sends row j of L (j+1 values) to every process
 *            with MPI_Bcast - this is the only communication per column
 *    Step 2  every process computes L[i][j] for ITS OWN rows i > j, using
 *            its own row i and the broadcast row j. No other data needed.
 *    MPI_Bcast also acts as the synchronisation point between columns
 *    (like the barriers in the OpenMP version).
 *
 * 3. Rank 0 builds A, sends the rows out (MPI_Send/MPI_Recv), and at the end
 *    collects the rows of L back to print the checksum and residual.
 */
#include <mpi.h>
#include <string.h>
#include "common.h"

 /* How many rows process 'rank' owns: rows rank, rank+size, rank+2*size, ... */
static int rows_owned(int n, int rank, int size)
{
    return (rank < n) ? (n - rank + size - 1) / size : 0;
}

/* Decompose. Aloc/Lloc hold only this process's rows (nloc x n each).
   rowj is a buffer of n doubles for the broadcast row.
   Returns 0 on success, -1 if A is not positive definite. */
static int cholesky_mpi(const double* Aloc, double* Lloc, double* rowj,
    int n, int rank, int size)
{
    int nloc = rows_owned(n, rank, size);

    for (int j = 0; j < n; j++) {
        int owner = j % size;

        /* Step 1: diagonal - only the owner of row j does this */
        if (rank == owner) {
            double* Lj = &Lloc[(j / size) * n];
            double s = 0.0;
            for (int k = 0; k < j; k++)
                s += Lj[k] * Lj[k];
            double d = Aloc[(j / size) * n + j] - s;
            /* sqrt(d) is always > 0, so -1 is a safe "failed" signal */
            Lj[j] = (d > 0.0) ? sqrt(d) : -1.0;
            memcpy(rowj, Lj, (size_t)(j + 1) * sizeof(double));
        }

        /* Send row j of L (L[j][0..j]) from the owner to everybody */
        MPI_Bcast(rowj, j + 1, MPI_DOUBLE, owner, MPI_COMM_WORLD);

        if (rowj[j] <= 0.0) return -1;   /* every process sees the same value */

        /* Step 2: my own rows below the diagonal.
           First local slot whose global row index i = li*size + rank is > j */
        int start = (j >= rank) ? (j - rank) / size + 1 : 0;
        for (int li = start; li < nloc; li++) {
            double* Li = &Lloc[li * n];
            double t = 0.0;
            for (int k = 0; k < j; k++)
                t += Li[k] * rowj[k];
            Li[j] = (Aloc[li * n + j] - t) / rowj[j];
        }
    }
    return 0;
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* argv[1] = a .mtx file from SuiteSparse, or a size n.
       Rank 0 reads the matrix and tells everyone the size. */
    int n = 0;
    double* Afull = NULL;
    if (rank == 0) {
        Afull = get_matrix(argc > 1 ? argv[1] : "1000", &n);
        if (!Afull) n = -1;
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (n <= 0) {
        MPI_Finalize();
        return 1;
    }
    int nloc = rows_owned(n, rank, size);

    /* Local storage: only my rows (calloc -> zeros above the diagonal) */
    double* Aloc = (double*)malloc((size_t)(nloc > 0 ? nloc : 1) * n * sizeof(double));
    double* Lloc = (double*)calloc((size_t)(nloc > 0 ? nloc : 1) * n, sizeof(double));
    double* rowj = (double*)malloc((size_t)n * sizeof(double));
    double* A = NULL, * L = NULL;          /* full matrices, rank 0 only */

    int ok = (Aloc && Lloc && rowj);
    if (rank == 0) {
        A = Afull;
        L = (double*)calloc((size_t)n * n, sizeof(double));
        ok = ok && A && L;
    }
    int all_ok;
    MPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!all_ok) {
        if (rank == 0) printf("Not enough memory for n = %d\n", n);
        MPI_Finalize();
        return 1;
    }

    /* ---------- Distribute: rank 0 builds A and sends each row to its owner */
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    if (rank == 0) {
        t_start = MPI_Wtime();                /* don't count reading the matrix */
        for (int i = 0; i < n; i++) {
            int owner = i % size;
            if (owner == 0)
                memcpy(&Aloc[(i / size) * n], &A[(size_t)i * n], (size_t)n * sizeof(double));
            else
                MPI_Send(&A[(size_t)i * n], n, MPI_DOUBLE, owner, i, MPI_COMM_WORLD);
        }
    }
    else {
        for (int li = 0; li < nloc; li++)
            MPI_Recv(&Aloc[li * n], n, MPI_DOUBLE, 0, li * size + rank,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    /* ---------- Decompose (this is the time compared with sequential/OpenMP) */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    int status = cholesky_mpi(Aloc, Lloc, rowj, n, rank, size);
    MPI_Barrier(MPI_COMM_WORLD);
    double compute_time = MPI_Wtime() - t0;

    if (status != 0) {
        if (rank == 0) printf("Matrix is not positive definite.\n");
        MPI_Finalize();
        return 1;
    }

    /* ---------- Collect: every process sends its rows of L back to rank 0 */
    if (rank == 0) {
        for (int i = 0; i < n; i++) {
            int owner = i % size;
            if (owner == 0)
                memcpy(&L[(size_t)i * n], &Lloc[(i / size) * n], (size_t)n * sizeof(double));
            else
                MPI_Recv(&L[(size_t)i * n], n, MPI_DOUBLE, owner, i,
                    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }
    else {
        for (int li = 0; li < nloc; li++)
            MPI_Send(&Lloc[li * n], n, MPI_DOUBLE, 0, li * size + rank, MPI_COMM_WORLD);
    }
    double total_time = MPI_Wtime() - t_start;   /* send A + decompose + collect L */

    if (rank == 0) {
        if (n <= 8) { print_corner("A", A, n, n); print_corner("L", L, n, n); }

        printf("Version   : MPI\n");
        printf("Matrix    : %s\n", argc > 1 ? argv[1] : "1000");
        printf("n         : %d\n", n);
        printf("Processes : %d\n", size);
        printf("Time (s)  : %.6f  (decomposition only)\n", compute_time);
        printf("Total (s) : %.6f  (incl. sending A out and collecting L)\n", total_time);
        printf("Checksum  : %.10e\n", checksum(L, n));
        printf("Residual  : %.3e  (max |A - L*L^T|, should be ~1e-12)\n",
            max_residual(A, L, n));

        /* Same CSV layout as the other versions, plus the total time */
        printf("CSV,mpi,%d,%d,%.9f,%.9f\n", n, size, compute_time, total_time);
        /* Machine-readable line for run_benchmark.py */
        printf("RESULT,mpi,%d,%d,%.6f,%.10e,1\n", n, size, compute_time, checksum(L, n));

        free(A); free(L);
    }

    free(Aloc); free(Lloc); free(rowj);
    MPI_Finalize();
    return 0;
}