#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>          /* timer (clock_gettime not on Windows) */
#include <cuda_runtime.h>
#include "common.h"

#define DIAG_THREADS 256      /* threads for diag_kernel, must be power of 2 */

/* check every CUDA call, stop if got error */
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error: %s (%s, line %d)\n",                   \
                    cudaGetErrorString(err), __FILE__, __LINE__);               \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* index for column-major (store by column) */
#define COL(i, k, n) ((size_t)(k) * (n) + (i))

/* helpers, matrix + checksum + residual are in common.h */
static double max_difference(const double *X, const double *Y, int n)
{
    double worst = 0.0;
    for (long k = 0; k < (long)n * n; k++) {
        double d = fabs(X[k] - Y[k]);
        if (d > worst) worst = d;
    }
    return worst;
}

static double now_seconds(void)
{
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

/* sequential version (CPU) */
static int cholesky_seq(const double *A, double *L, int n)
{
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < j; k++)
            s += L[j * n + k] * L[j * n + k];
        double d = A[j * n + j] - s;
        if (d <= 0.0) return -1;
        L[j * n + j] = sqrt(d);

        for (int i = j + 1; i < n; i++) {
            double t = 0.0;
            for (int k = 0; k < j; k++)
                t += L[i * n + k] * L[j * n + k];
            L[i * n + j] = (A[i * n + j] - t) / L[j * n + j];
        }
    }
    return 0;
}

/* CUDA kernels (GPU) */

/* step 1: find L[j][j]
   each thread adds part of the sum, then add them in halves
   256 -> 128 -> 64 ... -> 1 */
__global__ void diag_kernel(const double *A, double *L, int n, int j, int *failed)
{
    __shared__ double partial[DIAG_THREADS];   /* shared memory for this block */
    int tid = threadIdx.x;

    double s = 0.0;
    for (int k = tid; k < j; k += blockDim.x) {   /* thread 0 does k=0,256,512... */
        double v = L[COL(j, k, n)];
        s += v * v;
    }
    partial[tid] = s;
    __syncthreads();                              /* barrier, wait for all threads */

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }

    if (tid == 0) {                               /* only thread 0 writes */
        double d = A[COL(j, j, n)] - partial[0];
        if (d <= 0.0) { *failed = 1; d = 1.0; }   /* matrix not SPD */
        L[COL(j, j, n)] = sqrt(d);
    }
}

/* step 2: find L[i][j] below the diagonal, 1 thread = 1 row */
__global__ void column_kernel(const double *A, double *L, int n, int j)
{
    int i = j + 1 + blockIdx.x * blockDim.x + threadIdx.x;   /* which row this thread does */
    if (i >= n) return;                                      /* extra threads stop here */

    double t = 0.0;
    for (int k = 0; k < j; k++)
        t += L[COL(i, k, n)] * L[COL(j, k, n)];
    L[COL(i, j, n)] = (A[COL(i, j, n)] - t) / L[COL(j, j, n)];
}

/* CPU code that runs the GPU
   kernel_ms = GPU calculation only, total_ms = calculation + copying */
static int cholesky_cuda(const double *A, double *L, int n, int block,
                         float *kernel_ms, float *total_ms)
{
    size_t bytes = (size_t)n * n * sizeof(double);
    double *d_A, *d_L, *L_colmajor;
    int *d_failed, failed = 0;

    /* 1. allocate GPU memory */
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_L, bytes));
    CUDA_CHECK(cudaMalloc(&d_failed, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_L, 0, bytes));
    CUDA_CHECK(cudaMemset(d_failed, 0, sizeof(int)));
    L_colmajor = (double *)malloc(bytes);

    /* timers */
    cudaEvent_t t0, t1, t2, t3;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventCreate(&t2); cudaEventCreate(&t3);

    /* 2. copy A to GPU */
    cudaEventRecord(t0);
    CUDA_CHECK(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));

    /* 3. run kernels column by column */
    cudaEventRecord(t1);
    for (int j = 0; j < n; j++) {
        diag_kernel<<<1, DIAG_THREADS>>>(d_A, d_L, n, j, d_failed);

        int rows = n - j - 1;
        if (rows > 0) {
            int blocks = (rows + block - 1) / block;       /* round up */
            column_kernel<<<blocks, block>>>(d_A, d_L, n, j);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    cudaEventRecord(t2);

    /* 4. copy L back to CPU */
    CUDA_CHECK(cudaMemcpy(L_colmajor, d_L, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&failed, d_failed, sizeof(int), cudaMemcpyDeviceToHost));
    cudaEventRecord(t3);
    cudaEventSynchronize(t3);

    cudaEventElapsedTime(kernel_ms, t1, t2);
    cudaEventElapsedTime(total_ms, t0, t3);

    /* 5. change back to row-major */
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++)
            L[i * n + k] = L_colmajor[COL(i, k, n)];

    /* 6. free GPU memory */
    cudaFree(d_A); cudaFree(d_L); cudaFree(d_failed);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaEventDestroy(t2); cudaEventDestroy(t3);
    free(L_colmajor);
    return failed ? -1 : 0;
}

/* main */
int main(int argc, char *argv[])
{
    /* argv[1] = a .mtx file from SuiteSparse, or a size n */
    int n = 0;

    /* block sizes to test */
    int default_blocks[] = {64, 128, 256, 512};
    int *blocks = default_blocks, count = 4;
    if (argc > 2) {
        count = argc - 2;
        blocks = (int *)malloc(count * sizeof(int));
        for (int b = 0; b < count; b++) blocks[b] = atoi(argv[b + 2]);
    }

    /* check GPU */
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        printf("No CUDA-capable GPU found.\n");
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    double *A = get_matrix(argc > 1 ? argv[1] : "1000", &n);
    if (!A) return 1;
    size_t bytes = (size_t)n * n * sizeof(double);
    double *L_seq = (double *)calloc((size_t)n * n, sizeof(double));
    double *L_gpu = (double *)malloc(bytes);
    if (!L_seq || !L_gpu) { printf("Not enough memory for n = %d\n", n); return 1; }

    printf("=====================================================\n");
    printf(" Cholesky Decomposition  (A = L * L^T)  -  CUDA\n");
    printf(" Matrix: %s   (n = %d)\n", argc > 1 ? argv[1] : "1000", n);
    printf(" GPU: %s (%d multiprocessors)\n", prop.name, prop.multiProcessorCount);
    printf("=====================================================\n");

    /* sequential */
    double start = now_seconds();
    if (cholesky_seq(A, L_seq, n) != 0) { printf("Matrix is not positive definite.\n"); return 1; }
    double t_seq = now_seconds() - start;

    if (n <= 6) { print_corner("A", A, n, n); print_corner("L", L_seq, n, n); }

    printf("\n[Sequential - CPU]\n");
    printf("  Time      : %.6f s\n", t_seq);
    printf("  Checksum  : %.10e\n", checksum(L_seq, n));
    printf("  Residual  : %.3e  (max |A - L*L^T|, ~1e-12 = correct)\n",
           max_residual(A, L_seq, n));

    /* line for the python script to read */
    printf("RESULT,seq,%d,1,%.6f,%.10e,1\n", n, t_seq, checksum(L_seq, n));

    /* warm up GPU first, the first CUDA call is slow */
    CUDA_CHECK(cudaFree(0));

    /* CUDA, for each block size */
    printf("\n[CUDA - GPU]\n");
    printf("  Block | Kernel (s) | Total incl. copy (s) | Speedup kernel | Speedup total | Same?\n");
    printf("  ------+------------+----------------------+----------------+---------------+------\n");

    for (int b = 0; b < count; b++) {
        float kernel_ms, total_ms;
        if (cholesky_cuda(A, L_gpu, n, blocks[b], &kernel_ms, &total_ms) != 0) {
            printf("Matrix is not positive definite.\n");
            return 1;
        }
        double t_kernel = kernel_ms / 1000.0, t_total = total_ms / 1000.0;
        double diff = max_difference(L_seq, L_gpu, n);

        printf("  %5d | %10.6f | %20.6f | %14.3f | %13.3f | %s (diff %.1e)\n",
               blocks[b], t_kernel, t_total, t_seq / t_kernel, t_seq / t_total,
               diff < 1e-9 ? "YES" : "NO ", diff);
        printf("RESULT,cuda_kernel,%d,%d,%.6f,%.10e,%d\n", n, blocks[b], t_kernel,
               checksum(L_gpu, n), diff < 1e-9);
        printf("RESULT,cuda_total,%d,%d,%.6f,%.10e,%d\n", n, blocks[b], t_total,
               checksum(L_gpu, n), diff < 1e-9);
    }

    printf("\n  Checksum (GPU): %.10e\n", checksum(L_gpu, n));
    printf("\nNotes:\n");
    printf("  - Speedup = T_sequential / T_cuda. Efficiency (S / p) is not used for\n");
    printf("    CUDA: a GPU runs thousands of threads, so 'p' is not comparable.\n");
    printf("  - 'Total' includes copying the matrix to and from the GPU.\n");

    free(A); free(L_seq); free(L_gpu);
    if (blocks != default_blocks) free(blocks);
    return 0;
}
