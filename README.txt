Cholesky benchmark on public datasets (SuiteSparse Matrix Collection, sparse.tamu.edu)

1. Put the downloaded Matrix Market files (.tar.gz or .mtx) in the "datasets" folder.
   Filter used: Rows 10-8000, Columns 10-8000, Positive Definite = Yes,
   Rutherford-Boeing Type = Real.
2. Open "x64 Native Tools Command Prompt for VS 2022" and run:   build_all.bat
3. Close other apps, then run:                                   run_all_mtx.bat
   - prepare_mtx.py unpacks the files, checks each one with the sequential
     program and writes datasets_mtx.csv (expected checksums)
   - run_benchmark.py runs CUDA, OpenMP (1/2/4/8 threads) and MPI (1/2/4/8 processes)
   - plot_results.py draws the graphs into graphs\ and writes summary.txt

Each program also runs on one file directly, e.g.
   Cholesky_Seq.exe datasets\bcsstk01.mtx
   Cholesky_OMP.exe datasets\bcsstk01.mtx 8
   mpiexec -n 8 Cholesky_MPI.exe datasets\bcsstk01.mtx
   cholesky_cuda.exe datasets\bcsstk01.mtx 128
