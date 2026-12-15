@echo off
cd /d "%~dp0"
set REPO=YOUR_GITHUB_USERNAME/cholesky-datasets
echo ===== 0/3 Prepare datasets =====
python prepare_mtx.py --repo %REPO% || goto fail
echo ===== 1/3 CUDA (also gives the sequential times) =====
python run_benchmark.py --version cuda --cmd "cholesky_cuda.exe {file}"
echo ===== 2/3 OpenMP =====
python run_benchmark.py --version omp --cmd "Cholesky_OMP.exe {file} {workers}" --workers 1 2 4 8
echo ===== 3/3 MPI =====
python run_benchmark.py --version mpi --cmd "mpiexec -n {workers} Cholesky_MPI.exe {file}" --workers 1 2 4 8
echo ===== Graphs =====
python plot_results.py > summary.txt
type summary.txt
echo ALL DONE
pause
goto :eof
:fail
echo FAILED
pause
