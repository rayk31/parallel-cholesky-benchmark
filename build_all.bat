@echo off
cd /d "%~dp0"
where cl >nul 2>nul && goto build
rem cl not found: load the Visual Studio compiler (x64)
for %%V in (2022 18 2026 2019) do for %%E in (Community Professional Enterprise BuildTools) do (
  if exist "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
    goto build
  )
  if exist "C:\Program Files (x86)\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
    goto build
  )
)
echo Could not find Visual Studio. Open "x64 Native Tools Command Prompt for VS 2022" and run build_all.bat there.
goto fail
:build
cd /d "%~dp0"
cl /nologo /O2 Cholesky_Seq.c || goto fail
cl /nologo /O2 /openmp /EHsc Cholesky_OMP.cpp || goto fail
cl /nologo /O2 /I"%MSMPI_INC%." Cholesky_MPI.c "%MSMPI_LIB64%msmpi.lib" || goto fail
nvcc -O2 -arch=sm_89 cholesky_cuda.cu -o cholesky_cuda.exe || goto fail
echo.
echo BUILD OK
goto :eof
:fail
echo.
echo BUILD FAILED
pause
