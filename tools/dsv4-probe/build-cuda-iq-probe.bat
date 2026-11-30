@echo off
rem Builds cuda-iq-probe.exe with a chosen nvcc and code generation, against an already built ggml-base.
rem usage: build-cuda-iq-probe.bat <CUDA toolkit dir> <llama build dir> <out dir> <arch flags...>
rem   e.g. build-cuda-iq-probe.bat "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2" ...\build\llama-cuda out -gencode arch=compute_120,code=sm_120
rem        build-cuda-iq-probe.bat "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3" ...\build\llama-cuda out -gencode arch=compute_90,code=compute_90
setlocal
set "SRC=%~dp0"
set "TK=%~1"
set "LB=%~2"
set "OUT=%~3"
shift
shift
shift
set "ARCH=%1 %2 %3 %4 %5 %6"
if "%OUT%"=="" (echo usage: %~nx0 toolkit llama-build-dir out-dir arch-flags & exit /b 2)
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%OUT%" mkdir "%OUT%"
set "VT=%SRC%..\..\third_party\llama.cpp"
"%TK%\bin\nvcc.exe" -allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -std=c++17 -O2 %ARCH% -I"%VT%\ggml\src\ggml-cuda" -I"%VT%\ggml\src" -I"%VT%\ggml\include" "%SRC%cuda-iq-probe.cu" -o "%OUT%\cuda-iq-probe.exe" -L"%LB%\ggml\src\Release" -lggml-base -Xcompiler "/EHsc" || exit /b 1
copy /y "%LB%\bin\Release\ggml-base.dll" "%OUT%\" >nul
echo built %OUT%\cuda-iq-probe.exe
endlocal
