@echo off
rem Builds tools\vmm-pool-probe\vmm-pool-probe.exe (CUDA runtime and driver API only; does not touch the tree).
rem Run it under the GPU mutex:   powershell -NoProfile -File tools\with-gpu-lock.ps1 -VerdictTag pool00-probe -Command "tools\vmm-pool-probe\vmm-pool-probe.exe --reserve-gib 20 --commit-gib 4 --handles-mib 2,16,32,64"
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set HERE=%~dp0
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" -O2 -std=c++17 -gencode arch=compute_120,code=sm_120 ^
  -Xcompiler "/EHsc /Zc:__cplusplus" -o "%HERE%vmm-pool-probe.exe" "%HERE%vmm-pool-probe.cu" -lcuda > "%HERE%build.log" 2>&1
echo nvcc exit %ERRORLEVEL%
