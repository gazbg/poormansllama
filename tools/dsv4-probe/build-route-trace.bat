@echo off
rem Builds route-trace.exe against an ALREADY BUILT llama.cpp (import libs + DLLs), so no 40-minute CUDA build is needed.
rem usage: build-route-trace.bat <llama build dir, e.g. C:\...\build\llama-cuda> <out dir>
rem The headers come from the vendored tree next to this file; they must match the DLLs (llama.h / ggml-backend.h are
rem diffed by the caller).  The DLLs are COPIED to <out dir>, nothing in the llama build dir is modified.
setlocal
set "SRC=%~dp0"
set "LB=%~1"
set "OUT=%~2"
if "%LB%"=="" (echo usage: %~nx0 llama-build-dir out-dir & exit /b 2)
if "%OUT%"=="" (echo usage: %~nx0 llama-build-dir out-dir & exit /b 2)
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%OUT%" mkdir "%OUT%"
set "VT=%SRC%..\..\third_party\llama.cpp"
cl /nologo /O2 /EHsc /std:c++17 /DLLAMA_SHARED /DGGML_SHARED /I"%VT%\include" /I"%VT%\ggml\include" "%SRC%route-trace.cpp" "%VT%\src\llama-expert-source.cpp" /Fo"%OUT%\\" /Fe:"%OUT%\route-trace.exe" /link /LIBPATH:"%LB%\src\Release" /LIBPATH:"%LB%\ggml\src\Release" llama.lib ggml.lib ggml-base.lib || exit /b 1
for %%F in (llama.dll ggml.dll ggml-base.dll ggml-cpu.dll ggml-cuda.dll) do copy /y "%LB%\bin\Release\%%F" "%OUT%\" >nul
echo built %OUT%\route-trace.exe
endlocal
