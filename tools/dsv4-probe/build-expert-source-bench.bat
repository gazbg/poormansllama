@echo off
rem Builds expert-source-bench.exe (T-DV-04): the bench compiles llama-expert-source.cpp itself and only needs the gguf API from an ALREADY BUILT ggml-base.
rem usage: build-expert-source-bench.bat <llama build dir, e.g. ...\build\llama-cuda> <out dir>
setlocal
set "SRC=%~dp0"
set "LB=%~1"
set "OUT=%~2"
if "%LB%"=="" (echo usage: %~nx0 llama-build-dir out-dir & exit /b 2)
if "%OUT%"=="" (echo usage: %~nx0 llama-build-dir out-dir & exit /b 2)
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%OUT%" mkdir "%OUT%"
set "VT=%SRC%..\..\third_party\llama.cpp"
cl /nologo /O2 /EHsc /std:c++17 /DGGML_SHARED /I"%VT%\ggml\include" "%SRC%expert-source-bench.cpp" "%VT%\src\llama-expert-source.cpp" /Fo"%OUT%\\" /Fe:"%OUT%\expert-source-bench.exe" /link /LIBPATH:"%LB%\ggml\src\Release" ggml-base.lib || exit /b 1
for %%F in (ggml-base.dll) do copy /y "%LB%\bin\Release\%%F" "%OUT%\" >nul
echo built %OUT%\expert-source-bench.exe
endlocal
