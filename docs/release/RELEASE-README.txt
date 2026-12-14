poormansllama - Windows x64, CUDA 12 build (llama-server, llama-completion, llama-layer-streaming)
=====================================================================================================

This zip holds the server built from the vendored llama.cpp fork in this repository, with the
layer-residency and hybrid-MoE work (opt-in flags; default llama.cpp behaviour is unchanged).

WHAT IS IN THE ZIP
  llama-server.exe            the OpenAI-compatible server (its code is in llama-server-impl.dll)
  llama-completion.exe        the one-shot completion tool (code in llama-completion-impl.dll)
  llama-layer-streaming.exe   the layer-residency runner (experimental, for measurements)
  llama.dll, llama-common.dll, mtmd.dll, ggml*.dll
                              the engine; ggml-cuda.dll is the CUDA backend
  libcrypto-3-x64.dll, libssl-3-x64.dll
                              OpenSSL 3 (Apache License 2.0), used for HTTPS
  msvcp140.dll, vcruntime140.dll, vcruntime140_1.dll
                              Microsoft Visual C++ runtime (redistributable)
  LICENSE-llama.cpp.txt       llama.cpp license (MIT)

WHAT IS NOT IN THE ZIP: THE CUDA RUNTIME
  The CUDA runtime DLLs (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll) are published by
  llama.cpp, not here. Download  cudart-llama-bin-win-cuda-12.4-x64.zip  from the llama.cpp release
  page (https://github.com/ggml-org/llama.cpp/releases/tag/b13171) and copy its .dll files into the
  folder that holds llama-server.exe. The setup wizard does this for you (setup.ps1, install method
  "release").
  The build was made with CUDA 12.3; the 12.4 runtime is a compatible newer 12.x runtime.

REQUIREMENTS
  - Windows 10/11 x64.
  - An NVIDIA GPU with a current driver. Native code for compute capability 6.1 (Pascal, GTX 10xx),
    7.5 (Turing), 8.6 (Ampere) and 8.9 (Ada). Blackwell (RTX 50xx, sm_120) and Hopper use the PTX
    copy of the kernels: the driver compiles it on first use, so the first start is slower.
  - The CUDA runtime DLLs above, in the same folder.
  - No CUDA toolkit, CMake or Visual Studio is needed to run this build.

RUN
  llama-server.exe -m <model.gguf> --port 8090
  The wizard emits the measured flags for each supported model (see docs/SETUP.md in the repository).

VERIFY THE ZIP
  The release notes list the SHA-256 of this zip. In PowerShell:
    Get-FileHash .\poormansllama-*-win-cuda-12.3-x64.zip -Algorithm SHA256

NOT MEASURED IN THIS PACKAGE
  This file describes the build. The GPU behaviour of this exact zip is checked separately (see the
  release notes); a build that starts is not a performance or quality claim.
