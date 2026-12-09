llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

# G31: the C API a frontend uses for the hybrid MoE decode (stubs when LLAMA_LAYER_STREAMING is off)
target_sources(llama PRIVATE llama-hybrid-api.cpp)
# G32: the layer-major prefill of the server (stubs when LLAMA_LAYER_STREAMING is off)
target_sources(llama PRIVATE llama-lm-prefill.cpp)
# dense decode streaming: the streamed layers of a dense model are computed on the device from a ring of VRAM slots (stubs when LLAMA_LAYER_STREAMING is off)
target_sources(llama PRIVATE llama-dense-stream.cpp)
# background read-ahead of a memory-mapped per-layer embedding table
target_sources(llama PRIVATE llama-ple-readahead.cpp)

# private research: experimental CUDA-only layer streaming (default OFF)
if (LLAMA_LAYER_STREAMING)
    target_sources(llama PRIVATE
        llama-layer-streaming.cpp
        llama-layer-streaming-pool.cpp
    )
    # T-GPLR-36 follow-up: the host-memory sampler is a separate TU because it
    # needs <windows.h> (min/max/small macros) and llama-layer-streaming.cpp
    # uses std::min/std::max and locals named `small`.
    target_sources(llama PRIVATE llama-layer-streaming-host-mem.cpp)
    # T-Q36-AER: opt-in hybrid MoE decode (VRAM expert cache + host miss engine)
    target_sources(llama PRIVATE llama-moe-hybrid.cpp)
    # T-DV-04: the expert reader (unbuffered, overlapped-free thread pool; no mmap fault path) for models whose experts do not fit in RAM
    target_sources(llama PRIVATE llama-expert-source.cpp)
    # T-DV-11: the RAM tier of expert slices built on it (reserved address range per bank, slices committed as they are read)
    target_sources(llama PRIVATE llama-expert-pool.cpp)
    # opt-in page lock of the most used experts that are not in the video-memory cache (--hybrid-moe-ram-lock-mib)
    target_sources(llama PRIVATE llama-expert-lock.cpp)
    target_compile_definitions(llama PRIVATE LLAMA_LAYER_STREAMING)
endif()
