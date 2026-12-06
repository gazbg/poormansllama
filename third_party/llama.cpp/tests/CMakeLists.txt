find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# VOD-1 (docs/plans/vision-on-demand-plan.md): park / unpark of the vision projector. GPU test that needs a projector and a model path: built, NOT registered with ctest.
# Run: test-mtmd-park <mmproj.gguf> <text-model.gguf> [cycles] under tools/with-gpu-lock.ps1
llama_build(test-mtmd-park.cpp LINK mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

if (LLAMA_LAYER_STREAMING)
    # Host-only chunk-layout arithmetic for the layer-major tail-chunk design
    # (T-Q38CTX-01): no GPU, no model.
    llama_build_and_test(test-layer-streaming-layout.cpp)
    target_compile_definitions(test-layer-streaming-layout PRIVATE LLAMA_LAYER_STREAMING)

    # T-GPLR-00: host-only GGUF inventory arithmetic and malformed-metadata
    # fixtures: writes tiny synthetic GGUFs and checks the JSON byte classes.
    llama_build_and_test(test-layer-streaming-model-inspect.cpp)
    target_compile_definitions(test-layer-streaming-model-inspect PRIVATE LLAMA_LAYER_STREAMING)
    # T-GPLR-05: host-only generator for the unsupported-architecture fixture
    # used by the runner refusal tests (no CUDA, no model load). Links the
    # same combined llama-common target as the other host tests.
    add_executable(make-unsupported-fixture make-unsupported-fixture.cpp)
    target_link_libraries(make-unsupported-fixture PRIVATE llama-common)

    # T-GPLR-01: host-only package-descriptor validation, reference member
    # order, and capability-probe fixtures. No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-descriptors.cpp)
    target_compile_definitions(test-layer-streaming-descriptors PRIVATE LLAMA_LAYER_STREAMING)

    # T-DV-02: host-only DeepSeek V4.1 package fixtures; part B (a real file, metadata only) runs when DSV41_GGUF is set
    llama_build_and_test(test-layer-streaming-deepseek41-package.cpp)
    target_compile_definitions(test-layer-streaming-deepseek41-package PRIVATE LLAMA_LAYER_STREAMING)

    # T-DV-04: the expert reader; the class is not exported from libllama, so the test compiles it in
    llama_build_and_test(test-expert-source.cpp)
    target_sources(test-expert-source PRIVATE ../src/llama-expert-source.cpp)

    # T-DV-11: the RAM tier of expert slices (same reason: compiled into the test)
    llama_build_and_test(test-expert-pool.cpp)
    target_sources(test-expert-pool PRIVATE ../src/llama-expert-pool.cpp ../src/llama-expert-source.cpp)

    # the memory lock of the most used experts (same reason: compiled into the test); on Windows it also checks the real calls on a mapped temporary file
    llama_build_and_test(test-expert-lock.cpp)
    target_sources(test-expert-lock PRIVATE ../src/llama-expert-lock.cpp)

    # T-GPLR-56 A1: host-only proof of the pre-sink telemetry markers (process
    # start, load begin/end) that make Q computable. No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-tel-mark.cpp)
    target_compile_definitions(test-layer-streaming-tel-mark PRIVATE LLAMA_LAYER_STREAMING)

    # T-GPLR-39: host-only equivalence test for the exact top-k router row
    # selection (llama_ls_route_topk_row) that replaced the per-token stable
    # sort in tel_route: pins the emitted id order and the FNV route hash
    # against the pre-T-GPLR-39 algorithm. No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-route-topk.cpp)
    target_compile_definitions(test-layer-streaming-route-topk PRIVATE LLAMA_LAYER_STREAMING)

    # T-GPLR-36 follow-up: host-only test for the host-memory instrument
    # (llama_ls_host_mem_sample): field invariants plus the reactivity property
    # that it reads THIS process (a touched 256 MiB allocation must move the
    # working set). No CUDA, no model load. Skips on platforms without the
    # counters, which the instrument reports as ok == false rather than 0.
    llama_build_and_test(test-layer-streaming-host-mem.cpp)
    target_compile_definitions(test-layer-streaming-host-mem PRIVATE LLAMA_LAYER_STREAMING)

    # G-DYN: host-only test of the dense decode ring planner and the resident split (include/llama-dense-plan.h):
    # header-only arithmetic, no CUDA, no model, no ggml.
    llama_build_and_test(test-dense-ring-plan.cpp)

    # T-GPLR-58 A0: host-only proof of the speculative TG expert-row placement
    # RULES (llama_ls_spec_*), driven by a scripted proposal sequence: a
    # PENDING row is never a hit and is never evicted, an admission is refused
    # at the demand-capacity barrier, cancellation plans oldest-first, and the
    # mode-off shape keeps today's LRU behaviour. No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-tg-spec.cpp)
    target_compile_definitions(test-layer-streaming-tg-spec PRIVATE LLAMA_LAYER_STREAMING)

    # T-GPLR-58 A1: host-only proof of the predictor POLICY (the proposer
    # families, the bar and vote-fusion operators, the count-matched
    # structure-free null and the speculative-fill planner) plus the `--dump`
    # mode the outer port comparator reads. No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-tg-predict.cpp)
    target_compile_definitions(test-layer-streaming-tg-predict PRIVATE LLAMA_LAYER_STREAMING)

    # T-GPLR-71: host-only proof of the TG attention-view COVERAGE GUARD --
    # view_covers_live / should_arm_view_rebuild / record_built_view and
    # arm_tg_view_rebuild, driven directly so the shipped decision (not a copy
    # of it) is what is under test. Covers all three coverage directions, the
    # width reset that stops an un-instrumented build inheriting a stale one,
    # the storm bound over a tg sequence, and the legacy n_pad pin staying
    # inert. No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-tg-view.cpp)
    target_compile_definitions(test-layer-streaming-tg-view PRIVATE LLAMA_LAYER_STREAMING)

    # G22 stage C: host-only proof of the CPU-leg routing of the layer-major prefill (slot_layer() reads the host layer of a CPU-leg layer in phase 0
    # only, the async feed skips such layers and offers the next STREAMED layer). No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-cpu-leg.cpp)
    target_compile_definitions(test-layer-streaming-cpu-leg PRIVATE LLAMA_LAYER_STREAMING)

    # G28: host-only proof of the segmented layer-major prefill arithmetic (src/llama-ls-segments.h: chunks per segment, segment-relative slab offsets, slab size). Header-only, no libraries.
    add_executable(test-layer-streaming-segments test-layer-streaming-segments.cpp)
    add_test(NAME test-layer-streaming-segments COMMAND $<TARGET_FILE:test-layer-streaming-segments>)
    set_property(TEST test-layer-streaming-segments PROPERTY LABELS main)

    # T-GPLR-61 step A: host-only proof of the `moe-row-split` POLICY AND SHAPE
    # (AC1) -- ls_classify_row / ls_evaluate_gate / ls_plan_split driven
    # directly, so the shipped partition and refusal contract is what is under
    # test. Covers all seven AC1 fixtures (all-READY inert, all-PENDING under an
    # open gate, a closed gate returning PENDING rows to the ordinary wait path,
    # a mixed set, an absent row refusing, an unevaluable policy refusing, and
    # inert constant-width padding), plus the gate arithmetic against the
    # measured constants it was derived from. No CUDA, no model load. This does
    # NOT prove the identity gate -- that is AC2, a separate GPU task.
    llama_build_and_test(test-layer-streaming-expert-split.cpp)
    target_compile_definitions(test-layer-streaming-expert-split PRIVATE LLAMA_LAYER_STREAMING)

    # Review round 8: host-only proof of the Engram prefetch gate (src/llama-lm-epf.h): its meaning, no int overflow, and liveness (no deadlock) of the compute/thread model
    # over a grid of gates, windows, chunk counts and Engram layer sets. No CUDA, no model load.
    llama_build_and_test(test-layer-streaming-epf-gate.cpp)
    target_compile_definitions(test-layer-streaming-epf-gate PRIVATE LLAMA_LAYER_STREAMING)

    # Plan 12.23 (the final audit: no test covered the working-set trim watcher): host-only proof of the watcher's decisions (src/llama-hybrid-trim.h): the three triggers, their order,
    # the back-off against a bystander, a simulated session and the environment parse, with negative controls. No OS call, no model.
    llama_build_and_test(test-layer-streaming-trim-gate.cpp)
    target_compile_definitions(test-layer-streaming-trim-gate PRIVATE LLAMA_LAYER_STREAMING)

    # Plan 12.32: host-only proof of the --lm-prefill default batch for DeepSeek V4.1 (include/llama-lm-batch.h): the rule, the cases it must not touch, bounds, negative controls.
    llama_build_and_test(test-layer-streaming-lm-batch.cpp)

    # G14: host-only BITWISE equivalence of the lean host expert leg of the
    # hybrid MoE decode (src/llama-moe-lean.h) against the ggml graph it
    # replaces, over the quantization types a model may use, every miss count,
    # several thread counts and random requests. No CUDA, no model load.
    # `test-moe-lean-expert --bench` times the two paths (not a check).
    # It needs only ggml and the CPU backend (not libllama), so it builds in seconds.
    add_executable(test-moe-lean-expert test-moe-lean-expert.cpp)
    target_link_libraries(test-moe-lean-expert PRIVATE ggml)
    add_test(NAME test-moe-lean-expert COMMAND $<TARGET_FILE:test-moe-lean-expert>)
    set_property(TEST test-moe-lean-expert PROPERTY LABELS main)

    # Batched read of experts that are not in memory (src/llama-moe-miss-read.h, header only): the working-set check and the byte ranges. No CUDA, no model load.
    add_executable(test-moe-miss-read test-moe-miss-read.cpp)
    target_link_libraries(test-moe-miss-read PRIVATE ggml)
    add_test(NAME test-moe-miss-read COMMAND $<TARGET_FILE:test-moe-miss-read>)
    set_property(TEST test-moe-miss-read PROPERTY LABELS main)

    # Predicted read-ahead of routed experts (src/llama-moe-ahead.h, header only): the choice, the reader threads with fake reads, the counters. No CUDA, no model load.
    add_executable(test-moe-ahead test-moe-ahead.cpp)
    target_link_libraries(test-moe-ahead PRIVATE ggml)
    add_test(NAME test-moe-ahead COMMAND $<TARGET_FILE:test-moe-ahead>)
    set_property(TEST test-moe-ahead PROPERTY LABELS main)

    # Hybrid MoE decode with NON-quantized expert banks (bf16 layers of the Q8_K_XL quants): every cache miss is one zero slot, so a token's ids repeat
    # a slot, and CUDA MUL_MAT_ID (mmf) would write one output per (token, expert) only. Checks the flagged node against the CPU backend for bf16, f16,
    # f32, q8_0 and q4_K banks. Initializes CUDA when a device exists (SKIP otherwise): run it under tools/with-gpu-lock.ps1.
    add_executable(test-moe-hybrid-dup-ids test-moe-hybrid-dup-ids.cpp)
    target_link_libraries(test-moe-hybrid-dup-ids PRIVATE ggml)
    add_test(NAME test-moe-hybrid-dup-ids COMMAND $<TARGET_FILE:test-moe-hybrid-dup-ids>)
    set_property(TEST test-moe-hybrid-dup-ids PROPERTY LABELS main gpu)

    # --hybrid-moe-pool: the expert-pool buffer (reserved address range, memory mapped and unmapped in handles): copies and MUL_MAT_ID across handle borders,
    # release returns memory, the low handles survive a release and a recommit. Initializes CUDA when a device exists (SKIP otherwise): run it under tools/with-gpu-lock.ps1.
    add_executable(test-moe-hybrid-pool test-moe-hybrid-pool.cpp)
    target_link_libraries(test-moe-hybrid-pool PRIVATE ggml)
    add_test(NAME test-moe-hybrid-pool COMMAND $<TARGET_FILE:test-moe-hybrid-pool>)
    set_property(TEST test-moe-hybrid-pool PROPERTY LABELS main gpu)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()
