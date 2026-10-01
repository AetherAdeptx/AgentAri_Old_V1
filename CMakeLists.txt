cmake_minimum_required(VERSION 3.20)

project(AgentAri VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AGENTARI_BUILD_APP "Build the SDL realtime application" OFF)
option(AGENTARI_ENABLE_VULKAN "Build the Vulkan compute backend when the SDK is available" ON)
option(AGENTARI_ENABLE_CUDA "Build the optional CUDA/cuBLAS backend when the toolkit is available" ON)
option(AGENTARI_ENABLE_OPENCL "Build the optional vendor-neutral OpenCL backend when available" ON)
option(AGENTARI_ENABLE_OPENBLAS "Use OpenBLAS for exact CPU FP32 matrix products when available" ON)
option(AGENTARI_NATIVE_OPTIMIZED "Tune generated code for the build host" OFF)
option(AGENTARI_ENABLE_IPO "Enable link-time/interprocedural optimization" OFF)

if(AGENTARI_NATIVE_OPTIMIZED AND NOT MSVC)
    add_compile_options(-march=native -mtune=native)
endif()

# OpenCL remains an optional, open standard fallback for systems without a
# CUDA runtime.  It deliberately has no bearing on the CPU reference build.
set(AGENTARI_OPENCL_READY OFF)
if(AGENTARI_ENABLE_OPENCL)
    # Do not rely on FindOpenCL's cached unversioned linker alias. Immutable
    # distributions can retain a stale libOpenCL.so cache entry while the
    # versioned loader (libOpenCL.so.1) is still valid and linkable.
    find_path(AGENTARI_OPENCL_INCLUDE_DIR NAMES CL/cl.h
        PATHS /usr/include /usr/local/include)
    find_library(AGENTARI_OPENCL_LIBRARY
        NAMES OpenCL OpenCL.so.1 libOpenCL.so.1
        PATHS /usr/lib64 /usr/lib /usr/local/lib)
    if(AGENTARI_OPENCL_INCLUDE_DIR AND AGENTARI_OPENCL_LIBRARY AND
       EXISTS "${AGENTARI_OPENCL_LIBRARY}")
        set(AGENTARI_OPENCL_READY ON)
    endif()
endif()

if(AGENTARI_ENABLE_IPO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT AGENTARI_IPO_SUPPORTED OUTPUT AGENTARI_IPO_ERROR)
    if(NOT AGENTARI_IPO_SUPPORTED)
        message(FATAL_ERROR "AGENTARI_ENABLE_IPO requested but unavailable: ${AGENTARI_IPO_ERROR}")
    endif()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
endif()

# Keep warning policy strict without passing GCC-only switches to MSVC.
if(MSVC)
    set(AGENTARI_WARNING_FLAGS /W4 /permissive-)
else()
    set(AGENTARI_WARNING_FLAGS -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

set(AGENTARI_VULKAN_SDK_ROOT "${CMAKE_SOURCE_DIR}/third_party/vulkan-sdk/usr")
find_path(AGENTARI_VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h
    PATHS "${AGENTARI_VULKAN_SDK_ROOT}/include" /usr/include)
find_library(AGENTARI_VULKAN_LIBRARY NAMES vulkan libvulkan.so.1
    PATHS "${AGENTARI_VULKAN_SDK_ROOT}/lib64" /usr/lib64 /usr/lib)
find_program(AGENTARI_GLSLC_EXECUTABLE NAMES glslc
    PATHS "${AGENTARI_VULKAN_SDK_ROOT}/bin")

# CUDA is deliberately optional. The reference CPU path and Vulkan/OpenBLAS
# fallbacks remain buildable on systems without the proprietary CUDA toolkit.
set(AGENTARI_CUDA_READY OFF)
set(AGENTARI_CUDA_KERNELS_READY OFF)
if(AGENTARI_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND AND TARGET CUDA::cudart AND TARGET CUDA::cublas)
        set(AGENTARI_CUDA_READY ON)
        # cuBLAS itself only needs the runtime libraries. Custom kernels also
        # need nvcc, so keep those as a separate optional tier.
        include(CheckLanguage)
        check_language(CUDA)
        if(CMAKE_CUDA_COMPILER)
            enable_language(CUDA)
            set(CMAKE_CUDA_STANDARD 17)
            set(CMAKE_CUDA_STANDARD_REQUIRED ON)
            set(AGENTARI_CUDA_KERNELS_READY ON)
        endif()
    endif()
endif()

# OpenBLAS is optional and open source.  Tensor.cpp contains the small CBLAS
# declaration itself so builds do not require a separate development-header
# package; when the shared library is absent the existing SIMD CPU kernels
# remain the portable fallback.
find_library(AGENTARI_OPENBLAS_LIBRARY
    NAMES openblas openblaso libopenblaso.so.0
    PATHS /usr/lib64 /usr/lib /usr/local/lib)

# CMake caches find_* results. If a package was removed or a system linker
# alias disappeared, invalidate only that stale cache entry so an offline
# rebuild can fall back to the versioned loader or the CPU backend.
if(AGENTARI_VULKAN_LIBRARY AND NOT EXISTS "${AGENTARI_VULKAN_LIBRARY}")
    unset(AGENTARI_VULKAN_LIBRARY CACHE)
    find_library(AGENTARI_VULKAN_LIBRARY NAMES vulkan libvulkan.so.1
        PATHS "${AGENTARI_VULKAN_SDK_ROOT}/lib64" /usr/lib64 /usr/lib)
endif()
if(AGENTARI_VULKAN_INCLUDE_DIR AND NOT EXISTS
   "${AGENTARI_VULKAN_INCLUDE_DIR}/vulkan/vulkan.h")
    unset(AGENTARI_VULKAN_INCLUDE_DIR CACHE)
    find_path(AGENTARI_VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h
        PATHS "${AGENTARI_VULKAN_SDK_ROOT}/include" /usr/include)
endif()
if(AGENTARI_GLSLC_EXECUTABLE AND NOT EXISTS "${AGENTARI_GLSLC_EXECUTABLE}")
    unset(AGENTARI_GLSLC_EXECUTABLE CACHE)
    find_program(AGENTARI_GLSLC_EXECUTABLE NAMES glslc
        PATHS "${AGENTARI_VULKAN_SDK_ROOT}/bin")
endif()

set(AGENTARI_VULKAN_READY OFF)
if(AGENTARI_ENABLE_VULKAN AND AGENTARI_VULKAN_INCLUDE_DIR AND
   EXISTS "${AGENTARI_VULKAN_INCLUDE_DIR}/vulkan/vulkan.h" AND
   AGENTARI_VULKAN_LIBRARY AND EXISTS "${AGENTARI_VULKAN_LIBRARY}" AND
   AGENTARI_GLSLC_EXECUTABLE AND EXISTS "${AGENTARI_GLSLC_EXECUTABLE}")
    set(AGENTARI_VULKAN_READY ON)
    set(AGENTARI_VULKAN_SHADER "${CMAKE_CURRENT_BINARY_DIR}/agentari-matmul.comp.spv")
    set(AGENTARI_VULKAN_ELEMENTWISE_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/agentari-elementwise.comp.spv")
    add_custom_command(
        OUTPUT "${AGENTARI_VULKAN_SHADER}"
        COMMAND "${AGENTARI_GLSLC_EXECUTABLE}" -o "${AGENTARI_VULKAN_SHADER}"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul.comp"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${AGENTARI_VULKAN_ELEMENTWISE_SHADER}"
        COMMAND "${AGENTARI_GLSLC_EXECUTABLE}" -o "${AGENTARI_VULKAN_ELEMENTWISE_SHADER}"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/elementwise.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/elementwise.comp"
        VERBATIM
    )
    add_custom_target(agentari-vulkan-shader
        DEPENDS "${AGENTARI_VULKAN_SHADER}" "${AGENTARI_VULKAN_ELEMENTWISE_SHADER}")
endif()

if(AGENTARI_BUILD_APP)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(SDL3 REQUIRED IMPORTED_TARGET sdl3)
endif()

# Backend targets are separate so applications can link only the compute
# implementation they need. The public kernel policies remain header-only.
add_library(agentari-kernels-cpu INTERFACE)
target_include_directories(agentari-kernels-cpu INTERFACE include)

add_library(agentari-kernels-vulkan STATIC src/VulkanBackend.cpp)
target_include_directories(agentari-kernels-vulkan PUBLIC include)
if(AGENTARI_VULKAN_READY)
    add_dependencies(agentari-kernels-vulkan agentari-vulkan-shader)
    target_compile_definitions(agentari-kernels-vulkan PRIVATE
        AGENTARI_HAS_VULKAN=1
        AGENTARI_VULKAN_SHADER_PATH="${AGENTARI_VULKAN_SHADER}"
        AGENTARI_VULKAN_ELEMENTWISE_SHADER_PATH="${AGENTARI_VULKAN_ELEMENTWISE_SHADER}"
    )
    target_include_directories(agentari-kernels-vulkan PRIVATE "${AGENTARI_VULKAN_INCLUDE_DIR}")
    target_link_libraries(agentari-kernels-vulkan PUBLIC "${AGENTARI_VULKAN_LIBRARY}")
else()
    target_compile_definitions(agentari-kernels-vulkan PRIVATE AGENTARI_HAS_VULKAN=0)
endif()
target_compile_options(agentari-kernels-vulkan PRIVATE ${AGENTARI_WARNING_FLAGS})

add_library(agentari-kernels-cuda STATIC src/CudaBackend.cpp)
target_include_directories(agentari-kernels-cuda PUBLIC include)
if(AGENTARI_CUDA_READY)
    target_compile_definitions(agentari-kernels-cuda PRIVATE AGENTARI_HAS_CUDA=1)
    target_link_libraries(agentari-kernels-cuda PUBLIC CUDA::cudart CUDA::cublas)
else()
    target_compile_definitions(agentari-kernels-cuda PRIVATE AGENTARI_HAS_CUDA=0)
endif()
if(AGENTARI_CUDA_KERNELS_READY)
    target_sources(agentari-kernels-cuda PRIVATE src/CudaKernels.cu)
    target_compile_definitions(agentari-kernels-cuda PRIVATE AGENTARI_HAS_CUDA_KERNELS=1)
    set_target_properties(agentari-kernels-cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
else()
    target_compile_definitions(agentari-kernels-cuda PRIVATE AGENTARI_HAS_CUDA_KERNELS=0)
endif()
foreach(AGENTARI_WARNING_FLAG IN LISTS AGENTARI_WARNING_FLAGS)
    target_compile_options(agentari-kernels-cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${AGENTARI_WARNING_FLAG}>)
endforeach()

add_library(agentari-kernels-opencl STATIC src/OpenClBackend.cpp)
target_include_directories(agentari-kernels-opencl PUBLIC include)
if(AGENTARI_OPENCL_READY)
    target_compile_definitions(agentari-kernels-opencl PRIVATE AGENTARI_HAS_OPENCL=1)
    target_include_directories(agentari-kernels-opencl PRIVATE "${AGENTARI_OPENCL_INCLUDE_DIR}")
    target_link_libraries(agentari-kernels-opencl PUBLIC "${AGENTARI_OPENCL_LIBRARY}")
else()
    target_compile_definitions(agentari-kernels-opencl PRIVATE AGENTARI_HAS_OPENCL=0)
endif()
target_compile_options(agentari-kernels-opencl PRIVATE ${AGENTARI_WARNING_FLAGS})

add_library(agentari-nn STATIC
    src/AtomicTokenizer.cpp
    src/ByteLanguageModel.cpp
    src/ContextTokenizer.cpp
    src/HierarchicalPrediction.cpp
    src/HierarchicalTokenizer.cpp
    src/LosslessRag.cpp
    src/MemoryDatabase.cpp
    src/MemoryNeurons.cpp
    src/SemanticPartLearner.cpp
    src/SpatialNeuronMap.cpp
    src/TeacherFeedback.cpp
    src/WordVocabulary.cpp
    src/Hardware.cpp
    src/NeuralNetwork.cpp
    src/NeuronGuidance.cpp
    src/Profiler.cpp
    src/RunLog.cpp
    src/Tensor.cpp
    src/ThermalControl.cpp
    src/Tokenizer.cpp
    src/TokenizerNeural.cpp
    src/TransformerTraining.cpp
)

target_include_directories(agentari-nn PUBLIC include)
target_link_libraries(agentari-nn PUBLIC agentari-kernels-cpu agentari-kernels-vulkan
                                          agentari-kernels-cuda agentari-kernels-opencl)
if(AGENTARI_CUDA_READY)
    target_compile_definitions(agentari-nn PRIVATE AGENTARI_HAS_CUDA=1)
else()
    target_compile_definitions(agentari-nn PRIVATE AGENTARI_HAS_CUDA=0)
endif()
if(AGENTARI_ENABLE_OPENBLAS AND AGENTARI_OPENBLAS_LIBRARY)
    target_compile_definitions(agentari-nn PRIVATE AGENTARI_HAS_OPENBLAS=1)
    target_link_libraries(agentari-nn PRIVATE "${AGENTARI_OPENBLAS_LIBRARY}")
else()
    target_compile_definitions(agentari-nn PRIVATE AGENTARI_HAS_OPENBLAS=0)
endif()
target_compile_options(agentari-nn PRIVATE ${AGENTARI_WARNING_FLAGS})

if(AGENTARI_BUILD_APP)
    add_executable(agent-ari
        src/Agent.cpp
        src/AgentWorker.cpp
        src/Memory.cpp
        src/SdlWindow.cpp
        src/Tool.cpp
        src/main.cpp
    )

    target_include_directories(agent-ari PRIVATE include)
    target_compile_definitions(agent-ari PRIVATE
        AGENTARI_PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(agent-ari PRIVATE agentari-nn PkgConfig::SDL3)

    target_compile_options(agent-ari PRIVATE ${AGENTARI_WARNING_FLAGS})
endif()

enable_testing()

add_executable(agentari-tests
    tests/TensorTests.cpp
)
target_link_libraries(agentari-tests PRIVATE agentari-nn)
target_compile_options(agentari-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-tensor-tests COMMAND agentari-tests)

add_executable(agentari-gpu-probe
    tools/AgentAriGpuProbe.cpp
)
target_link_libraries(agentari-gpu-probe PRIVATE agentari-kernels-vulkan agentari-kernels-cuda
                                                 agentari-kernels-opencl)
target_compile_options(agentari-gpu-probe PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-transformer-training-tests
    tests/TransformerTrainingTests.cpp
)
target_link_libraries(agentari-transformer-training-tests PRIVATE agentari-nn)
target_compile_options(agentari-transformer-training-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-transformer-training-tests
         COMMAND agentari-transformer-training-tests)

add_executable(agentari-byte-language-model-tests
    tests/ByteLanguageModelTests.cpp
)
target_link_libraries(agentari-byte-language-model-tests PRIVATE agentari-nn)
target_compile_options(agentari-byte-language-model-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-byte-language-model-tests
         COMMAND agentari-byte-language-model-tests)

add_executable(agentari-tokenizer-tests
    tests/TokenizerTests.cpp
)
target_compile_definitions(agentari-tokenizer-tests PRIVATE
    AGENTARI_PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(agentari-tokenizer-tests PRIVATE agentari-nn)
target_compile_options(agentari-tokenizer-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-tokenizer-tests COMMAND agentari-tokenizer-tests)

add_executable(agentari-hierarchical-tokenizer-tests
    tests/HierarchicalTokenizerTests.cpp
)
target_link_libraries(agentari-hierarchical-tokenizer-tests PRIVATE agentari-nn)
target_compile_options(agentari-hierarchical-tokenizer-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-hierarchical-tokenizer-tests
         COMMAND agentari-hierarchical-tokenizer-tests)

add_executable(agentari-hierarchical-prediction-tests
    tests/HierarchicalPredictionTests.cpp
)
target_link_libraries(agentari-hierarchical-prediction-tests PRIVATE agentari-nn)
target_compile_options(agentari-hierarchical-prediction-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-hierarchical-prediction-tests
         COMMAND agentari-hierarchical-prediction-tests)

add_executable(agentari-system-tests
    tests/SystemTests.cpp
)
target_link_libraries(agentari-system-tests PRIVATE agentari-nn)
target_compile_options(agentari-system-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-system-tests COMMAND agentari-system-tests)

add_executable(agentari-memory-database-tests
    tests/MemoryDatabaseTests.cpp
)
target_link_libraries(agentari-memory-database-tests PRIVATE agentari-nn)
target_compile_options(agentari-memory-database-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-memory-database-tests COMMAND agentari-memory-database-tests)

add_executable(agentari-agent-worker-tests
    tests/AgentWorkerTests.cpp
    src/Agent.cpp
    src/AgentWorker.cpp
    src/Memory.cpp
    src/Tool.cpp
)
target_include_directories(agentari-agent-worker-tests PRIVATE include)
target_link_libraries(agentari-agent-worker-tests PRIVATE agentari-nn)
target_compile_options(agentari-agent-worker-tests PRIVATE ${AGENTARI_WARNING_FLAGS})
add_test(NAME agentari-agent-worker-tests COMMAND agentari-agent-worker-tests)

add_executable(agentari-word-demo
    tools/WordPredictorDemo.cpp
)
target_compile_definitions(agentari-word-demo PRIVATE
    AGENTARI_PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(agentari-word-demo PRIVATE agentari-nn)
target_compile_options(agentari-word-demo PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-hierarchical-demo
    tools/HierarchicalPredictionDemo.cpp
)
target_link_libraries(agentari-hierarchical-demo PRIVATE agentari-nn)
target_compile_options(agentari-hierarchical-demo PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-console
    tools/AgentAriConsole.cpp
)
target_link_libraries(agentari-console PRIVATE agentari-nn)
target_compile_options(agentari-console PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-trainer
    tools/AgentAriCorpusTrainer.cpp
)
target_compile_definitions(agentari-trainer PRIVATE
    AGENTARI_PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(agentari-trainer PRIVATE agentari-nn)
target_compile_options(agentari-trainer PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-benchmark
    tools/AgentAriBenchmark.cpp
)
target_link_libraries(agentari-benchmark PRIVATE agentari-nn)
target_compile_options(agentari-benchmark PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-monitor
    tools/AgentAriMonitor.cpp
)
target_compile_definitions(agentari-monitor PRIVATE
    AGENTARI_PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_options(agentari-monitor PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-creator
    tools/AgentAriCreator.cpp
)
target_include_directories(agentari-creator PRIVATE include)
target_compile_options(agentari-creator PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-teacher-demo
    tools/TeacherFeedbackDemo.cpp
)
target_link_libraries(agentari-teacher-demo PRIVATE agentari-nn)
target_compile_options(agentari-teacher-demo PRIVATE ${AGENTARI_WARNING_FLAGS})

add_executable(agentari-toy
    tools/AgentAriToy.cpp
)
target_compile_definitions(agentari-toy PRIVATE
    AGENTARI_PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(agentari-toy PRIVATE agentari-nn)
target_compile_options(agentari-toy PRIVATE ${AGENTARI_WARNING_FLAGS})

include(GNUInstallDirs)
if(AGENTARI_BUILD_APP)
    install(TARGETS agent-ari RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(TARGETS agentari-console RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS agentari-creator RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
