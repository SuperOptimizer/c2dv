cmake_minimum_required(VERSION 3.20)
# C++ is enabled only for the optional Metal backend (metal-cpp).
project(c2dv LANGUAGES C CXX)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Perf flags. -ffast-math is safe: the codec documents float transforms as NOT
# bit-exact across platforms (encoder/decoder share the recon path within a
# build). -mcpu=native tunes for the host (Apple Silicon incl. M4). LTO inlines
# across the accel vtable + hot loops.
set(CMAKE_C_FLAGS_RELEASE "-O3 -ffast-math -fno-math-errno -mcpu=native")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -ffast-math -fno-math-errno -mcpu=native")
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
add_compile_options(-Wall -Wextra -Wpedantic -fno-strict-aliasing)

# ---------------------------------------------------------------------------
# Optional GPU (Vulkan compute) backend.
#
# We need: the Vulkan loader/headers (to build c2dv_gpu.c) and a GLSL->SPIR-V
# compiler (glslc or glslangValidator) to compile the shaders into an embedded
# header. If either is missing, the GPU path is stubbed out and the codec uses
# the CPU path. This keeps the build working on machines without a Vulkan SDK.
# ---------------------------------------------------------------------------
find_package(Vulkan QUIET)
find_program(GLSLC glslc)
find_program(GLSLANG glslangValidator)

set(C2DV_GPU OFF)
if(Vulkan_FOUND AND (GLSLC OR GLSLANG))
    set(C2DV_GPU ON)
    message(STATUS "c2dv: GPU (Vulkan compute) backend ENABLED")
else()
    message(STATUS "c2dv: GPU backend disabled (Vulkan or glslc not found) — CPU only")
endif()

set(C2DV_SOURCES c2dv.c c2dv_gpu.c c2dv_metal.cpp)

# ---------------------------------------------------------------------------
# Optional Metal decode backend (Apple platforms). Native GPU decode for Macs
# and iOS, where Vulkan only runs via MoltenVK. Uses metal-cpp (header-only)
# and runtime shader compilation, so no offline `metal` toolchain is needed.
# Enable by pointing METAL_CPP_DIR at a metal-cpp checkout.
# ---------------------------------------------------------------------------
set(C2DV_METAL OFF)
if(APPLE)
    find_path(METAL_CPP_DIR Metal/Metal.hpp
        HINTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/metal-cpp
              $ENV{METAL_CPP_DIR})
    if(METAL_CPP_DIR)
        set(C2DV_METAL ON)
        # Regenerate the embedded .metal source string at configure time.
        execute_process(COMMAND ${CMAKE_COMMAND}
            -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/metal/c2dv_decode.metal
            -DOUT=${CMAKE_CURRENT_BINARY_DIR}/c2dv_metal_src.h
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_metal.cmake)
        message(STATUS "c2dv: Metal decode backend ENABLED (metal-cpp at ${METAL_CPP_DIR})")
    else()
        message(STATUS "c2dv: Metal backend disabled (set METAL_CPP_DIR to enable) — CPU fallback on Mac")
    endif()
endif()

if(C2DV_GPU)
    set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
    set(SPIRV_DIR ${CMAKE_CURRENT_BINARY_DIR}/spirv)
    file(MAKE_DIRECTORY ${SPIRV_DIR})
    set(SHADERS dwt97_fwd dwt97_inv dwt53_fwd dwt53_inv dct8 quant motioncomp
                rans_decode rans_encode_p1 rans_encode_p2
                gpn_dct_inv gpn_scatter)
    set(SPIRV_HEADER ${CMAKE_CURRENT_BINARY_DIR}/c2dv_spirv.h)

    # Compile each shader to a .spv.
    set(SPV_FILES "")
    foreach(s ${SHADERS})
        set(out ${SPIRV_DIR}/${s}.spv)
        if(GLSLC)
            add_custom_command(OUTPUT ${out}
                COMMAND ${GLSLC} -fshader-stage=comp
                        -I${SHADER_DIR} ${SHADER_DIR}/${s}.comp -o ${out}
                DEPENDS ${SHADER_DIR}/${s}.comp ${SHADER_DIR}/common.glsl
                COMMENT "glslc ${s}.comp")
        else()
            add_custom_command(OUTPUT ${out}
                COMMAND ${GLSLANG} -V -S comp -I${SHADER_DIR}
                        ${SHADER_DIR}/${s}.comp -o ${out}
                DEPENDS ${SHADER_DIR}/${s}.comp ${SHADER_DIR}/common.glsl
                COMMENT "glslangValidator ${s}.comp")
        endif()
        list(APPEND SPV_FILES ${out})
    endforeach()

    # Embed all .spv into a single C header. Pass the shader list as a
    # comma-separated string (a raw ;-list would be split by the shell and
    # break the cmake -P invocation).
    string(REPLACE ";" "," SHADERS_CSV "${SHADERS}")
    add_custom_command(OUTPUT ${SPIRV_HEADER}
        COMMAND ${CMAKE_COMMAND}
                -DSPIRV_DIR=${SPIRV_DIR}
                -DOUT_HEADER=${SPIRV_HEADER}
                -DSHADERS_CSV=${SHADERS_CSV}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
        DEPENDS ${SPV_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
        COMMENT "embed SPIR-V -> c2dv_spirv.h")
    add_custom_target(c2dv_spirv DEPENDS ${SPIRV_HEADER})
endif()

add_library(c2dv STATIC ${C2DV_SOURCES})
target_include_directories(c2dv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(c2dv PUBLIC m)
# Expose CPU coefficient-layer codec to the test for GPU<->CPU rANS parity.
target_compile_definitions(c2dv PRIVATE C2DV_TEST_HOOKS=1)

# Accelerate.framework (Apple): batched matmul-DCT via cblas_sgemm dispatches to
# the matrix coprocessor — private AMX on M1-M3, SME on M4 — automatically and
# portably across all Apple Silicon. ~2.1x on the transform when batched.
if(APPLE)
    target_compile_definitions(c2dv PRIVATE C2DV_HAVE_ACCELERATE=1 ACCELERATE_NEW_LAPACK=1)
    target_link_libraries(c2dv PUBLIC "-framework Accelerate")
endif()

if(C2DV_GPU)
    target_compile_definitions(c2dv PRIVATE C2DV_HAVE_VULKAN=1)
    target_include_directories(c2dv PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(c2dv PUBLIC Vulkan::Vulkan)
    add_dependencies(c2dv c2dv_spirv)
endif()

if(C2DV_METAL)
    target_compile_definitions(c2dv PRIVATE C2DV_HAVE_METAL=1)
    target_include_directories(c2dv PRIVATE ${METAL_CPP_DIR} ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(c2dv PUBLIC
        "-framework Metal" "-framework Foundation" "-framework QuartzCore")
endif()

# Optional OpenMP for per-tile CPU parallelism.
find_package(OpenMP QUIET)
if(OpenMP_C_FOUND)
    target_link_libraries(c2dv PUBLIC OpenMP::OpenMP_C)
    target_compile_definitions(c2dv PUBLIC C2DV_HAVE_OPENMP=1)
endif()

enable_testing()
add_executable(c2dv_test c2dv_test.c)
target_link_libraries(c2dv_test PRIVATE c2dv)
add_test(NAME c2dv_test COMMAND c2dv_test)

add_executable(c2dv_bench c2dv_bench.c)
target_link_libraries(c2dv_bench PRIVATE c2dv)
