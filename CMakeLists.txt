cmake_minimum_required(VERSION 3.20)
project(c2dv LANGUAGES C)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_C_FLAGS_RELEASE "-O3 -fno-math-errno -ffp-contract=fast")
add_compile_options(-Wall -Wextra -Wpedantic -fno-strict-aliasing)

# Core static library.
add_library(c2dv STATIC c2dv.c)
target_include_directories(c2dv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(c2dv PUBLIC m)

# Optional OpenMP for per-tile parallelism.
find_package(OpenMP QUIET)
if(OpenMP_C_FOUND)
    target_link_libraries(c2dv PUBLIC OpenMP::OpenMP_C)
    target_compile_definitions(c2dv PUBLIC C2DV_HAVE_OPENMP=1)
endif()

# Test executable.
enable_testing()
add_executable(c2dv_test c2dv_test.c)
target_link_libraries(c2dv_test PRIVATE c2dv)
add_test(NAME c2dv_test COMMAND c2dv_test)
