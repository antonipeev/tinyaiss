cmake_minimum_required(VERSION 3.16)
project(tinyAISS LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(TINYAISS_ENABLE_AVX2
       "Use AVX2/FMA kernels when the compiler supports them (the binary then needs an AVX2 CPU)" ON)
option(TINYAISS_SANITIZE
       "Build everything with AddressSanitizer and UndefinedBehaviorSanitizer (GCC/Clang)" OFF)

# SIMD flags (auto-detect compiler support; turn off with -DTINYAISS_ENABLE_AVX2=OFF
# to build a binary that also runs on x86-64 CPUs without AVX2)
include(CheckCXXCompilerFlag)

if(TINYAISS_ENABLE_AVX2)
    if(MSVC)
        check_cxx_compiler_flag("/arch:AVX2" HAS_AVX2)
        if(HAS_AVX2)
            add_compile_options(/arch:AVX2)
        endif()
    else()
        check_cxx_compiler_flag("-mavx2 -mfma" HAS_AVX2)
        if(HAS_AVX2)
            add_compile_options(-mavx2 -mfma)
        endif()
    endif()
endif()

if(TINYAISS_SANITIZE AND NOT MSVC)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# Library sources
add_library(tinyaiss STATIC
    core/aligned_matrix.cpp
    math/distance_l2.cpp
    math/distance_ip.cpp
    clustering/kmeans.cpp
    index_flat/index_flat.cpp
    index_ivf/ivf_lists.cpp
    index_ivf/index_ivf.cpp
    search/topk.cpp
    io/serialization.cpp
    api/tinyAISS.cpp
)

target_include_directories(tinyaiss PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Optional: enable warnings
if(MSVC)
    set(TINYAISS_WARNINGS /W4)
else()
    set(TINYAISS_WARNINGS -Wall -Wextra -pedantic)
endif()
target_compile_options(tinyaiss PRIVATE ${TINYAISS_WARNINGS})

# Tests
enable_testing()
find_package(Threads REQUIRED)

# Example executables
add_executable(example_usage
    tests/example_usage.cpp
)
target_link_libraries(example_usage tinyaiss)
add_test(NAME example_usage COMMAND example_usage)

add_executable(tinyaiss_demo
    main.cpp
)
target_link_libraries(tinyaiss_demo tinyaiss)

# Requirement tests: one CTest entry per business requirement ID (BR-001 ... BR-015;
# BR-016 is the build/docs check below). Run a single one with `ctest -R BR-005`,
# or `./tinyaiss_tests BR_005` directly.
add_executable(tinyaiss_tests
    tests/test_tinyaiss.cpp
)
target_link_libraries(tinyaiss_tests tinyaiss Threads::Threads)
target_compile_options(tinyaiss_tests PRIVATE ${TINYAISS_WARNINGS})

foreach(br 001 002 003 004 005 006 007 008 009 010 011 012 013 014 015)
    add_test(NAME BR-${br} COMMAND tinyaiss_tests BR_${br}_)
endforeach()

if(NOT WIN32)
    add_test(NAME BR-016-structure
             COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/verify_structure.sh
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
