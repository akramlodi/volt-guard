cmake_minimum_required(VERSION 3.28)
project(voltguard_inference LANGUAGES CXX)

if(NOT (CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64"))
  message(FATAL_ERROR "Only macOS on Apple silicon is supported: the pinned ONNX Runtime is for that platform.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(VOLTGUARD_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)

# Official release from Microsoft. Same version as onnxruntime in requirements.txt (a test checks this).
include(FetchContent)
FetchContent_Declare(onnxruntime
  URL https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-osx-arm64-1.32.0.tgz
  URL_HASH SHA256=8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043)
# CMake records that it unpacked the archive and does not notice if the folder is removed later.
# Dropping its records makes it unpack again. The downloaded archive is kept and its hash rechecked.
set(ort_folder "${FETCHCONTENT_BASE_DIR}/onnxruntime-src")
set(ort_records "${FETCHCONTENT_BASE_DIR}/onnxruntime-subbuild/onnxruntime-populate-prefix/src/onnxruntime-populate-stamp")
if(EXISTS "${ort_records}" AND NOT (EXISTS "${ort_folder}/include/onnxruntime_cxx_api.h"
                                    AND EXISTS "${ort_folder}/lib/libonnxruntime.dylib"))
  message(STATUS "ONNX Runtime is missing or incomplete in the build folder: unpacking it again")
  file(REMOVE_RECURSE "${ort_records}")
endif()
FetchContent_MakeAvailable(onnxruntime)
find_library(ORT_LIBRARY onnxruntime PATHS "${onnxruntime_SOURCE_DIR}/lib" NO_DEFAULT_PATH REQUIRED)

add_library(voltguard_options INTERFACE)
# Python parity needs exact IEEE arithmetic: no contraction into FMA except where std::fma is written out.
target_compile_options(voltguard_options INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Werror -ffp-contract=off)
if(VOLTGUARD_SANITIZE)
  target_compile_options(voltguard_options INTERFACE -fsanitize=address,undefined -fno-sanitize-recover=all)
  target_link_options(voltguard_options INTERFACE -fsanitize=address,undefined)
endif()

# Everything except ONNX Runtime, so that the unit tests need no model.
add_library(voltguard_core STATIC src/config.cpp src/features.cpp src/protocol.cpp)
target_include_directories(voltguard_core PUBLIC src)
target_link_libraries(voltguard_core PUBLIC voltguard_options)

add_executable(voltguard-inference src/main.cpp src/models.cpp)
target_include_directories(voltguard-inference SYSTEM PRIVATE "${onnxruntime_SOURCE_DIR}/include")
target_link_libraries(voltguard-inference PRIVATE voltguard_core "${ORT_LIBRARY}")

enable_testing()
add_executable(unit_tests tests/unit_tests.cpp)
target_link_libraries(unit_tests PRIVATE voltguard_core)
foreach(name config features golden protocol)
  add_test(NAME ${name} COMMAND unit_tests ${name} "${CMAKE_CURRENT_SOURCE_DIR}/tests/golden.bin"
                                "${CMAKE_CURRENT_SOURCE_DIR}/../configs/features.yaml")
endforeach()
add_test(NAME usage_error COMMAND voltguard-inference --nonsense)
# Also proves that the ONNX Runtime library loads: a crash would not print this.
set_tests_properties(usage_error PROPERTIES PASS_REGULAR_EXPRESSION "usage: voltguard-inference")
