cmake_minimum_required(VERSION 3.18)
project(citron_native LANGUAGES C CXX)

get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(llama_src "${root}/vendor/llama.cpp")
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_BACKEND_DL OFF)
add_subdirectory("${llama_src}" llama EXCLUDE_FROM_ALL)
find_package(Vulkan REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C)

add_library(citron_native MODULE bindings.c compute.c weights.c vocab.c
    "${root}/src/compute.c" "${root}/src/compact.c" "${root}/src/pack.c")
set_target_properties(citron_native PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(citron_native PRIVATE "${root}/src" "${llama_src}/ggml/src"
    "${RUBY_HEADER_DIR}" "${RUBY_ARCH_HEADER_DIR}")
target_link_libraries(citron_native PRIVATE llama ggml Vulkan::Vulkan OpenMP::OpenMP_C)
set_target_properties(citron_native PROPERTIES PREFIX "" SUFFIX ".${RUBY_DLEXT}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(citron_native PRIVATE "LINKER:--exclude-libs,ALL")
endif()
