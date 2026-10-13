cmake_minimum_required(VERSION 3.20)
project(prajapatt_native LANGUAGES CXX)

add_library(prajapatt_memory_ranker SHARED src/memory_ranker.cpp)
target_include_directories(
    prajapatt_memory_ranker
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_features(prajapatt_memory_ranker PRIVATE cxx_std_17)
set_target_properties(
    prajapatt_memory_ranker
    PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN YES
        OUTPUT_NAME prajapatt_memory_ranker
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}"
)
target_compile_definitions(
    prajapatt_memory_ranker
    PRIVATE PRAJAPATT_NATIVE_BUILD
)
