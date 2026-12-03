
cmake_minimum_required(VERSION 3.18)
project(inference_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(inference
    src/main.cpp
    src/safetensor.cpp
    src/tensor.cpp
    src/model.cpp
    src/storage.cpp
    src/tokenizer.cpp
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(inference PRIVATE
        -O3
        -march=native
    )
endif()

# Link-time optimization
include(CheckIPOSupported)
check_ipo_supported(RESULT lto_supported)

if(lto_supported)
    set_property(TARGET inference PROPERTY
        INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endif()


target_include_directories(inference PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

include(CTest)
if(BUILD_TESTING)
    add_executable(model_numerics tests/model_numerics.cpp src/model.cpp src/tensor.cpp
        src/storage.cpp src/safetensor.cpp src/tokenizer.cpp)
    target_include_directories(model_numerics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(model_numerics PRIVATE -O3 -march=native)
    endif()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME model.numpy_reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_model_numerics.py $<TARGET_FILE:model_numerics>)
        set_tests_properties(model.numpy_reference PROPERTIES TIMEOUT 180)
    endif()

    add_executable(tokenizer_tests tests/tokenizer_tests.cpp src/tokenizer.cpp)
    target_include_directories(tokenizer_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME tokenizer.english_reference COMMAND tokenizer_tests
        ${CMAKE_CURRENT_SOURCE_DIR}/models/gpt2
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/tokenizer_reference.json)

    add_executable(tensor_tests tests/tensor_tests.cpp src/tensor.cpp src/storage.cpp)
    target_include_directories(tensor_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    foreach(test_case IN ITEMS
        copy_dense
        copy_view
        copy_scalar
        copy_empty
        assign_dense
        assign_view
        assign_lifetime
        assign_self
        dense_layout
        dense_arithmetic
        allocated_size
        view_size
        view_indexing
        view_iteration
        view_arithmetic
        stepped_slice
        stepped_slice_remainder
        inner_axis_slice
        multi_axis_slice
        nested_slice
        empty_tensor
        scalar_tensor
        reshape_dense
        reshape_offset_view
        reshape_offset_slice
        reshape_stepped_split
        reshape_stepped_flatten
        reshape_contiguity
        reshape_gapped_flatten
        reshape_singleton_axes
        reshape_scalar
        reshape_empty
        reshape_mismatched_size
    )
        add_test(NAME tensor.${test_case} COMMAND tensor_tests ${test_case})
        set_tests_properties(tensor.${test_case} PROPERTIES TIMEOUT 10)
    endforeach()
    set_tests_properties(
        tensor.dense_layout tensor.dense_arithmetic tensor.allocated_size
        tensor.view_size tensor.view_indexing tensor.view_iteration tensor.view_arithmetic
        tensor.stepped_slice tensor.inner_axis_slice tensor.nested_slice
        tensor.scalar_tensor tensor.reshape_dense
        tensor.copy_dense tensor.copy_view tensor.copy_scalar tensor.copy_empty
        tensor.assign_dense tensor.assign_view tensor.assign_lifetime tensor.assign_self
        PROPERTIES LABELS "tensor_smoke")
endif()
