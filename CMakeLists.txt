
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


option(ENABLE_PROFILING "Enable profiling flags" OFF)

if(ENABLE_PROFILING)
    target_compile_options(inference PRIVATE
        -O3
        -g
        -fno-omit-frame-pointer
        -march=native
    )
endif()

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
        add_test(NAME model.layer_norm_numpy_reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_model_numerics.py $<TARGET_FILE:model_numerics> --group layer_norm)
        set_tests_properties(model.layer_norm_numpy_reference PROPERTIES TIMEOUT 180)
        add_test(NAME model.transformer_block_numpy_reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_transformer_numerics.py $<TARGET_FILE:model_numerics>)
        set_tests_properties(model.transformer_block_numpy_reference PROPERTIES TIMEOUT 240)
        add_test(NAME model.mlp_block_numpy_reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_mlp_numerics.py $<TARGET_FILE:model_numerics>)
        set_tests_properties(model.mlp_block_numpy_reference PROPERTIES TIMEOUT 240)
        add_test(NAME model.qkv_numpy_reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_attention_numerics.py $<TARGET_FILE:model_numerics> --group qkv)
        add_test(NAME model.causal_attention_numpy_reference COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_attention_numerics.py $<TARGET_FILE:model_numerics> --group attention)
        set_tests_properties(model.qkv_numpy_reference model.causal_attention_numpy_reference
            PROPERTIES TIMEOUT 240)
    endif()

    add_executable(tokenizer_tests tests/tokenizer_tests.cpp src/tokenizer.cpp)
    target_include_directories(tokenizer_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    add_test(NAME tokenizer.english_reference COMMAND tokenizer_tests
        ${CMAKE_CURRENT_SOURCE_DIR}/models/gpt2
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/tokenizer_reference.json)

    add_executable(tensor_tests tests/tensor_tests.cpp src/tensor.cpp src/storage.cpp)
    target_include_directories(tensor_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

    foreach(test_case IN ITEMS
        copy_from_dense
        copy_from_source_view
        copy_from_destination_view
        copy_from_both_views
        copy_from_offset_views
        copy_from_self
        copy_from_overlap_forward
        copy_from_overlap_transpose
        copy_from_empty
        copy_from_int8
        argmax_vector
        argmax_negative
        argmax_ties
        argmax_matrix
        argmax_rank_three
        argmax_scalar
        argmax_offset_slice
        argmax_stepped_slice
        argmax_stepped_matrix
        argmax_transpose_ties
        argmax_infinities
        matmul_noncontiguous_left_transpose
        matmul_noncontiguous_right_transpose
        matmul_noncontiguous_both_transposed
        matmul_noncontiguous_left_slice
        matmul_noncontiguous_right_slice
        matmul_noncontiguous_both_slices
        transpose_matrix
        transpose_square
        transpose_heads
        transpose_cycle
        transpose_identity
        transpose_inverse
        transpose_offset_slice
        transpose_stepped_slice
        transpose_contiguity
        matmul_square
        matmul_rectangular_wide
        matmul_rectangular_narrow
        matmul_single_row
        matmul_single_column
        matmul_fractional
        matmul_block_boundaries
        matmul_left_slice
        matmul_right_slice
        matmul_both_slices
        move_construct_dense
        move_construct_view
        move_construct_empty
        move_assign_dense
        move_assign_view
        move_assign_empty
        shallow_copy_dense
        shallow_copy_view
        shallow_copy_scalar
        shallow_copy_empty
        copy_transpose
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
        slice_stop_exclusive
        contiguous_slice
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
        tensor.copy_from_dense tensor.copy_from_source_view tensor.copy_from_destination_view
        tensor.copy_from_both_views tensor.copy_from_offset_views tensor.copy_from_self
        tensor.copy_from_overlap_forward tensor.copy_from_overlap_transpose
        tensor.copy_from_empty tensor.copy_from_int8
        tensor.argmax_vector tensor.argmax_negative tensor.argmax_ties tensor.argmax_matrix
        tensor.argmax_rank_three tensor.argmax_scalar tensor.argmax_offset_slice
        tensor.argmax_stepped_slice tensor.argmax_stepped_matrix tensor.argmax_transpose_ties tensor.argmax_infinities
        tensor.matmul_noncontiguous_left_transpose tensor.matmul_noncontiguous_right_transpose
        tensor.matmul_noncontiguous_both_transposed tensor.matmul_noncontiguous_left_slice
        tensor.matmul_noncontiguous_right_slice tensor.matmul_noncontiguous_both_slices
        tensor.transpose_matrix tensor.transpose_square tensor.transpose_heads
        tensor.transpose_cycle tensor.transpose_identity tensor.transpose_inverse
        tensor.transpose_offset_slice tensor.transpose_stepped_slice tensor.transpose_contiguity
        tensor.matmul_square tensor.matmul_rectangular_wide tensor.matmul_rectangular_narrow
        tensor.matmul_single_row tensor.matmul_single_column tensor.matmul_fractional
        tensor.matmul_block_boundaries tensor.matmul_left_slice tensor.matmul_right_slice
        tensor.matmul_both_slices
        tensor.move_construct_dense tensor.move_construct_view tensor.move_construct_empty
        tensor.move_assign_dense tensor.move_assign_view tensor.move_assign_empty
        tensor.dense_layout tensor.dense_arithmetic tensor.allocated_size
        tensor.view_size tensor.view_indexing tensor.view_iteration tensor.view_arithmetic
        tensor.slice_stop_exclusive tensor.contiguous_slice tensor.stepped_slice
        tensor.inner_axis_slice tensor.nested_slice
        tensor.scalar_tensor tensor.reshape_dense
        tensor.shallow_copy_dense tensor.shallow_copy_view tensor.shallow_copy_scalar tensor.shallow_copy_empty
        tensor.copy_transpose tensor.copy_dense tensor.copy_view tensor.copy_scalar tensor.copy_empty
        tensor.assign_dense tensor.assign_view tensor.assign_lifetime tensor.assign_self
        PROPERTIES LABELS "tensor_smoke")
endif()
