//===- utils.hpp - Tensor metadata utilities -----------------------------===//
///
/// \file
/// Defines shapes, slices, dtype metadata, and diagnostic formatting.
///
//===----------------------------------------------------------------------===//

#pragma once

#include <vector>
#include <optional>
#include <map>
#include <ostream> 
#include <fstream>
#include <regex>
#include <string>
#include <iostream>
#include "json.hpp"

/// Multiply axis extents, treating an empty shape as a one-element scalar.
size_t count_elements(std::vector<size_t> shape);
/// Format extents for diagnostics, retaining a trailing comma and space.
inline std::string print_shape(std::vector<size_t> vec) {
    std::string s =  "(";
    for (auto i : vec) s += std::to_string(i) + ", ";
    s += ")";

    return s;
    
}


/// Describe one axis with an inclusive start, exclusive stop, and positive
/// step.
/// Missing bounds select the beginning or end of the axis, respectively.
struct Slice {
    std::optional<int64_t> start;
    std::optional<int64_t> stop;
    int64_t step = 1;
};



/// Element representations recognized by checkpoint and storage metadata.
/// Arithmetic kernels currently implement the F32 path.
enum class DType {
    F32,
    F16,
    BF16,
    I8,
    I32
};

/// Legacy typed-buffer representation, currently limited to float vectors.
using Buffer = std::variant<
std::vector<float>
>;


/// Return the product of the tensor's logical extents.
size_t count_elements(std::vector<size_t> shape);
/// Translate checkpoint dtype names, defaulting to F32 for unrecognized names.
inline DType get_dtype(std::string dtype) {
    if (dtype == "BF16") return DType::BF16;
    if (dtype == "F16") return DType::F16;
    if (dtype == "I8") return DType::I8;
    if (dtype == "I32") return DType::I32;
    else return DType::F32;
}

/// Return the byte width of one element, or zero for an unknown enum value.
inline size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::F32: return 4;
        case DType::F16:
        case DType::BF16: return 2;
        case DType::I8:  return 1;
        case DType::I32: return 4;
        default: return 0;
    }
}



