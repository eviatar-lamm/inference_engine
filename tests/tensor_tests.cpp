#include "tensor.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

void check(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

Tensor make_tensor(std::vector<std::size_t> shape, std::initializer_list<float> values) {
    Tensor tensor(shape);
    std::copy(values.begin(), values.end(), tensor.get_raw<float>());
    return tensor;
}

void check_values(Tensor& tensor, std::initializer_list<float> expected) {
    auto it = tensor.begin<float>();
    auto end = tensor.end<float>();
    for (float value : expected) {
        check(it != end, "iterator ended early");
        const float actual = *it;
        check(actual == value, "expected " + std::to_string(value) + ", got " + std::to_string(actual));
        ++it;
    }
    check(it == end, "iterator has more elements than expected");
}

void check_values(Tensor&& tensor, std::initializer_list<float> expected) {
    check_values(tensor, expected);
}

void dense_layout() {
    auto tensor = make_tensor({2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    check(tensor.shape == std::vector<std::size_t>{2, 2, 3}, "shape differs from constructor input");
    check(tensor.strides == std::vector<std::size_t>{6, 3, 1}, "wrong row-major strides");
    check(tensor({1, 0, 2}).item<float>() == 9, "wrong value at [1, 0, 2]");
    tensor({0, 1, 0}).item<float>() = 20;
    check_values(tensor, {1, 2, 3, 20, 5, 6, 7, 8, 9, 10, 11, 12});
}

void dense_arithmetic() {
    auto left = make_tensor({2, 2}, {1, -2, 3, 4});
    auto right = make_tensor({2, 2}, {5, 6, -7, 8});
    check_values(left + right, {6, 4, -4, 12});
    check_values(left * right, {5, -12, -21, 32});
    check_values(left + 2, {3, 0, 5, 6});
    check_values(left * 0.5f, {0.5f, -1, 1.5f, 2});
    check_values(left / 2.0f, {0.5f, -1, 1.5f, 2});
    check_values(left, {1, -2, 3, 4});
}

void allocated_size() {
    Tensor tensor({2, 3});
    check(tensor.size() == 6, "a 2x3 tensor must contain six elements");
}

void view_size() {
    Tensor tensor({3, 3});
    auto row = tensor({1});
    check(row.size() == 3, "a row view must contain three elements");
}

void view_indexing() {
    auto tensor = make_tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto row = tensor({1});
    check(row({2}).item<float>() == 6, "row[2] must refer to tensor[1, 2]");
    row({2}).item<float>() = 99;
    check(tensor({1, 2}).item<float>() == 99, "writing through a row view must update its parent");
}

void view_iteration() {
    auto tensor = make_tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    check_values(tensor({1}), {4, 5, 6});
}

void view_arithmetic() {
    auto tensor = make_tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto row = tensor({1});
    auto other = make_tensor({3}, {10, 20, 30});
    check_values(row + other, {14, 25, 36});
    check_values(row * other, {40, 100, 180});
}

void slice_stop_exclusive() {
    auto tensor = make_tensor({5}, {1, 2, 3, 4, 5});
    auto prefix = tensor[Slice{std::nullopt, 2}];
    check(prefix.shape == std::vector<std::size_t>{2}, "[:2] must select exactly two elements");
    check_values(prefix, {1, 2});

    auto stepped = tensor[Slice{0, 4, 2}];
    check(stepped.shape == std::vector<std::size_t>{2}, "[0:4:2] must exclude index four");
    check_values(stepped, {1, 3});

    auto full = tensor[Slice{0, 5}];
    check_values(full, {1, 2, 3, 4, 5});
    auto clamped = tensor[Slice{0, 99}];
    check_values(clamped, {1, 2, 3, 4, 5});
}

void contiguous_slice() {
    auto tensor = make_tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto full = tensor[Slice{}];
    check(full.is_contigouse(), "a full slice of a contiguous tensor must remain contiguous");
    check_values(full, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});

    auto rows = tensor[Slice{1, 3}];
    check(rows.is_contigouse(), "consecutive full rows must remain contiguous at a nonzero offset");
    check(rows.shape == std::vector<std::size_t>{2, 3}, "row slice must retain both selected rows");
    check(rows.strides == std::vector<std::size_t>{3, 1}, "contiguous row slice must retain dense strides");
    check(rows.offset == 3, "row slice must start at the second row");
    check(rows.get_raw<float>() == tensor.get_raw<float>() + 3, "contiguous slice raw pointer must include its offset into parent storage");
    check_values(rows, {4, 5, 6, 7, 8, 9});
    *rows.begin<float>() = 99;
    check(tensor({1, 0}).item<float>() == 99, "contiguous slice writes must update the parent");
}

void stepped_slice() {
    auto tensor = make_tensor({6}, {1, 2, 3, 4, 5, 6});
    auto view = tensor[Slice{0, 6, 2}];
    check(view.shape == std::vector<std::size_t>{3}, "a step of two over six elements must select three");
    check(view.strides == std::vector<std::size_t>{2}, "a step of two must double the stride");
    check(view.offset == 0, "a slice starting at zero must keep the origin");
    check(!view.is_contigouse(), "a slice with gaps between elements must be noncontiguous");
    check_values(view, {1, 3, 5});
}

void stepped_slice_remainder() {
    auto tensor = make_tensor({5}, {1, 2, 3, 4, 5});
    auto view = tensor[Slice{0, 5, 2}];
    check(view.shape == std::vector<std::size_t>{3}, "[0:5:2] must include index four, before the exclusive stop");
    check_values(view, {1, 3, 5});
}

void inner_axis_slice() {
    auto tensor = make_tensor({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
    auto view = tensor[Slice{}, Slice{0, 4, 2}];
    check(view.shape == std::vector<std::size_t>{2, 2}, "slicing columns must preserve both rows");
    check(view.strides == std::vector<std::size_t>{4, 2}, "column slice must retain the row stride");
    check(view.offset == 0, "full rows and a column start of zero must keep the origin");
    check_values(view, {1, 3, 5, 7});
}

void multi_axis_slice() {
    auto tensor = make_tensor({2, 3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                         13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
    auto view = tensor[Slice{1}, Slice{1, 3}];
    check(view.shape == std::vector<std::size_t>{1, 2, 4}, "omitting the last axis must keep all its elements");
    check(view.strides == std::vector<std::size_t>{12, 4, 1}, "unit steps must keep the original strides");
    check(view.offset == 16, "the starts on the first two axes must both contribute to the offset");
    check_values(view, {17, 18, 19, 20, 21, 22, 23, 24});
    *view.begin<float>() = 99;
    check(tensor({1, 1, 0}).item<float>() == 99, "writing through the slice must update its parent");
}

void nested_slice() {
    auto tensor = make_tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
    auto first = tensor[Slice{1, 7, 2}];
    auto second = first[Slice{1, 3}];
    check(second.offset == 3, "a nested slice must compose both offsets and the parent stride");
    check(second.strides == std::vector<std::size_t>{2}, "nested slice must retain the parent stride");
    check_values(second, {4, 6});
}

void empty_tensor() {
    Tensor tensor({2, 0, 3});
    check(tensor.shape == std::vector<std::size_t>{2, 0, 3}, "empty tensor must retain its shape");
    check(tensor.size() == 0, "a tensor with a zero dimension must contain no elements");
}

void scalar_tensor() {
    Tensor scalar({});
    scalar.item<float>() = 7;
    check_values(scalar, {7});
}

void reshape_dense() {
    auto tensor = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto reshaped = tensor.reshape({3, 2});
    check(reshaped.shape == std::vector<std::size_t>{3, 2}, "wrong reshaped dimensions");
    check(reshaped.strides == std::vector<std::size_t>{2, 1}, "wrong dense reshape strides");
    check_values(reshaped, {1, 2, 3, 4, 5, 6});
    reshaped({2, 1}).item<float>() = 99;
    check(tensor({1, 2}).item<float>() == 99, "dense reshape must share storage");
    check(tensor.shape == std::vector<std::size_t>{2, 3}, "reshape changed the source shape");
}

void reshape_offset_view() {
    auto tensor = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto row = tensor({1});
    auto reshaped = row.reshape({2, 2});
    check_values(reshaped, {5, 6, 7, 8});
    reshaped({1, 1}).item<float>() = 99;
    check(tensor({1, 3}).item<float>() == 99, "reshaped row must update the correct parent element");
}

void reshape_offset_slice() {
    auto tensor = make_tensor({4, 2, 1}, {1, 2, 3, 4, 5, 6, 7, 8});
    auto view = tensor[Slice{1, 3}];
    auto reshaped = view.reshape({2, 2});
    check_values(reshaped, {3, 4, 5, 6});
}

void reshape_stepped_split() {
    auto tensor = make_tensor({12}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto view = tensor[Slice{0, 12, 2}];
    auto reshaped = view.reshape({2, 3});
    check_values(reshaped, {1, 3, 5, 7, 9, 11});
}

void reshape_stepped_flatten() {
    auto tensor = make_tensor({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
    auto view = tensor[Slice{}, Slice{0, 4, 2}];
    auto reshaped = view.reshape({4});
    check_values(reshaped, {1, 3, 5, 7});
}

void reshape_contiguity() {
    auto tensor = make_tensor({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
    auto view = tensor[Slice{}, Slice{0, 4, 2}];
    auto reshaped = view.reshape({4});
    check(reshaped.is_contigouse(), "reshaping a noncontiguous view must produce a contiguous copy");
    check(reshaped.shape == std::vector<std::size_t>{4}, "reshape must use the requested shape");
    check(reshaped.strides == std::vector<std::size_t>{1}, "contiguous flatten must have unit stride");
    check(reshaped.offset == 0, "contiguous copy must start at offset zero");
    check_values(reshaped, {1, 3, 5, 7});
    reshaped({0}).item<float>() = 99;
    check_values(view, {1, 3, 5, 7});
}

void reshape_gapped_flatten() {
    auto tensor = make_tensor({3, 2}, {1, 2, 3, 4, 5, 6});
    auto view = tensor[Slice{0, 3, 2}];
    // These rows cannot flatten into a single-stride view; preserve logical values.
    auto reshaped = view.reshape({4});
    check_values(reshaped, {1, 2, 5, 6});
}

void reshape_singleton_axes() {
    auto tensor = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto reshaped = tensor.reshape({1, 2, 1, 3, 1});
    check_values(reshaped, {1, 2, 3, 4, 5, 6});
    auto flattened = reshaped.reshape({6});
    check_values(flattened, {1, 2, 3, 4, 5, 6});
}

void reshape_scalar() {
    auto scalar = make_tensor({}, {7});
    auto reshaped = scalar.reshape({1, 1});
    check_values(reshaped, {7});
    auto restored = reshaped.reshape({});
    check(restored.shape.empty(), "reshape to scalar must have rank zero");
    check_values(restored, {7});
}

void reshape_empty() {
    Tensor tensor({2, 0, 3});
    auto reshaped = tensor.reshape({0, 6});
    check(reshaped.is_empty, "rejected empty reshape must remain empty");
    check(reshaped.shape == tensor.shape, "rejected empty reshape must retain the original shape");
    check(reshaped.size() == tensor.size(), "rejected empty reshape must retain the original size");
}

void reshape_mismatched_size() {
    auto tensor = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    // Preserve the implementation's current error contract: return the source.
    auto reshaped = tensor.reshape({5});
    check(reshaped.shape == tensor.shape, "invalid reshape must keep the original shape");
    check_values(reshaped, {1, 2, 3, 4, 5, 6});
    check_values(tensor, {1, 2, 3, 4, 5, 6});
}

// Copy construction owns a dense copy; assignment aliases the source storage.
void copy_dense() {
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    Tensor copy(source);
    check(copy.shape == source.shape && copy.strides == source.strides, "copy must retain dense layout");
    check(copy.dtype == source.dtype, "copy must retain dtype");
    check(copy.get_raw<float>() != source.get_raw<float>(), "copy must own independent storage");
    source({0, 0}).item<float>() = 99;
    check_values(copy, {1, 2, 3, 4});
    copy({1, 1}).item<float>() = -4;
    check_values(source, {99, 2, 3, 4});
}

void copy_view() {
    auto source = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto view = source[Slice{1, 3}, Slice{1, 4, 2}];
    Tensor copy(view);
    check(copy.shape == std::vector<std::size_t>{2, 2}, "copy must retain view shape");
    check(copy.offset == 0, "copy must reset the view offset");
    check(copy.strides == std::vector<std::size_t>{2, 1}, "copy must have dense strides");
    check(copy.is_contigouse(), "copy of a stepped view must be contiguous");
    source({1, 1}).item<float>() = 99;
    check_values(copy, {6, 8, 10, 12});
    copy({1, 1}).item<float>() = -12;
    check(source({2, 3}).item<float>() == 12, "copy writes must not reach the parent");
}

void copy_scalar() {
    auto source = make_tensor({}, {7});
    Tensor copy(source);
    check(copy.shape.empty() && copy.size() == 1, "copy must retain rank-zero shape");
    source.item<float>() = 99;
    check_values(copy, {7});
}

void copy_empty() {
    Tensor source({0, 3});
    Tensor copy(source);
    check(copy.shape == source.shape && copy.size() == 0, "copy must retain empty shape");
}

void assign_dense() {
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    const Tensor& const_source = source;
    Tensor target({1}, DType::I8);
    check(&(target = const_source) == &target, "assignment must return the destination");
    check(target.shape == source.shape && target.strides == source.strides, "assignment must replace layout");
    check(target.dtype == source.dtype, "assignment must replace dtype");
    check(target.get_raw<float>() == source.get_raw<float>(), "assignment must share storage");
    source({0, 0}).item<float>() = 99;
    check_values(target, {99, 2, 3, 4});
    target({1, 1}).item<float>() = -4;
    check_values(source, {99, 2, 3, -4});
}

void assign_view() {
    auto source = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto view = source[Slice{1, 3}, Slice{1, 4, 2}];
    Tensor target({1});
    target = view;
    check(target.shape == view.shape && target.strides == view.strides, "assignment must retain view layout");
    check(target.offset == view.offset, "assignment must retain view offset");
    check(!target.is_contigouse(), "assignment must retain noncontiguous metadata");
    check_values(target, {6, 8, 10, 12});
    target({0, 0}).item<float>() = 99;
    check(source({1, 1}).item<float>() == 99, "assigned view must write through to its parent");
    target = source;
    check(target.offset == 0 && target.is_contigouse(), "dense reassignment must reset view metadata");
    check_values(target, {1, 2, 3, 4, 5, 99, 7, 8, 9, 10, 11, 12});
}

void assign_lifetime() {
    Tensor target({1});
    {
        auto source = make_tensor({2}, {3, 4});
        target = source;
    }
    check_values(target, {3, 4});
    target = make_tensor({3}, {5, 6, 7});
    check_values(target, {5, 6, 7});
}

void assign_self() {
    auto source = make_tensor({6}, {1, 2, 3, 4, 5, 6});
    auto view = source[Slice{1, 6, 2}];
    Tensor& alias = view;
    check(&(view = alias) == &view, "self-assignment must return the destination");
    check(view.offset == 1 && view.strides == std::vector<std::size_t>{2}, "self-assignment must keep view layout");
    check(!view.is_contigouse(), "self-assignment must keep contiguity metadata");
    check_values(view, {2, 4, 6});
    *view.begin<float>() = 99;
    check(source({1}).item<float>() == 99, "self-assignment must keep shared storage");
}

void move_construct_dense() {
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    auto* storage = source.get_raw<float>();
    Tensor target(std::move(source));
    check(target.get_raw<float>() == storage, "move construction must transfer storage without copying");
    check(target.shape == std::vector<std::size_t>{2, 2}, "move construction must retain shape");
    check(target.strides == std::vector<std::size_t>{2, 1}, "move construction must retain strides");
    check(target.dtype == DType::F32 && !target.is_empty, "move construction must retain dtype and empty flag");
    check(target.offset == 0 && target.is_contigouse(), "dense move must retain layout metadata");
    check_values(target, {1, 2, 3, 4});
}

void move_construct_view() {
    auto parent = make_tensor({6}, {1, 2, 3, 4, 5, 6});
    auto view = parent[Slice{1, 6, 2}];
    Tensor target(std::move(view));
    check(target.get_raw<float>() == parent.get_raw<float>() + 1, "moved view raw pointer must retain its offset into parent storage");
    check(target.shape == std::vector<std::size_t>{3}, "moved view must retain shape");
    check(target.offset == 1 && target.strides == std::vector<std::size_t>{2}, "moved view must retain offset and strides");
    check(!target.is_contigouse(), "moved view must remain noncontiguous");
    check_values(target, {2, 4, 6});
    *target.begin<float>() = 99;
    check_values(parent, {1, 99, 3, 4, 5, 6});
}

void move_construct_empty() {
    Tensor source({2, 0, 3});
    const auto shape = source.shape;
    const auto strides = source.strides;
    Tensor target(std::move(source));
    check(target.is_empty && target.size() == 0, "moving an empty tensor must retain emptiness");
    check(target.shape == shape && target.strides == strides, "moving an empty tensor must retain layout");
}

void move_assign_dense() {
    Tensor target({1}, DType::I8);
    {
        auto source = make_tensor({2, 2}, {1, 2, 3, 4});
        auto* storage = source.get_raw<float>();
        check(&(target = std::move(source)) == &target, "move assignment must return the destination");
        check(target.get_raw<float>() == storage, "move assignment must transfer storage without copying");
    }
    check(target.shape == std::vector<std::size_t>{2, 2}, "move assignment must replace shape");
    check(target.strides == std::vector<std::size_t>{2, 1}, "move assignment must replace strides");
    check(target.dtype == DType::F32 && !target.is_empty, "move assignment must replace dtype and empty flag");
    check(target.offset == 0 && target.is_contigouse(), "dense move assignment must retain layout metadata");
    check_values(target, {1, 2, 3, 4});
}

void move_assign_view() {
    auto parent = make_tensor({6}, {1, 2, 3, 4, 5, 6});
    auto view = parent[Slice{1, 6, 2}];
    Tensor target({1});
    target = std::move(view);
    check(target.get_raw<float>() == parent.get_raw<float>() + 1, "move-assigned view raw pointer must retain its offset into parent storage");
    check(target.shape == std::vector<std::size_t>{3}, "move-assigned view must retain shape");
    check(target.offset == 1 && target.strides == std::vector<std::size_t>{2}, "move-assigned view must retain offset and strides");
    check(!target.is_contigouse(), "move-assigned view must remain noncontiguous");
    check_values(target, {2, 4, 6});
    *target.begin<float>() = 99;
    check_values(parent, {1, 99, 3, 4, 5, 6});
}

void move_assign_empty() {
    Tensor source({2, 0, 3});
    const auto shape = source.shape;
    const auto strides = source.strides;
    Tensor target({1});
    target = std::move(source);
    check(target.is_empty && target.size() == 0, "move assignment of an empty tensor must retain emptiness");
    check(target.shape == shape && target.strides == strides, "move assignment of an empty tensor must replace layout");
}

void check_matmul(Tensor& left, Tensor& right) {
    check(left.shape.size() == 2 && right.shape.size() == 2, "matmul fixtures must be matrices");
    check(left.is_contigouse() && right.is_contigouse(), "matmul fixtures must be contiguous");
    const auto left_shape = left.shape;
    const auto right_shape = right.shape;
    const auto rows = left_shape[0], inner = left_shape[1], cols = right_shape[1];
    check(inner == right_shape[0], "matmul fixtures must have compatible dimensions");
    const auto* left_data = left.get_raw<float>();
    const auto* right_data = right.get_raw<float>();
    const std::vector<float> a(left_data, left_data + left.size());
    const std::vector<float> b(right_data, right_data + right.size());

    auto result = Tensor::matmul(left, right);
    check(!result.is_empty && result.shape == std::vector<std::size_t>{rows, cols}, "matmul must produce shape [rows, cols]");
    check(result.dtype == DType::F32, "matmul must retain F32 dtype");
    check(result.is_contigouse() && result.strides == std::vector<std::size_t>{cols, 1}, "matmul result must be contiguous");
    check(result.offset == 0, "matmul result must start at offset zero");
    check(result.get_raw<float>() != left.get_raw<float>() && result.get_raw<float>() != right.get_raw<float>(),
          "matmul must allocate independent result storage");
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            double expected = 0;
            for (std::size_t k = 0; k < inner; ++k) expected += double(a[i * inner + k]) * b[k * cols + j];
            const float actual = result.get_raw<float>()[i * cols + j];
            check(std::isfinite(actual) && std::abs(actual - expected) <= 1e-5 + 1e-5 * std::abs(expected),
                  "matmul [" + std::to_string(i) + ", " + std::to_string(j) + "]: expected " +
                  std::to_string(expected) + ", got " + std::to_string(actual));
        }
    }
    check(left.shape == left_shape && right.shape == right_shape, "matmul must preserve input shapes");
    check(std::equal(a.begin(), a.end(), left_data) && std::equal(b.begin(), b.end(), right_data),
          "matmul must preserve input values");
}

void matmul_square() {
    auto left = make_tensor({2, 2}, {1, 2, 3, 4});
    auto right = make_tensor({2, 2}, {5, 6, 7, 8});
    check_matmul(left, right);
}

void matmul_rectangular_wide() {
    auto left = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto right = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    check_matmul(left, right);
}

void matmul_rectangular_narrow() {
    auto left = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto right = make_tensor({3, 2}, {1, 2, 3, 4, 5, 6});
    check_matmul(left, right);
}

void matmul_single_row() {
    auto left = make_tensor({1, 3}, {1, -2, 3});
    auto right = make_tensor({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    check_matmul(left, right);
}

void matmul_single_column() {
    auto left = make_tensor({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto right = make_tensor({3, 1}, {1, -2, 3});
    check_matmul(left, right);
}

void matmul_fractional() {
    auto left = make_tensor({2, 2}, {0.5f, -1, 2, 0.25f});
    auto right = make_tensor({2, 2}, {1.5f, 2, -0.5f, 4});
    check_matmul(left, right);
}

void matmul_block_boundaries() {
    Tensor left({5, 129});
    Tensor right({129, 131});
    for (std::size_t i = 0; i < left.size(); ++i) left.get_raw<float>()[i] = (int(i % 7) - 3) * 0.25f;
    for (std::size_t i = 0; i < right.size(); ++i) right.get_raw<float>()[i] = (int(i % 9) - 4) * 0.5f;
    check_matmul(left, right);
}

void matmul_left_slice() {
    auto parent = make_tensor({4, 3}, {90, 91, 92, 1, 2, 3, 4, 5, 6, 80, 81, 82});
    auto left = parent[Slice{1, 3}];
    auto right = make_tensor({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
    check(left.shape == std::vector<std::size_t>{2, 3} && left.offset == 3, "left slice must select two rows at offset three");
    check_matmul(left, right);
}

void matmul_right_slice() {
    auto left = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto parent = make_tensor({5, 3}, {90, 91, 92, 1, 2, 3, 4, 5, 6, 7, 8, 9, 80, 81, 82});
    auto right = parent[Slice{1, 4}];
    check(right.shape == std::vector<std::size_t>{3, 3} && right.offset == 3, "right slice must select three rows at offset three");
    check_matmul(left, right);
}

void matmul_both_slices() {
    auto left_parent = make_tensor({5, 3}, {90, 91, 92, 80, 81, 82, 1, 2, 3, 4, 5, 6, 70, 71, 72});
    auto first = left_parent[Slice{1, 5}];
    auto left = first[Slice{1, 3}];
    auto right_parent = make_tensor({5, 3}, {90, 91, 92, 1, 2, 3, 4, 5, 6, 7, 8, 9, 80, 81, 82});
    auto right = right_parent[Slice{1, 4}];
    check(left.shape == std::vector<std::size_t>{2, 3} && left.offset == 6, "nested left slice must retain shape and combined offset");
    check(right.shape == std::vector<std::size_t>{3, 3} && right.offset == 3, "right slice must retain shape and offset");
    check_matmul(left, right);
}

struct Test {
    std::string_view name;
    void (*run)();
};

constexpr Test tests[] = {
    {"matmul_square", matmul_square},
    {"matmul_rectangular_wide", matmul_rectangular_wide},
    {"matmul_rectangular_narrow", matmul_rectangular_narrow},
    {"matmul_single_row", matmul_single_row},
    {"matmul_single_column", matmul_single_column},
    {"matmul_fractional", matmul_fractional},
    {"matmul_block_boundaries", matmul_block_boundaries},
    {"matmul_left_slice", matmul_left_slice},
    {"matmul_right_slice", matmul_right_slice},
    {"matmul_both_slices", matmul_both_slices},
    {"move_construct_dense", move_construct_dense},
    {"move_construct_view", move_construct_view},
    {"move_construct_empty", move_construct_empty},
    {"move_assign_dense", move_assign_dense},
    {"move_assign_view", move_assign_view},
    {"move_assign_empty", move_assign_empty},
    {"copy_dense", copy_dense},
    {"copy_view", copy_view},
    {"copy_scalar", copy_scalar},
    {"copy_empty", copy_empty},
    {"assign_dense", assign_dense},
    {"assign_view", assign_view},
    {"assign_lifetime", assign_lifetime},
    {"assign_self", assign_self},
    {"dense_layout", dense_layout},
    {"dense_arithmetic", dense_arithmetic},
    {"allocated_size", allocated_size},
    {"view_size", view_size},
    {"view_indexing", view_indexing},
    {"view_iteration", view_iteration},
    {"view_arithmetic", view_arithmetic},
    {"slice_stop_exclusive", slice_stop_exclusive},
    {"contiguous_slice", contiguous_slice},
    {"stepped_slice", stepped_slice},
    {"stepped_slice_remainder", stepped_slice_remainder},
    {"inner_axis_slice", inner_axis_slice},
    {"multi_axis_slice", multi_axis_slice},
    {"nested_slice", nested_slice},
    {"empty_tensor", empty_tensor},
    {"scalar_tensor", scalar_tensor},
    {"reshape_dense", reshape_dense},
    {"reshape_offset_view", reshape_offset_view},
    {"reshape_offset_slice", reshape_offset_slice},
    {"reshape_stepped_split", reshape_stepped_split},
    {"reshape_stepped_flatten", reshape_stepped_flatten},
    {"reshape_contiguity", reshape_contiguity},
    {"reshape_gapped_flatten", reshape_gapped_flatten},
    {"reshape_singleton_axes", reshape_singleton_axes},
    {"reshape_scalar", reshape_scalar},
    {"reshape_empty", reshape_empty},
    {"reshape_mismatched_size", reshape_mismatched_size},
};

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: tensor_tests <test_case>\n";
        return 1;
    }

    for (const auto& test : tests) {
        if (test.name == argv[1]) {
            test.run();
            return 0;
        }
    }

    std::cerr << "Unknown test case: " << argv[1] << '\n';
    return 1;
}
