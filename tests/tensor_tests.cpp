#include "tensor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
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

// Construction and assignment share storage; copy() explicitly makes a dense copy.
void shallow_copy_dense() {
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    const Tensor& const_source = source;
    Tensor copy(const_source);
    check(copy.get_raw<float>() == source.get_raw<float>(), "default copy must share storage");
    check(copy.shape == source.shape && copy.strides == source.strides, "default copy must retain layout");
    check(copy.dtype == source.dtype && copy.offset == source.offset, "default copy must retain dtype and offset");
    check(copy.is_contigouse() && !copy.is_empty, "default copy must retain contiguity and empty flag");
    source({0, 0}).item<float>() = 99;
    check_values(copy, {99, 2, 3, 4});
    copy({1, 1}).item<float>() = -4;
    check_values(source, {99, 2, 3, -4});
    copy.shape = {4};
    copy.strides = {1};
    check(source.shape == std::vector<std::size_t>{2, 2} && source.strides == std::vector<std::size_t>{2, 1},
          "shallow copies must have independent metadata");
}

void shallow_copy_view() {
    auto parent = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto view = parent[Slice{1, 3}, Slice{1, 4, 2}];
    Tensor copy = view;
    check(copy.get_raw<float>() == view.get_raw<float>(), "default view copy must retain the same origin in storage");
    check(copy.shape == view.shape && copy.strides == view.strides, "default view copy must retain shape and strides");
    check(copy.offset == 5 && !copy.is_contigouse(), "default view copy must retain offset and noncontiguity");
    check_values(copy, {6, 8, 10, 12});
    *copy.begin<float>() = 99;
    check(parent({1, 1}).item<float>() == 99, "shallow view copy writes must reach the parent");
    parent({2, 3}).item<float>() = -12;
    check_values(copy, {99, 8, 10, -12});
}

void shallow_copy_scalar() {
    auto source = make_tensor({}, {7});
    Tensor copy(source);
    check(copy.shape.empty() && copy.size() == 1, "default scalar copy must retain rank-zero shape");
    check(copy.get_raw<float>() == source.get_raw<float>(), "default scalar copy must share storage");
    copy.item<float>() = 99;
    check(source.item<float>() == 99, "shallow scalar copy writes must reach the source");
}

void shallow_copy_empty() {
    Tensor source({2, 0, 3});
    Tensor copy(source);
    check(copy.is_empty && copy.size() == 0, "default empty copy must retain emptiness");
    check(copy.shape == source.shape && copy.strides == source.strides, "default empty copy must retain layout");
    check(copy.offset == source.offset && copy.dtype == source.dtype, "default empty copy must retain offset and dtype");
}

void copy_dense() {
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    const Tensor& const_source = source;
    auto copy = const_source.copy();
    check(copy.shape == source.shape && copy.strides == source.strides, "copy must retain dense layout");
    check(copy.dtype == source.dtype, "copy must retain dtype");
    check(copy.get_raw<float>() != source.get_raw<float>(), "copy must own independent storage");
    check_values(source, {1, 2, 3, 4});
    check_values(copy, {1, 2, 3, 4});
    source({0, 0}).item<float>() = 99;
    check_values(copy, {1, 2, 3, 4});
    copy({1, 1}).item<float>() = -4;
    check_values(source, {99, 2, 3, 4});
}

void copy_view() {
    auto source = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto view = source[Slice{1, 3}, Slice{1, 4, 2}];
    auto copy = view.copy();
    check(copy.shape == std::vector<std::size_t>{2, 2}, "copy must retain view shape");
    check(copy.offset == 0, "copy must reset the view offset");
    check(copy.strides == std::vector<std::size_t>{2, 1}, "copy must have dense strides");
    check(copy.is_contigouse(), "copy of a stepped view must be contiguous");
    check(copy.get_raw<float>() != view.get_raw<float>(), "explicit view copy must own independent storage");
    check_values(view, {6, 8, 10, 12});
    check_values(copy, {6, 8, 10, 12});
    source({1, 1}).item<float>() = 99;
    check_values(copy, {6, 8, 10, 12});
    copy({1, 1}).item<float>() = -12;
    check(source({2, 3}).item<float>() == 12, "copy writes must not reach the parent");
}

void copy_scalar() {
    auto source = make_tensor({}, {7});
    auto copy = source.copy();
    check(copy.shape.empty() && copy.size() == 1, "copy must retain rank-zero shape");
    check(copy.get_raw<float>() != source.get_raw<float>(), "explicit scalar copy must own independent storage");
    check(source.item<float>() == 7, "explicit copy must not modify the source scalar");
    source.item<float>() = 99;
    check_values(copy, {7});
}

void copy_empty() {
    Tensor source({0, 3});
    auto copy = source.copy();
    check(copy.is_empty && copy.shape == source.shape && copy.size() == 0, "explicit copy must retain empty shape and flag");
}

void copy_transpose() {
    auto parent = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto view = parent.transpose({1, 0});
    auto copy = view.copy();
    check(copy.shape == std::vector<std::size_t>{3, 2}, "explicit transpose copy must retain logical shape");
    check(copy.is_contigouse() && copy.strides == std::vector<std::size_t>{2, 1}, "explicit transpose copy must be dense");
    check(copy.offset == 0 && copy.get_raw<float>() != view.get_raw<float>(), "explicit transpose copy must own fresh storage");
    check_values(parent, {1, 2, 3, 4, 5, 6});
    check_values(copy, {1, 4, 2, 5, 3, 6});
    copy({2, 1}).item<float>() = 99;
    check(parent({1, 2}).item<float>() == 6, "explicit transpose copy writes must not reach the parent");
}

void copy_from_dense() {
    const auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    auto target = make_tensor({2, 2}, {-1, -1, -1, -1});
    auto* storage = target.get_raw<float>();
    target.copy_from(source);
    check(target.get_raw<float>() == storage, "copy_from must retain destination storage");
    check(target.get_raw<float>() != source.get_raw<float>(), "copy_from must not alias separate source storage");
    check_values(target, {1, 2, 3, 4});
    target.item<float>() = 99;
    check(source.get_raw<float>()[0] == 1, "copy_from must leave a separate source unchanged");
}

void copy_from_source_view() {
    auto parent = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto source = parent[Slice{1, 3}, Slice{1, 4, 2}];
    Tensor target({2, 2});
    target.copy_from(source);
    check_values(target, {6, 8, 10, 12});
    check_values(parent, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
}

void copy_from_destination_view() {
    auto parent = make_tensor({3, 4}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1});
    auto target = parent[Slice{1, 3}, Slice{1, 4, 2}];
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    target.copy_from(source);
    check(target.offset == 5 && target.strides == std::vector<std::size_t>{4, 2}, "copy_from must retain destination view layout");
    check_values(parent, {-1, -1, -1, -1, -1, 1, -1, 2, -1, 3, -1, 4});
    check_values(source, {1, 2, 3, 4});
}

void copy_from_both_views() {
    auto source_parent = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto source = source_parent.T();
    auto target_parent = make_tensor({3, 4}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1});
    auto target = target_parent[Slice{}, Slice{1, 4, 2}];
    target.copy_from(source);
    check_values(target_parent, {-1, 1, -1, 4, -1, 2, -1, 5, -1, 3, -1, 6});
    check_values(source_parent, {1, 2, 3, 4, 5, 6});
}

void copy_from_offset_views() {
    auto source_parent = make_tensor({6}, {90, 1, 2, 3, 4, 80});
    auto source = source_parent[Slice{1, 5}];
    auto target_parent = make_tensor({7}, {-1, -1, -1, -1, -1, -1, -1});
    auto target = target_parent[Slice{2, 6}];
    target.copy_from(source);
    check(target.get_raw<float>() == target_parent.get_raw<float>() + 2, "copy_from must retain destination offset");
    check_values(target_parent, {-1, -1, 1, 2, 3, 4, -1});
    check_values(source_parent, {90, 1, 2, 3, 4, 80});
}

void copy_from_self() {
    auto parent = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto view = parent.T();
    view.copy_from(view);
    check_values(parent, {1, 2, 3, 4, 5, 6});
}

void copy_from_overlap_forward() {
    auto parent = make_tensor({6}, {1, 2, 3, 4, 5, 6});
    auto source = parent[Slice{0, 5}];
    auto target = parent[Slice{1, 6}];
    target.copy_from(source);
    check_values(parent, {1, 1, 2, 3, 4, 5});
}

void copy_from_overlap_transpose() {
    auto parent = make_tensor({2, 2}, {1, 2, 3, 4});
    auto source = parent.T();
    parent.copy_from(source);
    check_values(parent, {1, 3, 2, 4});
}

void copy_from_empty() {
    Tensor source({2, 0, 3});
    Tensor target({2, 0, 3});
    target.copy_from(source);
    check(target.is_empty && target.size() == 0, "copy_from of empty tensors must retain emptiness");
    check(target.shape == source.shape, "copy_from must retain empty destination shape");
}

void copy_from_int8() {
    Tensor source({2}, DType::I8);
    Tensor target({2}, DType::I8);
    source.get_raw<std::int8_t>()[0] = 12;
    source.get_raw<std::int8_t>()[1] = -7;
    target.copy_from(source);
    check(target.get_raw<std::int8_t>()[0] == 12 && target.get_raw<std::int8_t>()[1] == -7,
          "copy_from must copy matching I8 tensors without reading or writing float-sized elements");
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

void transpose_matrix() {
    auto source = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto result = source.transpose({1, 0});
    check(result.shape == std::vector<std::size_t>{3, 2}, "matrix transpose must swap shape axes");
    check(result.strides == std::vector<std::size_t>{1, 3}, "matrix transpose must swap strides");
    check(result.offset == 0 && result.dtype == source.dtype, "transpose must retain offset and dtype");
    check(result.get_raw<float>() == source.get_raw<float>(), "transpose must share storage");
    check_values(result, {1, 4, 2, 5, 3, 6});
    check(source.shape == std::vector<std::size_t>{2, 3} && source.strides == std::vector<std::size_t>{3, 1},
          "transpose must not alter source layout");
    check_values(source, {1, 2, 3, 4, 5, 6});
}

void transpose_square() {
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    auto result = source.transpose({1, 0});
    check_values(result, {1, 3, 2, 4});
    result({1, 0}).item<float>() = 99;
    check_values(source, {1, 99, 3, 4});
    source({1, 0}).item<float>() = -3;
    check_values(result, {1, -3, 99, 4});
}

void transpose_heads() {
    auto source = make_tensor({3, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto result = source.transpose({1, 0, 2});
    check(result.shape == std::vector<std::size_t>{2, 3, 2}, "token/head transpose must produce [heads, tokens, head_dim]");
    check(result.strides == std::vector<std::size_t>{2, 4, 1}, "token/head transpose must permute strides");
    check_values(result, {1, 2, 5, 6, 9, 10, 3, 4, 7, 8, 11, 12});
}

void transpose_cycle() {
    auto source = make_tensor({2, 3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                         13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
    auto result = source.transpose({2, 0, 1});
    check(result.shape == std::vector<std::size_t>{4, 2, 3}, "three-axis cycle must permute shape in the given order");
    check(result.strides == std::vector<std::size_t>{1, 12, 4}, "three-axis cycle must permute strides in the given order");
    check_values(result, {1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22,
                          3, 7, 11, 15, 19, 23, 4, 8, 12, 16, 20, 24});
}

void transpose_identity() {
    auto source = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto result = source.transpose({0, 1});
    check(result.shape == source.shape && result.strides == source.strides, "identity transpose must retain layout");
    check(result.is_contigouse(), "identity transpose of a dense tensor must remain contiguous");
    check(result.get_raw<float>() == source.get_raw<float>(), "identity transpose must share storage");
    check_values(result, {1, 2, 3, 4, 5, 6});
}

void transpose_inverse() {
    auto source = make_tensor({2, 3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto permuted = source.transpose({2, 0, 1});
    auto restored = permuted.transpose({1, 2, 0});
    check(restored.shape == source.shape && restored.strides == source.strides, "inverse permutation must restore layout");
    check(restored.is_contigouse(), "restoring dense layout must restore contiguity");
    check(restored.get_raw<float>() == source.get_raw<float>(), "inverse transpose must retain storage");
    check_values(restored, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
}

void transpose_offset_slice() {
    auto parent = make_tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto slice = parent[Slice{1, 3}];
    auto result = slice.transpose({1, 0});
    check(result.shape == std::vector<std::size_t>{3, 2}, "offset slice transpose must swap shape axes");
    check(result.strides == std::vector<std::size_t>{1, 3}, "offset slice transpose must swap strides");
    check(result.offset == 3 && result.get_raw<float>() == parent.get_raw<float>() + 3, "transpose must retain slice origin");
    check_values(result, {4, 7, 5, 8, 6, 9});
    result({1, 0}).item<float>() = 99;
    check(parent({1, 1}).item<float>() == 99, "transposed slice writes must reach the correct parent element");
}

void transpose_stepped_slice() {
    auto parent = make_tensor({3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto slice = parent[Slice{}, Slice{0, 4, 2}];
    auto result = slice.transpose({1, 0});
    check(result.shape == std::vector<std::size_t>{2, 3}, "stepped slice transpose must swap shape axes");
    check(result.strides == std::vector<std::size_t>{2, 4}, "transpose must retain gaps in the permuted strides");
    check(!result.is_contigouse(), "transposing a gapped slice must remain noncontiguous");
    check_values(result, {1, 5, 9, 3, 7, 11});
    result({1, 2}).item<float>() = 99;
    check(parent({2, 2}).item<float>() == 99, "transposed stepped slice writes must reach the correct parent element");
}

void transpose_contiguity() {
    auto source = make_tensor({2, 2}, {1, 2, 3, 4});
    auto result = source.transpose({1, 0});
    check(!result.is_contigouse(), "swapping two nonsingleton dense axes must produce a noncontiguous view");
    auto restored = result.transpose({1, 0});
    check(restored.is_contigouse(), "transposing back must restore contiguity");
}

std::vector<float> matrix_values(const Tensor& tensor) {
    std::vector<float> values;
    values.reserve(tensor.size());
    const auto* data = tensor.get_raw<float>();
    for (std::size_t i = 0; i < tensor.shape[0]; ++i) {
        for (std::size_t j = 0; j < tensor.shape[1]; ++j) {
            values.push_back(data[i * tensor.strides[0] + j * tensor.strides[1]]);
        }
    }
    return values;
}

void check_matmul(Tensor& left, Tensor& right) {
    check(left.shape.size() == 2 && right.shape.size() == 2, "matmul fixtures must be matrices");
    const auto left_shape = left.shape;
    const auto right_shape = right.shape;
    const auto left_strides = left.strides;
    const auto right_strides = right.strides;
    const auto left_offset = left.offset, right_offset = right.offset;
    const auto rows = left_shape[0], inner = left_shape[1], cols = right_shape[1];
    check(inner == right_shape[0], "matmul fixtures must have compatible dimensions");
    const auto a = matrix_values(left);
    const auto b = matrix_values(right);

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
    check(left.strides == left_strides && right.strides == right_strides &&
          left.offset == left_offset && right.offset == right_offset, "matmul must preserve input strides and offsets");
    check(matrix_values(left) == a && matrix_values(right) == b, "matmul must preserve input values");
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

void matmul_noncontiguous_left_transpose() {
    auto parent = make_tensor({3, 2}, {1, 2, 3, 4, 5, 6});
    auto left = parent.T();
    auto right = make_tensor({3, 2}, {7, -2, 0, 3, 1, 4});
    check(!left.is_contigouse(), "left-transpose fixture must be noncontiguous");
    check_matmul(left, right);
}

void matmul_noncontiguous_right_transpose() {
    auto left = make_tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto keys = make_tensor({2, 3}, {1, -1, 2, 0, 3, 4});
    auto right = keys.T();
    check(!right.is_contigouse(), "right-transpose fixture must be noncontiguous");
    check_matmul(left, right);
}

void matmul_noncontiguous_both_transposed() {
    auto left_parent = make_tensor({3, 2}, {1, 2, 3, 4, 5, 6});
    auto right_parent = make_tensor({2, 3}, {7, -2, 0, 3, 1, 4});
    auto left = left_parent.T();
    auto right = right_parent.T();
    check(!left.is_contigouse() && !right.is_contigouse(), "both-transposed fixtures must be noncontiguous");
    check_matmul(left, right);
}

void matmul_noncontiguous_left_slice() {
    auto parent = make_tensor({4, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                       11, 12, 13, 14, 15, 16, 17, 18, 19, 20});
    auto left = parent[Slice{1, 4, 2}, Slice{1, 5, 2}];
    auto right = make_tensor({2, 2}, {1, 2, 3, 4});
    check(!left.is_contigouse() && left.offset == 6, "left slice must be noncontiguous with a nonzero offset");
    check(left.shape == std::vector<std::size_t>{2, 2}, "left slice must select a 2x2 matrix");
    check_matmul(left, right);
}

void matmul_noncontiguous_right_slice() {
    auto left = make_tensor({2, 2}, {1, 2, 3, 4});
    auto parent = make_tensor({5, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                       11, 12, 13, 14, 15, 16, 17, 18, 19, 20});
    auto right = parent[Slice{1, 5, 2}, Slice{1, 4, 2}];
    check(!right.is_contigouse() && right.offset == 5, "right slice must be noncontiguous with a nonzero offset");
    check(right.shape == std::vector<std::size_t>{2, 2}, "right slice must select a 2x2 matrix");
    check_matmul(left, right);
}

void matmul_noncontiguous_both_slices() {
    auto left_parent = make_tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
    auto right_parent = make_tensor({3, 4}, {1, -1, 2, 0, 3, 4, -2, 1, 2, 5, 1, -3});
    auto left = left_parent[Slice{0, 4, 2}];
    auto right = right_parent[Slice{}, Slice{0, 4, 2}];
    check(!left.is_contigouse() && !right.is_contigouse(), "both-sliced fixtures must be noncontiguous");
    check_matmul(left, right);
}

void argmax_vector() {
    const auto tensor = make_tensor({4}, {0.125f, -0.25f, 1.5f, 1.25f});
    check(Tensor::argmax(tensor) == std::vector<std::size_t>{2}, "argmax must return the maximum's logical index");
}

void argmax_negative() {
    const auto tensor = make_tensor({4}, {-9, -2, -7, -3});
    check(Tensor::argmax(tensor) == std::vector<std::size_t>{1}, "argmax must handle all-negative values");
}

void argmax_ties() {
    const auto tensor = make_tensor({4}, {4, 1, 4, 4});
    check(Tensor::argmax(tensor) == std::vector<std::size_t>{0}, "argmax must return the first maximum on ties");
}

void argmax_matrix() {
    auto tensor = make_tensor({2, 3}, {2, 9, 3, 4, 5, 10});
    check(Tensor::argmax(tensor) == std::vector<std::size_t>{1, 2}, "matrix argmax must return row and column coordinates");
    check(tensor.shape == std::vector<std::size_t>{2, 3} && tensor.strides == std::vector<std::size_t>{3, 1},
          "argmax must preserve input layout");
    check_values(tensor, {2, 9, 3, 4, 5, 10});
}

void argmax_rank_three() {
    const auto tensor = make_tensor({2, 2, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 99, 8, 9, 10});
    check(Tensor::argmax(tensor) == std::vector<std::size_t>{1, 0, 2}, "rank-three argmax must return all coordinates");
}

void argmax_scalar() {
    const auto tensor = make_tensor({}, {7});
    check(Tensor::argmax(tensor).empty(), "scalar argmax must return an empty coordinate vector");
}

void argmax_offset_slice() {
    auto parent = make_tensor({7}, {1000, -3, 5, 2, 1, 900, 800});
    auto view = parent[Slice{1, 5}];
    check(view.offset == 1, "offset argmax fixture must start inside parent storage");
    check(Tensor::argmax(view) == std::vector<std::size_t>{1}, "argmax must return a view-relative index and ignore outside values");
}

void argmax_stepped_slice() {
    auto parent = make_tensor({8}, {1000, -1, 900, 3, 800, 7, 700, 2});
    auto view = parent[Slice{1, 8, 2}];
    check(!view.is_contigouse(), "stepped argmax fixture must be noncontiguous");
    check(Tensor::argmax(view) == std::vector<std::size_t>{2}, "argmax must follow the view stride and skip unselected values");
}

void argmax_stepped_matrix() {
    auto parent = make_tensor({3, 4}, {1000, 2, 900, 3, 800, 4, 700, 5, 600, 6, 500, 99});
    auto view = parent[Slice{}, Slice{1, 4, 2}];
    check(Tensor::argmax(view) == std::vector<std::size_t>{2, 1}, "sliced matrix argmax must return logical coordinates");
}

void argmax_transpose_ties() {
    auto parent = make_tensor({2, 3}, {1, 9, 2, 9, 3, 4});
    auto view = parent.T();
    check(Tensor::argmax(view) == std::vector<std::size_t>{0, 1}, "transposed ties must use logical traversal order");
}

void argmax_infinities() {
    const float inf = std::numeric_limits<float>::infinity();
    const auto tensor = make_tensor({5}, {-inf, -3, inf, inf, -1});
    check(Tensor::argmax(tensor) == std::vector<std::size_t>{2}, "argmax must select the first positive infinity");
}

struct Test {
    std::string_view name;
    void (*run)();
};

constexpr Test tests[] = {
    {"copy_from_dense", copy_from_dense},
    {"copy_from_source_view", copy_from_source_view},
    {"copy_from_destination_view", copy_from_destination_view},
    {"copy_from_both_views", copy_from_both_views},
    {"copy_from_offset_views", copy_from_offset_views},
    {"copy_from_self", copy_from_self},
    {"copy_from_overlap_forward", copy_from_overlap_forward},
    {"copy_from_overlap_transpose", copy_from_overlap_transpose},
    {"copy_from_empty", copy_from_empty},
    {"copy_from_int8", copy_from_int8},
    {"argmax_vector", argmax_vector},
    {"argmax_negative", argmax_negative},
    {"argmax_ties", argmax_ties},
    {"argmax_matrix", argmax_matrix},
    {"argmax_rank_three", argmax_rank_three},
    {"argmax_scalar", argmax_scalar},
    {"argmax_offset_slice", argmax_offset_slice},
    {"argmax_stepped_slice", argmax_stepped_slice},
    {"argmax_stepped_matrix", argmax_stepped_matrix},
    {"argmax_transpose_ties", argmax_transpose_ties},
    {"argmax_infinities", argmax_infinities},
    {"matmul_noncontiguous_left_transpose", matmul_noncontiguous_left_transpose},
    {"matmul_noncontiguous_right_transpose", matmul_noncontiguous_right_transpose},
    {"matmul_noncontiguous_both_transposed", matmul_noncontiguous_both_transposed},
    {"matmul_noncontiguous_left_slice", matmul_noncontiguous_left_slice},
    {"matmul_noncontiguous_right_slice", matmul_noncontiguous_right_slice},
    {"matmul_noncontiguous_both_slices", matmul_noncontiguous_both_slices},
    {"transpose_matrix", transpose_matrix},
    {"transpose_square", transpose_square},
    {"transpose_heads", transpose_heads},
    {"transpose_cycle", transpose_cycle},
    {"transpose_identity", transpose_identity},
    {"transpose_inverse", transpose_inverse},
    {"transpose_offset_slice", transpose_offset_slice},
    {"transpose_stepped_slice", transpose_stepped_slice},
    {"transpose_contiguity", transpose_contiguity},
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
    {"shallow_copy_dense", shallow_copy_dense},
    {"shallow_copy_view", shallow_copy_view},
    {"shallow_copy_scalar", shallow_copy_scalar},
    {"shallow_copy_empty", shallow_copy_empty},
    {"copy_transpose", copy_transpose},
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
