//===- tensor.hpp - Tensor views and logical iteration -------------------===//
///
/// \file
/// Declares shared tensor descriptors, logical iterators, and F32 operations.
///
//===----------------------------------------------------------------------===//

#pragma once

#include <iostream>
#include <memory>
#include <cmath>

#include "utils.hpp"
#include "storage.hpp"





/// Walk a tensor's logical elements in row-major order, following its strides.
template <typename T>
class TensorIterator;

/// A tensor descriptor over shared storage, with element-based strides and
/// offset.
///
/// Copy construction and assignment share the buffer; copy() materializes an
/// independent dense tensor. Slices, indexed rows, and transposes are views.
/// Mutating a view updates its parent, while assigning a view rebinds only that
/// descriptor. Use copy_from() or add() to write values through a view.
/// Numerical kernels currently operate on F32 tensors.
class Tensor {
    public:
        /// Distance in elements between adjacent coordinates along each axis.
        std::vector<size_t> strides;
        /// Logical extent of each axis; an empty shape represents one scalar.
        std::vector<size_t> shape;
        /// Element type recorded by this descriptor.
        DType dtype = DType::F32;
        /// Index of the first logical element relative to the shared buffer.
        size_t offset = 0;
        /// Cached row-major layout flag, independent of the starting offset.
        bool is_contigouse_ = true;
        /// Mark a tensor with a zero-length axis and no usable element storage.
        bool is_empty = false;
        /// Wrap existing storage with dense strides and a zero offset.
        Tensor(std::vector<size_t> shape, std::shared_ptr<Storage>, DType dtype = DType::F32);
        /// Allocate zero-initialized storage, unless an extent is zero.
        Tensor(std::vector<size_t> shape, DType dtype = DType::F32);
        /// Copy metadata and retain shared ownership of the same buffer.
        Tensor(const Tensor&);
        /// Transfer buffer ownership while preserving the source view's layout.
        Tensor(Tensor&&);
        /// Reserved cloning interface; no definition is provided yet.
        static Tensor clone(const Tensor &);
        /// Release this descriptor's shared reference to its buffer.
        ~Tensor();
        /// Change shape without changing logical element order.
        ///
        /// Contiguous inputs produce a shared view; strided inputs are copied
        /// into dense storage. A size mismatch or empty input is diagnosed and
        /// returns a shallow copy of the original descriptor.
        Tensor reshape(std::vector<size_t>);
        /// Return a shared view whose axes follow the supplied permutation.
        /// The permutation must contain every valid axis exactly once.
        Tensor transpose(std::vector<size_t>) const;
        /// Reverse all axes; for a matrix this is the usual transpose.
        Tensor T() const ;
        /// Access the first logical element; the tensor must have storage.
        template <typename T>
        T& item() {
            return *get_raw<T>();
        }

        /// Return the first logical element, including this view's offset.
        /// The caller must use a type matching the stored representation.
        template <typename T>
        const T* get_raw()  const{
            return std::as_const(*storage_).get_raw<T>() + offset;
        }

        /// Return mutable data at this view's offset, without flattening
        /// strides.
        template <typename T>
        T* get_raw() {
            return storage_.get()->get_raw<T>() + offset;
        }

        /// Start logical traversal of a nonempty tensor or rank-zero scalar.
        template <typename T>
        TensorIterator<T> begin() {
            return TensorIterator<T>(*this, std::vector<size_t>(shape.size()));
        }
        /// Start logical traversal while retaining shared ownership of storage.
        template <typename T>
        TensorIterator<T> begin() const {
            return TensorIterator<T>(*this, std::vector<size_t>(shape.size()));
        }

        /// Return the sentinel after the last logical element.
        template <typename T>
        TensorIterator<T> end() const {
            std::vector<size_t> last_index(shape.size());
            if (shape.size() > 0) last_index[0] = shape[0];
            else {
                TensorIterator<T> it(*this, last_index);
                it.is_scalar = true;
                return it;
            }
            return TensorIterator<T>(*this, last_index);
        }
        /// Copy logical values into this tensor's existing storage and layout.
        ///
        /// Inputs must be nonempty F32 tensors with equal shapes and no
        /// overlapping source/destination regions, apart from exact self-copy.
        /// Shape or dtype mismatches are diagnosed without updating values.
        void copy_from(const Tensor&);
        /// Print a two-dimensional tensor in logical traversal order.
        friend std::ostream& operator<<(std::ostream& os, Tensor& tensor);
        /// Print a temporary two-dimensional tensor.
        friend std::ostream& operator<<(std::ostream& os, Tensor&& tensor);
        /// Materialize logical values into independent row-major storage.
        Tensor copy() const;
        /// Add equal-sized tensors elementwise, without broadcasting.
        Tensor operator+(const Tensor& other) const;
        /// Add a scalar to every logical element in a newly allocated tensor.
        Tensor operator+(float other);
        /// Scale every logical element into a newly allocated tensor.
        Tensor operator*(float);
        /// Divide every logical element by a scalar into new storage.
        Tensor operator/(float);
        /// Multiply equal-sized tensors elementwise, without broadcasting.
        Tensor operator*(const Tensor& other) const;
        /// Fix leading coordinates and return a view of the remaining axes.
        /// A complete coordinate returns a one-element view of shape {1}.
        Tensor operator()(std::vector<size_t>) const;
        /// Rebind this descriptor to the source buffer without copying values.
        Tensor& operator=(const Tensor& );
        /// Transfer the source buffer reference and copy its layout metadata.
        Tensor& operator=(Tensor&& );
        /// Sum all logical F32 values, including elements in strided views.
        float sum();
        /// Add an equal-sized tensor in place, including through a view.
        void add(Tensor&);

        /// Return the product of all extents, or one for a rank-zero scalar.
        size_t size() const;
        /// Slice leading axes using inclusive starts and exclusive stops.
        ///
        /// Omitted bounds select the full axis; stops are clipped to its
        /// extent. Supply nonnegative, ordered bounds and a positive step.
        /// Unspecified axes are retained. The result shares storage.
        template <typename... Args>
            requires (std::same_as<Args, Slice> && ...)
        Tensor operator[](Args ... args);
        /// Return the cached dense row-major layout flag.
        bool is_contigouse() const;
        /// Convert coordinates to a strided index relative to get_raw().
        /// Invalid coordinates return zero; the tensor offset is not added.
        static size_t get_raw_index(std::vector<size_t> index, const Tensor&);
        /// Return the arithmetic mean over all elements of a nonempty tensor.
        static float mean(Tensor&);
        /// Return population variance over all elements of a nonempty tensor.
        /// Despite the name, this does not take the final square root.
        static float std(Tensor&);
        /// Multiply [M, K] by [K, N] and return a dense [M, N] result.
        ///
        /// Inputs must be rank-two F32 tensors; strided views are supported.
        /// Incompatible inner extents or dtypes produce a diagnostic and a
        /// rank-zero tensor. This operation does not perform batched matmul.
        static Tensor matmul(const Tensor&, const Tensor&);
        /// Reserved tensor-conversion interface; no definition is provided yet.
        static Tensor from_tensor(Tensor&&);
        /// Return coordinates of the first maximum in logical row-major order.
        /// The input must be nonempty and contain no NaNs.
        static std::vector<size_t> argmax(const Tensor&);
        /// Return the largest logical value; the F32 path returns a float.
        std::variant<float, int> max();


    private:
        /// Keep the backing allocation alive across copies, views, and
        /// iterators.
        std::shared_ptr<Storage> storage_;
        std::vector<size_t> index_ = std::vector<size_t>(shape.size());

};



/// Compute dense row-major strides from axis extents.
std::vector<size_t> calulate_strides(std::vector<size_t> shape);


/// Retain a shallow tensor descriptor and advance logical coordinates.
///
/// Dereferencing applies the descriptor's strides and offset. Equality compares
/// positions, so compare iterators from the same traversal. A scalar's end
/// state
/// is tracked separately because it has no coordinate axes.
template <typename T>
class TensorIterator {
    public:
    /// Start at the supplied coordinates while keeping shared storage alive.
    TensorIterator(Tensor tensor, std::vector<size_t> position) : tensor_(tensor), index_(position) {}
    /// Distinguish a scalar's past-the-end state from its only element.
    bool is_scalar = false;
    
        /// Advance the last axis first, carrying into preceding axes.
        TensorIterator& operator++() {
            if (tensor_.shape.size() == 0) {
                is_scalar = true;
                return *this;
            }
            size_t last = index_.size() - 1 >= 0 ? index_.size() - 1 : 0;
            ++index_[last];
            size_t i = last;
            if (index_[last] == tensor_.shape[last]) {
                while (index_[i] == tensor_.shape[i]) {
                    if (i == 0) {
                        return *this;
                    }
                    index_[i] = 0;
                    index_[i - 1]++;
                    i--;
                }
            }
            return *this;
        }
        /// Compare coordinates and scalar traversal state.
        bool operator==(const TensorIterator& other) {
            return (index_ == other.index_) && (is_scalar == other.is_scalar);
        }

        /// Test whether traversal positions differ.
        bool operator!=(const TensorIterator& other) {
            return !(*this == other);
        }

        /// Access the current element through the stored view's layout.
        T& operator*() {
            return *(tensor_.get_raw<T>() + Tensor::get_raw_index(index_, tensor_));
        }
        /// Access the current element without mutating it through this
        /// reference.
        const T& operator*() const {
            return *(tensor_.get_raw<T>() + Tensor::get_raw_index(index_, tensor_));
        }

        /// Current logical coordinates, also used by reductions and printers.
        std::vector<size_t> index_;
    private:
        Tensor tensor_;
};

// Slicing composes strides and offsets, preserving the parent's allocation.
template <typename... Args>
    requires (std::same_as<Args, Slice> && ...)
Tensor Tensor::operator[](Args ... args) {

    std::array<Slice, sizeof...(Args)> values{
    static_cast<Slice>(args)...
    };

    if (values.size() > shape.size()) {
        std::cout << "Too many indexies, given " << values.size() << " slices, for Tensor with shape size of " << shape.size() << std::endl;
        return Tensor({});
    }
    size_t res_offset = 1;
    size_t total_offest = 0;
    for (int i = shape.size() - 1; i >= 1; --i) res_offset *= shape[i];

    std::vector<size_t> res_shape = shape;
    std::vector<size_t> res_strides = strides;
    res_shape = shape;
    size_t dim = 0;

    for (Slice slice : values) {

        float start = 0;
        float end = shape[dim];
        if (slice.start.has_value()) start = slice.start.value();
        if (slice.stop.has_value()) end = slice.stop.value() > end ? end : slice.stop.value();

        // Constructing the output tensor shape
        res_shape[dim] = std::ceil((end - start)/ (float) slice.step);
        res_strides[dim] *= slice.step;
        
        total_offest += strides[dim] * start;
        
        dim++;
    }
    Tensor res(res_shape, storage_);
    res.strides = res_strides;
    // std::cout << "total: " << total_offest << " paretnt: " << offset << std::endl;
    res.offset = total_offest + offset;

    if (res.strides != calulate_strides(res.shape))
        res.is_contigouse_ = false;
    return res;
}
