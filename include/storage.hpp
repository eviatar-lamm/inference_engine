//===- storage.hpp - Owned tensor buffers --------------------------------===//
///
/// \file
/// Declares byte-buffer ownership and typed storage access.
///
//===----------------------------------------------------------------------===//


#pragma once
#include <memory>

#include "utils.hpp"

/// Own a contiguous byte allocation used by one or more tensor descriptors.
///
/// Typed access reinterprets bytes without conversion or bounds checks. Tensor
/// descriptors provide shared ownership; this class owns the allocation itself.
class Storage {
    
    
    public:
        /// Element representation associated with the allocation.
        DType dtype = DType::F32;
        /// Adopt a byte buffer and retain the caller's size metadata verbatim.
        Storage(std::unique_ptr<std::byte[]> data, size_t size, DType dtype);
        /// Allocate and zero-initialize space for \p size elements of \p dtype.
        Storage(size_t size, DType dtype);
        
        /// Access an element using T-sized indexing, without a tensor offset.
        template <typename T>
        T& at(size_t index) {
            return reinterpret_cast<T*>(data_.get())[index];
        }

        /// Return the allocation base reinterpreted as T, without conversion.
        template <typename T>
        T* get_raw() {
            return reinterpret_cast<T*>(data_.get());
        }

        /// Return a read-only typed pointer to the allocation base.
        template <typename T>
        const T* get_raw() const {
            return reinterpret_cast<const T*>(data_.get());
        }

        /// Return recorded size metadata: elements for allocated storage, or
        /// the caller-supplied size for an adopted buffer.
        size_t size() {
            return size_ ;
        }

    private:
        std::unique_ptr<std::byte[]> data_;
        size_t size_;

};
