//===- storage.cpp - Tensor buffer allocation ----------------------------===//
///
/// \file
/// Implements owned buffer adoption and zero-initialized allocation.
///
//===----------------------------------------------------------------------===//


#include "storage.hpp"


// Adopt the buffer without copying or changing the supplied size metadata.
Storage::Storage(std::unique_ptr<std::byte[]> data, size_t size, DType dtype) : 
    data_(std::move(data)) , size_(size), dtype(dtype) {

}

// Value-initialization supplies the zeros expected by accumulating kernels.
Storage::Storage(size_t size, DType dtype) : 
    size_(size), dtype(dtype) , data_(std::make_unique<std::byte[]>(size * dtype_size(dtype))) {
}

