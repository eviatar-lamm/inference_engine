//===- tensor.cpp - Tensor operations and F32 kernels --------------------===//
///
/// \file
/// Implements tensor ownership, views, reductions, and matrix multiplication.
///
//===----------------------------------------------------------------------===//



#include <iostream>
#include <unistd.h>

#include "tensor.hpp"
#include "storage.hpp"



Tensor::Tensor(std::vector<size_t> shape, DType dtype) : shape(shape) , offset(0){
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        shape = std::vector<size_t>();
        is_empty = true;
    } else {
    storage_ = std::make_shared<Storage>(count_elements(shape), dtype);
    this->dtype = dtype;
    strides = calulate_strides(shape);
    }
}

Tensor::Tensor(Tensor&& other) : Tensor(other.shape, std::move(other.storage_), other.dtype) {
    offset = other.offset;
    strides = other.strides;
    is_empty = other.is_empty;
    is_contigouse_ = other.is_contigouse();
}


Tensor Tensor::copy() const {
    Tensor other(shape, dtype);

    if (!is_empty){
        switch(other.dtype) {
            default:
                auto other_it = other.begin<float>();
                auto current = begin<float>();
                while (other_it != other.end<float>()) {
                    *other_it = *current;
                    ++current;
                    ++other_it;
                }
        }
    }
    return other;
}

// Copy metadata while retaining shared ownership of the allocation.
Tensor::Tensor(const Tensor& other) {
    shape = other.shape;
    strides = other.strides;
    storage_ = other.storage_;
    offset = other.offset;
    dtype = other.dtype;
    is_empty = other.is_empty;
    is_contigouse_ = other.is_contigouse_;
}

Tensor::Tensor(std::vector<size_t> shape, std::shared_ptr<Storage> storage, DType dtype) 
: shape(shape) , storage_(std::move(storage)), offset(0) {
    
    strides = calulate_strides(shape);
    dtype = dtype;
}


// A dense axis stride is the product of all extents to its right.
std::vector<size_t> calulate_strides(std::vector<size_t> shape) {
    std::vector<size_t> strides;

    
    for (int i = 1; i < shape.size(); ++i) {
        size_t stride_i = 1;

        for (int j = i; j < shape.size(); ++j) {
            stride_i *= shape[j];
        }
        strides.push_back(stride_i);
    }
    strides.push_back(1);  
    return strides;
}

size_t count_elements(std::vector<size_t> shape) {
    size_t total = 1;
    for (auto el : shape) total *= el;
    return total;
}


size_t Tensor::get_raw_index(std::vector<size_t> index, const Tensor& tensor){
    size_t raw_index = 0;
    if (index.size() > tensor.shape.size()) return raw_index;
    for (size_t i = 0; i < index.size(); ++i) if (index[i] >= tensor.shape[i]) return 0; else raw_index += tensor.strides[i] * index[i];
    return raw_index;
}



void Tensor::copy_from(const Tensor& other) {
    if (other.shape != shape) {
        std::cerr << "Cannot preform copy, shapes do not match";
        return;
    }
    if (other.dtype != dtype) {
        std::cerr << "Tensor dtype do not match";
        return;
    }
    // Raw pointers include view offsets; strided copies traverse both layouts.
    if (other.is_contigouse() && is_contigouse()) {
        switch (dtype) {
            default:
                float* i = get_raw<float>();
                const float* j  = other.get_raw<float>();
                for (int k = 0; k < size(); ++k) *i++ = *j++;
        }
    } else {
        switch (dtype) {
            default:
                auto i = begin<float>();
                auto j = other.begin<float>();
                while (i != end<float>() && j != other.end<float>()) {
                    *i = *j;
                    ++i;
                    ++j;
                }
        }
    }
}


Tensor& Tensor::operator=(const Tensor& other) {
    shape = other.shape;
    strides = other.strides;
    storage_ = other.storage_;
    offset = other.offset;
    dtype = other.dtype;
    is_empty = other.is_empty;
    is_contigouse_ = other.is_contigouse_;
    return *this;
}

Tensor& Tensor::operator=(Tensor&& other) {
    shape = other.shape;
    strides = other.strides;
    storage_ = std::move(other.storage_);
    offset = other.offset;
    dtype = other.dtype;
    is_empty = other.is_empty;
    is_contigouse_ = other.is_contigouse_;
    return *this;
}

// Fix leading coordinates while retaining the remaining parent strides.
Tensor Tensor::operator()(std::vector<size_t> index) const{
    // Checking index dims
    for (int i = 0; i <index.size(); ++i) if (index[i] >= shape[i]) return Tensor({});
    if (index.size() > shape.size()) return Tensor({});
    
    for (int i = 0; i < index.size(); ++i) if (index[i] < 0) index[i] = shape[i] - index[i]; 

    // Represent a fully indexed element as a one-element view.
    std::vector<size_t> new_shape;
    std::vector<size_t> new_strides;
    if (index.size() == shape.size()) {
        new_shape.push_back(1);
        new_strides.push_back(1);
    }
    else {
        for (size_t i = index.size(); i < shape.size(); ++i) {
            new_shape.push_back(shape[i]);
            new_strides.push_back(strides[i]);
        }
    }

    Tensor new_tensor(new_shape, storage_);
    new_tensor.offset += Tensor::get_raw_index(index, *this) + offset;
    new_tensor.strides = new_strides;
    new_tensor.is_contigouse_ = is_contigouse();
    return new_tensor;
}




// Returns the number of element in a tensor
size_t Tensor::size() const {
    return count_elements(shape);
}


// Preserve dense storage and offset; materialize strided inputs before
// reshaping.
Tensor Tensor::reshape(std::vector<size_t> new_shape)  {
    if (count_elements(new_shape) != count_elements(shape)) {
        std::cerr << "Cannot reshape, new shape: " << print_shape(new_shape) << "does not have the same number of elements as the old: " << print_shape(shape) << "\n";
        return *this;
    }
    if (is_empty) {
        std::cerr << "Cannot reshape empty tensor" << std::endl;
        return *this;
    }

    if (is_contigouse()) {
        Tensor res(new_shape, storage_);
        res.offset = offset;
        return res;
    } else {
        Tensor res = this->copy();
        res.shape = new_shape;
        res.strides = calulate_strides(new_shape);
        return res;
    }
}

float Tensor::sum() {
    float sum = 0;
    switch(dtype) {
        default:
            for (auto i = begin<float>(); i != end<float>(); ++i) sum += *i;
    }
    return sum;
}

/// Print a rank-two tensor, using logical coordinates to determine row breaks.
std::ostream& print_tensor(std::ostream& os, Tensor& t) {
    os << "[";
    for (auto i = t.begin<float>(); i != t.end<float>(); ++i) {
        if (i.index_[1] == 0) os << "[";
        os << *i << ", ";
        if (i.index_[1] + 1 == t.shape[1] && i.index_[0] + 1 == t.shape[0]) os << "\b\b]]\n";
        else if(i.index_[1] + 1 == t.shape[1]) os << "\b\b]\n";
    }
    os << "\b";
    return os;
}

// Permute descriptor metadata without moving elements in the buffer.
Tensor Tensor::transpose(std::vector<size_t> dims) const {
    Tensor res({});
    res = *this;
    
    std::vector<size_t> new_strides = strides;
    std::vector<size_t> new_shape = shape;

    for (auto i = 0; i < dims.size(); ++i) {
        new_shape[i] = shape[dims[i]];
        new_strides[i] = strides[dims[i]];
    }
    res.strides = new_strides;
    res.shape = new_shape;

    if (new_strides == calulate_strides(new_shape)) res.is_contigouse_ = true;
    else res.is_contigouse_ = false;
    return res;
}

std::ostream& operator<<(std::ostream& os, Tensor& tensor) {
    
    return print_tensor(os ,tensor);
}


std::ostream& operator<<(std::ostream& os, Tensor&& tensor) {
    
    return print_tensor(os ,tensor);
}

// Reshapes Tensor to desired shape. In case of invalid shape return itself 
// This is strides aware implementation
// Tensor Tensor::reshape(std::vector<size_t> new_shape) {
//     if (count_elements(new_shape) != count_elements(shape)) {
//         std::cerr << "Cannot reshape, new shape: " << print_shape(new_shape) << "does not have the same number of elements as the old: " << print_shape(shape) << "\n";
//         return *this;
//     }
//     bool is_reshapble_contigues = true;
//     std::vector<int> scalars;
//     std::vector<size_t> basic_strides = calulate_strides(shape);
//     std::vector<size_t> new_strides = calulate_strides(new_shape);

//     // Calculating the strides scalars, for non contigues tensors
//     for (int i = 0; i < strides.size(); ++i) {
//         int scalar = strides[i]/basic_strides[i];
//         if (scalar != 1 && i != strides.size() - 1) is_reshapble_contigues = false;
//         scalars.push_back(scalar);
//     }
    
//     if (is)
//     int i = new_strides.size() - 1;
//     for (int j = scalars.size() - 1; j >= 0; --j) {
//         for (int k = i--; k >= 0; --k) new_strides[k] *= scalars[j];
//     }
//     Tensor res(new_shape, storage_);
//     res.strides = new_strides;
//     res.offset = offset;
//     res.is_contigouse_ = is_contigouse();
//     return res;



void Tensor::add(Tensor& other) {
    if (size() != other.size()) {   
        throw std::invalid_argument("Tensor sizes do not match: " + print_shape(shape) + "with " + print_shape(other.shape));
    }
    switch(dtype) {
        case(DType::F32): {
            auto i = this->begin<float>();
            auto other_i = other.begin<float>();

            while (i != this->end<float>()) {
                // std::cout << &operator()({1,1,4}).item<float>() << " " << &*i << std::endl;
                *i += *other_i;
                ++i;
                ++other_i;
            }
            break;
            }
        default:
    }
}

std::vector<size_t> Tensor::argmax(const Tensor& tensor) {
    std::vector<size_t> max_idx(tensor.shape.size());
    
    switch (tensor.dtype)
    {
    default:
        float max = -std::numeric_limits<float>::infinity();
        for (auto i = tensor.begin<float>(); i != tensor.end<float>(); ++i) {
            if (*i > max) {
                max = *i;
                max_idx = i.index_;
            }
        }
        return max_idx;
    }
    
}

Tensor Tensor::operator+(const Tensor& other) const {
    if (size() != other.size()) {   
        throw std::invalid_argument("Tensor sizes do not match: " + print_shape(shape) + "with " + print_shape(other.shape));
    }

    Tensor result(shape);
    switch(dtype) {
        case(DType::F32): {
            auto i = this->begin<float>();
            auto res_i = result.begin<float>();
            auto other_i = other.begin<float>();

            while (i != this->end<float>()) {
                // std::cout << &operator()({1,1,4}).item<float>() << " " << &*i << std::endl;
                *res_i = *i + *other_i;
                ++res_i;
                ++i;
                ++other_i;
            }
            break;
            }
        default:
            return Tensor(shape);
    }
    return result;
    
    }

// Tensor + scalar
Tensor Tensor::operator+(float other) {
    Tensor result(shape);

    switch(dtype) {
        case(DType::F32):{
            auto i = this->begin<float>();
            auto res_i = result.begin<float>();

            while (i != this->end<float>()) {
                *res_i = *i + other;
                ++res_i;
                ++i;
                // std::cout << print_shape(i.index_);
            }
            break;}
        default:
            return Tensor(shape);
    }

    return result;
}

// Tensor * scalar

Tensor Tensor::operator*(float other) {
    Tensor result(shape);
    switch(dtype) {
        case(DType::F32):{
            auto i = this->begin<float>();
            auto res_i = result.begin<float>();

            while (i != this->end<float>()) {
                *res_i = *i * other;
                ++res_i;
                ++i;
            }
            break;}
        default:
            return Tensor(shape);
    }

    return result;
}

Tensor Tensor::operator/(float other) {
    Tensor result(shape);
    switch(dtype) {
        case(DType::F32):{
            auto i = this->begin<float>();
            auto res_i = result.begin<float>();

            while (i != this->end<float>()) {
                *res_i = *i / other;
                ++res_i;
                ++i;
            }
            break;}
        default:
            return *this;
    }

    return result;
}





// Tensor * Tensor (element-wise)

Tensor Tensor::operator*(const Tensor& other) const{
    if (size() != other.size()) {
        throw std::invalid_argument("Tensor sizes do not match: " + print_shape(shape) + "with " + print_shape(other.shape));
    }

    Tensor result(shape);
    switch(dtype) {
        case(DType::F32):{
            auto i = this->begin<float>();
            auto res_i = result.begin<float>();
            auto other_i = other.begin<float>();

            while (i != this->end<float>()) {
                *res_i = *i * *other_i;

                ++res_i;
                ++i;
                ++other_i;
            } break;
        }
        default:
            return Tensor(shape);
            
    }

    return result;
}


bool Tensor::is_contigouse() const{
    return is_contigouse_;
}


std::variant<float,int> Tensor::max() {
    if (is_contigouse()) {
        switch(dtype) {
            default:
            float* raw = get_raw<float>();
            float max = -std::numeric_limits<float>::infinity();
            for (int i =0; i < size(); ++i) if (*(raw + i) > max) max = *(raw + i);
            return max;
        }
    } else {
        switch (dtype)
        {

        default:
            float max = -std::numeric_limits<float>::infinity();
            for (auto i = begin<float>(); i != end<float>(); ++i) if (*i > max) max = *i;
            return max;
        }
    } 
}

Tensor Tensor::T() const {
    std::vector<size_t> new_shape;
    for (int i = shape.size() - 1; i >= 0; --i) new_shape.push_back(i);    
    return transpose(new_shape);
}

// Use direct access for dense inputs and logical iteration for views.
float Tensor::mean(Tensor& t) {
    float res = 0;
    if (t.is_contigouse()) {
        switch (t.dtype) {
            default:
                float* data = t.get_raw<float>();
                for (int i = 0; i < t.size(); ++i) res += data[i];
            }
    } else {
        switch (t.dtype) {
            default:
                for (auto i = t.begin<float>(); i != t.end<float>(); ++i) res += *i;
        }
    }
    return res / t.size();
}

// Divide squared deviations by N, not N-1. The result is variance.
float Tensor::std(Tensor& t) {
    float res = 0;
    float mean = Tensor::mean(t);
    if (t.is_contigouse()) {
        switch (t.dtype) {
            default:
                float* data = t.get_raw<float>();
                for (int i = 0; i < t.size(); ++i) res += std::pow(data[i] - mean, 2);
            }
    } else {
        switch (t.dtype) {
            default:
                for (auto i = t.begin<float>(); i != t.end<float>(); ++i) res += std::pow(*i - mean, 2);
        }
    }
    return res / t.size();
}

Tensor::~Tensor() {
    // std::cerr << "Destroying tensor: " << this
    //           << " | Storage: " << storage_.get()
    //           << " | Owners: " << storage_.use_count()
    //           << std::endl;
}


/// Multiply dense F32 matrices using row and column tiles.
/// Accumulate products into a fresh, zero-initialized output allocation.
Tensor contigues_matmul_f32(const Tensor& t1, const Tensor& t2) {
    auto t1_shape = t1.shape;
    auto t2_shape = t2.shape;

    size_t N = t1_shape[0];
    size_t M = t2_shape[1];
    size_t K = t2_shape[0];
    // std::cout << print_shape(t1.shape) << " " << print_shape(t2.shape) << std::endl;
    Tensor res({N, M});
    const float* a = t1.get_raw<float>();
    const float* b = t2.get_raw<float>();
    float* c = res.get_raw<float>();
    const size_t ROW_BLOCK = 4;
    const size_t COL_BLOCK = 128;

    for (size_t row_block_index = 0; row_block_index < N; row_block_index += ROW_BLOCK) {
        for (size_t col_block_index = 0; col_block_index < M; col_block_index += COL_BLOCK) {
            const size_t row_limit = std::min(N, row_block_index + ROW_BLOCK);
            const size_t width = std::min(COL_BLOCK, M - col_block_index);

            for (size_t k = 0; k < K; ++k) {
                // Reuse one contiguous B segment across several output rows.
                const float* b_row = b + k* M + col_block_index;
                // std::cout << "b: " << k* M + col_block_index << " ";

                for (size_t i = row_block_index; i < row_limit; ++i) {
                    float* c_row = c + i*M + col_block_index;
                    const float av = a[i * K + k];

                    for (size_t j = 0; j < width; ++j) {
                        c_row[j] += av * b_row[j];
                        // std::cout << "i: " << av << ",j: " << b_row[j] << std::endl;
                    }
                }
            }   
        }
    }
    
    return res;
}

/// Select dense multiplication or stride-aware row/column dot products.
Tensor matmul_f32(const Tensor& t1, const Tensor& t2) {
    if (t1.is_contigouse() && t2.is_contigouse()) return contigues_matmul_f32(t1,t2);

    auto t1_shape = t1.shape;
    auto t2_shape = t2.shape;
    // A transposed view exposes each original column as a logical row.
    Tensor t2T = t2.T();
    size_t N = t1_shape[0];
    size_t M = t2_shape[1];
    size_t K = t2_shape[0];
    // std::cout << print_shape(t1.shape) << " " << print_shape(t2.shape) << std::endl;
    Tensor res({N, M});
    float* res_iter = res.get_raw<float>();
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < M; ++j) {
            *res_iter++ = (t1({i}) * t2T({j})).sum();
        }
    }
    return res;
    
    
}

Tensor Tensor::matmul(const Tensor& t1, const Tensor& t2) {
    if (t1.shape[1] != t2.shape[0]) {
        std::cerr << "Tensor shape does not match: " << print_shape(t1.shape) << " with " << print_shape(t2.shape) << std::endl;
        return Tensor({});
    }
    if (t1.dtype != t2.dtype) {
        std::cerr << "Tensors must be with compatible dtype" << std::endl;
        return Tensor({});
    }

    switch(t1.dtype) {
        default:
            return matmul_f32(t1,t2);
    }
 
}


