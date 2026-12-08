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

Tensor::Tensor(Tensor& other) : Tensor(other.shape, other.dtype){
    if (!is_empty){
        switch(other.dtype) {
            default:
                auto other_it = other.begin<float>();
                auto current = begin<float>();
                while (other_it != other.end<float>()) {
                    *current = *other_it;
                    ++current;
                    ++other_it;
                }
        }
    }
}

Tensor::Tensor(std::vector<size_t> shape, std::shared_ptr<Storage> storage) 
: shape(shape) , storage_(std::move(storage)), offset(0) {
    
    strides = calulate_strides(shape);
    dtype = storage_.get()->dtype;
}


//calculate strides by given shape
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


size_t Tensor::get_raw_index(std::vector<size_t> index, Tensor& tensor) {
    size_t raw_index = 0;
    if (index.size() > tensor.shape.size()) return raw_index;
    for (size_t i = 0; i < index.size(); ++i) if (index[i] >= tensor.shape[i]) return 0; else raw_index += tensor.strides[i] * index[i];
    return raw_index + tensor.offset;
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


// Returns tensor at given index numpy like
Tensor Tensor::operator()(std::vector<size_t> index) {
    // Checking index dims
    for (int i = 0; i <index.size(); ++i) if (index[i] >= shape[i]) return Tensor({});
    if (index.size() > shape.size()) return Tensor({});
    
    // Calculating new Tensor shape
    std::vector<size_t> new_shape;
    if (index.size() == shape.size()) new_shape.push_back(1);
    else for (size_t i = index.size(); i < shape.size(); ++i) new_shape.push_back(shape[i]);

    Tensor new_tensor(new_shape, storage_);
    new_tensor.offset += Tensor::get_raw_index(index, *this);
    return new_tensor;
}




// Returns the number of element in a tensor
size_t Tensor::size() {
    return count_elements(shape);
}


//Reshapes Tensor to desired shape
Tensor Tensor::reshape(std::vector<size_t> new_shape) {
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
        Tensor res(*this);
        res.shape = new_shape;
        res.strides = calulate_strides(new_shape);
        return res;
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
}




Tensor Tensor::operator+(Tensor& other) {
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
Tensor Tensor::operator+(int other) {
    Tensor result(shape);

    switch(dtype) {
        case(DType::F32):{
            auto i = this->begin<float>();
            auto res_i = result.begin<float>();

            while (i != this->end<float>()) {
                *res_i = *i + other;
                ++res_i;
                ++i;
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
            return Tensor(shape);
    }

    return result;
}





// Tensor * Tensor (element-wise)

Tensor Tensor::operator*(Tensor& other) {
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


bool Tensor::is_contigouse() {
    return is_contigouse_;
}

// Calculated Tensor's mean, along all axies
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
                return res / t.size();
            }
        }
    return res / t.size();
}

// Calculated Tensor's mean, along all axies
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



