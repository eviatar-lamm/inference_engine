#pragma once

#include <iostream>
#include <memory>
#include <cmath>

#include "utils.hpp"
#include "storage.hpp"





template <typename T>
class TensorIterator;

class Tensor {
    public:
        std::vector<size_t> strides;
        std::vector<size_t> shape;
        DType dtype = DType::F32;
        size_t offset = 0;
        bool is_contigouse_ = true;
        bool is_empty = false;
        Tensor(std::vector<size_t> shape, std::shared_ptr<Storage>, DType dtype = DType::F32);
        Tensor(std::vector<size_t> shape, DType dtype = DType::F32);
        Tensor(const Tensor&);
        Tensor(Tensor&&);
        static Tensor clone(const Tensor &);
        ~Tensor();
        Tensor reshape(std::vector<size_t>);
        Tensor transpose(std::vector<size_t>) const;
        Tensor T() const ;
        template <typename T>
        T& item() {
            return *get_raw<T>();
        }

        template <typename T>
        const T* get_raw()  const{
            return std::as_const(*storage_).get_raw<T>() + offset;
        }

        template <typename T>
        T* get_raw() {
            return storage_.get()->get_raw<T>() + offset;
        }

        template <typename T>
        TensorIterator<T> begin() {
            return TensorIterator<T>(*this, std::vector<size_t>(shape.size()));
        }
        template <typename T>
        TensorIterator<T> begin() const {
            return TensorIterator<T>(*this, std::vector<size_t>(shape.size()));
        }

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
        void copy_from(const Tensor&);
        friend std::ostream& operator<<(std::ostream& os, Tensor& tensor);
        friend std::ostream& operator<<(std::ostream& os, Tensor&& tensor);
        Tensor copy() const;
        Tensor operator+(Tensor& other);
        Tensor operator+(int other);
        Tensor operator*(float);
        Tensor operator/(float);
        Tensor operator*(const Tensor& other) const;
        Tensor operator()(std::vector<size_t>) const;
        Tensor& operator=(const Tensor& );
        Tensor& operator=(Tensor&& );
        float sum();
        void add(Tensor&);

        size_t size() const;
        template <typename... Args>
            requires (std::same_as<Args, Slice> && ...)
        Tensor operator[](Args ... args);
        bool is_contigouse() const;
        static size_t get_raw_index(std::vector<size_t> index, const Tensor&);
        static float mean(Tensor&);
        static float std(Tensor&);
        static Tensor matmul(const Tensor&, const Tensor&);
        static Tensor from_tensor(Tensor&&);
        std::variant<float, int> max();


    private:
        std::shared_ptr<Storage> storage_;
        std::vector<size_t> index_ = std::vector<size_t>(shape.size());

};



std::vector<size_t> calulate_strides(std::vector<size_t> shape);


template <typename T>
class TensorIterator {
    public:
    TensorIterator(Tensor tensor, std::vector<size_t> position) : tensor_(tensor), index_(position) {}
    bool is_scalar = false;
    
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
        bool operator==(const TensorIterator& other) {
            return (index_ == other.index_) && (is_scalar == other.is_scalar);
        }

        bool operator!=(const TensorIterator& other) {
            return !(*this == other);
        }

        T& operator*() {
            return *(tensor_.get_raw<T>() + Tensor::get_raw_index(index_, tensor_));
        }
        const T& operator*() const {
            return *(tensor_.get_raw<T>() + Tensor::get_raw_index(index_, tensor_));
        }

        std::vector<size_t> index_;
    private:
        Tensor tensor_;
};

// Slice operator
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
