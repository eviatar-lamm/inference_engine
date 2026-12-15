
#include <iostream>
#include <fstream>
#include <vector>
#include <string>

#include "safetensor.hpp"
#include "model.hpp"

#include "tokenizer.hpp"

using std::vector;
using std::cout;
using std::endl;
using std::ifstream;
using std::string;


void print_vector(std::vector<int> v) {
    for (auto e : v) {
        std::cout << e << " ";
    }
    std::cout << std::endl;
}



void print_vector(std::vector<size_t> v) {
    for (auto e : v) {
        std::cout << e << " ";
    }
    std::cout << std::endl;
}

template <typename T>
void print_arr(T* arr, int size) {
    for (int i = 0; i < size; ++i) std::cout << *arr++ << " ";
    std::cout << std::endl;
}

void print_tensor(Tensor& t) {
    for (auto i = t.begin<float>(); i != t.end<float>(); ++i) std::cout << *i << " ";
    std::cout << std::endl;
}


int main () {
    const std::string MODEL_PATH = "./models/gpt2/";
    const std::string TOKENSIZER_PATH = "./models/gpt2/";

    InferenceModel model(MODEL_PATH);
    SafeTensor loader(MODEL_PATH + "model.safetensors");
    // model.list_items();
    
    // model.predict("Hello, How are you? What is the capital of france?");
    

    Tensor x({10,768});
    x = x  + (-1);

    Tensor attn = loader.get_tensor("h.0.attn.c_attn.weight");
    Tensor bias = loader.get_tensor("h.0.attn.c_attn.bias");
    QKV qkv = model.project_qkv(x, attn, bias);


    casual_attention(qkv.Q, qkv.K, qkv.V);
    // std::cout << Tensor::matmul(Q, K);
    // std::cout << print_shape(t2.shape);
    // Tensor scores = Tensor::matmul(qkv.Q({0}), qkv.K.transpose({0,2,1})({0})) / std::sqrt(64);
    
    // std::cout << Tensor::matmul(scores, qkv.V({0}));
    std::cout << qkv.Q({2,0});

    
    return 0;
}

