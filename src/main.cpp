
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

    // InferenceModel model(MODEL_PATH);

    // model.list_items();
    
    // model.predict("Hello, How are you? What is the capital of france?");
    auto source = Tensor({3, 4});
    auto view = source[Slice{1, 3}, Slice{1, 4, 2}];
    Tensor target({1});
    target = view;
    target({0,0}).item<float>() = 1;
    std::cout << view({0,0}).get_raw<float>() << " " << &source({1,1}).item<float>() << " " << view.offset;
    return 0;
}

