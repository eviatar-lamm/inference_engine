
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

    Tensor a({3,2});
    int j = 1;
    for (auto i = a.begin<float>(); i != a.end<float>(); ++i) *i = j++;
    Tensor b = a[Slice({0,2,2})];
    Tensor res = b.reshape({4});
    for (auto i = res.begin<float>(); i != res.end<float>(); ++i) std::cout << " " << *i;
    return 0;
}

