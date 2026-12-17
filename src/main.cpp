//===- main.cpp - Example inference executable ---------------------------===//
///
/// \file
/// Runs greedy GPT-2 generation using assets in models/gpt2.
///
//===----------------------------------------------------------------------===//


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


/// Print token IDs for interactive debugging.
void print_vector(std::vector<int> v) {
    for (auto e : v) {
        std::cout << e << " ";
    }
    std::cout << std::endl;
}



/// Print tensor coordinates or extents for interactive debugging.
void print_vector(std::vector<size_t> v) {
    for (auto e : v) {
        std::cout << e << " ";
    }
    std::cout << std::endl;
}

/// Print the given number of elements from a contiguous sequence.
template <typename T>
void print_arr(T* arr, int size) {
    for (int i = 0; i < size; ++i) std::cout << *arr++ << " ";
    std::cout << std::endl;
}

/// Print logical F32 values from a nonempty tensor or strided view.
void print_tensor(Tensor& t) {
    for (auto i = t.begin<float>(); i != t.end<float>(); ++i) std::cout << *i << " ";
    std::cout << std::endl;
}



/// Load local GPT-2 assets and run the example greedy generation prompt.
int main () {
    const std::string MODEL_PATH = "./models/gpt2/";
    const std::string TOKENSIZER_PATH = "./models/gpt2/";

    InferenceModel model(MODEL_PATH);
    // SafeTensor loader(MODEL_PATH + "model.safetensors");
    // Tokenizer t(TOKENSIZER_PATH);
    // model.list_items();
    model.predict("Say hello, nothing more.");

    // std::cout << t.decode({648,649});
    
    return 0;
}

