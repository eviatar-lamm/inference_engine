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


/// Load local GPT-2 assets and run the example greedy generation prompt.
int main () {
    const std::string MODEL_PATH = "./models/gpt2/";
    const std::string TOKENSIZER_PATH = "./models/gpt2/";

    InferenceModel model(MODEL_PATH);

    model.predict("Say hello, nothing more.");
    
    return 0;
}

