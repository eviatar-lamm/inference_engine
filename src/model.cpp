#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <iostream>
#include <sstream>
#include <json.hpp>

#include "tensor.hpp"
#include "safetensor.hpp"
#include "model.hpp"




InferenceModel::InferenceModel(const std::string path) : tokenizer_(path) {
    from_safetensor(path);
}

DType check_dtype() {
    return DType::F32;
}

int InferenceModel::from_safetensor(const std::string path) {

    SafeTensor loader(path + "/model.safetensors");
    for (auto item : loader.header.items()) {
        if (item.key() == "__metadata__") continue;
        Tensor tensor_vec = loader.get_tensor(item.key());
        tensor_map.try_emplace(
            item.key() ,
            tensor_vec
        );
        
    } 
    
    std::ifstream file(path + "/config.json");
    std::stringstream buffer;

    buffer << file.rdbuf();
    config_ = json::parse(buffer.str());
    N_DIM = config_.at("n_embd").get<int>();
    MAX_CTX = config_.at("n_ctx").get<int>();
    NORM_EPSILON = config_.at("layer_norm_epsilon").get<float>();
    NUM_HEADS = config_.at("n_head").get<int>();
    return 0;

}
void InferenceModel::list_items() {
    for (const auto& [key, val] : tensor_map) {
        std::cout << key << std::endl;
    }
}




// Returns tensor of the vectorized tokens, of shape (batch, dim)
Tensor InferenceModel::vectorize(const std::vector<int>& tokens) {
    Tensor t({tokens.size(), (size_t) N_DIM});
    Tensor& wte = tensor_map.at("wte.weight");
    Tensor& wpe = tensor_map.at("wpe.weight");

    int len = tokens.size() < MAX_CTX ? tokens.size() : MAX_CTX;

    for (size_t i = 0; i < len; ++i) {
        Tensor wte_i = wte({(size_t) tokens[i]});
        Tensor wpe_i = wpe({i});
        Tensor res = wte_i + wpe_i;
        t({i}) = res;
    }
    return t;
}



// Applies normalization on the last axis on 2D tensor (batch, dim)
Tensor InferenceModel::batch_layer_norm(Tensor& t, Tensor& gemma, Tensor& bias) {
    std::vector<size_t> index = t.shape;
    index.pop_back();
    int last_index = index.size() - 1;
    size_t len = index[last_index];
    index[last_index] = 0;
    Tensor res(t.shape);
    for (int i = 0; i < len; ++i) {
        Tensor current = t(index);
        float current_mean = Tensor::mean(current);
        float current_std = Tensor::std(current);
        Tensor scaled_gemma = gemma / std::sqrt(current_std - NORM_EPSILON);
        Tensor centered_x = current + -current_mean;
        
        Tensor shifted_res = scaled_gemma * centered_x + bias;
        res(index) = shifted_res;
        index[last_index]++;
    }
    return res;
}

int InferenceModel::predict_next(const std::vector<int>& tokens) {
    Tensor vectorized = vectorize(tokens);

    for (int i = 0; i < NUM_HEADS; ++i) {
        Tensor& ln_gemma = tensor_map.at("h." + std::to_string(i) + ".ln_1.weight");
        Tensor& ln_bias = tensor_map.at("h." + std::to_string(i) + ".ln_1.bias");
        Tensor normlized = batch_layer_norm(vectorized, ln_gemma, ln_bias);

        
    }   
    return tokenizer_.EOS;
}

std::string InferenceModel::predict(std::string query) {
    std::vector<int> tokenized_query = tokenizer_.encode(query);
    int next_token = -1;
    while (next_token != tokenizer_.EOS) {
        next_token = predict_next(tokenized_query);
        tokenized_query.push_back(next_token);
    }

    return tokenizer_.decode(tokenized_query);
}

Tensor InferenceModel::get_layer(const std::string name) {
    if (tensor_map.contains(name)) {
    return tensor_map.at("layer.weight");
    } else {
        return Tensor({});
    }
}




