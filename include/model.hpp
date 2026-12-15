#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <iostream>
#include <json.hpp>
#include <unordered_map>

#include "tokenizer.hpp"
#include "safetensor.hpp"





using json = nlohmann::json;


struct QKV {
    Tensor Q;
    Tensor K;
    Tensor V;
};

// Applies casual mask - Tensor must be contigues
void apply_causel_mask(Tensor& tensor) ;
void casual_attention(
    Tensor& Q,
    Tensor& K,
    Tensor& V
);
class InferenceModel {

    public:
        InferenceModel(const std::string path);
        int from_safetensor(const std::string path);
        std::unordered_map<std::string, Tensor> tensor_map;
        std::string name;
        Tensor get_layer(const std::string name);
        void list_items();   
        std::string predict(std::string);
        int predict_next(const std::vector<int>&);
        Tensor batch_layer_norm(const Tensor&, Tensor&, Tensor&);

        QKV project_qkv(Tensor&, Tensor&, Tensor&);
    private:
        friend struct ModelNumericsAccess;
        Tokenizer tokenizer_;
        Tensor vectorize(const std::vector<int>&);
        json config_;
        int N_DIM;
        int MAX_CTX;
        int NUM_HEADS;
        float NORM_EPSILON;
        int NUM_LAYERS;
};
