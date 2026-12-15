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
        tensor_map.try_emplace(
            item.key() ,
            std::move(loader.get_tensor(item.key()))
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
    NUM_LAYERS = config_.at("n_layer").get<int>();
    return 0;

}
void InferenceModel::list_items() {
    for (const auto& [key, val] : tensor_map) {
        std::cout << key << ", " << print_shape(val.shape) << std::endl;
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
Tensor InferenceModel::batch_layer_norm(const Tensor& t, Tensor& gemma, Tensor& bias) {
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

// Projects and adds bias to normlized tokens
// normilized shape: (batch, ndim)
// atth shape: (ndim, 3*ndim)
// bias shape: (3*ndim)
QKV InferenceModel::project_qkv(Tensor& normilized, Tensor& attn, Tensor& bias) {
    Tensor projected = Tensor::matmul(normilized, attn);

    for (size_t i = 0; i < normilized.shape[0]; ++i) {
        projected({i}).add(bias);
    }

    size_t head_dim = N_DIM / NUM_HEADS;
    // std::cout << "head_dim: " << head_dim;
    size_t batch_size = normilized.shape[0];
    // Slicing (batch, Q + K + v) to (3, batch, ndim), then to (num heads, batch, head dim)
    QKV qkv = {
        projected[Slice({}), Slice({0,N_DIM})]
        .reshape({batch_size, (size_t) NUM_HEADS, head_dim}) // Reshaping to (batch, num heads, head dim)
        .transpose({1,0,2}), // transposing to (num heads, tokens, head dim)

        projected[Slice({}), Slice({N_DIM, 2*N_DIM})]
        .reshape({batch_size, (size_t) NUM_HEADS, head_dim})
        .transpose({1,0,2}),


        projected[Slice({}), Slice({2*N_DIM, 3*N_DIM})]
        .reshape({batch_size, (size_t) NUM_HEADS, head_dim})
        .transpose({1,0,2})
    };
    return qkv;
}

// Applies casual mask - Tensor must be contigues
void apply_causel_mask(Tensor& tensor) {
    switch (tensor.dtype) {
        default:
            for (size_t i = 0; i < tensor.shape[0]; ++i) {
                Tensor row = tensor({i});
                int counter = 0;
                for (auto j = row.begin<float>(); j != row.end<float>(); ++j) {
                    if (counter++ > i)
                        *j = -std::numeric_limits<float>::infinity();
                }
            }
    }  
}



// Applies soft max at the last dim
void apply_softmax(Tensor& tensor) {
    switch(tensor.dtype) {
        default:
        for (size_t i = 0; i < tensor.shape[0]; ++i) {
            Tensor row = tensor({i});
            float max = std::get<float>(row.max());
            float* raw = row.get_raw<float>();
            double sum = 0;
            for (int i = 0; i < row.shape[0]; ++i) sum += std::exp(*(raw + i) - max);
            for (int i = 0; i < row.shape[0]; ++i)  *(raw + i) = (std::exp(*(raw + i) - max))/sum;
        }
    }
    
}

// Applis attention for given QKV, stores the result in Q to avoid new allocation
// Q, K and V must me of shape (num heads, tokens, head dim)
void casual_attention(
    Tensor& Q,
    Tensor& K,
    Tensor& V
) {
    Tensor kT = K.transpose({0,2,1}); // k swaped axes
    for (size_t i = 0; i < Q.shape[0]; ++i) {
        int dim = V.shape[2];
        // std::cout << "DIM q: " << print_shape(query.shape) << " " << "DIM k: " << print_shape(kT.shape);
        Tensor qkT = Tensor::matmul(Q({i}), kT({i})) / std::sqrt(dim);
        // std::cout << qkT << "\n\n";
        apply_causel_mask(qkT);

        apply_softmax(qkT);
        // std::cout <<Tensor::matmul(qkT, V({i}))({0});
        // Reusing Q to avoid allocating new tensor
        Q({i}).copy_from(Tensor::matmul(qkT, V({i}))); // Q now is (num heads, tokens, head dim)
    }
}

int InferenceModel::predict_next(const std::vector<int>& tokens) {
    const Tensor X_0 = vectorize(tokens);

    for (int i = 0; i < 1; ++i) {
        Tensor& ln_gemma = tensor_map.at("h." + std::to_string(i) + ".ln_1.weight");
        Tensor& ln_bias = tensor_map.at("h." + std::to_string(i) + ".ln_1.bias");
        Tensor normlized = batch_layer_norm(X_0, ln_gemma, ln_bias);
        Tensor& attn = tensor_map.at("h." + std::to_string(i) + ".attn.c_attn.weight");
        Tensor& bias = tensor_map.at("h." + std::to_string(i) + ".attn.c_attn.bias");
        
        QKV qkv = project_qkv(normlized, attn, bias); // Now each in shape of (num heads, batch, ndim)
        casual_attention(qkv.Q, qkv.K, qkv.V); // Q now contains the applied attention, in the same shape as above

        Tensor Q = qkv.Q.transpose({1,0,2}); // (tokens, num heads, head dim)
        Q = Q.reshape({Q.shape[0], Q.shape[1] * Q.shape[2]}); // (tokens, ndim)

        Tensor& project_attn_weight = tensor_map.at("h." + std::to_string(i) + ".attn.c_proj.weight"); //(ndim, ndim)
        Tensor& project_attn_bias = tensor_map.at("h." + std::to_string(i) + ".attn.c_proj.bias"); // (ndim)
        Tensor projected = Tensor::matmul(Q, project_attn_weight) + project_attn_bias; 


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




