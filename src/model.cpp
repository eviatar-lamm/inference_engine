//===- model.cpp - GPT-2 forward pass and generation ---------------------===//
///
/// \file
/// Implements checkpoint loading, decoder branches, and greedy generation.
///
//===----------------------------------------------------------------------===//

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <iostream>
#include <sstream>
#include <json.hpp>
#include <math.h>

#include "tensor.hpp"
#include "safetensor.hpp"
#include "model.hpp"




InferenceModel::InferenceModel(const std::string path) : tokenizer_(path) {
    from_safetensor(path);
}

/// Return the dtype used by the current inference kernels.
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
    // Cache dense tied output weights once rather than copying on each token.
    tensor_map.try_emplace("wte.weightT", tensor_map.at("wte.weight").T().copy());
    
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




// Copy through row views; assignment would only rebind temporary descriptors.
Tensor InferenceModel::vectorize(const std::vector<int>& tokens) {
    Tensor t({tokens.size(), (size_t) N_DIM});
    Tensor& wte = tensor_map.at("wte.weight");
    Tensor& wpe = tensor_map.at("wpe.weight");

    int len = tokens.size() < MAX_CTX ? tokens.size() : MAX_CTX;

    for (size_t i = 0; i < len; ++i) {
        Tensor wte_i = wte({(size_t) tokens[i]});
        Tensor wpe_i = wpe({i});
        Tensor res = wte_i + wpe_i;
        t({i}).copy_from(res);
    }
    return t;
}



// Tensor::std returns variance. Add epsilon before taking one square root.
Tensor InferenceModel::batch_layer_norm(const Tensor& t, Tensor& gemma, Tensor& bias) {
    Tensor res(t.shape);
    for (size_t i = 0; i < t.shape[0]; ++i) {
        Tensor row = t({i});
        float current_mean = Tensor::mean(row);
        float current_std = Tensor::std(row);
        Tensor res_row = (((row + -current_mean) / std::sqrt(current_std + NORM_EPSILON)) * gemma) + bias;
        res({i}).copy_from(res_row);
    }
    // std::cout << res({0});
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
    // Split concatenated Q/K/V features, then expose [heads, tokens, head_dim].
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

// Keep the diagonal visible so each position can attend to itself.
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



/// Normalize each dense F32 row in place using stable softmax.
/// Subtract the maximum before exponentiation and accumulate in double.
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

// Each head produces dense [tokens, tokens] scores for row-wise softmax,
// even when the original Q/K/V descriptors are strided views.
void casual_attention(
    Tensor& Q,
    Tensor& K,
    Tensor& V
) {
    Tensor kT = K.transpose({0,2,1}); // [heads, head_dim, tokens].
    for (size_t i = 0; i < Q.shape[0]; ++i) {
        int dim = V.shape[2];
        // std::cout << "DIM q: " << print_shape(query.shape) << " " << "DIM k: " << print_shape(kT.shape);
        Tensor qkT = Tensor::matmul(Q({i}), kT({i})) / std::sqrt(dim);
        // std::cout << qkT << "\n\n";
        apply_causel_mask(qkT);

        apply_softmax(qkT);
        // std::cout <<Tensor::matmul(qkT, V({i}))({0});
        // Write through Q instead of replacing its view descriptor.
        Q({i}).copy_from(Tensor::matmul(qkT, V({i}))); // Q now is (num heads, tokens, head dim)
    }
}
// Intermediate arithmetic allocates independent storage, leaving x unchanged.
Tensor gelu(Tensor& x) {
    Tensor res = (((x * x * x) * 0.044715) + x) * std::sqrt(2/M_PI);
    for (auto i = res.begin<float>(); i != res.end<float>(); ++i) *i = std::tanh(*i);
    return x * 0.5 * (res + 1);
}

Tensor InferenceModel::transformer_block(const Tensor& x, int layer_num) {
    const std::string LAYER_NUMBER = std::to_string(layer_num);
    Tensor& ln_gemma = tensor_map.at("h." + LAYER_NUMBER + ".ln_1.weight");
    Tensor& ln_bias = tensor_map.at("h." + LAYER_NUMBER + ".ln_1.bias");
    Tensor normlized = batch_layer_norm(x, ln_gemma, ln_bias);
    Tensor& attn = tensor_map.at("h." + LAYER_NUMBER + ".attn.c_attn.weight");
    Tensor& bias = tensor_map.at("h." + LAYER_NUMBER + ".attn.c_attn.bias");
    
    QKV qkv = project_qkv(normlized, attn, bias); // Now each in shape of (num heads, batch, ndim)
    casual_attention(qkv.Q, qkv.K, qkv.V); // Q now contains the applied attention, in the same shape as above

    // Restore token-major order before combining adjacent head features.
    Tensor Q = qkv.Q.transpose({1,0,2}); // (tokens, num heads, head dim)
    Q = Q.reshape({Q.shape[0], Q.shape[1] * Q.shape[2]}); // (tokens, ndim)

    Tensor& project_attn_weight = tensor_map.at("h." + LAYER_NUMBER + ".attn.c_proj.weight"); //(ndim, ndim)
    Tensor& project_attn_bias = tensor_map.at("h." + LAYER_NUMBER + ".attn.c_proj.bias"); // (ndim)
    Tensor projected = Tensor::matmul(Q, project_attn_weight); // (tokens, ndim)
    for (size_t i = 0; i < projected.shape[0]; ++i) projected({i}).add(project_attn_bias);

    return projected;
}



Tensor InferenceModel::mlp_block(const Tensor& x, int layer_num) {
    const std::string LAYER_NUMBER = std::to_string(layer_num);
    Tensor& ln_gemma2 = tensor_map.at("h." + LAYER_NUMBER + ".ln_2.weight");
    Tensor& ln_bias2 = tensor_map.at("h." + LAYER_NUMBER + ".ln_2.bias");
    Tensor normlized2 = batch_layer_norm(x, ln_gemma2, ln_bias2);

    Tensor& linear_weight = tensor_map.at("h." + LAYER_NUMBER + ".mlp.c_fc.weight"); // (ndim, 3072)
    Tensor& linear_bias = tensor_map.at("h." + LAYER_NUMBER + ".mlp.c_fc.bias"); //
    Tensor& linear_proj_weight = tensor_map.at("h." + LAYER_NUMBER + ".mlp.c_proj.weight");
    Tensor& linear_proj_bias = tensor_map.at("h." + LAYER_NUMBER + ".mlp.c_proj.bias");
    
    // Expand hidden width, activate, and project back; add biases through
    // views.
    Tensor first_linear = Tensor::matmul(normlized2, linear_weight);
    for (size_t i = 0; i < first_linear.shape[0]; ++i) first_linear({i}).add(linear_bias);
    first_linear = gelu(first_linear);
    Tensor linear_projected = Tensor::matmul(first_linear, linear_proj_weight);
    for (size_t i = 0; i < linear_projected.shape[0]; ++i) linear_projected({i}).add(linear_proj_bias);
    return linear_projected;
}

int InferenceModel::predict_next(const std::vector<int>& tokens) {
    Tensor X_0 = vectorize(tokens);

    for (int i = 0; i < NUM_LAYERS; ++i) {
        
        // GPT-2 applies pre-normalization and a residual after each branch.
        Tensor projected = transformer_block(X_0, i);
        Tensor X_1 = X_0 + projected; //First residual 

        Tensor mlp = mlp_block(X_1, i);
        // std::cout << print_shape(Tensor::argmax(projected({0}))) << " ";
        X_0 = X_1 + mlp; // Second residual connection
    }   
    Tensor& w = tensor_map.at("ln_f.weight");
    Tensor& b = tensor_map.at("ln_f.bias");
    Tensor final_norm = batch_layer_norm(X_0, w, b);
    size_t last_row = final_norm.shape[0] - 1;
    
    // Project only the final token: [1, width] becomes [1, vocabulary_size].
    Tensor logits = Tensor::matmul(final_norm({last_row}).reshape({1,final_norm.shape[1]}), tensor_map.at("wte.weightT"));

    int next_token = Tensor::argmax(logits({0}))[0];
 
    return next_token;
}

std::string InferenceModel::predict(std::string query) {
    std::vector<int> tokenized_query = tokenizer_.encode(query);
    int next_token = -1;
    // Recompute the full prefix on every step; generation stops on EOS.
    while (next_token != tokenizer_.EOS) {
        next_token = predict_next(tokenized_query);
        tokenized_query.push_back(next_token);
        // std::cout << tokenizer_.decode({next_token}) << " ";
        std::cout << tokenizer_.decode({next_token});
        fflush(stdout);
    }
    return tokenizer_.decode(tokenized_query);
}

// TODO: Look up the requested key; the current key is a placeholder.
Tensor InferenceModel::get_layer(const std::string name) {
    if (tensor_map.contains(name)) {
    return tensor_map.at("layer.weight");
    } else {
        return Tensor({});
    }
}




