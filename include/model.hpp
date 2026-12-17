//===- model.hpp - GPT-2 inference interfaces ----------------------------===//
///
/// \file
/// Declares checkpoint-backed GPT-2 inference and attention helpers.
///
//===----------------------------------------------------------------------===//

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


/// Projected attention views, each laid out as [heads, tokens, head_dim].
struct QKV {
    Tensor Q;
    Tensor K;
    Tensor V;
};

/// Replace strictly future entries of a square F32 score matrix with -infinity.
/// The diagonal remains visible to causal self-attention.
void apply_causel_mask(Tensor& tensor) ;
/// Apply scaled causal self-attention and store the result in Q.
///
/// Q, K, and V have matching [heads, tokens, head_dim] layouts. K and V remain
/// unchanged; Q retains its storage and layout. Dropout is not applied.
/// \param [in,out] Q Queries on entry, attended values on return.
/// \param K Keys used to compute attention scores.
/// \param V Values combined using the normalized causal scores.
void casual_attention(
    Tensor& Q,
    Tensor& K,
    Tensor& V
);

/// Return the tanh approximation to GELU without changing the input.
/// Computes 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))) elementwise.
Tensor gelu(Tensor& x);
/// Load GPT-2 assets and run a greedy, full-prefix decoder on F32 tensors.
///
/// Checkpoint keys follow the GPT-2 safetensors layout. Attention and MLP
/// branches exclude residual additions, which are applied by predict_next().
/// Generation recomputes all token positions on each step; no KV cache is used.
class InferenceModel {

    public:
        /// Load config, tokenizer files, and model.safetensors from a
        /// directory.
        InferenceModel(const std::string path);
        /// Populate named weights, cache transposed embeddings, and read
        /// config.
        /// Returns zero after completing the load.
        int from_safetensor(const std::string path);
        /// Named checkpoint tensors plus the dense cached "wte.weightT" tensor.
        std::unordered_map<std::string, Tensor> tensor_map;
        /// Model label available to callers.
        std::string name;
        /// Legacy accessor; currently looks up "layer.weight" after a name
        /// check.
        Tensor get_layer(const std::string name);
        /// Print checkpoint keys and tensor shapes to standard output.
        void list_items();   
        /// Greedily append tokens until EOS, printing generated text as it
        /// arrives.
        /// Returns decoded prompt and completion, including the EOS token.
        std::string predict(std::string);
        /// Return the highest-logit token for a nonempty prefix within MAX_CTX.
        /// Uses tied token embeddings for the final vocabulary projection.
        int predict_next(const std::vector<int>&);
        /// Normalize each row of [tokens, width] and apply per-feature
        /// scale/bias.
        /// Computes gamma*(x-mean)/sqrt(population_variance+epsilon)+bias.
        Tensor batch_layer_norm(const Tensor&, Tensor&, Tensor&);

        /// Apply [width, 3*width] weights and bias, then split into head views.
        /// Input is [tokens, width]; width must be divisible by the head count.
        QKV project_qkv(Tensor&, Tensor&, Tensor&);
    private:
        /// Return the pre-normalized attention branch, before residual
        /// addition.
        Tensor transformer_block(const Tensor& x, int);
        /// Return the pre-normalized GELU MLP branch, before residual addition.
        Tensor mlp_block(const Tensor&, int);
        /// Allow numerical tests to call private stages without widening the
        /// API.
        friend struct ModelNumericsAccess;
        Tokenizer tokenizer_;
        /// Combine token and positional embeddings into [tokens, width].
        Tensor vectorize(const std::vector<int>&);
        json config_;
        /// Hidden width, maximum token positions, and attention head count.
        int N_DIM;
        int MAX_CTX;
        int NUM_HEADS;
        /// Stabilizer added to population variance before normalization.
        float NORM_EPSILON;
        int NUM_LAYERS;
};
