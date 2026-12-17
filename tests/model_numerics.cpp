#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Exercise private model stages without changing the model's public API.
struct ModelNumericsAccess {
    static Tensor vectorize(InferenceModel& model, const std::vector<int>& tokens) {
        return model.vectorize(tokens);
    }
    static QKV project_qkv(InferenceModel& model, Tensor& input, Tensor& weight, Tensor& bias, int heads) {
        model.N_DIM = input.shape[1];
        model.NUM_HEADS = heads;
        return model.project_qkv(input, weight, bias);
    }
    static void set_norm_epsilon(InferenceModel& model, float epsilon) {
        model.NORM_EPSILON = epsilon;
    }
    static Tensor transformer_block(InferenceModel& model, const Tensor& input, int layer) {
        return model.transformer_block(input, layer);
    }
    static Tensor mlp_block(InferenceModel& model, const Tensor& input, int layer) {
        return model.mlp_block(input, layer);
    }
};

// These stages currently live in model.cpp without public declarations.
void casual_attention(Tensor&, Tensor&, Tensor&);
void apply_causel_mask(Tensor&);
void apply_softmax(Tensor&);

Tensor read_tensor(const json& value) {
    Tensor result(value.at("shape").get<std::vector<size_t>>());
    auto data = value.at("data").get<std::vector<float>>();
    if (data.size() != result.size()) throw std::invalid_argument("wrong input size");
    std::copy(data.begin(), data.end(), result.get_raw<float>());
    return result;
}

json tensor_output(Tensor& tensor) {
    json data = json::array();
    if (!tensor.is_empty) {
        for (auto it = tensor.begin<float>(); it != tensor.end<float>(); ++it) {
            const float value = *it;
            if (std::isfinite(value)) data.push_back(value);
            else data.push_back(std::isnan(value) ? "nan" : (value < 0 ? "-inf" : "inf"));
        }
    }
    return {{"shape", tensor.shape}, {"data", data}};
}

json qkv_output(QKV& qkv) {
    return {{"Q", tensor_output(qkv.Q)}, {"K", tensor_output(qkv.K)}, {"V", tensor_output(qkv.V)}};
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        json request;
        std::cin >> request;
        const auto operation = request.at("operation").get<std::string>();
        if (operation == "causal_mask" || operation == "softmax") {
            auto input = read_tensor(request.at("input"));
            if (operation == "causal_mask") apply_causel_mask(input);
            else apply_softmax(input);
            std::cout << "NUMERICS " << json{{"output", tensor_output(input)}}.dump() << '\n';
            return 0;
        }
        if (operation == "causal_attention") {
            auto q = read_tensor(request.at("Q"));
            auto k = read_tensor(request.at("K"));
            auto v = read_tensor(request.at("V"));
            auto* q_data = q.get_raw<float>();
            casual_attention(q, k, v);
            std::cout << "NUMERICS " << json{{"Q", tensor_output(q)}, {"K", tensor_output(k)},
                                           {"V", tensor_output(v)},
                                           {"Q_storage_preserved", q.get_raw<float>() == q_data}}.dump() << '\n';
            return 0;
        }
        InferenceModel model(argv[1]);
        if (operation == "transformer_block" || operation == "mlp_block") {
            auto input = read_tensor(request.at("input"));
            const int layer = request.at("layer").get<int>();
            const std::string prefix = "h." + std::to_string(layer) + ".";
            std::vector<std::pair<std::string, std::vector<float>>> snapshots;
            const std::vector<const char*> suffixes = operation == "mlp_block"
                ? std::vector<const char*>{"ln_2.weight", "ln_2.bias", "mlp.c_fc.weight",
                                          "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"}
                : std::vector<const char*>{"ln_1.weight", "ln_1.bias", "attn.c_attn.weight",
                                          "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias"};
            for (const auto* suffix : suffixes) {
                const std::string key = prefix + suffix;
                const auto& weight = model.tensor_map.at(key);
                const auto* data = weight.get_raw<float>();
                snapshots.emplace_back(key, std::vector<float>(data, data + weight.size()));
            }
            auto result = operation == "mlp_block"
                ? ModelNumericsAccess::mlp_block(model, input, layer)
                : ModelNumericsAccess::transformer_block(model, input, layer);
            bool weights_unchanged = true;
            for (const auto& [key, before] : snapshots) {
                const auto& after = model.tensor_map.at(key);
                weights_unchanged &= before.size() == after.size() &&
                    std::equal(before.begin(), before.end(), after.get_raw<float>());
            }
            std::cout << "NUMERICS " << json{{"output", tensor_output(result)},
                                           {"input", tensor_output(input)},
                                           {"weights_unchanged", weights_unchanged}}.dump() << '\n';
            return 0;
        }
        if (operation == "layer_norm") {
            auto input = read_tensor(request.at("input"));
            auto gamma = read_tensor(request.at("gamma"));
            auto bias = read_tensor(request.at("bias"));
            if (request.contains("input_slice")) {
                const auto bounds = request.at("input_slice").get<std::vector<std::vector<int64_t>>>();
                input = input[Slice{bounds[0][0], bounds[0][1], bounds[0][2]},
                              Slice{bounds[1][0], bounds[1][1], bounds[1][2]}];
            }
            if (request.value("input_transpose", false)) input = input.T();
            if (request.contains("epsilon")) ModelNumericsAccess::set_norm_epsilon(model, request.at("epsilon").get<float>());
            auto result = model.batch_layer_norm(input, gamma, bias);
            auto output = tensor_output(result);
            output["input"] = tensor_output(input);
            output["gamma"] = tensor_output(gamma);
            output["bias"] = tensor_output(bias);
            std::cout << "NUMERICS " << output.dump() << '\n';
            return 0;
        }
        if (operation == "qkv" || operation == "qkv_attention") {
            auto input = read_tensor(request.at("input"));
            auto weight = read_tensor(request.at("weight"));
            auto bias = read_tensor(request.at("bias"));
            auto qkv = ModelNumericsAccess::project_qkv(model, input, weight, bias, request.at("heads").get<int>());
            auto* q_data = qkv.Q.get_raw<float>();
            if (operation == "qkv_attention") casual_attention(qkv.Q, qkv.K, qkv.V);
            auto output = qkv_output(qkv);
            if (operation == "qkv_attention") output["Q_storage_preserved"] = qkv.Q.get_raw<float>() == q_data;
            output["input"] = tensor_output(input);
            output["weight"] = tensor_output(weight);
            output["bias"] = tensor_output(bias);
            std::cout << "NUMERICS " << output.dump() << '\n';
            return 0;
        }
        Tensor result = [&]() {
            if (operation == "embedding") {
                return ModelNumericsAccess::vectorize(model, request.at("tokens").get<std::vector<int>>());
            }
            if (operation == "embedding_norm") {
                auto embedded = ModelNumericsAccess::vectorize(model, request.at("tokens").get<std::vector<int>>());
                return model.batch_layer_norm(embedded, model.tensor_map.at("h.0.ln_1.weight"),
                                        model.tensor_map.at("h.0.ln_1.bias"));
            }
            throw std::invalid_argument("unknown operation");
        }();
        // Embedding operations return newly allocated dense tensors. Avoid
        // iteration here so a zero-length output can also be inspected safely.
        std::vector<float> data(result.get_raw<float>(), result.get_raw<float>() + result.size());
        std::cout << "NUMERICS " << json{{"shape", result.shape}, {"data", data}}.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
