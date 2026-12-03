#include "model.hpp"

#include <algorithm>
#include <stdexcept>

// Exercise the private embedding stage without changing the model's public API.
struct ModelNumericsAccess {
    static Tensor vectorize(InferenceModel& model, const std::vector<int>& tokens) {
        return model.vectorize(tokens);
    }
};

Tensor read_tensor(const json& value) {
    Tensor result(value.at("shape").get<std::vector<size_t>>());
    auto data = value.at("data").get<std::vector<float>>();
    if (data.size() != result.size()) throw std::invalid_argument("wrong input size");
    std::copy(data.begin(), data.end(), result.get_raw<float>());
    return result;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        json request;
        std::cin >> request;
        InferenceModel model(argv[1]);
        Tensor result = [&]() {
            const auto operation = request.at("operation").get<std::string>();
            if (operation == "embedding") {
                return ModelNumericsAccess::vectorize(model, request.at("tokens").get<std::vector<int>>());
            }
            if (operation == "embedding_norm") {
                auto embedded = ModelNumericsAccess::vectorize(model, request.at("tokens").get<std::vector<int>>());
                return model.batch_layer_norm(embedded, model.tensor_map.at("h.0.ln_1.weight"),
                                        model.tensor_map.at("h.0.ln_1.bias"));
            }
            if (operation != "layer_norm") throw std::invalid_argument("unknown operation");
            auto input = read_tensor(request.at("input"));
            auto gamma = read_tensor(request.at("gamma"));
            auto bias = read_tensor(request.at("bias"));
            return model.batch_layer_norm(input, gamma, bias);
        }();
        // All three operations return newly allocated dense tensors. Avoid
        // iteration here so a zero-length output can also be inspected safely.
        std::vector<float> data(result.get_raw<float>(), result.get_raw<float>() + result.size());
        std::cout << "NUMERICS " << json{{"shape", result.shape}, {"data", data}}.dump() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
