
#include <span>
#include <string>
#include <fstream>
#include <memory>
#include <cstddef>


#include "safetensor.hpp"
#include "tensor.hpp"
#include "storage.hpp"

using std::cout;
using std::endl;
using json = nlohmann::json;
using std::byte;

SafeTensor::SafeTensor(const std::string& path) {
    file = std::ifstream(path);
    char* buffer = new char [HEADER_SIZE];
    if (file) {
        std::cout << "Reading header size..." << std::endl;
        file.read(buffer, HEADER_SIZE);
    } else {
        std::cout << "Error reading file, check the PATH specifed: " << path << std::endl;
        return;
    }
    // translating header information to unsigned 64
    unsigned long long header_un_long; 
    memcpy(&header_un_long, buffer, sizeof header_un_long);
    int header_size = (int) header_un_long;
    std::cout << "Json header size: " << header_size << std::endl;
    json_header_size = header_size;
    char* json_header = new char [header_size];

    if (file) {
        std::cout << "Reading json header..." << std::endl;
        file.read(json_header, header_size);
    }
    header = json::parse(json_header);
    
}

// Returns Tensor from safetensor file by name
Tensor SafeTensor::get_tensor(const std::string& name) {
    std::vector<uint64_t> offsets = header.at(name).at("data_offsets").get<std::vector<uint64_t>>();
    int start = offsets[0];

    // Getting Tensor shape
    std::vector<size_t> shape = header.at(name).at("shape").get<std::vector<size_t>>();
    DType dtype = get_dtype(header.at(name).at("dtype").get<std::string>());

    // Getting actual Tensor data array
    file.seekg(0, file.beg);
    file.seekg(HEADER_SIZE + json_header_size + start, file.beg);
    size_t num_elements = count_elements(shape);
    size_t num_bytes = num_elements * dtype_size(dtype);
    
    auto buffer = std::make_unique<std::byte[]>(num_bytes);

    file.read(
        reinterpret_cast<char*>(buffer.get()),
        static_cast<std::streamsize>(num_bytes)
    );
    auto ptr = std::make_shared<Storage>(
    std::move(buffer),
    num_bytes,
    dtype
    );
    return Tensor(shape, std::move(ptr));
    
    
}






