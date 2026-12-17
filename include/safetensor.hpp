//===- safetensor.hpp - Checkpoint loading interfaces --------------------===//
///
/// \file
/// Declares safetensors metadata parsing and named tensor loading.
///
//===----------------------------------------------------------------------===//

#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <iostream>
#include <json.hpp>
#include "storage.hpp"








#include "tensor.hpp"



/// Read a safetensors JSON header and load named payloads into owned storage.
///
/// Payload offsets are relative to the data section following the eight-byte
/// header length and JSON header. The input stream must remain readable while
/// tensors are loaded; returned tensors own their buffers independently.
class SafeTensor {
public:
    /// Open a checkpoint and parse its header; diagnostics go to standard
    /// output.
    SafeTensor(const std::string& path);

    /// Reserved typed-vector loader; no definition is provided yet.
    template<typename T>
    std::pair<std::vector<size_t>, std::vector<T>> get_tensor(const std::string& name);
    /// Read a named payload into a fresh tensor with the checkpoint shape.
    /// The inference path currently uses F32 checkpoints.
    Tensor get_tensor(const std::string& name);

    
    /// Parsed tensor metadata, including shapes, dtypes, and byte offsets.
    nlohmann::json header;
private:
    /// Reserved dtype helper; no definition is provided yet.
    DType check_dtype();
    std::ifstream file;
    int json_header_size;
    /// Width in bytes of the encoded JSON-header length.
    const int HEADER_SIZE = 8;
};

