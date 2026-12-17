//===- tokenizer.cpp - GPT-2 byte-level BPE ------------------------------===//
///
/// \file
/// Implements the byte alphabet, regex pretokenization, and ranked BPE merges.
///
//===----------------------------------------------------------------------===//

#include <limits>
#include <sstream>

#include "tokenizer.hpp"

using json = nlohmann::json;
using string = std::string;

/// Encode a Unicode code point as a UTF-8 byte sequence.
std::string to_utf8(char32_t cp);


/// Infer sequence width from a leading byte, assuming valid encoded input.
int get_utf_size(unsigned char c) {
    if (c <= 0x7F) return 1;
    if (c <= 0xCF) return 2;
    if (c <= 0xEF) return 3;
    return 4;
}

size_t get_utf8_point(string str) {

    int num_bits = str.size();
        // std::cout << (int) (unsigned char) str[0];

    if ((unsigned char) str[0] <= 0x7F) {
        return (size_t) str[0];
    } else if (num_bits >= 2 && (unsigned char) str[0] <= 0xCF) {
        return 
        ((size_t) (0x1F & (unsigned char) str[0]) << 6) + 
        ((unsigned char) str[1] & 0x3F);
    } else if (num_bits >= 3 && (unsigned char) str[0] <= 0xEF) {
        // std::cout << num_bits;
        return 
        ((size_t) (0xF & (unsigned char) str[0]) << 12) + 
        (((unsigned char) str[1] & 0x3F) << 6) + 
        ((unsigned char) str[2] & 0x3F);
    } else {
        return 
        ((size_t) (0xF & (unsigned char) str[0]) << 18) + 
        (((unsigned char) str[1] & 0x3F) << 12) + 
        (((unsigned char) str[2] & 0x3F) << 6) + 
        ((unsigned char) str[3] & 0x3F);

    }

}

std::string to_utf8(char32_t cp) {
    std::string result;

    if (cp <= 0x7F) {
        result += static_cast<char>(cp);
    } else if (cp <= 0x7FF) {
        result += static_cast<char>(0xC0 | (cp >> 6));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp <= 0xFFFF) {
        result += static_cast<char>(0xE0 | (cp >> 12));
        result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        result += static_cast<char>(0xF0 | (cp >> 18));
        result += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        result += static_cast<char>(0x80 | (cp & 0x3F));
    }

    return result;
}


std::string Tokenizer::decode(const std::vector<int>& vec) const {
    string concated = "";
    auto reversed_map = reversed_bytes_to_unicode();
    for (auto token : vec) {
        string raw = reverse_vocab_map.at(token);
        string text_token = "";
        for (int i = 0; i < raw.size();) {
            int utf_size = get_utf_size(raw[i]);
            size_t utf_point = get_utf8_point(raw.substr(i, i + utf_size));
            size_t reversed_point = reversed_map[utf_point];
            text_token.push_back((char) reversed_point);
            i += utf_size;
        }
        concated += text_token;
    }
    // std::cout << concated;
    return concated;
};


int Tokenizer::get_eos_id(std::string path) {
    std::ifstream file(path);
    std::stringstream buffer;

    buffer << file.rdbuf();
    nlohmann::json config = json::parse(buffer.str());
    return config.at("eos_token_id").get<int>();
}

void Tokenizer::load_vocab(const std::string& path) {
    std::ifstream file(path);
    std::stringstream buffer;

    buffer << file.rdbuf();
    nlohmann::json vocab = json::parse(buffer.str());
    
    for (auto pair : vocab.items()) {
        reverse_vocab_map.try_emplace(pair.value(), pair.key());
        vocab_map.try_emplace(pair.key(), pair.value());
    }
    std::cout << "here";
}

void Tokenizer::load_merge(const std::string& path) {

    std::ifstream file(path);
    std::string line;
    int priority = 1;
    while (std::getline(file, line)) {
        int space = line.find(" ");
        
        // File order determines priority; lower merge ranks win.
        std::string first = line.substr(0, space);
        std::string second = line.substr(space + 1, line.size());
        
        merge_map.try_emplace({first, second}, priority);
        
        ++priority;
    }
}

Tokenizer::Tokenizer(const std::string& path) : EOS(get_eos_id(path + "/config.json")){
    const std::string MERGE_PATH = path + "/merges.txt";
    const std::string VOCAB_PATH = path + "/vocab.json";
    load_merge(MERGE_PATH);
    load_vocab(VOCAB_PATH);
}



// Keep regex pieces separate so BPE merges cannot cross token boundaries.
std::vector<std::string> Tokenizer::pre_tokenize(const std::string& query) const {
    std::vector<std::string> token_array;
    try
        {
            const std::regex REG("'(?:s|t|re|ve|m|ll|d)| ?\\w+| ?\\d+| ?[^\\s\\w\\d]+|\\s+(?!\\S)|\\s+");
            auto words_begin = std::sregex_iterator(query.begin(), query.end(), REG);
            auto workds_end = std::sregex_iterator();
            for (std::sregex_iterator i = words_begin; i != workds_end; ++i) {
                token_array.push_back((*i).str());
            } 
            
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << '\n';
        }
    return token_array;
}





std::map<size_t,size_t> Tokenizer::reversed_bytes_to_unicode() const {
    // Rebuild the byte alphabet, then reverse its byte/code-point pairs.
    std::vector<size_t> bytes;
    std::map<size_t, size_t> bytes_to_unicode_map;
    for (size_t i = static_cast<size_t>(U'!'); i <= static_cast<size_t>(U'~'); ++i) bytes.push_back(i);
    for (size_t i = static_cast<size_t>(U'¡'); i <= static_cast<size_t>(U'¬'); ++i) bytes.push_back(i);
    for (size_t i = static_cast<size_t>(U'®'); i <= static_cast<size_t>(U'ÿ'); ++i) bytes.push_back(i);
    
    std::vector<size_t> gpt_bytes = bytes;
    
    size_t n = 0;
    for (size_t i = 0; i < (size_t) pow(2,8); ++i) {
        if (!std::count(bytes.begin(), bytes.end(), i)) {
            bytes.push_back(i);
            gpt_bytes.push_back((size_t) pow(2,8) + n);
            n++;
        } 
    }
    
    for (int i = 0; i < bytes.size(); ++i) bytes_to_unicode_map[gpt_bytes[i]] = bytes[i];
    return bytes_to_unicode_map;
}

std::map<size_t,size_t> Tokenizer::bytes_to_unicode() const {
    // Preserve printable bytes as code points; map remaining bytes above 255.
    std::vector<size_t> bytes;
    std::map<size_t, size_t> bytes_to_unicode_map;
    for (size_t i = static_cast<size_t>(U'!'); i <= static_cast<size_t>(U'~'); ++i) bytes.push_back(i);
    for (size_t i = static_cast<size_t>(U'¡'); i <= static_cast<size_t>(U'¬'); ++i) bytes.push_back(i);
    for (size_t i = static_cast<size_t>(U'®'); i <= static_cast<size_t>(U'ÿ'); ++i) bytes.push_back(i);
    
    std::vector<size_t> gpt_bytes = bytes;
    
    size_t n = 0;
    for (size_t i = 0; i < (size_t) pow(2,8); ++i) {
        if (!std::count(bytes.begin(), bytes.end(), i)) {
            bytes.push_back(i);
            gpt_bytes.push_back((size_t) pow(2,8) + n);
            n++;
        } 
    }
    
    for (int i = 0; i < bytes.size(); ++i) bytes_to_unicode_map[bytes[i]] = gpt_bytes[i];
    return bytes_to_unicode_map;
}




// Unknown pairs cannot be merged and use a sentinel rank.
int Tokenizer::get_rank(std::vector<std::string>& pair) const {
    auto it = merge_map.find(pair);

    if (it != merge_map.end())
        return it->second;

    return -1;
}

// Strict comparison preserves the first pair when priorities are tied.
std::vector<int> Tokenizer::get_lowest_pair(std::vector<std::string>& symbols) const {
    std::vector<int> lowest_pair{0, 0};
    int lowest_rank = std::numeric_limits<int>::max();;
    for (int i = 0; i < symbols.size() - 1; ++i) {
        int j = i + 1;
        std::vector<std::string> current_pair = {symbols[i], symbols[j]};
        // std::cout << current_pair[0] << " " << current_pair[1] << "\n";
        int current = get_rank(current_pair);
        if (current == -1) continue;
        if (current < lowest_rank) {
            // Keep both adjacent indices so the merge can erase the second
            // symbol.
            lowest_rank = current;
            lowest_pair[0] = i;
            lowest_pair[1] = j;
            
        }
    }
    return lowest_pair;
}



// Recompute ranks after each merge because neighboring pairs change.
void Tokenizer::bpe_merge(std::vector<std::string>& symbols) const{
    
    while(true) {
        // std::cout << "The array now: ";
        // for (auto d : symbols) std::cout << d << ", ";
        // std::cout << "\n";
        std::vector<int> lowest_pair = get_lowest_pair(symbols);
        // std::cout << "The lowest pair is: " << lowest_pair[0] << ", " << lowest_pair[1] << "\n";
        if (lowest_pair == std::vector<int>{0,0}) break;

        symbols[lowest_pair[0]] += symbols[lowest_pair[1]];

        symbols.erase(symbols.begin() + lowest_pair[1]);

    }

}

std::vector<int> Tokenizer::encode(const std::string& query) const {
    std::vector<std::string> pre_tokenized = pre_tokenize(query);
    std::map<size_t,size_t> bytes_to_unicode_map = bytes_to_unicode();

    std::vector<std::string> splited_tokens;

    for (std::string& pre_token : pre_tokenized) {
        std::vector<std::string> new_token;
        for (int i = 0; i < pre_token.size(); ++i) {
            new_token.push_back(to_utf8(bytes_to_unicode_map[static_cast<size_t>(pre_token[i])]));
        }

        // Merge symbols before resolving vocabulary IDs.
        bpe_merge(new_token);
        for (auto sym : new_token) splited_tokens.push_back(sym);
    }
    std::vector<int> tokens;
    for (auto encoded_token : splited_tokens) tokens.push_back(vocab_map.at(encoded_token));
    return tokens;

}

