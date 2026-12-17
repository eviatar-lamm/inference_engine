//===- tokenizer.hpp - Byte-level BPE interfaces -------------------------===//
///
/// \file
/// Declares GPT-2 vocabulary encoding, decoding, and merge operations.
///
//===----------------------------------------------------------------------===//

#pragma once

#include "utils.hpp"


/// Decode the leading UTF-8 sequence used by the tokenizer's byte alphabet.
/// The input must contain a complete encoded code point.
size_t get_utf8_point(std::string);
/// Convert text to GPT-2 byte-level BPE IDs and decode IDs back to bytes.
///
/// Vocabulary, merge priorities, and EOS are loaded from the model directory.
/// Pretokenization uses std::regex character classes; this is not a complete
/// implementation of GPT-2's Unicode-category regular expression.
class Tokenizer {
    public:
        /// End-of-sequence ID read from config.json.
        const int EOS;
        /// Pretokenize text, map bytes to symbols, merge BPE pairs, and look up
        /// IDs.
        std::vector<int> encode(const std::string&) const;
        /// Decode IDs by reversing vocabulary and byte-to-Unicode mappings.
        std::string decode(const std::vector<int>&) const;
        /// Read config.json, vocab.json, and merges.txt from the given
        /// directory.
        Tokenizer(const std::string& path);
        /// Build the reversible GPT-2 mapping from byte values to code points.
        std::map<size_t,size_t> bytes_to_unicode() const;
        /// Build the inverse mapping from GPT-2 code points to original bytes.
        std::map<size_t,size_t> reversed_bytes_to_unicode() const ;

        /// Merge the best-ranked adjacent symbol pair until no pair is known.
        /// Updates the supplied symbol sequence in place.
        void bpe_merge(std::vector<std::string>&) const;
    private:
        /// Read eos_token_id from a model configuration file.
        int get_eos_id(std::string);
        std::map<std::string, int> vocab_map;
        std::map<int, std::string> reverse_vocab_map;
        /// Earlier merge-file entries have lower ranks and higher priority.
        std::map<std::vector<std::string>,int> merge_map;
        /// Populate adjacent-pair priorities from the merge file.
        void load_merge(const std::string&);
        /// Populate forward and reverse vocabulary maps from JSON.
        void load_vocab(const std::string&);
        /// Split text into regex-matched pieces before byte encoding.
        std::vector<std::string> pre_tokenize(const std::string&) const;
        /// Return the best adjacent pair's indices, or {0, 0} if none is known.
        std::vector<int> get_lowest_pair(std::vector<std::string>&) const;
        /// Look up a two-symbol merge priority, returning -1 when absent.
        int get_rank(std::vector<std::string>&) const;




};

