#include "llama.h"

// Only the tokenizer and its vocabulary are shared with llama.cpp.
extern "C" llama_model *hm_vocab_open(const char *path) {
    auto params = llama_model_default_params();
    params.vocab_only = true;
    return llama_model_load_from_file(path, params);
}
extern "C" int hm_tokenize(llama_model *model, const char *text, int size, llama_token *ids, int capacity) {
    return llama_tokenize(llama_model_get_vocab(model), text, size, ids, capacity, true, true);
}
extern "C" int hm_piece(llama_model *model, llama_token id, char *text, int capacity) {
    return llama_token_to_piece(llama_model_get_vocab(model), id, text, capacity, 0, false);
}
extern "C" int hm_eog(llama_model *model, llama_token id) {
    return llama_vocab_is_eog(llama_model_get_vocab(model), id);
}
extern "C" void hm_vocab_close(llama_model *model) { llama_model_free(model); }
