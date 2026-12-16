// tokenizer.h — BPE tokenizers (GPT-2 byte-level and Gemma 4 SPM-style) read
// from GGUF.
//
// The tokenizer lives entirely in the GGUF file: vocabulary, merges, special
// token ids and the pre-tokenizer name. No external tokenizer.json is needed.
// tok_load accepts `tokenizer.ggml.model = gpt2` (Qwen3.5) and `gemma4`
// (Gemma 4: raw UTF-8 vocab, ▁ word marker, <0xXX> byte fallback).
#ifndef TOKENIZER_H
#define TOKENIZER_H
#include "gguf.h"
#include <stddef.h>

typedef struct Tokenizer Tokenizer;

// Load from an already-open GGUF. Returns NULL if the file has no BPE vocab.
Tokenizer *tok_load(GgufFile *g);
void tok_free(Tokenizer *t);

// Encode UTF-8 text. Writes at most max_ids ids, returns the number written
// (or -1 on overflow). parse_special recognises chat/tool tokens such as
// <|im_start|> in the input instead of encoding them as plain text.
int tok_encode(const Tokenizer *t, const char *text, int *ids, int max_ids, int parse_special);

// Append the raw bytes of one token to buf (NUL-terminated). Returns the byte
// length, or -1 if the id is out of range.
int tok_piece(const Tokenizer *t, int id, char *buf, int bufsz);

// Borrow the raw bytes of a token (no copy). Returns the length; *out points
// into tokenizer-owned storage valid until tok_free.
int tok_token_bytes(const Tokenizer *t, int id, const unsigned char **out);

int tok_n_vocab(const Tokenizer *t);
int tok_eos(const Tokenizer *t);
int tok_bos(const Tokenizer *t);
int tok_unk(const Tokenizer *t);
int tok_add_bos(const Tokenizer *t);
// -1 if the literal text is not a token.
int tok_id(const Tokenizer *t, const char *text);
// True for end-of-generation tokens (eos / im_end / endoftext family).
int tok_is_eog(const Tokenizer *t, int id);

#endif
