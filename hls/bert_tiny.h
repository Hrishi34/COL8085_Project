// BERT-tiny (SST-2) integer inference, written from bert_tiny_int/SPEC.md.
// Basic, unoptimised HLS C++: the goal is numbers that match the Python reference bit for bit.
#pragma once
#include <cstdint>

#define N_MAX 64     // longest sequence supported (SST-2 validation max is 55 tokens)
#define HID 128      // hidden size
#define FFN 512      // feed-forward size
#define NHEAD 2      // attention heads
#define HDIM 64      // head dimension
#define NLAYER 2     // encoder layers

// token_ids: n valid entries (n <= N_MAX), WordPiece ids from the BERT tokenizer
// w8 : int8 memory  - weights, embedding tables, GELU/tanh tables  (layout in bert_layout.h)
// w64: the SAME memory as w8 seen as 64-bit words (BERT_W8_SIZE / 8 of them); the dense layers read their weights
//      through it, 8 per beat. Every weight matrix starts on an 8-byte boundary (bert_layout.h guarantees it).
// p32: int32 memory - biases, rescale multipliers M, LayerNorm constants
// logits: INT16 on a common grid; real logit = value * S_LOGIT, class = argmax
void bert_tiny(const int16_t token_ids[N_MAX], int n, const int8_t *w8, const uint64_t *w64, const int32_t *p32,
               int16_t logits[2]);

#ifndef __SYNTHESIS__
#include <map>
#include <string>
#include <vector>
// per-stage values of the last call, keyed like the vector files ("l0.q", "emb_out", ...); testbench only
extern std::map<std::string, std::vector<int32_t> > g_taps;
#endif
