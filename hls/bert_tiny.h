// BERT-tiny (SST-2) integer inference matching the Python reference.
#pragma once
#include <cstdint>

#define N_MAX 64
#define HID 128
#define FFN 512
#define NHEAD 2
#define HDIM 64
#define NLAYER 2

// Memory pointers:
// w8/w64: INT8 memory (weights, LUTs). w64 reads 8 bytes/beat on 8-byte boundaries.
// p32: INT32 memory (biases, multipliers, LayerNorm constants).
void bert_tiny(const int16_t token_ids[N_MAX], int n, const int8_t *w8, const uint64_t *w64, const int32_t *p32,
               int16_t logits[2]);

#ifndef __SYNTHESIS__
#include <map>
#include <string>
#include <vector>

// Testbench only: per-stage values of the last call
extern std::map<std::string, std::vector<int32_t> > g_taps;
#endif
