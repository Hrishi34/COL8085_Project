// See bert_tiny.h. Every function below corresponds to one row of bert_tiny_int/SPEC.md.
#include "bert_tiny.h"
#include "bert_layout.h"

// ---------------------------------------------------------------------------------------------
// debug taps: copy intermediate tensors out so the testbench can compare stage by stage.
// Compiled out for synthesis (__SYNTHESIS__ is defined by Vitis HLS then).
#ifndef __SYNTHESIS__
std::map<std::string, std::vector<int32_t> > g_taps;
template <typename T, int C>
static void tap2(const std::string &name, const T (*a)[C], int rows) {
  std::vector<int32_t> &v = g_taps[name];
  v.clear();
  for (int i = 0; i < rows; i++)
    for (int c = 0; c < C; c++) v.push_back((int32_t)a[i][c]);
}
#define TAP2(name, arr, rows) tap2(name, arr, rows)
#define LAYER_PREFIX(l) std::string pre = "l" + std::to_string(l) + "."
#else
#define TAP2(name, arr, rows)
#define LAYER_PREFIX(l)
#endif

// ---------------------------------------------------------------------------------------------
// rescale: out = clamp((acc*M + 2^(SH-1)) >> SH, lo, hi).
static inline int64_t clamp64(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline int64_t rq(int64_t acc, int64_t M, int SH, int64_t lo, int64_t hi) {
#pragma HLS INLINE
  return clamp64((acc * M + ((int64_t)1 << (SH - 1))) >> SH, lo, hi);
}

// multiply-accumulates per clock in dense(); must divide 128 and be a multiple of 8. The arrays that dense() reads
// (h, ctx, a, g, t) are split into LANES banks below, so every lane has its own memory port.
// Some Vitis HLS versions do not expand macros inside #pragma lines, so the pragmas below write the number 32 (and 64 for
// HDIM, and the m_axi depths) literally: change them together with LANES.
#define LANES 32

// dense layer: y = rq(x*W^T + b), W row-major [OUT][K], per-output-channel multiplier M[o]
// W points at the matrix inside the weight memory read as 64-bit words (8 weights per word, little-endian)
template <int K, int OUT, typename TO>
static void dense(const int8_t x[N_MAX][K], int rows, const uint64_t *W, const int32_t *b, const int32_t *M,
                  int SH, int lo, int hi, TO y[N_MAX][OUT]) {
#pragma HLS INLINE off
  static_assert(LANES % 8 == 0 && K % LANES == 0, "LANES must be a multiple of 8 and divide every K (128 and 512)");
  int8_t w_row[K];
#pragma HLS ARRAY_PARTITION variable = w_row cyclic factor = 32 dim = 1

  for (int o = 0; o < OUT; o++) {
    int32_t b_o = b[o];
    int32_t m_o = M[o];
    for (int j = 0; j < K / 8; j++) {
#pragma HLS PIPELINE II = 1
      const uint64_t word = W[o * (K / 8) + j];
      for (int l = 0; l < 8; l++) w_row[j * 8 + l] = (int8_t)(word >> (8 * l));
    }
    // all tokens in ONE pipelined loop (t = token * K/LANES + weight group), so the pipeline never drains between tokens
    int32_t acc = 0;
    for (int t = 0; t < rows * (K / LANES); t++) {
#pragma HLS LOOP_TRIPCOUNT min = K / 32 max = 64 * (K / 32) avg = 25 * (K / 32)
#pragma HLS PIPELINE II = 1
      const int i = t / (K / LANES), kk = t % (K / LANES);
      int32_t s = (kk == 0) ? b_o : acc;   // new token: start from the bias
      for (int l = 0; l < LANES; l++) s += (int32_t)x[i][kk * LANES + l] * (int32_t)w_row[kk * LANES + l];
      acc = s;
      if (kk == K / LANES - 1) y[i][o] = (TO)rq(acc, m_o, SH, lo, hi);   // token done: write the result
    }
  }
}

// exact floor(sqrt(v)), one result bit per step (v < 2^42)
static int64_t isqrt(int64_t v) {
#pragma HLS INLINE
  int64_t r = 0;
  for (int b = 20; b >= 0; b--) {
#pragma HLS PIPELINE II = 1
    int64_t t = r | ((int64_t)1 << b);
    if (t * t <= v) r = t;
  }
  return r;
}

// LayerNorm over HID values per row: INT16 in, INT8 out
static void layernorm(const int16_t x[N_MAX][HID], int rows, const int32_t *Mc, const int32_t *Bc, int SH,
                      int8_t out[N_MAX][HID]) {
#pragma HLS INLINE off
  const int tot = LN_F + SH;
  for (int i = 0; i < rows; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
    int32_t sum = 0;
    for (int c = 0; c < HID; c++) {
#pragma HLS PIPELINE II = 1
#pragma HLS UNROLL factor = 8
      sum += x[i][c];
    }
    int32_t mean = (sum + (HID >> 1)) >> LN_MEAN_SHIFT;
    int32_t d[HID];
#pragma HLS ARRAY_PARTITION variable = d cyclic factor = 8 dim = 1
    int64_t sq = 0;
    for (int c = 0; c < HID; c++) {
#pragma HLS PIPELINE II = 1
#pragma HLS UNROLL factor = 8
      d[c] = (int32_t)x[i][c] - mean;
      sq += (int64_t)d[c] * d[c];
    }
    int64_t variance = (sq + (HID >> 1)) >> LN_MEAN_SHIFT;
    int64_t sd = isqrt(variance);
    if (sd < 1) sd = 1;
    for (int c = 0; c < HID; c++) {
#pragma HLS PIPELINE II = 1
      int64_t nrm = ((int64_t)d[c] * ((int64_t)1 << LN_F)) / sd;
      int64_t v = (nrm * Mc[c] + Bc[c] + ((int64_t)1 << (tot - 1))) >> tot;
      out[i][c] = (int8_t)clamp64(v, -127, 127);
    }
  }
}

// integer softmax of one row of n INT16 scores -> unsigned 8-bit probabilities (value P/256)
static void softmax_row(const int16_t *sc, int n, int LN2, int B, int C, uint8_t *P) {
#pragma HLS INLINE off
  int32_t mx = sc[0];
  for (int j = 1; j < n; j++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
#pragma HLS PIPELINE II = 1
    if (sc[j] > mx) mx = sc[j];
  }
  int64_t e[N_MAX];
  int64_t es = 0;
  for (int j = 0; j < n; j++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
#pragma HLS PIPELINE II = 1
    int32_t xi = (int32_t)sc[j] - mx;
    int32_t z = (-xi) / LN2;
    int32_t p = xi + z * LN2;
    int64_t poly = (int64_t)(p + B) * (p + B) + C;
    e[j] = poly >> (z > 30 ? 30 : z);
    es += e[j];
  }
  int64_t factor = ((int64_t)1 << RECIP_BITS) / es;
  const int sh = RECIP_BITS - SM_OUT_BITS;
  for (int j = 0; j < n; j++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
#pragma HLS PIPELINE II = 1
    P[j] = (uint8_t)clamp64((e[j] * factor + ((int64_t)1 << (sh - 1))) >> sh, 0, 255);
  }
}

// multi-head self attention: ctx = softmax(q k^T / 8) v, heads of HDIM dims side by side
static void attention(int l, const int8_t q[N_MAX][HID], const int8_t k[N_MAX][HID], const int8_t v[N_MAX][HID],
                      int n, const LayerCfg &c, int8_t ctx[N_MAX][HID]) {
#pragma HLS INLINE off
#ifndef __SYNTHESIS__
  LAYER_PREFIX(l);
  std::vector<int32_t> &dbg_s = g_taps[pre + "scores"];
  std::vector<int32_t> &dbg_p = g_taps[pre + "probs"];
  dbg_s.assign(NHEAD * n * n, 0);
  dbg_p.assign(NHEAD * n * n, 0);
#endif
  for (int hd = 0; hd < NHEAD; hd++) {
    for (int i = 0; i < n; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
      int16_t sc[N_MAX];
      uint8_t P[N_MAX];
      for (int j = 0; j < n; j++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
#pragma HLS PIPELINE II = 1
        int32_t acc = 0;
        for (int d = 0; d < HDIM; d++) {
#pragma HLS UNROLL factor = 8
          acc += (int32_t)q[i][hd * HDIM + d] * (int32_t)k[j][hd * HDIM + d];
        }
        sc[j] = (int16_t)rq(acc, c.score.M, c.score.SH, -32767, 32767);
      }
      softmax_row(sc, n, c.sm_ln2, c.sm_b, c.sm_c, P);
      // ctx = P * v: j outer, so each clock adds one row of v to all HDIM accumulators at once
      int32_t acc[HDIM];
#pragma HLS ARRAY_PARTITION variable = acc complete
      for (int j = 0; j < n; j++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
#pragma HLS PIPELINE II = 1
        for (int d = 0; d < HDIM; d++) acc[d] = (j == 0 ? 0 : acc[d]) + (int32_t)P[j] * (int32_t)v[j][hd * HDIM + d];
      }
      for (int d = 0; d < HDIM; d++) {
#pragma HLS PIPELINE II = 1
        ctx[i][hd * HDIM + d] = (int8_t)rq(acc[d], c.pv.M, c.pv.SH, -127, 127);
      }
#ifndef __SYNTHESIS__
      for (int j = 0; j < n; j++) {
        dbg_s[(hd * n + i) * n + j] = sc[j];
        dbg_p[(hd * n + i) * n + j] = P[j];
      }
#endif
    }
  }
}

// residual: res = clamp16( rq_noclamp(skip) + y ), skip is INT8 on its own grid, y already INT16
static void residual(const int8_t skip[N_MAX][HID], const int16_t y[N_MAX][HID], int n, const RqCfg &r,
                     int16_t res[N_MAX][HID]) {
#pragma HLS INLINE off
  for (int i = 0; i < n; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
    for (int c = 0; c < HID; c++) {
#pragma HLS PIPELINE II = 1
#pragma HLS UNROLL factor = 8
      int64_t t = (((int64_t)skip[i][c] * r.M + ((int64_t)1 << (r.SH - 1))) >> r.SH) + y[i][c];
      res[i][c] = (int16_t)clamp64(t, -32767, 32767);
    }
  }
}

// one encoder layer; h is input and output (INT8, n rows)
static void encoder_layer(int l, const LayerCfg &c, int n, const int8_t *w8, const uint64_t *w64,
                          const int32_t *p32, int8_t h[N_MAX][HID]) {
#pragma HLS INLINE off
  static int8_t q[N_MAX][HID], k[N_MAX][HID], v[N_MAX][HID], ctx[N_MAX][HID], a[N_MAX][HID];
  static int8_t u[N_MAX][FFN], g[N_MAX][FFN];
  static int16_t y[N_MAX][HID], res[N_MAX][HID];

#pragma HLS ARRAY_PARTITION variable = q cyclic factor = 8 dim = 2
#pragma HLS ARRAY_PARTITION variable = k cyclic factor = 8 dim = 2
#pragma HLS ARRAY_PARTITION variable = v cyclic factor = 64 dim = 2
#pragma HLS ARRAY_PARTITION variable = ctx cyclic factor = 32 dim = 2
#pragma HLS ARRAY_PARTITION variable = a cyclic factor = 32 dim = 2
#pragma HLS ARRAY_PARTITION variable = u cyclic factor = 8 dim = 2
#pragma HLS ARRAY_PARTITION variable = g cyclic factor = 32 dim = 2
#pragma HLS ARRAY_PARTITION variable = y cyclic factor = 8 dim = 2
#pragma HLS ARRAY_PARTITION variable = res cyclic factor = 8 dim = 2

#ifndef __SYNTHESIS__
  LAYER_PREFIX(l);
#endif
  dense<HID, HID, int8_t>(h, n, w64 + c.q.w / 8, p32 + c.q.b, p32 + c.q.m, c.q.SH, -127, 127, q);
  dense<HID, HID, int8_t>(h, n, w64 + c.k.w / 8, p32 + c.k.b, p32 + c.k.m, c.k.SH, -127, 127, k);
  dense<HID, HID, int8_t>(h, n, w64 + c.v.w / 8, p32 + c.v.b, p32 + c.v.m, c.v.SH, -127, 127, v);
  TAP2(pre + "q", q, n);
  TAP2(pre + "k", k, n);
  TAP2(pre + "v", v, n);
  attention(l, q, k, v, n, c, ctx);
  TAP2(pre + "ctx", ctx, n);
  dense<HID, HID, int16_t>(ctx, n, w64 + c.o.w / 8, p32 + c.o.b, p32 + c.o.m, c.o.SH, -32767, 32767, y);
  TAP2(pre + "o", y, n);
  residual(h, y, n, c.res1_h, res);
  TAP2(pre + "res1", res, n);
  layernorm(res, n, p32 + c.ln1.mc, p32 + c.ln1.bc, c.ln1.SH, a);
  TAP2(pre + "ln1", a, n);
  dense<HID, FFN, int8_t>(a, n, w64 + c.f1.w / 8, p32 + c.f1.b, p32 + c.f1.m, c.f1.SH, -127, 127, u);
  TAP2(pre + "ffn1", u, n);
  for (int i = 0; i < n; i++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
    for (int o = 0; o < FFN; o++) {
#pragma HLS PIPELINE II = 1
      g[i][o] = w8[c.gelu + u[i][o] + 127];
    }
  }
  TAP2(pre + "gelu", g, n);
  dense<FFN, HID, int16_t>(g, n, w64 + c.f2.w / 8, p32 + c.f2.b, p32 + c.f2.m, c.f2.SH, -32767, 32767, y);
  TAP2(pre + "ffn2", y, n);
  residual(a, y, n, c.res2_a, res);
  TAP2(pre + "res2", res, n);
  layernorm(res, n, p32 + c.ln2.mc, p32 + c.ln2.bc, c.ln2.SH, h);
  TAP2(pre + "ln2", h, n);
}

// ---------------------------------------------------------------------------------------------
void bert_tiny(const int16_t token_ids[N_MAX], int n, const int8_t *w8, const uint64_t *w64, const int32_t *p32,
               int16_t logits[2]) {
#pragma HLS INTERFACE m_axi port = w8 offset = slave bundle = gmem0 max_widen_bitwidth = 64 depth = 4383232
#pragma HLS INTERFACE m_axi port = w64 offset = slave bundle = gmem2 depth = 547904
#pragma HLS INTERFACE m_axi port = p32 offset = slave bundle = gmem1 max_widen_bitwidth = 64 depth = 6151
  static int8_t h[N_MAX][HID];
  static int16_t x[N_MAX][HID];
#pragma HLS ARRAY_PARTITION variable = h cyclic factor = 32 dim = 2
#pragma HLS ARRAY_PARTITION variable = x cyclic factor = 8 dim = 2

  // embeddings: word + position + token-type(0), each INT8 with its own scale, onto one INT16 grid
  const int32_t M0 = p32[EMB_M + 0], M1 = p32[EMB_M + 1], M2 = p32[EMB_M + 2];
  for (int j = 0; j < n; j++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64 avg = 25
    const int id = token_ids[j];
    for (int c = 0; c < HID; c++) {
#pragma HLS PIPELINE II = 1
      int64_t t = (int64_t)w8[EMB_WORD + (long)id * HID + c] * M0 + (int64_t)w8[EMB_POS + (long)j * HID + c] * M1 +
                  (int64_t)w8[EMB_TYPE + c] * M2 + ((int64_t)1 << (EMB_SH - 1));
      x[j][c] = (int16_t)clamp64(t >> EMB_SH, -32767, 32767);
    }
  }
  TAP2("emb_sum", x, n);
  layernorm(x, n, p32 + EMB_LN.mc, p32 + EMB_LN.bc, EMB_LN.SH, h);
  TAP2("emb_out", h, n);

  for (int l = 0; l < NLAYER; l++) encoder_layer(l, LAYER[l], n, w8, w64, p32, h);

  // pooler on the [CLS] row only, tanh table, then the 2-way classifier
  static int8_t pre[N_MAX][HID], t[N_MAX][HID];
  static int16_t lg[N_MAX][2];
#pragma HLS ARRAY_PARTITION variable = pre cyclic factor = 8 dim = 2
#pragma HLS ARRAY_PARTITION variable = t cyclic factor = 32 dim = 2
  dense<HID, HID, int8_t>(h, 1, w64 + POOL.w / 8, p32 + POOL.b, p32 + POOL.m, POOL.SH, -127, 127, pre);
  TAP2("pool_pre", pre, 1);
  for (int c = 0; c < HID; c++) {
#pragma HLS PIPELINE II = 1
    t[0][c] = w8[TANH_LUT + pre[0][c] + 127];
  }
  TAP2("pool_out", t, 1);
  dense<HID, 2, int16_t>(t, 1, w64 + CLS.w / 8, p32 + CLS.b, p32 + CLS.m, CLS.SH, -32767, 32767, lg);
  TAP2("logits", lg, 1);
  logits[0] = lg[0][0];
  logits[1] = lg[0][1];
}