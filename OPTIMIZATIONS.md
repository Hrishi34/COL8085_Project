# HLS optimizations so far (BERT-tiny SST-2, INT8, Vitis HLS, `xcu250-figd2104-2L-e`)

This file records every optimization applied to `hls/bert_tiny.cpp`, in the order we did them:
**clock 10 → 5 ns, A1', A2, A3, B1.** For each one: where in the code it lives, what was added, the
intuitive reason, a more detailed reason, and the result from the Vitis HLS synthesis report.

## 0. Overview

Latency of the accelerator = **number of clock cycles × clock period**. The two levers are independent:
the clock change shortens the period; A1', A2, A3 and B1 remove cycles.

| Step | Report folder (`vitis_projects/akhtar_opt/`) | Cycles (n = 64) | vs previous step | Latency est. | DSP | LUT | FF | BRAM |
|---|---|---|---|---|---|---|---|---|
| Starting design, 10 ns | `solution1_10nsclokc` | 6,550,934 | – | 65.5 ms | 155 | 50.9K | 33.8K | 116 |
| Clock 5 ns | `solution2_5nsclock` | 6,725,793 | +2.7 % | 37.4 ms | 155 | 49.9K | 34.9K | 116 |
| A1' wide weight port | `solution4_5clk_A1dash_opt` | 6,367,489 | −5.3 % | 35.4 ms | 161 | 51.7K | 37.2K | 120 |
| A2 pipeline across tokens | `solution5_A1dash_A2_opt` | 4,934,533 | −22.5 % | 27.4 ms | 167 | 52.3K | 39.2K | 120 |
| A3 32 MAC lanes | `solution6_A1dash_A2_A3_opt` | 2,476,908 | −49.8 % | 13.8 ms | 239 | 73.9K | 42.2K | 112 |
| B1 attention value loop | `solution7_A1dash_A2_A3_B1_opt` | 1,316,460 | −46.9 % | 7.3 ms | 323 | 85.0K | 48.2K | 104 |

**Net: 5.1× fewer cycles and 5.1× lower latency than the 5 ns starting point (9× vs the 10 ns one),
using about 2 % of the DSPs, 4 % of the LUTs and 1 % of the BRAM of the device (per the report).**

How to read the numbers:
- They are HLS **estimates**, not measurements. The report prices the worst case, a 64-token sentence
  (real SST-2 sentences average about 25 tokens, so they finish faster).
- The latency column is cycles × the module's estimated clock. Since the layernorm module misses 5 ns
  timing by 1.91 ns (see "Known leftover" at the end), HLS prices everything at about 5.56 ns per cycle.
  If layernorm met 5 ns, B1 would be about 6.6 ms.
- Functional check at every step: C simulation is bit-exact against the Python reference (872
  validation sentences, 0 logit mismatches, plus 981,444 per-stage values on the 6 test sentences).

---

## 1. Clock period 10 ns → 5 ns

**Where:** not in the C++ code. It is the clock-period setting of the Vitis HLS solution. The 5 ns runs were set
in the Vitis GUI (the Tcl flow's equivalent is `create_clock -period 10 -name default` in `run_opt.tcl`,
which still says 10). Nothing else was changed.

**Intuitive reason:** the hardware does the same work, but its "tick" is twice as fast. Latency is
cycles × tick length, so halving the tick halves the time, as long as the cycle count doesn't grow much.

**More detailed reason:** HLS fits operations into each cycle based on the period. At 10 ns it can chain
several operations (for example a multiply, an add and a compare) inside one cycle. At 5 ns it must split
those chains with extra pipeline registers. In `dense()` this added one pipeline stage per iteration, so
the cycle count rose slightly (6,550,934 → 6,725,793, +2.7 %), but each cycle is half as long, so the
latency estimate fell from 65.5 ms to 37.4 ms. That is 1.75×, not 2×, for two reasons: the extra
cycles, and the layernorm module, which cannot meet 5 ns (slack −1.91 ns) and drags the estimate to
about 5.56 ns per cycle. The resource numbers barely changed (DSP 155, BRAM 116, LUT 50.9K → 49.9K).

**Caveat:** this is HLS's estimate. The real maximum clock is decided later by Vivado placement and routing.

---

## 2. A1' — read weights through a wide (64-bit) off-chip port

**Where in the code**
- `bert_tiny_int/gen_hls_files.py`, `gen_header()` (3 lines): pads the start of every weight matrix
  (and the total size) to a multiple of 8 bytes. It regenerates `hls/bert_layout.h`
  (`BERT_W8_SIZE` is now 4,383,232).
- `hls/bert_tiny.h` and `bert_tiny()` in `hls/bert_tiny.cpp`: one new argument `const uint64_t *w64`.
  It is the **same memory as `w8`**, seen as 64-bit words. It gets its own m_axi pragma
  (`bundle = gmem2`), and `depth = ...` was added to all three m_axi pragmas (C/RTL cosim needs it).
- `dense()`: the weight pointer is now `const uint64_t *W`. The load loop runs `K / 8` times instead of
  `K` times. Each iteration reads one 64-bit word and splits it into 8 weights of `w_row`:
  ```cpp
  const uint64_t word = W[o * (K / 8) + j];
  for (int l = 0; l < 8; l++) w_row[j * 8 + l] = (int8_t)(word >> (8 * l));
  ```
- All 8 `dense<...>(...)` calls (in `encoder_layer` and `bert_tiny`): `w8 + X.w` became `w64 + X.w / 8`.
- `hls/tb_bert_tiny.cpp`: builds `w64` as a cast of `w8.data()`, passes it to the 3 `bert_tiny()` calls,
  and checks that every weight matrix is 8-byte aligned.

**Intuitive reason:** `dense()` first copies one row of weights from external memory into an on-chip
buffer, and that copy was going one byte at a time. Fetching 8 bytes per step makes the copy about 7×
shorter.

**More detailed reason:** the starting code asked HLS to widen the port (`max_widen_bitwidth = 64`), but
HLS reported "Widen Fail" and kept a 1-byte-per-cycle port. Two causes:
(1) the pointer is `int8_t *`, so HLS can't assume the data is aligned, and
(2) the weight matrices started at arbitrary byte offsets (for example layer 0 `q` at byte 4,136,959,
which is 7 mod 8).
Hints such as `__builtin_assume_aligned` did not help. What works is padding the layout so every matrix
starts on an 8-byte boundary, and giving HLS a genuine 64-bit pointer, so the port becomes 64 bits
wide and a 128×128 matrix is one burst of 2,048 beats. We added a second pointer instead of changing
`w8` because the embedding tables and the GELU/tanh tables still need single-byte random reads.
The weights stay in external memory, so no extra BRAM is needed and they can still be changed at run time.

**Result:** the weight-load loop dropped from 131 to 19 cycles per output row (K = 128) and from 515 to
67 (K = 512). That is 14,336 cycles per 128×128 dense call, about 172K per layer, and 358K overall:
**6,725,793 → 6,367,489 cycles (−5.3 %)**. The gain is modest because the compute part of `dense()`
is still much slower than the load; A2 and A3 fix that.

---

## 3. A2 — one pipelined loop across all tokens in `dense()`

**Where in the code:** only `dense()`. The per-token loop and the inner weight-group loop were merged into
a single loop (`for t < rows * (K/8)`) with `#pragma HLS PIPELINE II = 1`. Before and after:
```cpp
// before: a separate pipelined loop for each token
for (int i = 0; i < rows; i++) {
  int32_t acc = b_o;
  for (int k = 0; k < K; k++) { /* PIPELINE II=1, UNROLL factor=8 */ acc += x[i][k] * w_row[k]; }
  y[i][o] = rq(acc, ...);
}
// after: one loop over (token, weight group)
int32_t acc = 0;
for (int t = 0; t < rows * (K / 8); t++) {       // PIPELINE II=1
  const int i = t / (K / 8), kk = t % (K / 8);
  int32_t s = (kk == 0) ? b_o : acc;             // new token: start from the bias
  for (int l = 0; l < 8; l++) s += x[i][kk * 8 + l] * w_row[kk * 8 + l];
  acc = s;
  if (kk == K / 8 - 1) y[i][o] = rq(acc, ...);   // token finished: write the result
}
```
`LOOP_TRIPCOUNT` was updated to `K/8 .. 64*(K/8)`. It only affects the report's estimate, not the hardware.

**Intuitive reason:** an assembly line is fast only while it is full. Starting a fresh line for every
token wastes the time spent filling it and emptying it. Make it one long line so it never empties.

**More detailed reason:** a pipelined loop with a trip count of 16 (K = 128, 8 per step) needs about 10
extra cycles to fill and drain, so each (token, output) pair cost about 26 cycles for only 16 cycles of
real work. In the merged loop the accumulator restarts from the bias when `kk == 0` and the result is written
when `kk` is last, so a new token follows the previous one directly. The loop-carried dependency is
just one add (`acc`), which fits in a cycle, so II = 1 still holds. The fill and drain are now paid once per
output row, not once per token. No extra multipliers are needed (8 MACs per cycle, as before).

**Result:** a 128×128 dense call went from 216,969 to 136,457 cycles; the 128→512 call from 835,081
to 545,289. **Whole design 6,367,489 → 4,934,533 cycles (−22.5 %)**, matching the estimate.

---

## 4. A3 — 32 multiply-accumulates per cycle in `dense()` (`LANES`)

**Where in the code**
- New macro above `dense()`: `#define LANES 32`, with a comment and a
  `static_assert(LANES % 8 == 0 && K % LANES == 0, ...)` inside `dense()`.
- `dense()` compute loop: the literal `8` became `LANES` (`K / LANES` iterations of the merged loop,
  `kk * LANES + l`, `for l < LANES`). `w_row` is partitioned with `factor = LANES`.
  The weight-load loop stays at 8 (it is tied to the 64-bit port).
- `ARRAY_PARTITION ... cyclic factor = LANES dim = 2` on the arrays that `dense()` **reads**:
  `ctx`, `a`, `g` in `encoder_layer()`, and `h`, `t` in `bert_tiny()` (previously factor 8).
  Arrays that are only written (`q`, `k`, `u`, `y`, `res`, `x`, `pre`) stay at 8.

**Intuitive reason:** use more multipliers at once. Going from 8 to 32 multiplies per clock cuts the
compute time to a quarter.

**More detailed reason:** the merged loop does one group of products per clock, so the group size is the
speed. To do 32 products per clock, all 32 inputs `x` and all 32 weights must be readable in the same
clock. A BRAM has only 2 read ports, so the arrays are cut into 32 separate banks (cyclic: element
`c` lives in bank `c mod 32`); then lane `l` always reads from its own bank. Without this partitioning HLS
would raise II, because it must spread the reads over several cycles. HLS cost is roughly 1 DSP per 2 int8
lanes. 32 is a compromise: 64 or 128 are only one number away (the `static_assert` rejects values that don't divide
128 and 512), but they cost more DSPs and make the fixed weight-load time a bigger share.

**Result:** 128×128 dense call 136,457 → 38,153 cycles (3.6×, not 4×, because about 40 cycles per output
row, the weight load and pipeline fill, are fixed); the 128→512 call 545,289 → 152,073.
**Whole design 4,934,533 → 2,476,908 cycles (−49.8 %)**. Cost: DSP 167 → 239, LUT 52K → 74K.

---

## 5. B1 — attention: loop interchange for the value (P·V) product

**Where in the code**
- `attention()`, the part after `softmax_row(...)`: the loops were swapped. Before, the outer loop went over
  the 64 output dimensions `d` and the inner loop over the tokens `j`, with one accumulator. Now the
  outer loop goes over `j` (pipelined, II = 1) and updates all 64 accumulators at once:
  ```cpp
  int32_t acc[HDIM];
  #pragma HLS ARRAY_PARTITION variable = acc complete
  for (int j = 0; j < n; j++) {          // PIPELINE II = 1
    for (int d = 0; d < HDIM; d++)
      acc[d] = (j == 0 ? 0 : acc[d]) + (int32_t)P[j] * (int32_t)v[j][hd * HDIM + d];
  }
  for (int d = 0; d < HDIM; d++) {       // PIPELINE II = 1: rescale and write ctx
    ctx[i][hd * HDIM + d] = (int8_t)rq(acc[d], c.pv.M, c.pv.SH, -127, 127);
  }
  ```
- `encoder_layer()`: the partition of `v` changed from `cyclic factor = 8` to `factor = HDIM` (64), so a whole
  row of `v` can be read in one clock.

**Intuitive reason:** the old code computed the 64 outputs one after another, with one multiplier. Each
clock, the new code reads one row of `v` and updates all 64 outputs at the same time.

**More detailed reason:** `ctx[d] = Σ_j P[j] · v[j][d]`. The old order (for each `d`, sum over `j`) is
a 1-multiplier-per-clock loop that also restarts, with fill and drain, for each of the 64 values of `d`
(about 69 cycles each → about 4,416 cycles per (head, query)). With `j` outermost, each clock does one `j`
for all 64 `d` in parallel. This needs 64 registers (`acc`, completely partitioned, so each is a separate register and
the add dependency is just one add per element), 64 multipliers (`P` is unsigned, so about 1 DSP per
lane, roughly +64 DSP), and 64 read ports into `v` (hence the partition by 64). The final rescale `rq` needs the finished
sums, so it is a separate 64-cycle loop. Per (head, query): 5,207 → 674 cycles.

**Result:** attention 666,497 → 86,273 cycles per layer (−87 %). **Whole design 2,476,908 → 1,316,460
cycles (−46.9 %)**. Cost: DSP 239 → 323, LUT 74K → 85K. After B1, dense is about 73 % of a layer's cycles
(447K of 615K), attention 14 %.

---

## Known leftover (not changed yet)

- **LayerNorm timing: slack −1.91 ns at 5 ns.** The culprit is `isqrt()`: a 42-bit multiply and a compare in one cycle.
- Loops still above II = 1 in the report: the embedding loop (II = 3, three reads on one port) and the
  attention score loop (II = 4, because `q` and `k` are split into only 8 banks).

## Next candidates (investigated, not applied)

- **B2:** partition `q` and `k` by `HDIM` instead of 8 (2 pragma lines): score loop II 4 → 1, estimated
  attention −25K cycles per layer (whole run about −3.8 %), no extra DSP.
- **B3:** running both heads in parallel is **not** just an `UNROLL`. A toy test gave no speedup (HLS ran
  the two copies one after the other) for 2× the DSPs. It needs `DATAFLOW` or merging the heads into one
  loop, and gains only about 5 %, so it is deferred.
- **`LANES` 32 → 64:** one number; estimated whole run about 0.9M cycles (−30 %).
- Smaller items: overlap the weight load with compute, layernorm (about 70K cycles per run), the GELU loop
  (33K per layer), the embedding loop, and softmax (about 290 cycles per row).

## Terms

- **II (initiation interval):** cycles between starting consecutive loop iterations. II = 1 means one new iteration per clock.
- **Pipeline fill/drain:** the extra cycles before the first result appears and after the last input enters.
- **Partitioning:** splitting an array into independent memories so more elements can be read per clock
  (each BRAM gives only 2 reads per clock).
- **DSP / LUT / FF / BRAM:** FPGA multipliers, logic cells, registers, and on-chip memory blocks.
