# BERT-tiny integer spec (SST-2, n <= 64 tokens)

Reference implementation: `int_ref.py` (class `IntBert`). Everything below is bit-exact to it.
Model: gokuls/BERT-tiny-sst2 - 2 layers, hidden 128, 2 heads of 64, FFN 512, 2 classes.

**Rescale (used everywhere):** `rq(acc; M, SH, lo, hi) = clamp((acc*M + 2^(SH-1)) >> SH, lo, hi)`
`>>` is an arithmetic shift (floor), so rounding is half-up. M is an UNSIGNED 24-bit multiplier
(top bit always set), per output channel for dense layers; SH is one shift per layer.
Ranges: INT8 = [-127,127], INT16 = [-32767,32767]. Sequence length n is variable, no padding, no mask.

## Dataflow
| step | operation |
|---|---|
| embed | `x = clamp16((Word[id]*M0 + Pos[j]*M1 + Type[0]*M2 + 2^(SH-1)) >> SH)`; token-type is always 0; then `h = LN(x)` (INT8) |
| q,k,v | `rq(h*W + b; M_c, SH, +-127)` INT8 x INT8 -> INT32 accumulate |
| scores (per head) | `s[i,j] = rq(q_i . k_j; M, SH, +-32767)`; the 1/sqrt(64) = 1/8 is folded into M |
| softmax (per row) | see below -> `P` unsigned 8-bit, value P/256 |
| context | `ctx_i = rq(sum_j P[i,j]*v_j; M, SH, +-127)`, heads concatenated to 128 |
| attn out | `y = rq(ctx*Wo + bo; M_c, SH, +-32767)` (INT16, residual grid) |
| residual 1 | `res1 = clamp16(((h*M_h + 2^(SH-1)) >> SH) + y)`; `a = LN(res1)` (INT8) |
| FFN | `u = rq(a*W1 + b1; +-127)`; `g = GELU_LUT[u+127]`; `y2 = rq(g*W2 + b2; +-32767)` |
| residual 2 | `res2 = clamp16(((a*M_a + 2^(SH-1)) >> SH) + y2)`; `h = LN(res2)` |
| head (CLS row only) | `pre = rq(h[0]*Wp + bp; +-127)`; `t = TANH_LUT[pre+127]`; `logits = rq(t*Wc + bc; +-32767)` |

Final logits are INT16 on a common grid: real logit = value * `S_LOGIT` (params.json). Class = argmax.

**softmax_int** (input: INT16 scores of one row; constants LN2=177, B=346, C=62895 for the 2^-8 grid,
authoritative values in `params.vh`):
`x = s - max(s)` (<=0); `z = (-x) div LN2` (floor); `p = x + z*LN2`; `poly = (p+B)^2 + C`;
`e = poly >> min(z,30)`; `S = sum(e)`; `f = floor(2^40 / S)` (one divide per row);
`P = clamp((e*f + 2^31) >> 32, 0, 255)`.

**LN** (one token row of 128, input INT16, output INT8; Mc/Bc/SH from the files):
`mean = (sum(x)+64) >> 7`; `d = x - mean`; `var = (sum(d*d)+64) >> 7`; `std = max(1, floor(sqrt(var)))`
(exact integer sqrt, e.g. one bit per cycle); `nrm = trunc((d << 12) / std)` (truncate toward zero);
`out = clamp8((nrm*Mc[c] + Bc[c] + 2^(tot-1)) >> tot)` with `tot = 12 + SH`.

## Files (`hw_export/`)
- `weights/*.mem`: one value per line, hex two's complement, width and signedness in `manifest.json`
  (`bits`, `signed`; the `*_m` multiplier files are unsigned). Matrices are row-major `[out][in]`.
  Names: `l{0,1}_{q,k,v,o,f1,f2}_{w,b,m}`, `l*_ln{1,2}_{mc,bc}`, `l*_gelu_lut`, `emb_*`, `pool_*`, `tanh_lut`, `cls_*`.
- `params.vh` / `params.json`: every scalar (shifts SH, scalar multipliers, softmax constants, F_LN=12, ...).
- `vectors/s0..s5/`: 6 test sentences (shortest, longest, median, 3 random). `ids.mem` = token ids (16-bit),
  then one flat row-major dump per stage (`emb_out`, `l0.q`, `l0.scores`, `l0.probs`, ..., `logits`) and `meta.json`.
  Debug RTL stage by stage: the first stage file that differs shows where it goes wrong.
- `bitwidths.txt`: widest value seen per point over the 872 validation sentences.

## Bit widths
| point | observed (872 val sentences) | worst-case bound |
|---|---|---|
| dense accumulator | <= 21 bits signed | 25 bits (K=512: 127*127*512 + bias) |
| score / PV accumulator | 18 / 16 bits | 21 / 22 bits (K=64, P up to 255) |
| acc * M product | 45 bits | ~49 bits |
| LN variance | 28 bits | 32 bits unsigned (d up to 65534) |
| LN normalised value `nrm` | 17 bits | NOT bounded by construction (std=1 -> 2^28); observed max is small |
| softmax poly / exp-sum | 19 / 22 bits | 19 / 24 bits unsigned |
Observed maxima are not guarantees; provision the worst-case column or add saturation (and then update `int_ref.py` too).
