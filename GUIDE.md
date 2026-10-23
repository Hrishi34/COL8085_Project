# Project guide: BERT-tiny on an FPGA

Read in this order. Sections 1-3 explain what exists; section 4 is the hands-on part (Vitis HLS GUI,
no Tcl script); sections 5-6 are open questions and next steps. You do not need to run any Python.

How far to trust this file: every number below was produced on this machine on 2026-10-20 with
Vitis HLS 2023.1. The GUI menu names in section 4 come from Xilinx's own tutorials for the same
(classic) Vitis HLS GUI; I could not click through the GUI myself, so a menu may be worded slightly
differently on your screen.

---------------------------------------------------------------------------------------------------

## 0. The project in one picture

```
 "bad ."  --tokenizer-->  [101, 2919, 1012, 102]  --HARDWARE-->  [13682, -11674]  --larger wins-->  class 0
  text     (software)      4 "token" numbers        hls/bert_tiny.cpp   2 scores ("logits")           = negative
```

- **Task:** SST-2. Given one movie-review sentence, say positive (1) or negative (0).
- **Model:** BERT-tiny, an already-trained network from HuggingFace (`gokuls/BERT-tiny-sst2`). We do
  not train anything; we only run it ("inference").
- **Tokenizer:** turning text into numbers is done in software (the project spec allows software
  pre-processing). The hardware starts from the token numbers.
- **What is finished**
  1. The model is chosen and its accuracy is checked with 8-bit integers (83.49% vs 83.72% in floats).
  2. Every arithmetic step is defined exactly, in integers (`bert_tiny_int/SPEC.md`), with a Python
     reference that follows it (`bert_tiny_int/int_ref.py`).
  3. Weights and test cases are exported as text files (`bert_tiny_int/hw_export/`).
  4. The hardware is written in HLS C++ (`hls/bert_tiny.cpp`). It gives **identical numbers** to the
     Python reference on all 872 validation sentences and on every intermediate stage of 6 test
     sentences (981,444 values compared).
  5. It synthesizes on your part, `xcu250-figd2104-2L-e` (section 4), and the generated Verilog gives the
     same logits as the C++ in C/RTL cosimulation for the test sentence "bad ." (section 4.8).
- **What is left:** you understand it (sections 1-3), you can run and inspect it yourself (section 4),
  and the design gets faster (it is deliberately slow and simple right now).

What the three "versions" of the model are, since they get confused:

| version | where | arithmetic | accuracy on 872 val sentences |
|---|---|---|---|
| PyTorch model | HuggingFace | 32-bit floats | 83.72% |
| integer reference | `int_ref.py` | integers only, as in SPEC.md | 83.49% |
| hardware (HLS C++) | `hls/bert_tiny.cpp` | the same integers | 83.49%, bit-for-bit equal to the integer reference |

The hardware equals the integer reference exactly. It is close to, but not equal to, the float
PyTorch model, because integers round. Example, test sentence s5: float logits `[-1.0629, 1.1809]`,
integer logits `[-1.1316, 1.2313]`. Same decision, slightly different numbers.

---------------------------------------------------------------------------------------------------

## 1. BERT-tiny in plain words

A **token** is a word (or word piece) turned into a number from a fixed dictionary of 30,522 entries.
"bad ." becomes 4 numbers: `[CLS]`=101 (a marker that always starts a sentence), `bad`=2919, `.`=1012,
`[SEP]`=102 (end marker). A sentence of `n` tokens is processed as a table with `n` rows and 128 columns:
every token is represented by 128 numbers.

```
ids (n numbers)
  |  EMBEDDING: look up each id's row of 128 numbers in a big table, add a "position" row, clean up (LayerNorm)
  v
n x 128 table
  |  ENCODER LAYER 1 ----------------------------------------------.
  |    1. ATTENTION: every token looks at all tokens and mixes in    |
  |       information from the ones it finds relevant                |  the same box
  |    2. add the input back (skip connection) + LayerNorm           |  repeated twice
  |    3. FEED-FORWARD: 128 -> 512 numbers -> GELU -> back to 128    |  (layer 1, layer 2),
  |    4. add the input back + LayerNorm -------------------------- '   different weights
  v
n x 128 table
  |  keep ONLY ROW 0 (the [CLS] token; it has gathered the meaning of the whole sentence)
  |  POOLER: 128 -> 128, then tanh
  |  CLASSIFIER: 128 -> 2
  v
2 numbers (logits). The larger one is the answer.
```

**Attention, slowly.** For each token the layer makes three 128-number vectors by three
matrix multiplications: a *query* q ("what am I looking for"), a *key* k ("what do I contain") and a
*value* v ("what I pass on"). Token i compares its q against every token's k (a dot product, giving
n scores), turns the n scores into percentages that add up to 100% (softmax), and takes that
percentage-weighted mix of all the v vectors. "2 heads" means this is done twice, independently, on
two halves of 64 columns each, and the results are glued back to 128 columns. That is all there is to it.

**It is mostly the same work as a CNN:** multiply-and-add (a "MAC"). Only three operations are not:

| operation | what it does | why it is special |
|---|---|---|
| **softmax** | turns n scores into percentages | needs an exponential and a divide |
| **LayerNorm** | re-centres and re-scales the 128 numbers of one token (mean 0, spread 1) | needs a square root and a divide |
| **GELU / tanh** | a smooth bend applied to each number | curved functions, not multiply-add |

**Where the numbers live** (weights = numbers the training found):

| part | shape | count |
|---|---|---|
| word table | 30,522 x 128 | 3,906,816 |
| position table | 512 x 128 (only first 64 rows used) | 65,536 |
| token-type table | 2 x 128 (only row 0 used) | 256 |
| attention: Q, K, V, output, each 128 x 128 | per layer | 65,536 |
| feed-forward: 128 x 512 and 512 x 128 | per layer | 131,072 |
| both layers | | 393,216 |
| pooler 128 x 128 + classifier 128 x 2 | | 16,640 |
| lookup tables for GELU (x2) and tanh, 255 entries each | | 765 |
| **total** | | **4,383,229** |

Two useful facts. (1) 89% of the weights are the word table (91% with the position and type tables),
which is only a lookup (read one row), not computation. The real computing weights are about 0.41 million. (2) Per token and per layer the
dense layers cost 196,608 MACs (plus 256 x n for attention). A 25-token sentence costs about
10 million MACs in total.

---------------------------------------------------------------------------------------------------

## 2. Quantization in plain words

**The idea.** A float has a decimal point; hardware multipliers for floats are large and slow. An
integer multiplier is small. So we store every number as an 8-bit integer from -127 to 127 plus
**one scale** for the whole tensor that says what one step is worth: `real value = integer x scale`.

**A tiny example** (3-element dot product; real answer is 0.50*0.30 + (-1.20)*0.10 + 0.80*(-0.40) = **-0.29**):

| | values |
|---|---|
| real inputs x | 0.50, -1.20, 0.80 |
| scale Sx = 1.2/127 | integers x_int = 53, -127, 85 |
| real weights w | 0.30, 0.10, -0.40 |
| scale Sw = 0.4/127 | integers w_int = 95, 32, -127 |
| integer dot product ("acc") | 53*95 + (-127)*32 + 85*(-127) = **-9824** |
| back to real | -9824 x Sx x Sw = -0.2924 (true answer -0.29, tiny error) |

**Why there is a "rescale" after every matrix multiplication.** `acc` is on the scale Sx x Sw. The
next layer wants its input on its own scale So (say 0.005), as an 8-bit integer again. So we need
`out = acc x (Sx x Sw / So)`. Here the ratio is 0.005952. Multiplying by a fraction like that would
need a float, so hardware replaces it with **an integer M and a shift**: ratio ~ M / 2^SH.

```
out = clamp( (acc * M + 2^(SH-1)) >> SH ,  -127, 127 )        <- this is rq() in bert_tiny.cpp, one line
```
- `acc * M`: integer multiply. M is an integer between 2^23 and 2^24, chosen so the ratio is stored
  with the most precision available in 24 bits. For the example, SH = 31 gives M = 12,781,848.
- `>> SH`: shift right = divide by 2^SH (cheap in hardware).
- `+ 2^(SH-1)` before the shift = round to nearest instead of always rounding down.
- `clamp`: if the result is outside -127..127, stop at the limit instead of wrapping around.
- Check: acc = -9824 gives out = **-58**, and -58 x 0.005 = -0.29. Correct.
- Each output column of a layer has its **own** M (different columns have different weight sizes),
  which keeps the accuracy higher.

**Why some tensors are 16-bit.** After attention and feed-forward, the result is added back to the
input (the skip connection). That sum needs more room than 8 bits, so those tensors are INT16
(-32767..32767) until the next LayerNorm squeezes them back to 8 bits.

**Why "bit-exact" matters (your earlier question).** Your idea, "if each operation just has a
stated precision, the output is the same", is right only if every rounding choice is also fixed:
round half up here, round toward zero there, shift = floor for negatives. Two correct
implementations that round differently end up one unit apart, and the demo compares numbers exactly.
SPEC.md exists to fix all of those choices once. The softmax and LayerNorm rules are the longest,
because each has a divide, an exponential or a square root, and their rounding errors get
amplified through the rest of the network. GELU and tanh are the easy ones: an 8-bit input has only
255 possible values, so the exact answer for each is precomputed into a 255-entry table.

**SPEC.md, decoded**

| SPEC.md row | in plain words |
|---|---|
| rescale `rq(acc; M, SH, lo, hi)` | the formula above; used after every layer |
| embed | look up word row + position row + type row, put the three on one INT16 scale, add, then LayerNorm |
| q,k,v | three 128->128 matrix multiplications, then rescale to INT8 |
| scores | q . k for each pair of tokens, rescaled to INT16; the usual division by sqrt(64) = 8 is hidden inside M |
| softmax | scores -> 8-bit percentages (value P/256); algorithm in SPEC.md |
| context | percentages x v, summed, rescaled to INT8; the two heads side by side |
| attn out / residual 1 | 128->128 matrix multiplication; add the layer's input back (on a common scale); LayerNorm |
| FFN | 128->512, GELU table, 512->128 |
| residual 2 | add back again; LayerNorm |
| head | row 0 only: 128->128, tanh table, 128->2 |
| bit widths | how many bits each intermediate value needs; the hardware can use exactly that many |

---------------------------------------------------------------------------------------------------

## 3. What every file is

```
Project/
  Project_Details.pdf          the course spec
  GUIDE.md                     this file
  .venv/                       Python environment (1.4 GB). Ignore.
  bert_tiny_int/               Python that PRODUCED everything. You never need to run it again.
    fetch.py                     downloads the model and the SST-2 sentences
    ptq.py                       the first experiment: simulates int8 in floating point, accuracy table (results.txt)
    int_ref.py                   THE REFERENCE: the integer arithmetic of SPEC.md in Python; writes hw_export/
    verify_export.py             rebuilds the model from hw_export files only and re-checks it
    gen_hls_files.py             writes hls/bert_layout.h from hw_export
    SPEC.md                      the exact arithmetic, written for a hardware implementer
    results.txt, int_ref_log.txt logs of the above
    hw_export/                   the DATA the hardware needs and the answer keys
      weights/  (59 .mem files)    one value per line, in hex
      params.vh, params.json       the single numbers: shifts (SH), softmax constants, ...
      manifest.json                list of the .mem files with shape and bit width
      vectors/s0 ... s5/           6 test sentences, with the expected value of EVERY stage
      regression/val_logits.txt    all 872 validation sentences with their expected 2 logits
      bitwidths.txt                widest value seen at each point (for choosing bit widths later)
  hls/                         the HARDWARE (HLS C++) and its test
    bert_tiny.h                  the interface: inputs token ids + n, weights memories, output 2 logits
    bert_tiny.cpp                the hardware description (below)
    bert_layout.h                GENERATED; says where each weight array starts in the two weight memories
    tb_bert_tiny.cpp             the TESTBENCH: loads weights, runs the 6 + 872 sentences, compares, prints PASS.
                                 With a second argument 0-5 it runs only that one sentence (used for cosimulation)
    run_hls.tcl, run_steps.txt   command-line version of section 4 (optional)
```

**`weights/*.mem`.** Plain text, one hex value per line. Names: `l0_q_w` = layer 0, query, weights
(128x128 = 16,384 lines, each two hex digits = one signed byte; `e2` = -30); `_b` biases; `_m` the
multipliers M from section 2; `_mc`/`_bc` LayerNorm per-column constants; `_lut` the GELU/tanh tables;
`emb_*` the embedding tables; `pool_*`, `cls_*` pooler and classifier.

**`vectors/s0..s5`.** The answer key. `ids.mem` is the input (s0: `0065 0b67 03f4 0066` = 101, 2919,
1012, 102). Then one file per stage in the order the data flows: `emb_out`, `l0.q`, `l0.k`, `l0.v`,
`l0.scores`, `l0.probs`, `l0.ctx`, `l0.o`, `l0.res1`, `l0.ln1`, `l0.ffn1`, `l0.gelu`, `l0.ffn2`,
`l0.res2`, `l0.ln2`, the same for `l1.*`, then `pool_pre`, `pool_out`, `logits`. s0 is "bad ." (4
tokens), so its files are short enough to read: `l0.q.mem` has 512 lines = 4 tokens x 128, and
`l0.scores.mem` has 32 = 2 heads x 4 x 4. Its `logits.mem` is `3572`, `d266` = 13682, -11674; the real
logits are these times 1.61e-4 = 2.207, -1.883, so class 0 (negative) wins, which is the right label.
If a hardware version ever fails, the first stage file that differs tells you where the bug is.

| sentence | tokens | label | hardware says | note |
|---|---|---|---|---|
| s0 "bad ." | 4 | negative | negative | shortest |
| s1 "it 's one of those baseball pictures..." | 55 | positive | positive | longest |
| s2 "zhang ... has done an amazing job..." | 25 | positive | positive | median |
| s3 "the special effects and many scenes..." | 47 | positive | positive | |
| s4 "well-nigh unendurable ..." | 32 | negative | negative | |
| s5 "i 've always dreamed of attending cannes..." | 26 | negative | **positive** | wrong, but the float PyTorch model is wrong too, so hardware = PyTorch |

**`hls/bert_tiny.cpp`, function by function** (each is one row of SPEC.md)

| function (line) | does |
|---|---|
| `rq` (28) | the rescale formula of section 2 |
| `dense` (33) | one matrix multiplication: for each token and output column, add up `x * weight`, add the bias, call `rq` |
| `isqrt` (46) | exact integer square root, one result bit at a time (used by LayerNorm) |
| `layernorm` (56) | mean, variance, square root, divide, per-column scale and shift, per token |
| `softmax_row` (81) | integer softmax of one row of scores |
| `attention` (102) | for each head and token: scores against all tokens, `softmax_row`, mix the v vectors |
| `residual` (137) | add the layer input back onto the layer output |
| `encoder_layer` (147) | the whole box of section 1 (Q,K,V -> attention -> output -> add -> LayerNorm -> feed-forward -> add -> LayerNorm) |
| `bert_tiny` (183) | embedding, 2 x `encoder_layer`, pooler, tanh, classifier. This is the top function that becomes hardware. |

Everything wrapped in `#ifndef __SYNTHESIS__` (the "taps", `g_taps`, `TAP2`) is for the testbench
only: it copies every stage's values out so they can be compared with the answer key. Vitis HLS
removes it when it synthesizes.

**Weights are not stored inside the design.** `bert_tiny` receives two pointers, `w8` (all int8
data: matrices, embedding tables, lookup tables; 4,383,229 bytes) and `p32` (all int32 data: biases,
M multipliers, LayerNorm constants; 6,151 words). In hardware these become two AXI master ports
that read from external memory. `bert_layout.h` gives each array's start position inside those two
memories. The current code reads them one value at a time, which is one reason it is slow (section 6).

---------------------------------------------------------------------------------------------------

## 4. Doing it yourself in the Vitis HLS GUI

### 4.0 Your part is already installed: nothing to download

I checked in Vivado 2023.1 on this machine: `xcu250-figd2104-2L-e` is installed, with 1,728,000 LUTs,
3,456,000 flip-flops, 12,288 DSPs, 2,688 block RAMs (36 Kb) and 1,280 UltraRAMs. (`xcvu19p` is not
installed here; that is why we use the U250.) If Vitis ever says a part is "not installed", the part
name is mistyped (it is `2L`, capital L) or device support was removed; in Vivado, "Help > Add Design Tools or
Devices" is where more devices are installed.

### 4.1 Start the GUI

Open a terminal in a scratch folder (NOT inside Project/, tools drop log files into the folder they start in):

```
mkdir -p ~/hls_run && cd ~/hls_run
vitis_hls
```
If `vitis_hls` is not found: `source /tools/Xilinx/Vitis_HLS/2023.1/settings64.sh` first.

### 4.2 Create the project (New Project wizard)

Click **Create Project** on the welcome page (or **File > New Project**).

1. **Project name / location:** name `bert_tiny_prj`, location `~/hls_run`. **Next**.
2. **Add/Remove Files:** **Add Files...** and pick `Project/hls/bert_tiny.cpp`.
   Click **Browse...** beside **Top Function** and choose `bert_tiny`. **Next**.
   (The headers `bert_tiny.h` and `bert_layout.h` are found automatically because they sit next to
   the .cpp; I tested with only the two .cpp files added. Adding the headers as well is harmless.)
3. **Add/Remove Testbench Files:** **Add Files...**, pick `Project/hls/tb_bert_tiny.cpp`. No data files
   needed; the testbench gets the data folder as an argument in 4.3. **Next**.
4. **Solution Configuration:**
   - Solution name: `solution1` (keep).
   - Clock period: `10` (ns, i.e. 100 MHz). Leave uncertainty blank (default is 27% = 2.7 ns).
   - Part selection: click the **...** button. In the Device Selection dialog use the **Parts** tab, type
     `xcu250` in the search box, select **xcu250-figd2104-2L-e**, **OK**.
   - Flow target: **Vivado IP Flow Target**.
   - **Finish**.

### 4.3 Tell C simulation two things

Open **Project > Project Settings...** and go to the **Simulation** tab.

| box | value |
|---|---|
| **Input Arguments** (the `argv` of the testbench) | `/home/hrishi/Documents/IITD/Sem3/HWDesign/Project/bert_tiny_int/hw_export` |
| **Linker Flags** | `-B/usr/bin` |

Why: the testbench needs to know where the weight files are (without this it prints `FAIL: cannot load ...`).
The linker flag is a workaround for this Ubuntu: Vitis 2023.1 ships an old linker that cannot read
the system libraries and fails with `unknown type [0x13] section .relr.dyn`; `-B/usr/bin` makes
it use the system linker instead. I tested both: with the flag it passes, without it the compile fails.
No other compiler flags are needed. If your GUI shows these two boxes in the dialog that opens when
you click **Run C Simulation** instead of in Project Settings, fill them there.

### 4.4 Run C simulation (does the C++ give the right numbers?)

**Project > Run C Simulation** (or **Flow Navigator** on the left > **C Simulation** > **Run**), then **OK**
in the dialog. It runs 6 sentences with every stage checked, then all 872 validation sentences; expect
somewhere between tens of seconds and a couple of minutes. The console should end with:

```
loaded 59 arrays: w8 4383229 bytes, p32 6151 words
s0: n= 4 logits=[13682, -11674]  all stages match
s1: n=55 logits=[-9310, 8589]  all stages match
s2: n=25 logits=[-15646, 14669]  all stages match
s3: n=47 logits=[-12755, 11812]  all stages match
s4: n=32 logits=[13041, -10956]  all stages match
s5: n=26 logits=[-7015, 7633]  all stages match
validation set: 872 sentences, 0 logit mismatches, accuracy 83.49%
PASS: bit-exact match with the Python reference (981444 stage values compared)
INFO: [SIM 211-1] CSim done with 0 errors.
```
Compare your lines with these. `PASS` means: every number the C++ produced equals the Python reference.
To see that the test can fail, change one thing in `bert_tiny.cpp` (e.g. delete the `+ ((int64_t)1 << (SH - 1))`
rounding term inside `rq`), run again, and look at the `MISMATCH` lines; put it back afterwards.

### 4.5 Run C synthesis (what hardware does it become, and how big is it?)

**Solution > Run C Synthesis > Active Solution** (or the **C Synthesis** toolbar button / Flow
Navigator), **OK**. About a minute. The **Synthesis Summary** report opens by itself. The same
information is in text form at `~/hls_run/bert_tiny_prj/solution1/syn/report/bert_tiny_csynth.rpt`.

What to look at, and what I got for this design on `xcu250-figd2104-2L-e`. **These are HLS's quick
estimates and they are loose; the real numbers from Vivado synthesis are in 4.5b below and are the ones to put in the report.**

| item | where | value |
|---|---|---|
| Clock | Performance Estimates > Timing | target 10.00 ns, estimated 7.30 ns (so about 137 MHz is possible), uncertainty 2.70 |
| Latency | Performance Estimates > Latency | shows `?`: the number of tokens `n` is only known at run time, so the tool cannot add it up |
| LUT | Utilization Estimates | 36,781 of 1,728,000 (2%) |
| Flip-flops (FF) | | 31,177 of 3,456,000 (<1%) |
| DSP | | 117 of 12,288 (<1%) |
| BRAM_18K | | 60 of 5,376 (1%). Note the unit is **18 Kb halves**, so this is 30 of the 2,688 36-Kb blocks |
| URAM | | 0 |

Per sub-module (the "Instance" table in the same report): `encoder_layer` 22,747 LUT / 17,549 FF /
90 DSP / 44 BRAM_18K; inside it `attention` 6,515 LUT / 53 DSP; `layernorm` is a separate module of 8,452 LUT / 9,540 FF / 15 DSP. The
project spec asks for resource numbers per sub-module, and this table is where they come from.

Warnings you will see and can ignore for now: "II violation" and "loop constraints were NOT satisfied"
(performance notes, the code is deliberately un-optimized) and "dangling m_axi port" (cosmetic).

### 4.5b The real numbers: Vivado synthesis of the generated Verilog

HLS only *estimates* area before any real logic synthesis. To get the real post-synthesis numbers run Vivado's
synthesis on the generated RTL: **Solution > Export RTL**, and in that dialog tick the option that runs Vivado
synthesis ("evaluate"; I used the Tcl command `export_design -flow syn`, and I have not seen the GUI dialog, so
the wording may differ). It took 8 minutes here. Results on `xcu250-figd2104-2L-e` (post-synthesis, **not**
placed and routed):

| | HLS estimate (4.5) | Vivado synthesis (real) |
|---|---|---|
| LUT | 36,781 | **10,730** (0.62% of 1,728,000) |
| FF | 31,177 | **11,777** (0.34%) |
| DSP | 117 | **146** (1.2% of 12,288) |
| Block RAM | 60 BRAM_18K | **41 tiles** = 40 RAMB36 + 2 RAMB18 (1.5% of 2,688); the Vivado summary line "BRAM: 82" counts half-tiles |
| URAM | 0 | 0 |
| clock path | 7.30 ns | 6.115 ns (target 10 ns: met) |

HLS over-estimated logic by about 3x and under-estimated DSPs and BRAM. Where the block RAM goes (from
`impl/report/verilog/bert_tiny_utilization_hierarchical_synth.rpt`): 40 RAMB36 are all *activation buffers*
(the intermediate tables of section 1): inside `encoder_layer` q 2, k 2, v 2, ctx 2, a 2, u 8, g 8, y 4, res 4 = 34,
and in the top level h 2, x 4; the other 2 RAMB18 are the AXI read FIFOs. **No weights are on chip.** Logic used as
memory is small: 727 of the 10,730 LUTs (188 as small RAMs, 539 as shift registers); the flip-flops are pipeline
registers and counters. Per module (real): `encoder_layer` 6,152 LUT / 6,034 FF / 34 RAMB36 / 119 DSP, of which
`attention` 1,973 LUT / 82 DSP and `layernorm` 2,061 LUT / 15 DSP (a third of that is one 30-bit divider).

### 4.6 Compare before/after later

For every optimization, make a **new solution** (**Project > New Solution...**) instead of editing
`solution1`; each keeps its own reports, so you can show baseline vs optimized numbers in the report
and slides. To change the part or clock period of an existing solution: **Solution > Solution Settings...**

### 4.7 If it goes wrong

| symptom | cause / fix |
|---|---|
| `unknown type [0x13] section .relr.dyn`, then `csim_design failed: compilation error(s)` | Linker Flags box is empty: set `-B/usr/bin` (4.3) |
| `FAIL: cannot load ...` on the first line | Input Arguments path wrong or empty (4.3) |
| `Part '...' is not installed` | part name mistyped, use `xcu250-figd2104-2L-e` |
| the GUI project will not behave | run the script version from `~/hls_run` (`vitis_hls -f .../hls/run_hls.tcl`, see `hls/run_steps.txt`), then **File > Open Project** on `~/hls_run/bert_tiny_prj` |
| stray `vivado.jou` / `vivado.log` files in a folder | the tool was started inside that folder; harmless, delete them |

### 4.8 C/RTL cosimulation: the generated Verilog, simulated in Vivado's simulator (xsim)

C simulation runs the **C++**. The spec's demo is a *behavioral simulation* of the **hardware**. For HLS
that is **C/RTL cosimulation**: the tool turns `bert_tiny` into Verilog, runs your testbench against it in
xsim (the simulator that comes with Vivado), and checks that the Verilog gives the same output as the C++.
(**Solution > Export RTL** is a separate step that packages the Verilog as an IP for Vivado.)

**It must be one sentence.** Cosimulation re-runs *every* call the testbench makes to `bert_tiny` in the
RTL simulator. Our full testbench makes 878 calls, far too many. So the testbench takes an optional
second argument, the sentence number 0-5; with it, it makes exactly one call and checks only the 2 logits.

Steps (done and verified here with the equivalent Tcl commands; not clicked through in the GUI):

1. **Project > Project Settings > Simulation > Input Arguments:** add ` 0` after the path, so it reads
   `/home/hrishi/Documents/IITD/Sem3/HWDesign/Project/bert_tiny_int/hw_export 0`
   (`0` = "bad .", 4 tokens, the shortest). Keep Linker Flags `-B/usr/bin`. Remove the ` 0` again when you want
   the full C simulation of 4.4.
2. Run C synthesis first (4.5); cosimulation simulates the Verilog that synthesis wrote.
3. **Solution > Run C/RTL Cosimulation.** In the dialog: Verilog, simulator = Vivado Simulator (xsim), Dump Trace =
   none (the default), then **OK**. If this dialog has its own Input Arguments / Linker Flags boxes, fill them
   exactly as in 4.3 (including the ` 0`).
4. Wait. It took 4.5 minutes here for the whole run (about 1 minute for synthesis, the rest for xsim).
   The console should contain:

```
single sentence s0: n=4 logits=[13682, -11674] expected=[13682, -11674]
PASS: logits match the Python reference
INFO: [COSIM 212-323] Starting verilog simulation.
// RTL Simulation : 1 / 1 [n/a] @ "19038165000"
INFO: [COSIM 212-1000] *** C/RTL co-simulation finished: PASS ***
```

**What I measured (sentence s0, xcu250-figd2104-2L-e, 10 ns clock):**

| item | value |
|---|---|
| result | PASS |
| hardware latency for "bad ." | **1,903,802 clock cycles** = 19.0 ms at 100 MHz |
| report | `solution1/sim/report/bert_tiny_cosim.rpt` |
| RTL output | `solution1/sim/tv/rtldatafile/rtl.bert_tiny.autotvout_logits.dat`: `3572 d266` = 13682, -11674, written by the simulator, byte-identical to the C++ output file |
| simulator speed | about 9,000 clock cycles per second, 208 s of CPU, 300 MB of memory; the `sim/` folder is 103 MB |

So the measured cycle count agrees with the estimate from section 6 (about 1.2 cycles per multiply-add):
a 25-token sentence is roughly 12 million cycles, so its cosimulation would take about 20-25 minutes
(my extrapolation, not measured). Do not cosimulate the 55-token sentence s1 until the design is faster.

**Waveforms** (to look at signals inside the hardware) need Dump Trace set to `all`; that is slower and
needs much more disk. I have not tried it.

**A problem cosimulation found (and I fixed):** HLS copies the C++ variable names into the Verilog. My
`layernorm` had a variable called `var`, which is a reserved word in SystemVerilog, so xsim refused to compile
the generated file (`syntax error near 'var'`). C simulation and synthesis never noticed. It is renamed to
`variance`; no number changed (the full 872-sentence test still passes). If you ever see a similar error
in a generated `.v` file, rename the C++ variable.

---------------------------------------------------------------------------------------------------

## 5. Questions to ask the instructor (cheap to ask, risky to guess)

1. Is HLS (C++ synthesized by Vitis HLS) acceptable, and does C/RTL cosimulation count as the
   "behavioral simulation in Vivado" for the demo?
2. May the token-embedding lookup and its LayerNorm be treated as pre-processing in software?
3. The demo wants "PyTorch outputs in the same quantized format". Is our integer reference
   (`int_ref.py`, bit-for-bit equal to the hardware) acceptable for that, or should the PyTorch side be a
   PyTorch quantized model?
4. The target is `xcu250-figd2104-2L-e`; confirm that the resource report should use this part.
5. Is it acceptable that the weights sit in external memory (read over AXI), or must the design keep them on
   chip? This decides whether BRAM/URAM (about 951 BRAM36 or 119 URAM for all weights) counts in our resource report.

---------------------------------------------------------------------------------------------------

## 6. Why it is slow and what optimizing means

The baseline does about **one multiply-add per clock cycle**: a 128x128 dense layer takes about
19,500 cycles per token (128 x 128 = 16,384 MACs plus overhead), against 12,288 DSPs on the chip that
could work in parallel. Roughly 10-12 million cycles per 25-token sentence, about 0.1 s at 100 MHz (my
estimate from the report; the tool itself cannot total it). Typical improvements, each worth
documenting with before/after numbers because the project marks "decisions" and "optimizations":

1. **Compute more at once:** unroll the inner loop so many multiply-adds happen per cycle (more DSPs).
2. **Read weights in bursts / keep them on chip** instead of one value at a time from external memory.
3. **Narrower types:** use the exact bit widths from `hw_export/bitwidths.txt` instead of 32/64-bit.
4. **Pipeline** the loops so each cycle starts new work.

After every change, run C simulation: the testbench must still say `PASS`. If a single number changes,
it fails; that is the safety net.

A suggested reading order: section 1 (20 min), the table in section 2 (20 min), open `bert_tiny.cpp`
next to the `encoder_layer` box in section 1 (30 min), then section 4 in the GUI (30 min).

---------------------------------------------------------------------------------------------------

## 7. What the software does, and where the memory lives

**What is in software (the testbench side) and what is in hardware (`bert_tiny`).**

| step | where |
|---|---|
| text -> lower case -> word pieces -> token ids, with `[CLS]`=101 first and `[SEP]`=102 last (the tokenizer) | **software**, done once in Python; the ids are stored in `ids.mem` / `val_logits.txt` and the testbench only reads them |
| loading the weights into the two memories `w8` / `p32` | **software** (stands in for filling the board's external memory) |
| look up word row + position row + token-type row, put them on one scale, add | **hardware** (`bert_tiny.cpp` lines 190-200) |
| embedding LayerNorm, both encoder layers, pooler, tanh, classifier | **hardware** |
| comparing the 2 logits (bigger one = class), checking against the reference | **software** (testbench) |

So the hardware's input is **token ids plus the count n**, not embedding vectors. Tokenizing is the only real
pre-processing we push to software.

**Where the memory is** (real Vivado numbers, section 4.5b):
- Weights (35 Mb of int8 data, 89% of it the word-embedding table) are **not on chip**; they are read from external
  memory over the two AXI ports. That is why block RAM looks small.
- Block RAM (41 tiles, 1.5% of the device) holds the **intermediate activation buffers** only.
- Logic cells are used for computing, not storage (727 of 10,730 LUTs act as memory).

If weights were stored on chip instead (a design decision to take when optimizing; all sizes are int8):

| what | size | BRAM36 blocks (36 Kb) | URAM blocks (288 Kb) |
|---|---|---|---|
| word table | 31.25 Mb | 848 (32% of U250) | 106 (8%) |
| position table, rows actually used (64) | 0.07 Mb | 2 | 1 |
| position table as stored now (512 rows) | 0.52 Mb | 15 | 2 |
| all int8 data | 35.07 Mb | 951 (35%) | 119 (9%) |
| (VU19P for comparison) all int8 data | | 46% of its BRAM | 39% of its URAM |

Rule of thumb for the three kinds of on-chip memory: flip-flops (1 bit each, fastest and most flexible, but
expensive) and LUT-RAM (about 64 bits per LUT) suit tiny tables of a few hundred bytes; block RAM (36 Kb, 2 ports)
and URAM (288 Kb) suit anything bigger. Speed comes from *how many values can be read per cycle*, which means splitting
an array across many blocks; so a faster design uses **more** block RAM, not less.
