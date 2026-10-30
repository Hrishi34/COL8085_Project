# BERT-tiny SST-2 INT8 accelerator (Vitis HLS, `xcu250-figd2104-2L-e`)

## Contents

- `hls/bert_tiny.cpp` - the design: HLS C++ for the whole model (top function `bert_tiny`)
- `hls/bert_tiny.h` - top-function signature and size constants
- `hls/bert_layout.h` - where each weight / constant sits in the weight memories
- `hls/tb_bert_tiny.cpp` - C testbench: checks every stage of 6 sentences and the logits of all 872 validation sentences
- `hls/run_opt.tcl` - runs C simulation, synthesis and cosim setup
- `bert_tiny_int/fetch.py` - downloads the model and the SST-2 data
- `bert_tiny_int/ptq.py` - float / fake-quant model, calibration, accuracy table
- `bert_tiny_int/int_ref.py` - integer-only reference model that the hardware matches bit for bit
- `misc/hw_export/` - `weights/` weights and constants (.mem), `vectors/` expected per-stage values of 6 sentences, `regression/` expected logits of all 872 sentences


## Run

Vitis HLS 2023.1:

```
cd hls
vitis_hls -f run_opt.tcl
```

It runs C simulation, C synthesis (5 ns clock) and cosim setup, with `misc/hw_export` as test data.
Results: `hls/bert_tiny_prj/sol2_pragmas/syn/report/bert_tiny_csynth.rpt`, Verilog in `.../syn/verilog/`.

If csim fails to link on Linux (`ld: ... .relr.dyn`), add `-ldflags "-B/usr/bin"` to the `csim_design` line.

## Expected output

C simulation:

```
PASS: bit-exact match (981444 stage values compared)
```

Synthesis, latency of `bert_tiny` (worst case, 64 tokens):

```
Latency (cycles)  min 130165   max 1316140
```
