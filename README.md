# BERT-Tiny FPGA Acceleration — Pragma Optimization Branch

This branch contains our Stage 1 hardware optimization for the **BERT-Tiny inference engine** on the **Xilinx Alveo U250 FPGA** (`xcu250-figd2104-2L-e`) using **Vitis HLS 2022.1 / 2023.1**.

The goal of this branch is to evaluate a pure-pragma optimization approach (`sol2_pragmas`) against our original baseline (`sol1`) to measure throughput gains, resource utilization (DSPs, BRAMs, LUTs), and latency before merging to `main`.

---

## 📁 What's Included in This Branch

* **`bert_tiny.cpp`**: Our Stage 1 optimized version featuring loop pipelining (`II=1`), loop unrolling (`factor=8`), array partitioning (`cyclic factor=8`), AXI bus widening (`max_widen_bitwidth=64`), and loop trip-counts.
* **`bert_tiny_baseline.cpp`**: Our original baseline code with added loop trip-counts (`LOOP_TRIPCOUNT`) to ensure fair, exact latency calculations during reporting.
* **`run_opt.tcl`**: A new Vitis HLS automation script configured to compile and synthesize the optimized solution (`sol2_pragmas`).
* **`run_hls.tcl`**: The original Tcl script used to compile and synthesize the baseline solution (`sol1`).

---

## 🚀 How to Run and Compare Both Solutions

Follow these steps in your Vitis HLS environment to run C-Simulation, perform C-Synthesis, and generate side-by-side comparison reports.

### Step 1: Open Vitis HLS Command Prompt

Open your terminal or Vitis HLS Command Prompt and navigate to the `hls` directory of the project:

```cmd
cd path/to/bert-tiny-sst2-version1/hls

```

### Step 2: Run the Baseline Solution (`sol1`)

To run C-Simulation and generate the baseline hardware synthesis report (`sol1`), execute:

```cmd
set RUN_CSYNTH=1
vitis_hls -f run_hls.tcl

```

* *Verification:* Check that the console prints `PASS: bit-exact match with the Python reference`.

### Step 3: Run the Pragma-Optimized Solution (`sol2_pragmas`)

To run C-Simulation (proving 100% bit-exact accuracy across all 872 test sentences) and generate the optimized hardware synthesis report (`sol2_pragmas`), execute:

```cmd
vitis_hls -f run_opt.tcl

```

* *Verification:* Check that the console prints `PASS: bit-exact match` and successfully finishes `csynth_design`.

---

## 📊 Where to Find and Compare the Reports

Once both scripts finish executing, Vitis HLS will have generated two separate solution folders inside `bert_tiny_prj/`. You can open and compare the synthesis summary reports side-by-side:

1. **Baseline Report (`sol1`):**
```text
bert_tiny_prj/sol1/syn/report/bert_tiny_csynth.rpt

```


2. **Optimized Report (`sol2_pragmas`):**
```text
bert_tiny_prj/sol2_pragmas/syn/report/bert_tiny_csynth.rpt

```



### Key Performance Metrics to Compare:

* **Total Latency ($n=25$ avg sentence length):** Compare how many clock cycles the full model takes (`sol1` ~30.09M cycles vs. `sol2_pragmas` ~6.35M cycles).
* **Sub-Module Latency:** Inspect `attention` and `encoder_layer` latency reductions.
* **Resource Utilization:** Review changes in **DSPs**, **BRAM_18K**, **LUTs**, and **Flip-Flops** against the Alveo U250 budget to ensure we stay well within chip resource limits.

---

## 💡 Summary of Results (Why We Should Merge)

* **Performance:** The pragma-optimized design achieves a **4.74$\times$ overall speedup** (cutting latency from ~30M to ~6.35M cycles) with **zero timing violations** (maintaining an estimated Fmax of ~137 MHz against our 100 MHz target).
* **Resource Cost:** Consumes only **1% of available BRAMs** (104/5376), **1% of DSPs** (154/12288), and **2% of LUTs** (50,470/1728000), leaving the rest of the Alveo U250 chip open.
* **Accuracy:** Maintains **100% bit-exact parity** with the Python reference model (981,444 intermediate values verified).

