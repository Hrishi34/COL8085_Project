# Vitis HLS 2023.1:  vitis_hls -f run_hls.tcl         (C simulation)
#                    RUN_CSYNTH=1 vitis_hls -f run_hls.tcl   (C simulation + synthesis)
#                    SENTENCE=0 RUN_COSIM=1 vitis_hls -f run_hls.tcl   (one sentence: C sim + synthesis + C/RTL cosim)
# Run it from a scratch directory: it creates the project folder bert_tiny_prj in the current dir.
# Target part: PART env var, default xcu250-figd2104-2L-e (the part the group decided on; installed with Vivado 2023.1).
set hls_dir    [file dirname [file normalize [info script]]]
set export_dir [file normalize "$hls_dir/../bert_tiny_int/hw_export"]
open_project -reset bert_tiny_prj
set_top bert_tiny
add_files    "$hls_dir/bert_tiny.cpp"    -cflags "-I$hls_dir -std=c++14"
add_files -tb "$hls_dir/tb_bert_tiny.cpp" -cflags "-I$hls_dir -std=c++14"
open_solution -reset sol1 -flow_target vivado
set part "xcu250-figd2104-2L-e"
if {[info exists ::env(PART)]} { set part $::env(PART) }
set_part $part
create_clock -period 10 -name default
# -B/usr/bin: use the system linker; Vitis 2023.1 bundles a binutils that cannot read Ubuntu 24.04 libs
# SENTENCE=0..5 : run only that one test sentence (needed for cosim, which is far too slow for all 878)
set tb_argv $export_dir
if {[info exists ::env(SENTENCE)]} { append tb_argv " $::env(SENTENCE)" }
csim_design -ldflags "-B/usr/bin" -argv $tb_argv
if {[info exists ::env(RUN_CSYNTH)] || [info exists ::env(RUN_COSIM)]} { csynth_design }
# RUN_COSIM=1 : C/RTL cosimulation with xsim (use together with SENTENCE=0)
if {[info exists ::env(RUN_COSIM)]} { cosim_design -tool xsim -ldflags "-B/usr/bin" -argv $tb_argv }
# RUN_SYN=1 : also run Vivado synthesis on the generated RTL (about 8 minutes); gives the REAL LUT/FF/DSP/BRAM numbers,
# in bert_tiny_prj/sol1/impl/report/verilog/ (the HLS numbers from csynth are only rough estimates)
if {[info exists ::env(RUN_SYN)]} { export_design -flow syn -rtl verilog }
exit
