# run_opt.tcl - C-Sim and Synthesis for Stage 1 (Pragmas Only)
set hls_dir    [file dirname [file normalize [info script]]]
set export_dir [file normalize "$hls_dir/../bert_tiny_int/hw_export"]

# ADD -reset HERE to clear out old baseline files
open_project -reset bert_tiny_prj
set_top bert_tiny

# Load ONLY the NEW optimized file
add_files     "$hls_dir/bert_tiny.cpp"    -cflags "-I$hls_dir -std=c++14"
add_files -tb "$hls_dir/tb_bert_tiny.cpp" -cflags "-I$hls_dir -std=c++14"

# Create a fresh solution folder for the optimized build
open_solution -reset sol2_pragmas -flow_target vivado
set part "xcu250-figd2104-2L-e"
if {[info exists ::env(PART)]} { set part $::env(PART) }
set_part $part
create_clock -period 5 -name default

# 1. Run C-Simulation to prove the pragmas are 100% bit-exact
csim_design -argv "$export_dir"

# 2. Run C-Synthesis to generate the new Latency and Resource report
csynth_design
exit
