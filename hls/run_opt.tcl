# run_opt.tcl - C-Sim, C-Synthesis, and RTL Co-Simulation
set hls_dir    [file dirname [file normalize [info script]]]
set export_dir [file normalize "$hls_dir/../bert_tiny_int/hw_export"]

if {![file exists $export_dir] && [file exists "$hls_dir/weights"]} {
    set export_dir "$hls_dir/weights"
}

open_project -reset bert_tiny_prj
set_top bert_tiny

add_files     "$hls_dir/bert_tiny.cpp"    -cflags "-I$hls_dir -std=c++14"
add_files -tb "$hls_dir/tb_bert_tiny.cpp" -cflags "-I$hls_dir -std=c++14"

if {[file exists "$hls_dir/weights"]} {
    add_files -tb "$hls_dir/weights"
}

open_solution -reset sol2_pragmas -flow_target vivado
set part "xcu250-figd2104-2L-e"
if {[info exists ::env(PART)]} { set part $::env(PART) }
set_part $part
create_clock -period 5 -name default

# 1. C-Simulation
csim_design -argv "$export_dir"

# 2. C-Synthesis
csynth_design

# 3. Generate RTL Co-Simulation scripts without launching XSIM yet (-setup)
cosim_design -setup -argv "$export_dir 0" -trace_level all -wave_debug -tool xsim

# 4. Patch the auto-generated bert_tiny.tcl script for XSIM
set sim_dir "$hls_dir/bert_tiny_prj/sol2_pragmas/sim/verilog"
set xsim_tcl "$sim_dir/bert_tiny.tcl"

if {[file exists $xsim_tcl]} {
    set fp [open $xsim_tcl r]
    set content [read $fp]
    close $fp

    # Automatically display logits_d1 and logits_d0 in Signed Decimal (-radix dec) in the waveform
    regsub -all {(logits_d[01][^\n]*-radix )hex} $content {\1dec} content

    # Remove 'quit' if present so the GUI stays open
    regsub -all {\mquit\M} $content "" content

    # Append the puts command right after 'run all'
    append content "\nputs \"========================================================\"\n"
    append content "set l0 \[get_value -radix dec /apatb_bert_tiny_top/AESL_inst_bert_tiny/logits_d1\]\n"
    append content "set l1 \[get_value -radix dec /apatb_bert_tiny_top/AESL_inst_bert_tiny/logits_d0\]\n"
    append content "puts \"RTL Final Logits: \\\[\$l0, \$l1\\\] -> \[expr {\$l1 > \$l0 ? \"POSITIVE (1)\" : \"NEGATIVE (0)\"}\]\"\n"
    append content "puts \"========================================================\"\n"

    set fp [open $xsim_tcl w]
    puts $fp $content
    close $fp
}

# 5. Patch run_xsim.bat to launch the Vivado XSIM GUI and execute it
set bat_file "$sim_dir/run_xsim.bat"
if {[file exists $bat_file]} {
    set fp [open $bat_file r]
    set bat_content [read $fp]
    close $fp

    # Add -gui flag to the xsim call if not already present
    regsub {xsim\.bat([^\n]*)-tclbatch} $bat_content {xsim.bat -gui\1-tclbatch} bat_content

    set fp [open $bat_file w]
    puts $fp $bat_content
    close $fp

    cd $sim_dir
    exec cmd.exe /c run_xsim.bat >@stdout 2>@stderr
    cd $hls_dir
}

exit
