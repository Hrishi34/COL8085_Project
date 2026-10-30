// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2022.1 (64-bit)
// Tool Version Limit: 2022.04
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// ==============================================================
`timescale 1ns/1ps
module bert_tiny_control_s_axi
#(parameter
    C_S_AXI_ADDR_WIDTH = 6,
    C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          ACLK,
    input  wire                          ARESET,
    input  wire                          ACLK_EN,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] AWADDR,
    input  wire                          AWVALID,
    output wire                          AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0] WDATA,
    input  wire [C_S_AXI_DATA_WIDTH/8-1:0] WSTRB,
    input  wire                          WVALID,
    output wire                          WREADY,
    output wire [1:0]                    BRESP,
    output wire                          BVALID,
    input  wire                          BREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] ARADDR,
    input  wire                          ARVALID,
    output wire                          ARREADY,
    output wire [C_S_AXI_DATA_WIDTH-1:0] RDATA,
    output wire [1:0]                    RRESP,
    output wire                          RVALID,
    input  wire                          RREADY,
    output wire [63:0]                   w8,
    output wire [63:0]                   w64,
    output wire [63:0]                   p32
);
//------------------------Address Info-------------------
// 0x00 : reserved
// 0x04 : reserved
// 0x08 : reserved
// 0x0c : reserved
// 0x10 : Data signal of w8
//        bit 31~0 - w8[31:0] (Read/Write)
// 0x14 : Data signal of w8
//        bit 31~0 - w8[63:32] (Read/Write)
// 0x18 : reserved
// 0x1c : Data signal of w64
//        bit 31~0 - w64[31:0] (Read/Write)
// 0x20 : Data signal of w64
//        bit 31~0 - w64[63:32] (Read/Write)
// 0x24 : reserved
// 0x28 : Data signal of p32
//        bit 31~0 - p32[31:0] (Read/Write)
// 0x2c : Data signal of p32
//        bit 31~0 - p32[63:32] (Read/Write)
// 0x30 : reserved
// (SC = Self Clear, COR = Clear on Read, TOW = Toggle on Write, COH = Clear on Handshake)

//------------------------Parameter----------------------
localparam
    ADDR_W8_DATA_0  = 6'h10,
    ADDR_W8_DATA_1  = 6'h14,
    ADDR_W8_CTRL    = 6'h18,
    ADDR_W64_DATA_0 = 6'h1c,
    ADDR_W64_DATA_1 = 6'h20,
    ADDR_W64_CTRL   = 6'h24,
    ADDR_P32_DATA_0 = 6'h28,
    ADDR_P32_DATA_1 = 6'h2c,
    ADDR_P32_CTRL   = 6'h30,
    WRIDLE          = 2'd0,
    WRDATA          = 2'd1,
    WRRESP          = 2'd2,
    WRRESET         = 2'd3,
    RDIDLE          = 2'd0,
    RDDATA          = 2'd1,
    RDRESET         = 2'd2,
    ADDR_BITS                = 6;

//------------------------Local signal-------------------
    reg  [1:0]                    wstate = WRRESET;
    reg  [1:0]                    wnext;
    reg  [ADDR_BITS-1:0]          waddr;
    wire [C_S_AXI_DATA_WIDTH-1:0] wmask;
    wire                          aw_hs;
    wire                          w_hs;
    reg  [1:0]                    rstate = RDRESET;
    reg  [1:0]                    rnext;
    reg  [C_S_AXI_DATA_WIDTH-1:0] rdata;
    wire                          ar_hs;
    wire [ADDR_BITS-1:0]          raddr;
    // internal registers
    reg  [63:0]                   int_w8 = 'b0;
    reg  [63:0]                   int_w64 = 'b0;
    reg  [63:0]                   int_p32 = 'b0;

//------------------------Instantiation------------------


//------------------------AXI write fsm------------------
assign AWREADY = (wstate == WRIDLE);
assign WREADY  = (wstate == WRDATA);
assign BRESP   = 2'b00;  // OKAY
assign BVALID  = (wstate == WRRESP);
assign wmask   = { {8{WSTRB[3]}}, {8{WSTRB[2]}}, {8{WSTRB[1]}}, {8{WSTRB[0]}} };
assign aw_hs   = AWVALID & AWREADY;
assign w_hs    = WVALID & WREADY;

// wstate
always @(posedge ACLK) begin
    if (ARESET)
        wstate <= WRRESET;
    else if (ACLK_EN)
        wstate <= wnext;
end

// wnext
always @(*) begin
    case (wstate)
        WRIDLE:
            if (AWVALID)
                wnext = WRDATA;
            else
                wnext = WRIDLE;
        WRDATA:
            if (WVALID)
                wnext = WRRESP;
            else
                wnext = WRDATA;
        WRRESP:
            if (BREADY)
                wnext = WRIDLE;
            else
                wnext = WRRESP;
        default:
            wnext = WRIDLE;
    endcase
end

// waddr
always @(posedge ACLK) begin
    if (ACLK_EN) begin
        if (aw_hs)
            waddr <= AWADDR[ADDR_BITS-1:0];
    end
end

//------------------------AXI read fsm-------------------
assign ARREADY = (rstate == RDIDLE);
assign RDATA   = rdata;
assign RRESP   = 2'b00;  // OKAY
assign RVALID  = (rstate == RDDATA);
assign ar_hs   = ARVALID & ARREADY;
assign raddr   = ARADDR[ADDR_BITS-1:0];

// rstate
always @(posedge ACLK) begin
    if (ARESET)
        rstate <= RDRESET;
    else if (ACLK_EN)
        rstate <= rnext;
end

// rnext
always @(*) begin
    case (rstate)
        RDIDLE:
            if (ARVALID)
                rnext = RDDATA;
            else
                rnext = RDIDLE;
        RDDATA:
            if (RREADY & RVALID)
                rnext = RDIDLE;
            else
                rnext = RDDATA;
        default:
            rnext = RDIDLE;
    endcase
end

// rdata
always @(posedge ACLK) begin
    if (ACLK_EN) begin
        if (ar_hs) begin
            rdata <= 'b0;
            case (raddr)
                ADDR_W8_DATA_0: begin
                    rdata <= int_w8[31:0];
                end
                ADDR_W8_DATA_1: begin
                    rdata <= int_w8[63:32];
                end
                ADDR_W64_DATA_0: begin
                    rdata <= int_w64[31:0];
                end
                ADDR_W64_DATA_1: begin
                    rdata <= int_w64[63:32];
                end
                ADDR_P32_DATA_0: begin
                    rdata <= int_p32[31:0];
                end
                ADDR_P32_DATA_1: begin
                    rdata <= int_p32[63:32];
                end
            endcase
        end
    end
end


//------------------------Register logic-----------------
assign w8  = int_w8;
assign w64 = int_w64;
assign p32 = int_p32;
// int_w8[31:0]
always @(posedge ACLK) begin
    if (ARESET)
        int_w8[31:0] <= 0;
    else if (ACLK_EN) begin
        if (w_hs && waddr == ADDR_W8_DATA_0)
            int_w8[31:0] <= (WDATA[31:0] & wmask) | (int_w8[31:0] & ~wmask);
    end
end

// int_w8[63:32]
always @(posedge ACLK) begin
    if (ARESET)
        int_w8[63:32] <= 0;
    else if (ACLK_EN) begin
        if (w_hs && waddr == ADDR_W8_DATA_1)
            int_w8[63:32] <= (WDATA[31:0] & wmask) | (int_w8[63:32] & ~wmask);
    end
end

// int_w64[31:0]
always @(posedge ACLK) begin
    if (ARESET)
        int_w64[31:0] <= 0;
    else if (ACLK_EN) begin
        if (w_hs && waddr == ADDR_W64_DATA_0)
            int_w64[31:0] <= (WDATA[31:0] & wmask) | (int_w64[31:0] & ~wmask);
    end
end

// int_w64[63:32]
always @(posedge ACLK) begin
    if (ARESET)
        int_w64[63:32] <= 0;
    else if (ACLK_EN) begin
        if (w_hs && waddr == ADDR_W64_DATA_1)
            int_w64[63:32] <= (WDATA[31:0] & wmask) | (int_w64[63:32] & ~wmask);
    end
end

// int_p32[31:0]
always @(posedge ACLK) begin
    if (ARESET)
        int_p32[31:0] <= 0;
    else if (ACLK_EN) begin
        if (w_hs && waddr == ADDR_P32_DATA_0)
            int_p32[31:0] <= (WDATA[31:0] & wmask) | (int_p32[31:0] & ~wmask);
    end
end

// int_p32[63:32]
always @(posedge ACLK) begin
    if (ARESET)
        int_p32[63:32] <= 0;
    else if (ACLK_EN) begin
        if (w_hs && waddr == ADDR_P32_DATA_1)
            int_p32[63:32] <= (WDATA[31:0] & wmask) | (int_p32[63:32] & ~wmask);
    end
end


//------------------------Memory logic-------------------

endmodule
