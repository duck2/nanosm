// nanosm issue loop (16 warps, 2 RF banks, 3-cycle read window, 6 depbars, 8 credits).
// Tracks src/machine/issue.cpp and its drivers at master (RFC21 two-bank window, RFC22
// single-instruction fetch with strict landing, greedy-then-highest-warp pick).
//
// Every combinational piece is a keep_hierarchy leaf of at most 6 inputs and 1 output so
// Yosys XC7 maps each leaf to one LUT6 and reports honest register-to-register depth.
//
// Input ports are grouped by timing class:
//   - Registered (Q-only) inputs from other units
//   - SAME-CYCLE inputs from other units' decisions of this cycle (marked `// SAME-CYCLE`)

module issue #(
    parameter int WARPS             = 16,
    parameter int RF_BANKS          = 2,
    parameter int RF_WINDOW         = 3,
    parameter int DEPBARS           = 6,
    parameter int SFU_OCCUPANCY     = 4,   // ceil(lanes / sfu.lanes)
    parameter int ALU_WRITE_DELAY   = 6,   // issue_to_operands + core.alu_latency_cycles
    parameter int FPU_WRITE_DELAY   = 9,   // issue_to_operands + core.fadd_latency_cycles
    parameter int SFU_WRITE_DELAY   = 16,  // issue_to_operands + timing.sfu
    parameter int CAP_TMA_QUEUE     = 4,
    parameter int CAP_MMA_QUEUE     = 2,
    parameter int CAP_ACC_LD        = 1,
    parameter int CAP_ACC_ST        = 1,
    parameter int CAP_READ_QUEUE    = 4,
    parameter int CAP_WRITE_QUEUE   = 4,
    parameter int CAP_LSU_QUEUE     = 4,
    parameter int CAP_TMA_STORE_REC = 4,
    parameter int RF_ASYNC_WRITERS  = 5    // writeback(2), atomic_return, load_buffer, acc_ld
) (
    input  logic                            clk,
    input  logic                            rst,

    // ---- Registered (Q-only) inputs: front-end instruction buffers (head & next) ----
    input  logic [WARPS-1:0]                buf_has_head_q,   // buffer.size() >= 1
    input  logic [WARPS-1:0]                buf_has_next_q,   // buffer.size() >= 2
    input  logic [WARPS*5-1:0]              h_stall_q,        // head.control.stall
    input  logic [WARPS*DEPBARS-1:0]        h_wait_mask_q,    // head.control.wait_mask
    input  logic [WARPS*DEPBARS-1:0]        h_raise_mask_q,   // head set_depbar | read_depbar mask
    input  logic [WARPS*2-1:0]              h_shmem_kind_q,   // 0=none, 1=read, 2=write, 3=fence
    input  logic [WARPS*2-1:0]              h_write_cls_q,    // 0=none, 1=ALU, 2=FPU, 3=SFU
    input  logic [WARPS-1:0]                h_write_bank_q,   // head fixed RF write bank
    input  logic [WARPS*2-1:0]              h_reads_b0_q,     // head distinct RF reads in bank 0
    input  logic [WARPS*2-1:0]              h_reads_b1_q,     // head distinct RF reads in bank 1
    input  logic [WARPS*10-1:0]             h_needs_q,        // head global needs [9:0] (see below)
    input  logic [WARPS*2-1:0]              h_urf_later_q,    // head URF rounds after round 0 (0..2)
    input  logic [WARPS-1:0]                h_is_halt_q,      // head unit == halt
    input  logic [WARPS-1:0]                h_holds_branch_q, // head bra / bra.uni / sync (not ssy)
    input  logic [WARPS-1:0]                h_is_probe_q,     // head mbar.test_wait / mbar.try_wait

    input  logic [WARPS*DEPBARS-1:0]        n_wait_mask_q,    // next.control.wait_mask
    input  logic [WARPS*2-1:0]              n_shmem_kind_q,   // next shmem order kind
    input  logic [WARPS*2-1:0]              n_write_cls_q,    // next fixed RF write class
    input  logic [WARPS-1:0]                n_write_bank_q,   // next fixed RF write bank
    input  logic [WARPS*2-1:0]              n_reads_b0_q,     // next distinct RF reads in bank 0
    input  logic [WARPS*2-1:0]              n_reads_b1_q,     // next distinct RF reads in bank 1
    input  logic [WARPS*10-1:0]             n_needs_q,        // next global needs [9:0]

    // ---- Registered (Q-only) inputs: 1-cycle-late clears, bubble request, launch ----
    input  logic [WARPS*DEPBARS-1:0]        depbar_q_nonzero, // depbar_.cur()[w][bar] != 0
    input  logic [WARPS-1:0]                shmem_q_reads_nz, // shmem_counts_.cur()[w].reads != 0
    input  logic [WARPS-1:0]                shmem_q_writes_nz,// shmem_counts_.cur()[w].writes != 0
    input  logic [WARPS-1:0]                shmem_q_nar_nz,   // shmem_counts_.cur()[w].not_at_ram != 0
    input  logic [RF_BANKS-1:0]             rf_read_denied_q, // rf_read_policy_.cur()[b].denied != 0
    input  logic                            launch_tma_credit_q, // cycle-0 launch-copy TMA credit

    // ---- SAME-CYCLE inputs from other units' decisions of this cycle ----
    input  logic [WARPS-1:0]                branch_redirect,  // SAME-CYCLE: resolve_branch taken redirect
    input  logic [WARPS-1:0]                mbar_probe_return,// SAME-CYCLE: deliver_shmem_read probe back
    input  logic [WARPS-1:0]                mbar_slot_take,   // SAME-CYCLE: advance_shmem_sides try_wait pop
    input  logic [WARPS-1:0]                mbar_slot_clear,  // SAME-CYCLE: completed_waits (wake/probe/timeout)
    input  logic [1:0]                      credit_ret_tma_q, // SAME-CYCLE: Credit::tma_queue returns (0..2)
    input  logic [1:0]                      credit_ret_mma_q, // SAME-CYCLE: Credit::mma_queue returns (0..2)
    input  logic                            credit_ret_acc_ld,// SAME-CYCLE: Credit::acc_ld return (0..1)
    input  logic                            credit_ret_acc_st,// SAME-CYCLE: Credit::acc_st return (0..1)
    input  logic [1:0]                      credit_ret_read_q,// SAME-CYCLE: Credit::read_queue returns (0..2)
    input  logic [1:0]                      credit_ret_write_q,// SAME-CYCLE: Credit::write_queue returns (0..2)
    input  logic [1:0]                      credit_ret_lsu_q, // SAME-CYCLE: Credit::lsu_queue returns (0..2)
    input  logic [2:0]                      credit_ret_tma_srec,// SAME-CYCLE: Credit::tma_store_record returns (0..4)
    input  logic [RF_ASYNC_WRITERS-1:0]     rf_writer_valid,  // SAME-CYCLE: async RF write request valid
    input  logic [RF_ASYNC_WRITERS-1:0]     rf_writer_bank,   // SAME-CYCLE: async RF write request bank

    // ---- Outputs ----
    output logic [WARPS-1:0]                ready,            // ready warps this cycle
    output logic                            grant,            // 1 if a warp issues this cycle
    output logic [WARPS-1:0]                winner_oh,        // one-hot winning warp
    output logic [3:0]                      winner_id         // binary winning warp (0 when !grant)
);

    // Ordinary global busy bits [9:0]:
    //   0: tma_queue, 1: mma_queue, 2: acc_ld, 3: acc_st, 4: read_queue,
    //   5: write_queue, 6: lsu_queue, 7: tma_store_record, 8: sfu_busy, 9: urf_held.
    // RF write inhibit is folded into per-warp self_ok in prep.
    localparam int NB = 10;
    localparam int MAX_CAL_A = (ALU_WRITE_DELAY > FPU_WRITE_DELAY) ? ALU_WRITE_DELAY : FPU_WRITE_DELAY;
    localparam int MAX_WRITE_DELAY = (MAX_CAL_A > SFU_WRITE_DELAY) ? MAX_CAL_A : SFU_WRITE_DELAY;

    // =========================================================================
    // Clocked state
    // =========================================================================
    logic [WARPS-1:0]           pstate_q;         // one-hot last_issued_ (warp 0 at reset)
    logic [WARPS-1:0]           self_ok_q;        // per-warp local + folded-inhibit readiness
    logic [WARPS-1:0]           self_x_q;         // self_ok_q & pstate_q
    logic [NB-1:0]              gneeds_q;         // copy of last_issued's needs
    logic [3:0]                 gu_q;             // copy of last_issued's {b1[1:0], b0[1:0]}
    logic [NB-1:0]              busy_q;           // global busy flags
    logic [2:0]                 cred_tma_q;       // Credit::tma_queue (0..4)
    logic [1:0]                 cred_mma_q;       // Credit::mma_queue (0..2)
    logic [2:0]                 cred_read_q;      // Credit::read_queue (0..4)
    logic [2:0]                 cred_write_q;     // Credit::write_queue (0..4)
    logic [2:0]                 cred_lsu_q;       // Credit::lsu_queue (0..4)
    logic [2:0]                 cred_tma_srec_q;  // Credit::tma_store_record (0..4)
    logic [1:0]                 sfu_busy_q;       // SFU occupancy countdown (0..3)
    logic                       urf_later2_q;     // 1 when URF has 2 rounds left (busy_q[9] holds >= 1)
    logic [5:0]                 win_q;            // RF read window {bank1[2:0], bank0[2:0]}
    logic [3:0]                 occ_q;            // popcount of win_q per bank {bank1[1:0], bank0[1:0]}
    logic [7:0]                 bubble_pipe_q;    // RF read bubble pipes {bank1[3:0], bank0[3:0]}
    logic [MAX_WRITE_DELAY-1:0] cal_b0_q;         // RF write calendar bank 0 (bit 0 = this cycle)
    logic [MAX_WRITE_DELAY-1:0] cal_b1_q;         // RF write calendar bank 1 (bit 0 = this cycle)
    logic [RF_BANKS-1:0]        rf_write_owed_q;  // rf_write_policy_.cur()[b].owed
    logic [WARPS*5-1:0]         stall_left_q;     // per-warp 5-bit stall countdown
    logic [WARPS-1:0]           halted_q;         // per-warp halted bit
    logic [WARPS-1:0]           probe_q;          // per-warp mbar probe in flight
    logic [WARPS-1:0]           mbar_slot_q;      // per-warp mbar wait slot occupied

    // =========================================================================
    // 1. Ready per warp (2 LUT levels) and greedy-ready g (3 LUT levels)
    // =========================================================================
    logic [WARPS-1:0] r;
    logic [WARPS*4-1:0] h_u;
    logic [WARPS*4-1:0] n_u;
    genvar gw, gj, gb, gk, gd;

    generate
        for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_pack_u
            assign h_u[4*gw +: 4] = {h_reads_b1_q[2*gw +: 2], h_reads_b0_q[2*gw +: 2]};
            assign n_u[4*gw +: 4] = {n_reads_b1_q[2*gw +: 2], n_reads_b0_q[2*gw +: 2]};
            issue_ready2 u_rdy (
                .s    (self_ok_q[gw]),
                .n    (h_needs_q[NB*gw +: NB]),
                .b    (busy_q),
                .u    (h_u[4*gw +: 4]),
                .occ  (occ_q),
                .y    (r[gw])
            );
        end
    endgenerate
    assign ready = r;

    // g = last_issued can issue now (level 3: self_x OR is 2 levels, fit/pairs is 1 -> and_nor5 L3)
    logic g, sl;
    logic [2:0] sc;
    leaf_or6 u_sc0 (.x(self_x_q[5:0]),              .y(sc[0]));
    leaf_or6 u_sc1 (.x(self_x_q[11:6]),             .y(sc[1]));
    leaf_or6 u_sc2 (.x({2'b0, self_x_q[15:12]}),    .y(sc[2]));
    leaf_or6 u_sl  (.x({3'b0, sc}),                 .y(sl));
    issue_ready2 u_g (
        .s    (sl),
        .n    (gneeds_q),
        .b    (busy_q),
        .u    (gu_q),
        .occ  (occ_q),
        .y    (g)
    );

    // =========================================================================
    // 2. Highest-numbered-first priority prefix (rp[p] = r[15 - p]) & winner (4 LUT levels)
    // =========================================================================
    logic [WARPS-1:0] rp;
    generate
        for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_rev_r
            assign rp[gw] = r[WARPS - 1 - gw];
        end
    endgenerate

    logic [1:0] cfull;
    leaf_or6 u_cf0 (.x(rp[5:0]),  .y(cfull[0]));
    leaf_or6 u_cf1 (.x(rp[11:6]), .y(cfull[1]));

    logic [4:0] any_grp;
    generate
        for (gk = 0; gk < 5; gk = gk + 1) begin : g_any
            leaf_or6 u_ag (.x({3'b0, rp[3*gk +: 3]}), .y(any_grp[gk]));
        end
    endgenerate

    logic any_a, any_b;
    leaf_or6 u_aa    (.x({3'b0, any_grp[2:0]}),         .y(any_a));
    leaf_or6 u_ab    (.x({3'b0, any_grp[4:3], rp[15]}), .y(any_b));
    leaf_or6 u_grant (.x({rp[15], any_grp[4:0]}),       .y(grant));

    logic [WARPS-1:0] winner;
    logic [WARPS-1:0] pstate_d;
    generate
        for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_pick
            // Priority rank p = 0 is warp 15 (highest), p = 15 is warp 0 (lowest).
            localparam int P     = WARPS - 1 - gw;
            localparam int NFULL = P / 6;
            localparam int REM   = P % 6;
            logic [5:0] remv;
            genvar gi;
            for (gi = 0; gi < 6; gi = gi + 1) begin : g_remv
                if (gi < REM) assign remv[gi] = rp[6*NFULL + gi];
                else          assign remv[gi] = 1'b0;
            end
            logic [2:0] o;
            if (REM + NFULL <= 3) begin : g_raw
                for (gi = 0; gi < 3; gi = gi + 1) begin : g_o
                    if (gi < NFULL)            assign o[gi] = cfull[gi];
                    else if (gi - NFULL < REM) assign o[gi] = remv[gi - NFULL];
                    else                       assign o[gi] = 1'b0;
                end
            end else begin : g_ord
                logic ro;
                leaf_or6 u_ro (.x(remv), .y(ro));
                for (gi = 0; gi < 3; gi = gi + 1) begin : g_o
                    if (gi < NFULL)       assign o[gi] = cfull[gi];
                    else if (gi == NFULL) assign o[gi] = ro;
                    else                  assign o[gi] = 1'b0;
                end
            end
            leaf_gpick6 u_pw (.g(g), .l(pstate_q[gw]), .r(r[gw]), .o(o), .y(winner[gw]));
            leaf_ln5    u_ln (.w(winner[gw]), .g(g), .aa(any_a), .ab(any_b), .l(pstate_q[gw]), .y(pstate_d[gw]));
        end
    endgenerate
    assign winner_oh = winner;

    // Binary winner_id (5 LUT levels, 0 when !grant)
    generate
        for (gb = 0; gb < 4; gb = gb + 1) begin : g_wid
            logic [WARPS-1:0] wbit_w, wbit_p;
            for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_wb
                localparam int REV = WARPS - 1 - gw;
                assign wbit_w[gw] = gw[gb];
                assign wbit_p[gw] = REV[gb];
            end
            logic w_ls, w_va, w_vb;
            issue_sel16 u_wls (.s(pstate_q), .x(wbit_w), .y(w_ls));
            issue_ptree u_wpt (.r(rp), .x(wbit_p), .any_grp(any_grp), .va(w_va), .vb(w_vb));
            leaf_fin6   u_wfn (.k(1'b0), .g(g), .lc(w_ls), .a(any_a), .va(w_va), .vb(w_vb), .y(winner_id[gb]));
        end
    endgenerate

    // =========================================================================
    // 3. Shared prep helpers: RF write inhibit (L2), owed keep (L3), calendar taps, read bubbles (L1)
    // =========================================================================
    logic [1:0] wr_x3, ob, inh_next, wr_rdy, keep_owed;
    leaf_wr3a u_wx0 (.v(rf_writer_valid[2:0]), .k(rf_writer_bank[2:0]), .y(wr_x3[0]));
    leaf_wr3b u_wx1 (.v(rf_writer_valid[2:0]), .k(rf_writer_bank[2:0]), .y(wr_x3[1]));
    leaf_and2 u_ob0 (.a(rf_write_owed_q[0]), .b(cal_b0_q[0]), .y(ob[0]));
    leaf_and2 u_ob1 (.a(rf_write_owed_q[1]), .b(cal_b1_q[0]), .y(ob[1]));
    leaf_inha u_in0 (.x(wr_x3[0]), .v(rf_writer_valid[4:3]), .k(rf_writer_bank[4:3]), .ob(ob[0]), .y(inh_next[0]));
    leaf_inhb u_in1 (.x(wr_x3[1]), .v(rf_writer_valid[4:3]), .k(rf_writer_bank[4:3]), .ob(ob[1]), .y(inh_next[1]));
    leaf_wr5a u_wr0 (.x(wr_x3[0]), .v(rf_writer_valid[4:3]), .k(rf_writer_bank[4:3]), .y(wr_rdy[0]));
    leaf_wr5b u_wr1 (.x(wr_x3[1]), .v(rf_writer_valid[4:3]), .k(rf_writer_bank[4:3]), .y(wr_rdy[1]));
    leaf_keep_owed u_ko0 (.owed(rf_write_owed_q[0]), .rdy(wr_rdy[0]), .booked(cal_b0_q[0]), .y(keep_owed[0]));
    leaf_keep_owed u_ko1 (.owed(rf_write_owed_q[1]), .rdy(wr_rdy[1]), .booked(cal_b1_q[0]), .y(keep_owed[1]));

    // Calendar entries at each class's delay next cycle (delays never differ by 1: src/profile.cpp)
    logic [1:0] cal_next_alu, cal_next_fpu, cal_next_sfu;
    assign cal_next_alu = (ALU_WRITE_DELAY < MAX_WRITE_DELAY) ? {cal_b1_q[ALU_WRITE_DELAY + 1], cal_b0_q[ALU_WRITE_DELAY + 1]} : 2'b00;
    assign cal_next_fpu = (FPU_WRITE_DELAY < MAX_WRITE_DELAY) ? {cal_b1_q[FPU_WRITE_DELAY + 1], cal_b0_q[FPU_WRITE_DELAY + 1]} : 2'b00;
    assign cal_next_sfu = (SFU_WRITE_DELAY < MAX_WRITE_DELAY) ? {cal_b1_q[SFU_WRITE_DELAY + 1], cal_b0_q[SFU_WRITE_DELAY + 1]} : 2'b00;

    // RF read-window bubble injection from Q (denied_q & pipe empty)
    logic [1:0] resv;
    leaf_resv5 u_rv0 (.denied(rf_read_denied_q[0]), .pipe(bubble_pipe_q[3:0]), .y(resv[0]));
    leaf_resv5 u_rv1 (.denied(rf_read_denied_q[1]), .pipe(bubble_pipe_q[7:4]), .y(resv[1]));

    // =========================================================================
    // 4. Per-warp prep (4 LUT levels) -> self_ok_d, self_x_d, stall_left_d, halted_d, probe_d, mbar_slot_d (5 LUT levels)
    // =========================================================================
    logic [WARPS-1:0]   self_if_not, self_if_won;
    logic [WARPS-1:0]   self_ok_d, self_x_d;
    logic [WARPS*5-1:0] stall_left_d;
    logic [WARPS-1:0]   halted_d, probe_d, mbar_slot_d;

    generate
        for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_prep
            wire [DEPBARS-1:0] depnz = depbar_q_nonzero[DEPBARS*gw +: DEPBARS];
            wire [DEPBARS-1:0] hw    = h_wait_mask_q[DEPBARS*gw +: DEPBARS];
            wire [DEPBARS-1:0] hr    = h_raise_mask_q[DEPBARS*gw +: DEPBARS];
            wire [DEPBARS-1:0] nw    = n_wait_mask_q[DEPBARS*gw +: DEPBARS];
            wire [1:0]         hk    = h_shmem_kind_q[2*gw +: 2];
            wire [1:0]         nk    = n_shmem_kind_q[2*gw +: 2];
            wire [1:0]         hc    = h_write_cls_q[2*gw +: 2];
            wire [1:0]         nc    = n_write_cls_q[2*gw +: 2];
            wire               hb    = h_write_bank_q[gw];
            wire               nb_   = n_write_bank_q[gw];
            wire [4:0]         hs    = h_stall_q[5*gw +: 5];
            wire [4:0]         qs    = stall_left_q[5*gw +: 5];

            // --- if not winning ---
            logic [2:0] dn;
            for (gj = 0; gj < 3; gj = gj + 1) begin : g_dn
                leaf_pair2 u_dn (.w0(hw[2*gj]), .n0(depnz[2*gj]), .w1(hw[2*gj+1]), .n1(depnz[2*gj+1]), .y(dn[gj]));
            end
            logic oxn, misc_n, stall_n, dep_ord_n;
            leaf_ordx   u_oxn (.k(hk), .wnz(shmem_q_writes_nz[gw]), .rnz(shmem_q_reads_nz[gw]), .nnz(shmem_q_nar_nz[gw]), .y(oxn));
            leaf_misc_n u_mn  (.halted(halted_q[gw]), .probe(probe_q[gw]), .probe_ret(mbar_probe_return[gw]),
                               .slot(mbar_slot_q[gw]), .slot_clr(mbar_slot_clear[gw]), .slot_take(mbar_slot_take[gw]), .y(misc_n));
            leaf_nor4   u_stn (.x(qs[4:1]), .y(stall_n));
            leaf_dep_ord_n u_don (.d(dn), .ox(oxn), .has_head(buf_has_head_q[gw]), .redir(branch_redirect[gw]), .y(dep_ord_n));

            logic cal_n_alu, cal_n_fpu, cal_n_sfu, cal_ok_n, inh_ok_n;
            if (ALU_WRITE_DELAY < MAX_WRITE_DELAY) begin : g_cna
                leaf_bank2 u_cna (.bank(hb), .c(cal_next_alu), .y(cal_n_alu));
            end else begin : g_cna0
                assign cal_n_alu = 1'b0;
            end
            if (FPU_WRITE_DELAY < MAX_WRITE_DELAY) begin : g_cnf
                leaf_bank2 u_cnf (.bank(hb), .c(cal_next_fpu), .y(cal_n_fpu));
            end else begin : g_cnf0
                assign cal_n_fpu = 1'b0;
            end
            if (SFU_WRITE_DELAY < MAX_WRITE_DELAY) begin : g_cns
                leaf_bank2 u_cns (.bank(hb), .c(cal_next_sfu), .y(cal_n_sfu));
            end else begin : g_cns0
                assign cal_n_sfu = 1'b0;
            end
            leaf_cal_ok u_cokn (.cls(hc), .ba(cal_n_alu), .bf(cal_n_fpu), .bs(cal_n_sfu), .y(cal_ok_n));
            leaf_inh_ok u_iokn (.cls(hc), .bank(hb), .i0(inh_next[0]), .i1(inh_next[1]), .y(inh_ok_n));
            leaf_and5   u_sfn  (.a(dep_ord_n), .b(cal_ok_n), .c(misc_n), .d(stall_n), .e(inh_ok_n), .y(self_if_not[gw]));

            // --- if winning ---
            logic [2:0] dw;
            for (gj = 0; gj < 3; gj = gj + 1) begin : g_dw
                leaf_pair2r u_dw (.w0(nw[2*gj]), .n0(depnz[2*gj]), .r0(hr[2*gj]),
                                  .w1(nw[2*gj+1]), .n1(depnz[2*gj+1]), .r1(hr[2*gj+1]), .y(dw[gj]));
            end
            logic oxw, pc, h_st_le1, won_misc, dep_ord_w;
            leaf_ordx     u_oxw (.k(nk), .wnz(shmem_q_writes_nz[gw]), .rnz(shmem_q_reads_nz[gw]), .nnz(shmem_q_nar_nz[gw]), .y(oxw));
            leaf_pc       u_pc  (.xk(nk), .hk(hk), .xval(buf_has_next_q[gw]), .h_halt(h_is_halt_q[gw]), .y(pc));
            leaf_nor4     u_hst (.x(hs[4:1]), .y(h_st_le1));
            leaf_won_misc u_wm  (.holds_br(h_holds_branch_q[gw]), .is_probe(h_is_probe_q[gw]),
                                 .slot(mbar_slot_q[gw]), .slot_clr(mbar_slot_clear[gw]), .slot_take(mbar_slot_take[gw]), .y(won_misc));
            leaf_dep_ord_w u_dow (.d(dw), .ox(oxw), .pc(pc), .st_le1(h_st_le1), .y(dep_ord_w));

            logic cal_w_alu, cal_w_fpu, cal_w_sfu, cal_ok_w, inh_ok_w;
            if (ALU_WRITE_DELAY < MAX_WRITE_DELAY) begin : g_cwa
                leaf_bank2 u_cwa (.bank(nb_), .c(cal_next_alu), .y(cal_w_alu));
            end else begin : g_cwa0
                assign cal_w_alu = 1'b0;
            end
            if (FPU_WRITE_DELAY < MAX_WRITE_DELAY) begin : g_cwf
                leaf_bank2 u_cwf (.bank(nb_), .c(cal_next_fpu), .y(cal_w_fpu));
            end else begin : g_cwf0
                assign cal_w_fpu = 1'b0;
            end
            if (SFU_WRITE_DELAY < MAX_WRITE_DELAY) begin : g_cws
                leaf_bank2 u_cws (.bank(nb_), .c(cal_next_sfu), .y(cal_w_sfu));
            end else begin : g_cws0
                assign cal_w_sfu = 1'b0;
            end
            leaf_cal_ok u_cokw (.cls(nc), .ba(cal_w_alu), .bf(cal_w_fpu), .bs(cal_w_sfu), .y(cal_ok_w));
            leaf_inh_ok u_iokw (.cls(nc), .bank(nb_), .i0(inh_next[0]), .i1(inh_next[1]), .y(inh_ok_w));
            leaf_and4   u_sfw  (.a(dep_ord_w), .b(cal_ok_w), .c(won_misc), .d(inh_ok_w), .y(self_if_won[gw]));

            // Next per-warp state (level 5)
            leaf_mux3 u_sn (.s(winner[gw]), .a(self_if_won[gw]), .b(self_if_not[gw]), .y(self_ok_d[gw]));
            leaf_sgn6 u_sx (.w(winner[gw]), .a(self_if_won[gw]), .b(self_if_not[gw]),
                            .l(pstate_q[gw]), .aa(any_a), .ab(any_b), .y(self_x_d[gw]));

            logic [4:0] st_won, st_not;
            leaf_dec5_0 u_sw0 (.x(hs), .y(st_won[0]));
            leaf_dec5_1 u_sw1 (.x(hs), .y(st_won[1]));
            leaf_dec5_2 u_sw2 (.x(hs), .y(st_won[2]));
            leaf_dec5_3 u_sw3 (.x(hs), .y(st_won[3]));
            leaf_dec5_4 u_sw4 (.x(hs), .y(st_won[4]));
            leaf_dec5_0 u_sn0 (.x(qs), .y(st_not[0]));
            leaf_dec5_1 u_sn1 (.x(qs), .y(st_not[1]));
            leaf_dec5_2 u_sn2 (.x(qs), .y(st_not[2]));
            leaf_dec5_3 u_sn3 (.x(qs), .y(st_not[3]));
            leaf_dec5_4 u_sn4 (.x(qs), .y(st_not[4]));
            for (gj = 0; gj < 5; gj = gj + 1) begin : g_st_mux
                leaf_mux3 u_stm (.s(winner[gw]), .a(st_won[gj]), .b(st_not[gj]), .y(stall_left_d[5*gw + gj]));
            end

            leaf_or_and  u_hd (.a(halted_q[gw]), .b(winner[gw]), .c(h_is_halt_q[gw]), .y(halted_d[gw]));
            leaf_probe_d u_pd (.q(probe_q[gw]), .ret(mbar_probe_return[gw]), .w(winner[gw]), .set(h_is_probe_q[gw]), .y(probe_d[gw]));
            leaf_slot_d  u_sd (.q(mbar_slot_q[gw]), .clr(mbar_slot_clear[gw]), .take(mbar_slot_take[gw]), .y(mbar_slot_d[gw]));
        end
    endgenerate

    // =========================================================================
    // 5. Global next state: gneeds, gu, 8 credits + busy, SFU, URF, RF window, write calendar, owed (all 5 LUT levels)
    // =========================================================================
    logic [NB-1:0] gneeds_d, busy_d;
    logic [3:0]    gu_d;

    // gneeds_d (copy of last_issued's needs)
    generate
        for (gj = 0; gj < NB; gj = gj + 1) begin : g_gneeds
            logic [WARPS-1:0] nw_w, nn_w, nw_p;
            for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_c
                assign nw_w[gw] = n_needs_q[NB*gw + gj];
                assign nn_w[gw] = h_needs_q[NB*gw + gj];
                assign nw_p[gw] = n_needs_q[NB*(WARPS - 1 - gw) + gj];
            end
            logic lw, lh, lwh, na, nb_;
            issue_sel16 u_nw (.s(pstate_q), .x(nw_w), .y(lw));
            issue_sel16 u_nh (.s(pstate_q), .x(nn_w), .y(lh));
            leaf_mux3   u_nm (.s(g), .a(lw), .b(lh), .y(lwh));
            issue_ptree u_nt (.r(rp), .x(nw_p), .any_grp(any_grp), .va(na), .vb(nb_));
            leaf_fin6h  u_nf (.g(g), .aa(any_a), .ab(any_b), .lh(lwh), .va(na), .vb(nb_), .y(gneeds_d[gj]));
        end
    endgenerate

    // gu_d (copy of last_issued's per-bank read counts)
    generate
        for (gj = 0; gj < 4; gj = gj + 1) begin : g_gu
            logic [WARPS-1:0] nw_w, nn_w, nw_p;
            for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_c
                assign nw_w[gw] = n_u[4*gw + gj];
                assign nn_w[gw] = h_u[4*gw + gj];
                assign nw_p[gw] = n_u[4*(WARPS - 1 - gw) + gj];
            end
            logic lw, lh, lwh, na, nb_;
            issue_sel16 u_nw (.s(pstate_q), .x(nw_w), .y(lw));
            issue_sel16 u_nh (.s(pstate_q), .x(nn_w), .y(lh));
            leaf_mux3   u_nm (.s(g), .a(lw), .b(lh), .y(lwh));
            issue_ptree u_nt (.r(rp), .x(nw_p), .any_grp(any_grp), .va(na), .vb(nb_));
            leaf_fin6h  u_nf (.g(g), .aa(any_a), .ab(any_b), .lh(lwh), .va(na), .vb(nb_), .y(gu_d[gj]));
        end
    endgenerate

    // Credit helpers: 3-bit (cap 4), 2-bit (cap 2), 1-bit (cap 1)
    logic [2:0] cred_tma_d, cred_read_d, cred_write_d, cred_lsu_d, cred_tma_srec_d;
    logic [1:0] cred_mma_d;

    // Helper extraction of h_needs bit j (sets == needs for credits 0..7 and SFU 8)
    logic [9*WARPS-1:0] sets_w;
    logic [9*WARPS-1:0] sets_p;
    generate
        for (gj = 0; gj < 9; gj = gj + 1) begin : g_sets
            for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_sw
                assign sets_w[gj*WARPS + gw] = h_needs_q[NB*gw + gj];
                assign sets_p[gj*WARPS + gw] = h_needs_q[NB*(WARPS - 1 - gw) + gj];
            end
        end
    endgenerate

    // Credit 0: tma_queue (cap 4, ret 0..2, plus cycle-0 launch_tma_credit_q)
    issue_credit3_launch #(.CAP(CAP_TMA_QUEUE)) u_c0 (
        .cur      (cred_tma_q),
        .ret      (credit_ret_tma_q),
        .launch   (launch_tma_credit_q),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[0*WARPS +: WARPS]),
        .sets_p   (sets_p[0*WARPS +: WARPS]),
        .next_cnt (cred_tma_d),
        .next_busy(busy_d[0])
    );

    // Credit 1: mma_queue (cap 2, ret 0..2)
    issue_credit2 #(.CAP(CAP_MMA_QUEUE)) u_c1 (
        .cur      (cred_mma_q),
        .ret      (credit_ret_mma_q),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[1*WARPS +: WARPS]),
        .sets_p   (sets_p[1*WARPS +: WARPS]),
        .next_cnt (cred_mma_d),
        .next_busy(busy_d[1])
    );

    // Credits 2, 3: acc_ld, acc_st (cap 1: counter is busy_q[k] itself)
    issue_credit1 u_c2 (
        .cur      (busy_q[2]),
        .ret      (credit_ret_acc_ld),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[2*WARPS +: WARPS]),
        .sets_p   (sets_p[2*WARPS +: WARPS]),
        .next_busy(busy_d[2])
    );
    issue_credit1 u_c3 (
        .cur      (busy_q[3]),
        .ret      (credit_ret_acc_st),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[3*WARPS +: WARPS]),
        .sets_p   (sets_p[3*WARPS +: WARPS]),
        .next_busy(busy_d[3])
    );

    // Credits 4, 5, 6: read_queue, write_queue, lsu_queue (cap 4, ret 0..2)
    issue_credit3 #(.CAP(CAP_READ_QUEUE)) u_c4 (
        .cur      (cred_read_q),
        .ret      ({1'b0, credit_ret_read_q}),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[4*WARPS +: WARPS]),
        .sets_p   (sets_p[4*WARPS +: WARPS]),
        .next_cnt (cred_read_d),
        .next_busy(busy_d[4])
    );
    issue_credit3 #(.CAP(CAP_WRITE_QUEUE)) u_c5 (
        .cur      (cred_write_q),
        .ret      ({1'b0, credit_ret_write_q}),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[5*WARPS +: WARPS]),
        .sets_p   (sets_p[5*WARPS +: WARPS]),
        .next_cnt (cred_write_d),
        .next_busy(busy_d[5])
    );
    issue_credit3 #(.CAP(CAP_LSU_QUEUE)) u_c6 (
        .cur      (cred_lsu_q),
        .ret      ({1'b0, credit_ret_lsu_q}),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[6*WARPS +: WARPS]),
        .sets_p   (sets_p[6*WARPS +: WARPS]),
        .next_cnt (cred_lsu_d),
        .next_busy(busy_d[6])
    );

    // Credit 7: tma_store_record (cap 4, ret 0..4)
    issue_credit3 #(.CAP(CAP_TMA_STORE_REC)) u_c7 (
        .cur      (cred_tma_srec_q),
        .ret      (credit_ret_tma_srec),
        .pstate   (pstate_q),
        .rp       (rp),
        .any_grp  (any_grp),
        .g        (g),
        .any_a    (any_a),
        .sets_w   (sets_w[7*WARPS +: WARPS]),
        .sets_p   (sets_p[7*WARPS +: WARPS]),
        .next_cnt (cred_tma_srec_d),
        .next_busy(busy_d[7])
    );

    // Global bit 8: SFU occupancy countdown (loads SFU_OCCUPANCY - 1 = 3 on accept)
    logic [1:0] sfu_busy_d;
    logic       sfu_ls, sfu_va, sfu_vb, sfu_dec0, sfu_dec1;
    localparam logic [1:0] SFU_RELOAD = SFU_OCCUPANCY - 1;
    issue_sel16 u_sfu_ls (.s(pstate_q), .x(sets_w[8*WARPS +: WARPS]), .y(sfu_ls));
    issue_ptree u_sfu_pt (.r(rp), .x(sets_p[8*WARPS +: WARPS]), .any_grp(any_grp), .va(sfu_va), .vb(sfu_vb));
    leaf_andn2  u_sfd0   (.a(sfu_busy_q[1]), .b(sfu_busy_q[0]), .y(sfu_dec0)); // (2->1)
    leaf_and2   u_sfd1   (.a(sfu_busy_q[1]), .b(sfu_busy_q[0]), .y(sfu_dec1)); // (3->2)
    leaf_fin6   u_sfub   (.k(sfu_busy_q[1]), .g(g), .lc(sfu_ls), .a(any_a), .va(sfu_va), .vb(sfu_vb), .y(busy_d[8]));
    if (SFU_RELOAD[0]) begin : g_sfr0
        leaf_fin6 u_sfu0 (.k(sfu_dec0), .g(g), .lc(sfu_ls), .a(any_a), .va(sfu_va), .vb(sfu_vb), .y(sfu_busy_d[0]));
    end else begin : g_sfr0z
        assign sfu_busy_d[0] = sfu_dec0;
    end
    if (SFU_RELOAD[1]) begin : g_sfr1
        leaf_fin6 u_sfu1 (.k(sfu_dec1), .g(g), .lc(sfu_ls), .a(any_a), .va(sfu_va), .vb(sfu_vb), .y(sfu_busy_d[1]));
    end else begin : g_sfr1z
        assign sfu_busy_d[1] = sfu_dec1;
    end

    // Global bit 9: URF later rounds (0: busy=0/l2=0, 1: busy=1/l2=0, 2: busy=1/l2=1)
    logic urf_later2_d;
    logic [WARPS-1:0] urf_set_w, urf_set_p, urf_b1_w, urf_b1_p;
    generate
        for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_urf_bits
            leaf_or2 u_us (.a(h_urf_later_q[2*gw]), .b(h_urf_later_q[2*gw+1]), .y(urf_set_w[gw]));
            assign urf_b1_w[gw] = h_urf_later_q[2*gw+1];
        end
        for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_urf_rev
            assign urf_set_p[gw] = urf_set_w[WARPS - 1 - gw];
            assign urf_b1_p[gw]  = urf_b1_w[WARPS - 1 - gw];
        end
    endgenerate
    logic urf_ls, urf_va, urf_vb;
    logic urf1_ls, urf1_va, urf1_vb;
    issue_sel16 u_uls  (.s(pstate_q), .x(urf_set_w), .y(urf_ls));
    issue_ptree u_upt  (.r(rp), .x(urf_set_p), .any_grp(any_grp), .va(urf_va), .vb(urf_vb));
    leaf_fin6   u_ubusy(.k(urf_later2_q), .g(g), .lc(urf_ls), .a(any_a), .va(urf_va), .vb(urf_vb), .y(busy_d[9]));
    issue_sel16 u_u1ls (.s(pstate_q), .x(urf_b1_w), .y(urf1_ls));
    issue_ptree u_u1pt (.r(rp), .x(urf_b1_p), .any_grp(any_grp), .va(urf1_va), .vb(urf1_vb));
    leaf_fin6   u_u1d  (.k(1'b0), .g(g), .lc(urf1_ls), .a(any_a), .va(urf1_va), .vb(urf1_vb), .y(urf_later2_d));

    // RF 2-bank 3-cycle read window & count next state (uses gu_q directly -> 5 LUT levels even with resv at L1)
    logic [5:0] win_d;
    logic [3:0] occ_d;
    generate
        for (gb = 0; gb < RF_BANKS; gb = gb + 1) begin : g_win
            logic [WARPS-1:0] x0_p, x1_p, x3_p, x4_p;
            logic lw0, lw1, lw3, lw4, xn0, xn1, xn3, xn4;
            for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_wc
                localparam int W = WARPS - 1 - gw;
                leaf_wc0 u_c0 (.win(win_q[3*gb +: 3]), .u(h_u[4*W + 2*gb +: 2]), .y(x0_p[gw]));
                leaf_wc1 u_c1 (.win(win_q[3*gb +: 3]), .u(h_u[4*W + 2*gb +: 2]), .y(x1_p[gw]));
                leaf_wc3 u_c3 (.win(win_q[3*gb +: 3]), .u(h_u[4*W + 2*gb +: 2]), .resv(resv[gb]), .y(x3_p[gw]));
                leaf_wc4 u_c4 (.win(win_q[3*gb +: 3]), .u(h_u[4*W + 2*gb +: 2]), .resv(resv[gb]), .y(x4_p[gw]));
            end
            leaf_wc0 u_lw0 (.win(win_q[3*gb +: 3]), .u(gu_q[2*gb +: 2]), .y(lw0));
            leaf_wc1 u_lw1 (.win(win_q[3*gb +: 3]), .u(gu_q[2*gb +: 2]), .y(lw1));
            leaf_wc3 u_lw3 (.win(win_q[3*gb +: 3]), .u(gu_q[2*gb +: 2]), .resv(resv[gb]), .y(lw3));
            leaf_wc4 u_lw4 (.win(win_q[3*gb +: 3]), .u(gu_q[2*gb +: 2]), .resv(resv[gb]), .y(lw4));
            leaf_wc0 u_xn0 (.win(win_q[3*gb +: 3]), .u(2'd0),            .y(xn0));
            leaf_wc1 u_xn1 (.win(win_q[3*gb +: 3]), .u(2'd0),            .y(xn1));
            leaf_wc3 u_xn3 (.win(win_q[3*gb +: 3]), .u(2'd0),            .resv(resv[gb]), .y(xn3));
            leaf_wc4 u_xn4 (.win(win_q[3*gb +: 3]), .u(2'd0),            .resv(resv[gb]), .y(xn4));

            issue_wbit u_y0 (.rp(rp), .xp(x0_p), .any_grp(any_grp), .g(g), .any_a(any_a), .any_b(any_b), .lw(lw0), .xn(xn0), .y(win_d[3*gb + 0]));
            issue_wbit u_y1 (.rp(rp), .xp(x1_p), .any_grp(any_grp), .g(g), .any_a(any_a), .any_b(any_b), .lw(lw1), .xn(xn1), .y(win_d[3*gb + 1]));
            assign win_d[3*gb + 2] = resv[gb];
            issue_wbit u_y3 (.rp(rp), .xp(x3_p), .any_grp(any_grp), .g(g), .any_a(any_a), .any_b(any_b), .lw(lw3), .xn(xn3), .y(occ_d[2*gb + 0]));
            issue_wbit u_y4 (.rp(rp), .xp(x4_p), .any_grp(any_grp), .g(g), .any_a(any_a), .any_b(any_b), .lw(lw4), .xn(xn4), .y(occ_d[2*gb + 1]));
        end
    endgenerate

    // RF write calendar shift & booking + RF write owed update (5 LUT levels)
    logic [MAX_WRITE_DELAY-1:0] cal_b0_d, cal_b1_d;
    logic [RF_BANKS-1:0]        rf_write_owed_d;
    logic [1:0]                 book_alu, book_fpu, book_sfu;

    generate
        for (gb = 0; gb < RF_BANKS; gb = gb + 1) begin : g_cal_book
            logic [WARPS-1:0] sa_w, sa_p, sf_w, sf_p, ss_w, ss_p, swb_w, swb_p;
            for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_cw
                if (gb == 0) begin : g_b0
                    leaf_cls_b0_1 u_ca (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(sa_w[gw]));
                    leaf_cls_b0_2 u_cf (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(sf_w[gw]));
                    leaf_cls_b0_3 u_cs (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(ss_w[gw]));
                    leaf_wr_b0    u_wb (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(swb_w[gw]));
                end else begin : g_b1
                    leaf_cls_b1_1 u_ca (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(sa_w[gw]));
                    leaf_cls_b1_2 u_cf (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(sf_w[gw]));
                    leaf_cls_b1_3 u_cs (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(ss_w[gw]));
                    leaf_wr_b1    u_wb (.cls(h_write_cls_q[2*gw +: 2]), .bank(h_write_bank_q[gw]), .y(swb_w[gw]));
                end
            end
            for (gw = 0; gw < WARPS; gw = gw + 1) begin : g_cr
                assign sa_p[gw]  = sa_w[WARPS - 1 - gw];
                assign sf_p[gw]  = sf_w[WARPS - 1 - gw];
                assign ss_p[gw]  = ss_w[WARPS - 1 - gw];
                assign swb_p[gw] = swb_w[WARPS - 1 - gw];
            end
            logic a_ls, a_va, a_vb, f_ls, f_va, f_vb, s_ls, s_va, s_vb, o_ls, o_va, o_vb;
            logic shift_a, shift_f, shift_s;
            assign shift_a = (ALU_WRITE_DELAY < MAX_WRITE_DELAY) ? ((gb == 0) ? cal_b0_q[ALU_WRITE_DELAY] : cal_b1_q[ALU_WRITE_DELAY]) : 1'b0;
            assign shift_f = (FPU_WRITE_DELAY < MAX_WRITE_DELAY) ? ((gb == 0) ? cal_b0_q[FPU_WRITE_DELAY] : cal_b1_q[FPU_WRITE_DELAY]) : 1'b0;
            assign shift_s = (SFU_WRITE_DELAY < MAX_WRITE_DELAY) ? ((gb == 0) ? cal_b0_q[SFU_WRITE_DELAY] : cal_b1_q[SFU_WRITE_DELAY]) : 1'b0;

            issue_sel16 u_als (.s(pstate_q), .x(sa_w), .y(a_ls));
            issue_ptree u_apt (.r(rp), .x(sa_p), .any_grp(any_grp), .va(a_va), .vb(a_vb));
            leaf_fin6   u_afn (.k(shift_a), .g(g), .lc(a_ls), .a(any_a), .va(a_va), .vb(a_vb), .y(book_alu[gb]));

            issue_sel16 u_fls (.s(pstate_q), .x(sf_w), .y(f_ls));
            issue_ptree u_fpt (.r(rp), .x(sf_p), .any_grp(any_grp), .va(f_va), .vb(f_vb));
            leaf_fin6   u_ffn (.k(shift_f), .g(g), .lc(f_ls), .a(any_a), .va(f_va), .vb(f_vb), .y(book_fpu[gb]));

            issue_sel16 u_sls (.s(pstate_q), .x(ss_w), .y(s_ls));
            issue_ptree u_spt (.r(rp), .x(ss_p), .any_grp(any_grp), .va(s_va), .vb(s_vb));
            leaf_fin6   u_sfn (.k(shift_s), .g(g), .lc(s_ls), .a(any_a), .va(s_va), .vb(s_vb), .y(book_sfu[gb]));

            issue_sel16 u_ols (.s(pstate_q), .x(swb_w), .y(o_ls));
            issue_ptree u_opt (.r(rp), .x(swb_p), .any_grp(any_grp), .va(o_va), .vb(o_vb));
            leaf_fin6   u_ofn (.k(keep_owed[gb]), .g(g), .lc(o_ls), .a(any_a), .va(o_va), .vb(o_vb), .y(rf_write_owed_d[gb]));
        end

        for (gd = 0; gd < MAX_WRITE_DELAY; gd = gd + 1) begin : g_cal_shift
            if (gd == ALU_WRITE_DELAY - 1) begin : g_ca
                assign cal_b0_d[gd] = book_alu[0];
                assign cal_b1_d[gd] = book_alu[1];
            end else if (gd == FPU_WRITE_DELAY - 1) begin : g_cf
                assign cal_b0_d[gd] = book_fpu[0];
                assign cal_b1_d[gd] = book_fpu[1];
            end else if (gd == SFU_WRITE_DELAY - 1) begin : g_cs
                assign cal_b0_d[gd] = book_sfu[0];
                assign cal_b1_d[gd] = book_sfu[1];
            end else if (gd + 1 < MAX_WRITE_DELAY) begin : g_sh
                assign cal_b0_d[gd] = cal_b0_q[gd + 1];
                assign cal_b1_d[gd] = cal_b1_q[gd + 1];
            end else begin : g_hi
                assign cal_b0_d[gd] = 1'b0;
                assign cal_b1_d[gd] = 1'b0;
            end
        end
    endgenerate

    // =========================================================================
    // 6. Synchronous state update
    // =========================================================================
    always_ff @(posedge clk) begin
        if (rst) begin
            pstate_q        <= 16'h0001; // warp 0 tried first at launch
            self_ok_q       <= 16'h0000;
            self_x_q        <= 16'h0000;
            gneeds_q        <= {NB{1'b0}};
            gu_q            <= 4'h0;
            busy_q          <= {NB{1'b0}};
            cred_tma_q      <= 3'd0;
            cred_mma_q      <= 2'd0;
            cred_read_q     <= 3'd0;
            cred_write_q    <= 3'd0;
            cred_lsu_q      <= 3'd0;
            cred_tma_srec_q <= 3'd0;
            sfu_busy_q      <= 2'd0;
            urf_later2_q    <= 1'b0;
            win_q           <= 6'd0;
            occ_q           <= 4'd0;
            bubble_pipe_q   <= 8'd0;
            cal_b0_q        <= {MAX_WRITE_DELAY{1'b0}};
            cal_b1_q        <= {MAX_WRITE_DELAY{1'b0}};
            rf_write_owed_q <= 2'b00;
            stall_left_q    <= {(WARPS*5){1'b0}};
            halted_q        <= 16'h0000;
            probe_q         <= 16'h0000;
            mbar_slot_q     <= 16'h0000;
        end else begin
            pstate_q        <= pstate_d;
            self_ok_q       <= self_ok_d;
            self_x_q        <= self_x_d;
            gneeds_q        <= gneeds_d;
            gu_q            <= gu_d;
            busy_q          <= busy_d;
            cred_tma_q      <= cred_tma_d;
            cred_mma_q      <= cred_mma_d;
            cred_read_q     <= cred_read_d;
            cred_write_q    <= cred_write_d;
            cred_lsu_q      <= cred_lsu_d;
            cred_tma_srec_q <= cred_tma_srec_d;
            sfu_busy_q      <= sfu_busy_d;
            urf_later2_q    <= urf_later2_d;
            win_q           <= win_d;
            occ_q           <= occ_d;
            bubble_pipe_q   <= {resv[1], bubble_pipe_q[7:5], resv[0], bubble_pipe_q[3:1]};
            cal_b0_q        <= cal_b0_d;
            cal_b1_q        <= cal_b1_d;
            rf_write_owed_q <= rf_write_owed_d;
            stall_left_q    <= stall_left_d;
            halted_q        <= halted_d;
            probe_q         <= probe_d;
            mbar_slot_q     <= mbar_slot_d;
        end
    end
endmodule

// =============================================================================
// Hierarchical helpers (composed purely of 1-LUT leaves below)
// =============================================================================

module issue_ready2 (
    input  logic       s,
    input  logic [9:0] n,
    input  logic [9:0] b,
    input  logic [3:0] u,
    input  logic [3:0] occ,
    output logic       y
);
    logic [4:0] p;
    leaf_fitpair6 u_f0 (.u(u[1:0]), .occ(occ[1:0]), .n(n[0]), .b(b[0]), .y(p[0]));
    leaf_fitpair6 u_f1 (.u(u[3:2]), .occ(occ[3:2]), .n(n[1]), .b(b[1]), .y(p[1]));
    leaf_pairs3   u_p2 (.a(n[4:2]),        .b(b[4:2]),        .y(p[2]));
    leaf_pairs3   u_p3 (.a(n[7:5]),        .b(b[7:5]),        .y(p[3]));
    leaf_pairs3   u_p4 (.a({1'b0, n[9:8]}),.b({1'b0, b[9:8]}),.y(p[4]));
    leaf_and_nor5 u_an (.a(s), .p(p), .y(y));
endmodule

module issue_sel16 (
    input  logic [15:0] s,
    input  logic [15:0] x,
    output logic        y
);
    logic [5:0] q;
    genvar k;
    generate
        for (k = 0; k < 5; k = k + 1) begin : g_q
            leaf_pairs3 u_q (.a(s[3*k +: 3]), .b(x[3*k +: 3]), .y(q[k]));
        end
    endgenerate
    leaf_and2 u_t (.a(s[15]), .b(x[15]), .y(q[5]));
    leaf_or6  u_o (.x(q), .y(y));
endmodule

module issue_ptree (
    input  logic [15:0] r,
    input  logic [15:0] x,
    input  logic [4:0]  any_grp,
    output logic        va,
    output logic        vb
);
    logic [5:0] v;
    genvar k;
    generate
        for (k = 0; k < 5; k = k + 1) begin : g_c
            leaf_prio3 u_c (.r(r[3*k +: 3]), .c(x[3*k +: 3]), .y(v[k]));
        end
    endgenerate
    leaf_and2 u_c5 (.a(r[15]), .b(x[15]), .y(v[5]));
    leaf_pm3  u_a  (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .y(va));
    leaf_pm3  u_b  (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .y(vb));
endmodule

module issue_wbit (
    input  logic [15:0] rp,
    input  logic [15:0] xp,
    input  logic [4:0]  any_grp,
    input  logic        g,
    input  logic        any_a,
    input  logic        any_b,
    input  logic        lw,
    input  logic        xn,
    output logic        y
);
    logic lwh, va, vb;
    leaf_mux3   u_m (.s(g), .a(lw), .b(xn), .y(lwh));
    issue_ptree u_t (.r(rp), .x(xp), .any_grp(any_grp), .va(va), .vb(vb));
    leaf_fin6h  u_f (.g(g), .aa(any_a), .ab(any_b), .lh(lwh), .va(va), .vb(vb), .y(y));
endmodule

// 3-bit credit counter (CAP up to 4) + busy bit, all closing at level 5.
module issue_credit3 #(
    parameter int CAP = 4
) (
    input  logic [2:0]  cur,
    input  logic [2:0]  ret,
    input  logic [15:0] pstate,
    input  logic [15:0] rp,
    input  logic [4:0]  any_grp,
    input  logic        g,
    input  logic        any_a,
    input  logic [15:0] sets_w,
    input  logic [15:0] sets_p,
    output logic [2:0]  next_cnt,
    output logic        next_busy
);
    logic b0, b1, b2, c2, keep, gate;
    leaf_sub3_b0 u_b0 (.a(cur), .b(ret), .y(b0));
    leaf_sub3_b1 u_b1 (.a(cur), .b(ret), .y(b1));
    leaf_sub3_b2 u_b2 (.a(cur), .b(ret), .y(b2));
    leaf_sub3_c2 u_c2 (.a(cur), .b(ret), .y(c2));
    generate
        if (CAP == 4) begin : g_cap4
            leaf_sub3_eq4 u_kp (.a(cur), .b(ret), .y(keep));
            leaf_sub3_eq3 u_gt (.a(cur), .b(ret), .y(gate));
        end else if (CAP == 2) begin : g_cap2
            leaf_sub3_eq2 u_kp (.a(cur), .b(ret), .y(keep));
            leaf_sub3_eq1 u_gt (.a(cur), .b(ret), .y(gate));
        end else begin : g_cap3
            leaf_sub3_eq3 u_kp (.a(cur), .b(ret), .y(keep));
            leaf_sub3_eq2 u_gt (.a(cur), .b(ret), .y(gate));
        end
    endgenerate

    logic ls;
    issue_sel16 u_ls (.s(pstate), .x(sets_w), .y(ls));

    logic [5:0] v;
    genvar k;
    generate
        for (k = 0; k < 5; k = k + 1) begin : g_p
            leaf_prio3 u_p (.r(rp[3*k +: 3]), .c(sets_p[3*k +: 3]), .y(v[k]));
        end
    endgenerate
    leaf_and2 u_p5 (.a(rp[15]), .b(sets_p[15]), .y(v[5]));

    // busy_next = keep | (taken & gate)
    logic bg_ls, bg_va, bg_vb;
    leaf_and2 u_bgls (.a(ls), .b(gate), .y(bg_ls));
    leaf_pm3g u_bgva (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(gate), .y(bg_va));
    leaf_pm3g u_bgvb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(gate), .y(bg_vb));
    leaf_fin6 u_busy (.k(keep), .g(g), .lc(bg_ls), .a(any_a), .va(bg_va), .vb(bg_vb), .y(next_busy));

    // next_cnt = base + taken (carry-folded into pm3g so every bit closes at level 5)
    logic c0_va, c0_vb;
    leaf_pm3   u_c0va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .y(c0_va));
    leaf_pm3   u_c0vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .y(c0_vb));
    leaf_fin6x u_cnt0 (.b(b0), .g(g), .lc(ls), .a(any_a), .va(c0_va), .vb(c0_vb), .y(next_cnt[0]));

    logic c1_ls, c1_va, c1_vb;
    leaf_and2  u_c1ls (.a(ls), .b(b0), .y(c1_ls));
    leaf_pm3g  u_c1va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(b0), .y(c1_va));
    leaf_pm3g  u_c1vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(b0), .y(c1_vb));
    leaf_fin6x u_cnt1 (.b(b1), .g(g), .lc(c1_ls), .a(any_a), .va(c1_va), .vb(c1_vb), .y(next_cnt[1]));

    logic c2_ls, c2_va, c2_vb;
    leaf_and2  u_c2ls (.a(ls), .b(c2), .y(c2_ls));
    leaf_pm3g  u_c2va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(c2), .y(c2_va));
    leaf_pm3g  u_c2vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(c2), .y(c2_vb));
    leaf_fin6x u_cnt2 (.b(b2), .g(g), .lc(c2_ls), .a(any_a), .va(c2_va), .vb(c2_vb), .y(next_cnt[2]));
endmodule

// TMA queue credit counter: same as issue_credit3 with cycle-0 launch_tma_credit_q folded into level 1.
module issue_credit3_launch #(
    parameter int CAP = 4
) (
    input  logic [2:0]  cur,
    input  logic [1:0]  ret,
    input  logic        launch,
    input  logic [15:0] pstate,
    input  logic [15:0] rp,
    input  logic [4:0]  any_grp,
    input  logic        g,
    input  logic        any_a,
    input  logic [15:0] sets_w,
    input  logic [15:0] sets_p,
    output logic [2:0]  next_cnt,
    output logic        next_busy
);
    logic b0, b1, b2, c2, keep, gate;
    leaf_sub3l_b0 u_b0 (.a(cur), .b(ret), .l(launch), .y(b0));
    leaf_sub3l_b1 u_b1 (.a(cur), .b(ret), .l(launch), .y(b1));
    leaf_sub3l_b2 u_b2 (.a(cur), .b(ret), .l(launch), .y(b2));
    leaf_sub3l_c2 u_c2 (.a(cur), .b(ret), .l(launch), .y(c2));
    generate
        if (CAP == 4) begin : g_cap4
            leaf_sub3l_eq4 u_kp (.a(cur), .b(ret), .l(launch), .y(keep));
            leaf_sub3l_eq3 u_gt (.a(cur), .b(ret), .l(launch), .y(gate));
        end else if (CAP == 2) begin : g_cap2
            leaf_sub3l_eq2 u_kp (.a(cur), .b(ret), .l(launch), .y(keep));
            leaf_sub3l_eq1 u_gt (.a(cur), .b(ret), .l(launch), .y(gate));
        end else begin : g_cap1
            leaf_sub3l_eq1 u_kp (.a(cur), .b(ret), .l(launch), .y(keep));
            leaf_sub3l_eq0 u_gt (.a(cur), .b(ret), .l(launch), .y(gate));
        end
    endgenerate

    logic ls;
    issue_sel16 u_ls (.s(pstate), .x(sets_w), .y(ls));

    logic [5:0] v;
    genvar k;
    generate
        for (k = 0; k < 5; k = k + 1) begin : g_p
            leaf_prio3 u_p (.r(rp[3*k +: 3]), .c(sets_p[3*k +: 3]), .y(v[k]));
        end
    endgenerate
    leaf_and2 u_p5 (.a(rp[15]), .b(sets_p[15]), .y(v[5]));

    logic bg_ls, bg_va, bg_vb;
    leaf_and2 u_bgls (.a(ls), .b(gate), .y(bg_ls));
    leaf_pm3g u_bgva (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(gate), .y(bg_va));
    leaf_pm3g u_bgvb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(gate), .y(bg_vb));
    leaf_fin6 u_busy (.k(keep), .g(g), .lc(bg_ls), .a(any_a), .va(bg_va), .vb(bg_vb), .y(next_busy));

    logic c0_va, c0_vb;
    leaf_pm3   u_c0va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .y(c0_va));
    leaf_pm3   u_c0vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .y(c0_vb));
    leaf_fin6x u_cnt0 (.b(b0), .g(g), .lc(ls), .a(any_a), .va(c0_va), .vb(c0_vb), .y(next_cnt[0]));

    logic c1_ls, c1_va, c1_vb;
    leaf_and2  u_c1ls (.a(ls), .b(b0), .y(c1_ls));
    leaf_pm3g  u_c1va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(b0), .y(c1_va));
    leaf_pm3g  u_c1vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(b0), .y(c1_vb));
    leaf_fin6x u_cnt1 (.b(b1), .g(g), .lc(c1_ls), .a(any_a), .va(c1_va), .vb(c1_vb), .y(next_cnt[1]));

    logic c2_ls, c2_va, c2_vb;
    leaf_and2  u_c2ls (.a(ls), .b(c2), .y(c2_ls));
    leaf_pm3g  u_c2va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(c2), .y(c2_va));
    leaf_pm3g  u_c2vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(c2), .y(c2_vb));
    leaf_fin6x u_cnt2 (.b(b2), .g(g), .lc(c2_ls), .a(any_a), .va(c2_va), .vb(c2_vb), .y(next_cnt[2]));
endmodule

// 2-bit credit counter (CAP = 2) + busy bit, level 5.
module issue_credit2 #(
    parameter int CAP = 2
) (
    input  logic [1:0]  cur,
    input  logic [1:0]  ret,
    input  logic [15:0] pstate,
    input  logic [15:0] rp,
    input  logic [4:0]  any_grp,
    input  logic        g,
    input  logic        any_a,
    input  logic [15:0] sets_w,
    input  logic [15:0] sets_p,
    output logic [1:0]  next_cnt,
    output logic        next_busy
);
    logic b0, b1, keep, gate;
    leaf_sub2_b0 u_b0 (.a(cur), .b(ret), .y(b0));
    leaf_sub2_b1 u_b1 (.a(cur), .b(ret), .y(b1));
    generate
        if (CAP == 2) begin : g_cap2
            leaf_sub2_eq2 u_kp (.a(cur), .b(ret), .y(keep));
            leaf_sub2_eq1 u_gt (.a(cur), .b(ret), .y(gate));
        end else begin : g_cap1
            leaf_sub2_eq1 u_kp (.a(cur), .b(ret), .y(keep));
            leaf_sub2_eq0 u_gt (.a(cur), .b(ret), .y(gate));
        end
    endgenerate

    logic ls;
    issue_sel16 u_ls (.s(pstate), .x(sets_w), .y(ls));

    logic [5:0] v;
    genvar k;
    generate
        for (k = 0; k < 5; k = k + 1) begin : g_p
            leaf_prio3 u_p (.r(rp[3*k +: 3]), .c(sets_p[3*k +: 3]), .y(v[k]));
        end
    endgenerate
    leaf_and2 u_p5 (.a(rp[15]), .b(sets_p[15]), .y(v[5]));

    logic bg_ls, bg_va, bg_vb;
    leaf_and2 u_bgls (.a(ls), .b(gate), .y(bg_ls));
    leaf_pm3g u_bgva (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(gate), .y(bg_va));
    leaf_pm3g u_bgvb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(gate), .y(bg_vb));
    leaf_fin6 u_busy (.k(keep), .g(g), .lc(bg_ls), .a(any_a), .va(bg_va), .vb(bg_vb), .y(next_busy));

    logic c0_va, c0_vb;
    leaf_pm3   u_c0va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .y(c0_va));
    leaf_pm3   u_c0vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .y(c0_vb));
    leaf_fin6x u_cnt0 (.b(b0), .g(g), .lc(ls), .a(any_a), .va(c0_va), .vb(c0_vb), .y(next_cnt[0]));

    logic c1_ls, c1_va, c1_vb;
    leaf_and2  u_c1ls (.a(ls), .b(b0), .y(c1_ls));
    leaf_pm3g  u_c1va (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(b0), .y(c1_va));
    leaf_pm3g  u_c1vb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(b0), .y(c1_vb));
    leaf_fin6x u_cnt1 (.b(b1), .g(g), .lc(c1_ls), .a(any_a), .va(c1_va), .vb(c1_vb), .y(next_cnt[1]));
endmodule

// 1-bit credit counter (CAP = 1: counter is busy_q itself), level 5.
module issue_credit1 (
    input  logic        cur,
    input  logic        ret,
    input  logic [15:0] pstate,
    input  logic [15:0] rp,
    input  logic [4:0]  any_grp,
    input  logic        g,
    input  logic        any_a,
    input  logic [15:0] sets_w,
    input  logic [15:0] sets_p,
    output logic        next_busy
);
    logic keep, gate, ls, bg_ls, bg_va, bg_vb;
    leaf_andn2 u_kp (.a(cur), .b(ret), .y(keep));
    leaf_nor2  u_gt (.a(cur), .b(ret), .y(gate));

    issue_sel16 u_ls (.s(pstate), .x(sets_w), .y(ls));

    logic [5:0] v;
    genvar k;
    generate
        for (k = 0; k < 5; k = k + 1) begin : g_p
            leaf_prio3 u_p (.r(rp[3*k +: 3]), .c(sets_p[3*k +: 3]), .y(v[k]));
        end
    endgenerate
    leaf_and2 u_p5 (.a(rp[15]), .b(sets_p[15]), .y(v[5]));

    leaf_and2 u_bgls (.a(ls), .b(gate), .y(bg_ls));
    leaf_pm3g u_bgva (.a0(any_grp[0]), .v0(v[0]), .a1(any_grp[1]), .v1(v[1]), .v2(v[2]), .gt(gate), .y(bg_va));
    leaf_pm3g u_bgvb (.a0(any_grp[3]), .v0(v[3]), .a1(any_grp[4]), .v1(v[4]), .v2(v[5]), .gt(gate), .y(bg_vb));
    leaf_fin6 u_busy (.k(keep), .g(g), .lc(bg_ls), .a(any_a), .va(bg_va), .vb(bg_vb), .y(next_busy));
endmodule

// =============================================================================
// 1-LUT6 leaves (each at most 6 inputs, 1 output, kept as its own cell)
// =============================================================================

// Pick and priority-tree leaves
(* keep_hierarchy *) module leaf_fitpair6 (input logic [1:0] u, occ, input logic n, b, output logic y);
    logic [2:0] s; assign s = {1'b0, u} + {1'b0, occ}; assign y = (s > 3'd3) | (n & b);
endmodule
(* keep_hierarchy *) module leaf_pairs3   (input logic [2:0] a, b, output logic y); assign y = |(a & b); endmodule
(* keep_hierarchy *) module leaf_and_nor5 (input logic a, input logic [4:0] p, output logic y); assign y = a & ~(|p); endmodule
(* keep_hierarchy *) module leaf_or6      (input logic [5:0] x, output logic y); assign y = |x; endmodule
(* keep_hierarchy *) module leaf_or2      (input logic a, b, output logic y); assign y = a | b; endmodule
(* keep_hierarchy *) module leaf_nor2     (input logic a, b, output logic y); assign y = ~(a | b); endmodule
(* keep_hierarchy *) module leaf_nor4     (input logic [3:0] x, output logic y); assign y = ~(|x); endmodule
(* keep_hierarchy *) module leaf_and2     (input logic a, b, output logic y); assign y = a & b; endmodule
(* keep_hierarchy *) module leaf_andn2    (input logic a, b, output logic y); assign y = a & ~b; endmodule
(* keep_hierarchy *) module leaf_and4     (input logic a, b, c, d, output logic y); assign y = a & b & c & d; endmodule
(* keep_hierarchy *) module leaf_and5     (input logic a, b, c, d, e, output logic y); assign y = a & b & c & d & e; endmodule
(* keep_hierarchy *) module leaf_or_and   (input logic a, b, c, output logic y); assign y = a | (b & c); endmodule
(* keep_hierarchy *) module leaf_mux3     (input logic s, a, b, output logic y); assign y = s ? a : b; endmodule
(* keep_hierarchy *) module leaf_gpick6   (input logic g, l, r, input logic [2:0] o, output logic y); assign y = g ? l : (r & ~(|o)); endmodule
(* keep_hierarchy *) module leaf_ln5      (input logic w, g, aa, ab, l, output logic y); assign y = w | (~g & ~aa & ~ab & l); endmodule
(* keep_hierarchy *) module leaf_sgn6     (input logic w, a, b, l, aa, ab, output logic y); assign y = w ? a : (l & ~aa & ~ab & b); endmodule
(* keep_hierarchy *) module leaf_prio3    (input logic [2:0] r, c, output logic y); assign y = r[0] ? c[0] : r[1] ? c[1] : (r[2] & c[2]); endmodule
(* keep_hierarchy *) module leaf_pm3      (input logic a0, v0, a1, v1, v2, output logic y); assign y = a0 ? v0 : a1 ? v1 : v2; endmodule
(* keep_hierarchy *) module leaf_pm3g     (input logic a0, v0, a1, v1, v2, gt, output logic y); assign y = gt & (a0 ? v0 : a1 ? v1 : v2); endmodule
(* keep_hierarchy *) module leaf_fin6     (input logic k, g, lc, a, va, vb, output logic y); assign y = k | (g ? lc : (a ? va : vb)); endmodule
(* keep_hierarchy *) module leaf_fin6x    (input logic b, g, lc, a, va, vb, output logic y); assign y = b ^ (g ? lc : (a ? va : vb)); endmodule
(* keep_hierarchy *) module leaf_fin6h    (input logic g, aa, ab, lh, va, vb, output logic y); assign y = (g | (~aa & ~ab)) ? lh : (aa ? va : vb); endmodule

// RF read-window step leaves (book earliest free slots, shift, popcount with resv)
`define ISSUE_WINSTEP \
    function automatic [4:0] winstep(input logic [2:0] win, input logic [1:0] u, input logic resv); \
        logic [2:0] w; logic [1:0] left; int i; \
        begin \
            w = win; left = u; \
            for (i = 0; i < 3; i = i + 1) if (!w[i] && left != 2'd0) begin w[i] = 1'b1; left = left - 2'd1; end \
            winstep[2:0] = {resv, w[2], w[1]}; \
            winstep[4:3] = {1'b0, resv} + {1'b0, w[2]} + {1'b0, w[1]}; \
        end \
    endfunction

(* keep_hierarchy *) module leaf_wc0 (input logic [2:0] win, input logic [1:0] u, output logic y);
    `ISSUE_WINSTEP logic [4:0] t; assign t = winstep(win, u, 1'b0); assign y = t[0];
endmodule
(* keep_hierarchy *) module leaf_wc1 (input logic [2:0] win, input logic [1:0] u, output logic y);
    `ISSUE_WINSTEP logic [4:0] t; assign t = winstep(win, u, 1'b0); assign y = t[1];
endmodule
(* keep_hierarchy *) module leaf_wc3 (input logic [2:0] win, input logic [1:0] u, input logic resv, output logic y);
    `ISSUE_WINSTEP logic [4:0] t; assign t = winstep(win, u, resv); assign y = t[3];
endmodule
(* keep_hierarchy *) module leaf_wc4 (input logic [2:0] win, input logic [1:0] u, input logic resv, output logic y);
    `ISSUE_WINSTEP logic [4:0] t; assign t = winstep(win, u, resv); assign y = t[4];
endmodule
`undef ISSUE_WINSTEP

(* keep_hierarchy *) module leaf_resv5 (input logic denied, input logic [3:0] pipe, output logic y);
    assign y = denied & ~(|pipe);
endmodule

// Prep leaves (depbars, shmem order, calendar, write inhibit, misc, stall decrement)
(* keep_hierarchy *) module leaf_pair2  (input logic w0, n0, w1, n1, output logic y); assign y = (w0 & n0) | (w1 & n1); endmodule
(* keep_hierarchy *) module leaf_pair2r (input logic w0, n0, r0, w1, n1, r1, output logic y); assign y = (w0 & (n0 | r0)) | (w1 & (n1 | r1)); endmodule
(* keep_hierarchy *) module leaf_ordx   (input logic [1:0] k, input logic wnz, rnz, nnz, output logic y);
    assign y = ~((k == 2'd1) & wnz) & ~((k == 2'd2) & rnz) & ~((k == 2'd3) & nnz);
endmodule
(* keep_hierarchy *) module leaf_pc (input logic [1:0] xk, hk, input logic xval, h_halt, output logic y);
    logic hs, conflict;
    assign hs = (hk == 2'd1) | (hk == 2'd2);
    assign conflict = ((xk == 2'd1) & (hk == 2'd2)) | ((xk == 2'd2) & (hk == 2'd1)) | ((xk == 2'd3) & hs);
    assign y = xval & ~h_halt & ~conflict;
endmodule
(* keep_hierarchy *) module leaf_misc_n (input logic halted, probe, probe_ret, slot, slot_clr, slot_take, output logic y);
    assign y = ~halted & ~(probe & ~probe_ret) & ~((slot & ~slot_clr) | slot_take);
endmodule
(* keep_hierarchy *) module leaf_won_misc (input logic holds_br, is_probe, slot, slot_clr, slot_take, output logic y);
    assign y = ~holds_br & ~is_probe & ~((slot & ~slot_clr) | slot_take);
endmodule
(* keep_hierarchy *) module leaf_dep_ord_n (input logic [2:0] d, input logic ox, has_head, redir, output logic y);
    assign y = ~(|d) & ox & has_head & ~redir;
endmodule
(* keep_hierarchy *) module leaf_dep_ord_w (input logic [2:0] d, input logic ox, pc, st_le1, output logic y);
    assign y = ~(|d) & ox & pc & st_le1;
endmodule
(* keep_hierarchy *) module leaf_bank2  (input logic bank, input logic [1:0] c, output logic y); assign y = bank ? c[1] : c[0]; endmodule
(* keep_hierarchy *) module leaf_cal_ok (input logic [1:0] cls, input logic ba, bf, bs, output logic y);
    assign y = (cls == 2'd1) ? ~ba : (cls == 2'd2) ? ~bf : (cls == 2'd3) ? ~bs : 1'b1;
endmodule
(* keep_hierarchy *) module leaf_inh_ok (input logic [1:0] cls, input logic bank, i0, i1, output logic y);
    assign y = ~((|cls) & (bank ? i1 : i0));
endmodule
(* keep_hierarchy *) module leaf_wr3a   (input logic [2:0] v, k, output logic y); assign y = |(v & ~k); endmodule
(* keep_hierarchy *) module leaf_wr3b   (input logic [2:0] v, k, output logic y); assign y = |(v & k); endmodule
(* keep_hierarchy *) module leaf_wr5a   (input logic x, input logic [1:0] v, k, output logic y); assign y = x | (|(v & ~k)); endmodule
(* keep_hierarchy *) module leaf_wr5b   (input logic x, input logic [1:0] v, k, output logic y); assign y = x | (|(v & k)); endmodule
(* keep_hierarchy *) module leaf_inha   (input logic x, input logic [1:0] v, k, input logic ob, output logic y); assign y = ob & (x | (|(v & ~k))); endmodule
(* keep_hierarchy *) module leaf_inhb   (input logic x, input logic [1:0] v, k, input logic ob, output logic y); assign y = ob & (x | (|(v & k))); endmodule
(* keep_hierarchy *) module leaf_keep_owed (input logic owed, rdy, booked, output logic y); assign y = owed & (~rdy | booked); endmodule
(* keep_hierarchy *) module leaf_probe_d (input logic q, ret, w, set, output logic y); assign y = (q & ~ret) | (w & set); endmodule
(* keep_hierarchy *) module leaf_slot_d  (input logic q, clr, take, output logic y); assign y = (q & ~clr) | take; endmodule

// Write-calendar class+bank match leaves
(* keep_hierarchy *) module leaf_cls_b0_1 (input logic [1:0] cls, input logic bank, output logic y); assign y = (cls == 2'd1) & ~bank; endmodule
(* keep_hierarchy *) module leaf_cls_b0_2 (input logic [1:0] cls, input logic bank, output logic y); assign y = (cls == 2'd2) & ~bank; endmodule
(* keep_hierarchy *) module leaf_cls_b0_3 (input logic [1:0] cls, input logic bank, output logic y); assign y = (cls == 2'd3) & ~bank; endmodule
(* keep_hierarchy *) module leaf_wr_b0    (input logic [1:0] cls, input logic bank, output logic y); assign y = (|cls) & ~bank; endmodule
(* keep_hierarchy *) module leaf_cls_b1_1 (input logic [1:0] cls, input logic bank, output logic y); assign y = (cls == 2'd1) & bank; endmodule
(* keep_hierarchy *) module leaf_cls_b1_2 (input logic [1:0] cls, input logic bank, output logic y); assign y = (cls == 2'd2) & bank; endmodule
(* keep_hierarchy *) module leaf_cls_b1_3 (input logic [1:0] cls, input logic bank, output logic y); assign y = (cls == 2'd3) & bank; endmodule
(* keep_hierarchy *) module leaf_wr_b1    (input logic [1:0] cls, input logic bank, output logic y); assign y = (|cls) & bank; endmodule

// 5-bit saturating decrement leaves (stall countdown)
(* keep_hierarchy *) module leaf_dec5_0 (input logic [4:0] x, output logic y); logic [4:0] d; assign d = (x == 5'd0) ? 5'd0 : (x - 5'd1); assign y = d[0]; endmodule
(* keep_hierarchy *) module leaf_dec5_1 (input logic [4:0] x, output logic y); logic [4:0] d; assign d = (x == 5'd0) ? 5'd0 : (x - 5'd1); assign y = d[1]; endmodule
(* keep_hierarchy *) module leaf_dec5_2 (input logic [4:0] x, output logic y); logic [4:0] d; assign d = (x == 5'd0) ? 5'd0 : (x - 5'd1); assign y = d[2]; endmodule
(* keep_hierarchy *) module leaf_dec5_3 (input logic [4:0] x, output logic y); logic [4:0] d; assign d = (x == 5'd0) ? 5'd0 : (x - 5'd1); assign y = d[3]; endmodule
(* keep_hierarchy *) module leaf_dec5_4 (input logic [4:0] x, output logic y); logic [4:0] d; assign d = (x == 5'd0) ? 5'd0 : (x - 5'd1); assign y = d[4]; endmodule

// Credit subtractor leaves (base = a - b, or a - b + l for TMA launch copy)
(* keep_hierarchy *) module leaf_sub3_b0  (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = d[0]; endmodule
(* keep_hierarchy *) module leaf_sub3_b1  (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = d[1]; endmodule
(* keep_hierarchy *) module leaf_sub3_b2  (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = d[2]; endmodule
(* keep_hierarchy *) module leaf_sub3_c2  (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = d[1] & d[0]; endmodule
(* keep_hierarchy *) module leaf_sub3_eq4 (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = (d == 3'd4); endmodule
(* keep_hierarchy *) module leaf_sub3_eq3 (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = (d == 3'd3); endmodule
(* keep_hierarchy *) module leaf_sub3_eq2 (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = (d == 3'd2); endmodule
(* keep_hierarchy *) module leaf_sub3_eq1 (input logic [2:0] a, b, output logic y); logic [2:0] d; assign d = a - b; assign y = (d == 3'd1); endmodule

(* keep_hierarchy *) module leaf_sub3l_b0  (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = d[0]; endmodule
(* keep_hierarchy *) module leaf_sub3l_b1  (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = d[1]; endmodule
(* keep_hierarchy *) module leaf_sub3l_b2  (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = d[2]; endmodule
(* keep_hierarchy *) module leaf_sub3l_c2  (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = d[1] & d[0]; endmodule
(* keep_hierarchy *) module leaf_sub3l_eq4 (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = (d == 3'd4); endmodule
(* keep_hierarchy *) module leaf_sub3l_eq3 (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = (d == 3'd3); endmodule
(* keep_hierarchy *) module leaf_sub3l_eq2 (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = (d == 3'd2); endmodule
(* keep_hierarchy *) module leaf_sub3l_eq1 (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = (d == 3'd1); endmodule
(* keep_hierarchy *) module leaf_sub3l_eq0 (input logic [2:0] a, input logic [1:0] b, input logic l, output logic y); logic [2:0] d; assign d = a - {1'b0, b} + {2'b0, l}; assign y = (d == 3'd0); endmodule

(* keep_hierarchy *) module leaf_sub2_b0  (input logic [1:0] a, b, output logic y); logic [1:0] d; assign d = a - b; assign y = d[0]; endmodule
(* keep_hierarchy *) module leaf_sub2_b1  (input logic [1:0] a, b, output logic y); logic [1:0] d; assign d = a - b; assign y = d[1]; endmodule
(* keep_hierarchy *) module leaf_sub2_eq2 (input logic [1:0] a, b, output logic y); logic [1:0] d; assign d = a - b; assign y = (d == 2'd2); endmodule
(* keep_hierarchy *) module leaf_sub2_eq1 (input logic [1:0] a, b, output logic y); logic [1:0] d; assign d = a - b; assign y = (d == 2'd1); endmodule
(* keep_hierarchy *) module leaf_sub2_eq0 (input logic [1:0] a, b, output logic y); logic [1:0] d; assign d = a - b; assign y = (d == 2'd0); endmodule
