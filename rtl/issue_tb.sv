// Lockstep replay testbench for rtl/issue.sv against simulator port dumps.
// Feeds only port inputs from +trace=<file> from synchronous reset and checks
// grant, winner_id, and winner_oh on every cycle (grant and no-grant alike).
`timescale 1ns/1ps

module issue_tb;
    localparam int WARPS            = 16;
    localparam int RF_BANKS         = 2;
    localparam int DEPBARS          = 6;
    localparam int RF_ASYNC_WRITERS = 5;

    logic                        clk = 1'b0;
    logic                        rst = 1'b1;

    logic [WARPS-1:0]            buf_has_head_q      = '0;
    logic [WARPS-1:0]            buf_has_next_q      = '0;
    logic [WARPS*5-1:0]          h_stall_q           = '0;
    logic [WARPS*DEPBARS-1:0]    h_wait_mask_q       = '0;
    logic [WARPS*2-1:0]          h_shmem_kind_q      = '0;
    logic [WARPS*2-1:0]          h_write_cls_q       = '0;
    logic [WARPS-1:0]            h_write_bank_q      = '0;
    logic [WARPS*2-1:0]          h_reads_b0_q        = '0;
    logic [WARPS*2-1:0]          h_reads_b1_q        = '0;
    logic [WARPS*10-1:0]         h_needs_q           = '0;
    logic [WARPS*2-1:0]          h_urf_later_q       = '0;
    logic [WARPS-1:0]            h_is_halt_q         = '0;
    logic [WARPS-1:0]            h_holds_branch_q    = '0;
    logic [WARPS-1:0]            h_is_probe_q        = '0;

    logic [WARPS*DEPBARS-1:0]    n_wait_mask_q       = '0;
    logic [WARPS*2-1:0]          n_shmem_kind_q      = '0;
    logic [WARPS*2-1:0]          n_write_cls_q       = '0;
    logic [WARPS-1:0]            n_write_bank_q      = '0;
    logic [WARPS*2-1:0]          n_reads_b0_q        = '0;
    logic [WARPS*2-1:0]          n_reads_b1_q        = '0;
    logic [WARPS*10-1:0]         n_needs_q           = '0;

    logic [WARPS*DEPBARS-1:0]    depbar_q_nonzero    = '0;
    logic [WARPS-1:0]            shmem_q_reads_nz    = '0;
    logic [WARPS-1:0]            shmem_q_writes_nz   = '0;
    logic [WARPS-1:0]            shmem_q_nar_nz      = '0;
    logic [RF_BANKS-1:0]         rf_read_denied_q    = '0;
    logic [RF_BANKS-1:0]         rf_read_fixed_q     = '0;
    logic                        launch_tma_credit_q = 1'b0;

    logic [WARPS-1:0]            branch_redirect     = '0;
    logic [WARPS-1:0]            mbar_probe_return   = '0;
    logic [WARPS-1:0]            mbar_slot_take      = '0;
    logic [WARPS-1:0]            mbar_slot_clear     = '0;
    logic [1:0]                  credit_ret_tma_q    = '0;
    logic [1:0]                  credit_ret_mma_q    = '0;
    logic                        credit_ret_acc_ld   = 1'b0;
    logic                        credit_ret_acc_st   = 1'b0;
    logic [1:0]                  credit_ret_read_q   = '0;
    logic [1:0]                  credit_ret_write_q  = '0;
    logic [1:0]                  credit_ret_lsu_q    = '0;
    logic [2:0]                  credit_ret_tma_srec = '0;
    logic [RF_ASYNC_WRITERS-1:0] rf_writer_valid     = '0;
    logic [RF_ASYNC_WRITERS-1:0] rf_writer_bank      = '0;

    logic [WARPS-1:0]            ready;
    logic                        grant;
    logic [WARPS-1:0]            winner_oh;
    logic [3:0]                  winner_id;

    issue dut (
        .clk                (clk),
        .rst                (rst),
        .buf_has_head_q     (buf_has_head_q),
        .buf_has_next_q     (buf_has_next_q),
        .h_stall_q          (h_stall_q),
        .h_wait_mask_q      (h_wait_mask_q),
        .h_shmem_kind_q     (h_shmem_kind_q),
        .h_write_cls_q      (h_write_cls_q),
        .h_write_bank_q     (h_write_bank_q),
        .h_reads_b0_q       (h_reads_b0_q),
        .h_reads_b1_q       (h_reads_b1_q),
        .h_needs_q          (h_needs_q),
        .h_urf_later_q      (h_urf_later_q),
        .h_is_halt_q        (h_is_halt_q),
        .h_holds_branch_q   (h_holds_branch_q),
        .h_is_probe_q       (h_is_probe_q),
        .n_wait_mask_q      (n_wait_mask_q),
        .n_shmem_kind_q     (n_shmem_kind_q),
        .n_write_cls_q      (n_write_cls_q),
        .n_write_bank_q     (n_write_bank_q),
        .n_reads_b0_q       (n_reads_b0_q),
        .n_reads_b1_q       (n_reads_b1_q),
        .n_needs_q          (n_needs_q),
        .depbar_q_nonzero   (depbar_q_nonzero),
        .shmem_q_reads_nz   (shmem_q_reads_nz),
        .shmem_q_writes_nz  (shmem_q_writes_nz),
        .shmem_q_nar_nz     (shmem_q_nar_nz),
        .rf_read_denied_q   (rf_read_denied_q),
        .rf_read_fixed_q    (rf_read_fixed_q),
        .launch_tma_credit_q(launch_tma_credit_q),
        .branch_redirect    (branch_redirect),
        .mbar_probe_return  (mbar_probe_return),
        .mbar_slot_take     (mbar_slot_take),
        .mbar_slot_clear    (mbar_slot_clear),
        .credit_ret_tma_q   (credit_ret_tma_q),
        .credit_ret_mma_q   (credit_ret_mma_q),
        .credit_ret_acc_ld  (credit_ret_acc_ld),
        .credit_ret_acc_st  (credit_ret_acc_st),
        .credit_ret_read_q  (credit_ret_read_q),
        .credit_ret_write_q (credit_ret_write_q),
        .credit_ret_lsu_q   (credit_ret_lsu_q),
        .credit_ret_tma_srec(credit_ret_tma_srec),
        .rf_writer_valid    (rf_writer_valid),
        .rf_writer_bank     (rf_writer_bank),
        .ready              (ready),
        .grant              (grant),
        .winner_oh          (winner_oh),
        .winner_id          (winner_id)
    );

    task automatic step_clk;
        begin
            #1 clk = 1'b1;
            #1 clk = 1'b0;
        end
    endtask

    string  trace_path;
    integer fd, rc;
    integer cyc, cycles, grants, no_grants, mismatches;
    logic       exp_grant;
    logic [3:0] exp_winner;
    logic [WARPS-1:0] exp_oh;

    initial begin
        if (!$value$plusargs("trace=%s", trace_path)) begin
            $display("ERROR: missing +trace=<path>");
            $fatal(1, "missing +trace");
        end
        fd = $fopen(trace_path, "r");
        if (fd == 0) begin
            $display("ERROR: cannot open trace '%s'", trace_path);
            $fatal(1, "cannot open trace");
        end

        rst = 1'b1;
        step_clk();
        step_clk();
        rst = 1'b0;

        cycles     = 0;
        grants     = 0;
        no_grants  = 0;
        mismatches = 0;

        while (!$feof(fd)) begin
            rc = $fscanf(fd,
                "%d %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                cyc,
                buf_has_head_q, buf_has_next_q,
                h_stall_q, h_wait_mask_q,
                h_shmem_kind_q, h_write_cls_q, h_write_bank_q,
                h_reads_b0_q, h_reads_b1_q, h_needs_q, h_urf_later_q,
                h_is_halt_q, h_holds_branch_q, h_is_probe_q,
                n_wait_mask_q, n_shmem_kind_q, n_write_cls_q, n_write_bank_q,
                n_reads_b0_q, n_reads_b1_q, n_needs_q,
                depbar_q_nonzero, shmem_q_reads_nz, shmem_q_writes_nz, shmem_q_nar_nz,
                rf_read_denied_q, rf_read_fixed_q, launch_tma_credit_q,
                branch_redirect, mbar_probe_return, mbar_slot_take, mbar_slot_clear,
                credit_ret_tma_q, credit_ret_mma_q, credit_ret_acc_ld, credit_ret_acc_st,
                credit_ret_read_q, credit_ret_write_q, credit_ret_lsu_q, credit_ret_tma_srec,
                rf_writer_valid, rf_writer_bank,
                exp_grant, exp_winner);
            if (rc <= 0) begin
                // Trailing whitespace or EOF.
            end else if (rc != 45) begin
                $display("ERROR: malformed trace row at cycle %0d (parsed %0d of 45 fields)", cycles, rc);
                $fatal(1, "malformed trace row");
            end else begin
                #1;
                exp_oh = exp_grant ? (16'd1 << exp_winner) : 16'd0;
                if (exp_grant) grants = grants + 1;
                else           no_grants = no_grants + 1;
                if (grant !== exp_grant || winner_oh !== exp_oh ||
                    (exp_grant && (winner_id !== exp_winner)) ||
                    (!exp_grant && (winner_id !== 4'd0))) begin
                    mismatches = mismatches + 1;
                    if (mismatches <= 10) begin
                        $display("MISMATCH cycle=%0d expected=(grant=%0b winner=%0d) actual=(grant=%0b winner_id=%0d winner_oh=%h) ready=%h",
                            cyc, exp_grant, exp_winner, grant, winner_id, winner_oh, ready);
                    end
                end
                cycles = cycles + 1;
                step_clk();
            end
        end

        $fclose(fd);
        $display("REPLAY cycles=%0d grants=%0d no_grants=%0d mismatches=%0d",
            cycles, grants, no_grants, mismatches);
        if (cycles == 0 || mismatches != 0) begin
            $fatal(1, "issue lockstep replay failed");
        end
        $finish;
    end
endmodule
