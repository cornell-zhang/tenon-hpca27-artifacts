# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""PIM device target trees -- the importable device library.

Each ``build_<backend>_target()`` returns a fresh ``@allo.target`` device tree
containing structure, functional semantics, and ``emit=`` callbacks only.
Executable cycle programs are separate modules under :mod:`allo.pim.costs`.
Codegen passes a backend-specific context whose ``cmd(...)`` translates Tenon
handles into each simulator's operand encoding.

Moved here from ``tests/spmw/_fixtures.py`` (2026-06-30): these are reusable
hardware descriptions, not test scaffolding. The five suite backends are
keyed by ``target.name`` so a kernel folder names a backend, never a tree.
"""

from __future__ import annotations

import math

import allo
from allo.spmw_match import select


def build_samsung_target():
    """Samsung HBM-PIM target tree -- faithful to PIMSimulator + ISCA'21.

    Structure: the target `samsung_hbm_pim` contains two scopes -- a device
    scope `hbm_pim` (the near-bank PIM fabric) and a `host` scope that declares
    the explicit host<->device data-transfer primitives, naming device memory
    (`hbm_pim.banks`, `hbm_pim.grf_a`, `hbm_pim.crf`, ...) as one endpoint.

    Hardware model (design_doc/compiler/samsung-pim-isa.md; PIMSimulator
    src/{PIMCmd,PIMRank,PIMBlock}.{h,cpp}, ini/HBM2_samsung_2M_16B_x64.ini):
      * 16 pseudo-channels (paper); 16 banks/channel = 4 bank-groups x 4 banks.
      * 8 PIM execution units/channel, one per even/odd bank pair (NUM_PIM_BLOCKS=8).
      * Per PIM block: GRF_A[8] + GRF_B[8] (each 256-bit = 16 FP16), SRF (1 burst,
        split SRF_M lanes 0-7 / SRF_A lanes 8-15). CRF = 32 microcode words
        shared by the channel's 8 blocks (hard 32-instruction cap).
      * 9 real opcodes: NOP/JUMP/EXIT (flow), ADD/MUL/MAC/MAD (arith), MOV/FILL
        (data-move). ReLU is the isRelu flag on MOV/FILL, not a separate opcode.

    The emit lambdas use Tenon handles directly; codegen passes a backend
    `ctx` whose `cmd(...)` translates them to the simulator's operand encoding.
    Cycle behavior lives exclusively in ``allo.pim.costs.samsung``.
    """

    @allo.target("samsung_hbm_pim")
    def samsung_hbm_pim():
        # ============================ device ============================ #
        @allo.device
        def hbm_pim():
            # 16 pseudo-channels (sim runs up to 64 logical channels).
            @allo.unit(mapping={"channel": 16})
            def pseudo_channel():
                # 16 banks/channel (4 bank-groups x 4 banks), FP16,
                # 16384 rows x 128 cols (ini NUM_BANKS/NUM_ROWS/NUM_COLS).
                banks = allo.mem(
                    banks=16,
                    bank_groups=4,
                    rows=16384,
                    cols=128,
                    width=8,
                    name="banks",
                )
                # 32-word microcode store shared by the channel's 8 PIM
                # blocks; hard cap = 32 instructions (CRF, PIMRank.h:90-98).
                crf = allo.mem(entries=32, width=32, name="crf")

                # 8 PIM execution units, one per even/odd bank pair.
                @allo.unit(mapping={"pim": 8})
                def pim():
                    _, pid = allo.get_uid()
                    even_bank = banks[2 * pid]
                    odd_bank = banks[2 * pid + 1]
                    # GRF_A / GRF_B: 8 entries x 256-bit (16 FP16) each.
                    grf_a = allo.reg(8, 256, name="grf_a")
                    grf_b = allo.reg(8, 256, name="grf_b")
                    # SRF: 1 burst (256-bit), SRF_M lanes 0-7 / SRF_A 8-15;
                    # a read broadcasts one scalar lane to all 16 lanes.
                    srf = allo.reg(1, 256, name="srf")

                    # ----------------- data-move opcodes ----------------- #
                    # Bank-row tile -> 8 GRF entries is FILL (8x auto-repeat
                    # sweeping column&7), NOT a single MOV (PIMRank.cpp:362-377).
                    allo.move(
                        "LD_A",
                        src=even_bank,
                        dst=grf_a,
                        emit=lambda ctx: ctx.cmd("FILL", dst=grf_a, src0=even_bank),
                    )
                    allo.move(
                        "LD_B",
                        src=odd_bank,
                        dst=grf_b,
                        emit=lambda ctx: ctx.cmd("FILL", dst=grf_b, src0=odd_bank),
                    )
                    # GRF -> bank writeback is a NOP+WRITE column-command drain,
                    # NOT a MOV: ISA-1.0 validationCheck forbids a bank dst with
                    # a GRF src (PIMCmd.cpp:73-97; PIMRank.cpp:474-487).
                    allo.move(
                        "ST_A",
                        src=grf_a,
                        dst=even_bank,
                        emit=lambda ctx: ctx.drain(dst=even_bank, src0=grf_a),
                    )
                    allo.move(
                        "ST_B",
                        src=grf_b,
                        dst=odd_bank,
                        emit=lambda ctx: ctx.drain(dst=odd_bank, src0=grf_b),
                    )
                    # JUMP: real backward-branch flow opcode for the inner-K
                    # fold (PIMCmd.cpp:39-42; PIMRank.cpp:344-359).
                    allo.move(
                        "JUMP",
                        src=grf_b,
                        dst=grf_b,
                        emit=lambda ctx: ctx.cmd("JUMP"),
                    )

                    # ------------------- compute opcodes ----------------- #
                    # Legal operand sources: GRF_A/GRF_B, SRF_M/SRF_A,
                    # EVEN/ODD_BANK (PIMCmd.h:45-55). dst forbids a bank when
                    # the src is a GRF (ISA-1.0); enforced at emit/codegen.
                    # SRF_M/SRF_A are real ISA sources, but `srf` is left out of
                    # the operand set: SamsungCtx._opd encodes only GRF_A/GRF_B
                    # and the conductor (TenonConductor.inc, pim_driver GENERIC)
                    # has no SRF upload, so an SRF operand could be placed but
                    # neither emitted nor executed (release audit C-01, Q6).
                    any_bank = allo.any_(banks)
                    any_reg = allo.any_([grf_a, grf_b])
                    operand = allo.or_(any_bank, any_reg)
                    allo.op(
                        "MUL",
                        src=(operand, operand),
                        dst=any_reg,
                        fn=lambda x, y: x * y,
                        emit=lambda x, y, dst, ctx: ctx.cmd(
                            "MUL", dst=dst, src0=x, src1=y
                        ),
                    )
                    allo.op(
                        "ADD",
                        src=(operand, operand),
                        dst=any_reg,
                        fn=lambda x, y: x + y,
                        emit=lambda x, y, dst, ctx: ctx.cmd(
                            "ADD", dst=dst, src0=x, src1=y
                        ),
                    )
                    # MAC reads its dst as the accumulator (dst += src0*src1);
                    # GEMV uses dst=GRF_B (PIMBlock.cpp:64-85).
                    allo.op(
                        "MAC",
                        src=(operand, operand),
                        dst=grf_b,
                        accumulates=True,
                        fn=lambda x, y, acc: acc + x * y,
                        emit=lambda x, y, acc, ctx: ctx.cmd(
                            "MAC", dst=acc, src0=x, src1=y
                        ),
                    )
                    # MAD: explicit 3-source multiply-add (dst = s0*s1 + s2);
                    # only opcode with a real src2 (PIMBlock.cpp:87-107). No
                    # PolyBench kernel emits it yet -- declared for ISA parity.
                    allo.op(
                        "MAD",
                        src=(operand, operand, operand),
                        dst=any_reg,
                        fn=lambda x, y, z: x * y + z,
                        emit=lambda x, y, z, dst, ctx: ctx.cmd(
                            "MAD", dst=dst, src0=x, src1=y, src2=z
                        ),
                    )
                    # ReLU rides the isRelu flag on MOV (PIMRank.cpp:427-428),
                    # not a separate opcode.
                    allo.op(
                        "RELU",
                        src=(operand,),
                        dst=any_reg,
                        fn=lambda x: max(x, 0),
                        emit=lambda x, dst, ctx: ctx.cmd(
                            "MOV", dst=dst, src0=x, is_relu=1
                        ),
                    )

        # ============================= host ============================= #
        # The host's data-transfer primitives. Each names device memory
        # (hbm_pim.*) as one endpoint and host DRAM as the other; they are
        # the faithful preload/readback the pim_driver performs over
        # PIM_REG_RA (row 0x3fff) and ordinary bank RD/WR column commands.
        @allo.unit(mode="host")
        def host():
            host_dram = allo.mem(name="host_dram", bytes=1 << 34)

            # HAB broadcast: ONE host write replicated to GRF_A across all 8
            # PIM blocks (PIM_REG_RA cols 0x08-0x0f, PIMRank.cpp:183-187).
            allo.move(
                "BCAST_GRF_A",
                src=host_dram,
                dst=hbm_pim.grf_a,
                verb=allo.broadcast,
                emit=lambda ctx: ctx.host_broadcast(hbm_pim.grf_a),
            )
            allo.move(
                "BCAST_GRF_B",
                src=host_dram,
                dst=hbm_pim.grf_b,
                verb=allo.broadcast,
                emit=lambda ctx: ctx.host_broadcast(hbm_pim.grf_b),
            )
            # Scalar broadcast into SRF (col 0x01, PIMRank.cpp:196-201). A
            # scalar-into-vector replicate is still a broadcast; SRF is
            # disambiguated from GRF by device-handle identity, not by verb.
            allo.move(
                "BCAST_SRF",
                src=host_dram,
                dst=hbm_pim.srf,
                verb=allo.broadcast,
                emit=lambda ctx: ctx.host_broadcast(hbm_pim.srf),
            )
            # CRF program upload: <=32 microcode words (cols 0x04-0x07,
            # PIMRank.cpp:190-195). Microcode upload, no collective verb.
            allo.move(
                "PROGRAM_CRF",
                src=host_dram,
                dst=hbm_pim.crf,
                verb=allo.move_only,
                emit=lambda ctx: ctx.program_crf(hbm_pim.crf),
            )
            # Per-bank operand preload (scatter): host writes operand rows
            # into bank DRAM (BANK_TO_PIM, PIMRank.cpp:154-158).
            allo.move(
                "SCATTER_BANKS",
                src=host_dram,
                dst=hbm_pim.banks,
                verb=allo.scatter,
                emit=lambda ctx: ctx.host_scatter(hbm_pim.banks),
            )
            # Result readback (gather): host reads result bursts from bank
            # DRAM (PIMRank.cpp:247-253). Samsung output sum finishes on the
            # host CPU after gather (no cross-bank device reduce).
            allo.move(
                "GATHER_BANKS",
                src=hbm_pim.banks,
                dst=host_dram,
                verb=allo.gather,
                emit=lambda ctx: ctx.host_gather(hbm_pim.banks),
            )

    return samsung_hbm_pim


def build_aim_target():
    """Return the structural SK hynix GDDR6-AiM target.

    The topology and storage geometry follow ``aim_simulator``'s
    ``GDDR6_AiM_org`` preset: 32 channels, four bank groups per channel,
    four banks per group, 16K rows, and 1K columns.  One 256-bit column is
    the 16-lane BF16 vector consumed by a processing unit.  The Hot Chips
    34 system design exposes a 512 KiB host-side GPR SRAM, a 2 KiB Global
    Buffer per channel, and bank-resident activation LUT rows.

    This target deliberately contains no timing.  Simulator-derived cycle
    behavior lives in :mod:`allo.pim.costs.aim`.
    """

    @allo.target("aim")
    def aim():
        @allo.device
        def gddr6_aim():
            # System Architecture and Software Stack for GDDR6-AiM, slide 10:
            # the Operations Engine owns a 512 KiB GPR SRAM.  A 256-bit entry
            # is the granularity exposed by the simulator's GPR commands.
            gpr = allo.mem(
                size_bytes=512 * 1024,
                entries=(512 * 1024) // 32,
                width=256,
                name="gpr",
            )
            # A declared host computation between launches
            # (``allo.host_compute``): the host reads its inputs out of the
            # GPR and writes its outputs back into it.  Never matched from
            # source; priced by the cost program's HOST_COMPUTE rule from the
            # stage's declared volumes.
            allo.op(
                "HOST_COMPUTE",
                src=(gpr,),
                dst=gpr,
                fn=lambda x: x,
                matchable=False,
            )

            @allo.unit(mapping={"channel": 32})
            def channel():
                gb = allo.mem(entries=64, width=256, name="gb")
                # CENT's reference mapper uses a 32-entry register-reuse
                # window, and its functional model sizes the abstract latch
                # array from the same default reuse_size=32.  `slots` records
                # that installed mapper/simulator contract; it must not be
                # read as a claim about the circuit-level physical latch count.
                # The window is distinct from the 16 BF16 SIMD lanes.
                mac_reg = allo.reg(16, 16, name="mac_reg", slots=32)
                af_reg = allo.reg(16, 16, name="af_reg")
                # The JSSC design stores activation lookup tables in a
                # reserved word line in every DRAM bank.
                af_lut = allo.mem(
                    banks=16,
                    rows=1,
                    cols=1024,
                    width=16,
                    name="af_lut",
                )
                # Bank-slot conventions of CENT's AiM mapper, which the
                # installed simulator traces follow.  The EWMUL and bank-pair
                # MAC ISRs carry no bank operand: EWMUL reads slots
                # ewmul_slots[0] and [1] of every bank group and writes slot
                # [2]; a bank-pair MAC reads its shared buffer from
                # bank_pair_slots of every bank_pair_stride-bank pair.
                banks = allo.mem(
                    banks=16,
                    bank_groups=4,
                    rows=16384,
                    cols=1024,
                    width=16,
                    ewmul_slots=(0, 1, 2),
                    bank_pair_stride=2,
                    bank_pair_slots=(0, 1),
                    name="banks",
                )

                # Channel-wide data paths and instructions.  These are not
                # declared inside a bank: a single ISR channel mask launches
                # them over the channel's shared GB or all 16 banks.  AiM ops
                # and moves declare no `emit`: the only ISR encoder is
                # allo.pim.aim_lowering, reached through AimCtx.emit_program.
                allo.move(
                    "WR_ABK",
                    src=gpr,
                    dst=banks,
                )
                allo.move(
                    "WR_GB",
                    src=gpr,
                    dst=gb,
                )
                allo.move(
                    "WR_BIAS",
                    src=gpr,
                    dst=mac_reg,
                )
                allo.move(
                    "RD_MAC",
                    src=mac_reg,
                    dst=gpr,
                )
                allo.move(
                    "RD_AF",
                    src=af_reg,
                    dst=gpr,
                )
                allo.move(
                    "COPY_BKGB",
                    src=banks,
                    dst=gb,
                )
                allo.move(
                    "COPY_GBBK",
                    src=gb,
                    dst=banks,
                )

                any_bank = allo.any_(banks)
                # The y source also admits the banks: CENT's bank-pair MAC
                # (RMSNorm partial sums, x and y the same buffer) reads both
                # operands from bank_pair_slots of every bank_pair_stride pair
                # instead of the GB.
                allo.op(
                    "MAC_ABK",
                    src=(banks, allo.or_(gb, banks)),
                    dst=mac_reg,
                    accumulates=True,
                    matchable=False,
                    fn=lambda x, y, acc: acc + x * y,
                )
                allo.op(
                    "ADD",
                    src=(gpr, gpr),
                    dst=gpr,
                    fn=lambda x, y: x + y,
                    vector_width=16,
                )
                # The installed AF LUT is CENT's logistic sigmoid, written in
                # its exact tanh identity. The matcher keys on the callee name
                # ``tanh``.
                # AF reads the MAC accumulator latch (CENT/JSSC'23 issue order
                # MAC -> AF -> RD_AF; the AF ISR has no GPR operand).
                # A lookup table maps each input to one stored output value:
                # the whole expression is evaluated off-line in wide precision
                # and rounded once into the table's BF16 entry, so a source
                # that evaluates the expression in f32 and rounds once at the
                # store (`y[i] = 0.5 * tanh(0.5 * x[i]) + 0.5` with f32
                # literals) binds to it (`intermediate`).
                allo.op(
                    "AF",
                    src=(mac_reg,),
                    dst=af_reg,
                    fn=lambda x: 0.5 * math.tanh(0.5 * x) + 0.5,
                    vector_width=16,
                    intermediate="f32",
                )

                @allo.unit(mapping={"bank_group": 4})
                def bank_group():
                    # EWMUL multiplies two banks of the selected four-bank
                    # group into a third bank of the same group.
                    allo.op(
                        "MUL",
                        src=(any_bank, any_bank),
                        dst=any_bank,
                        fn=lambda x, y: x * y,
                        vector_width=16,
                    )

                    @allo.unit(mapping={"bank": 4})
                    def bank():
                        _, bg_id, bank_id = allo.get_uid()
                        bank_ref = banks[4 * bg_id + bank_id]

                        allo.move(
                            "WR_SBK",
                            src=gpr,
                            dst=bank_ref,
                        )
                        allo.move(
                            "RD_SBK",
                            src=bank_ref,
                            dst=gpr,
                        )
                        allo.move(
                            "ST_SBK",
                            src=gpr,
                            dst=bank_ref,
                        )
                        # y admits the bank too: the bank-pair form (see
                        # MAC_ABK above).
                        allo.op(
                            "MAC",
                            src=(bank_ref, allo.or_(gb, bank_ref)),
                            dst=mac_reg,
                            accumulates=True,
                            fn=lambda x, y, acc: acc + x * y,
                        )

        # Host DRAM traffic. Scatter and gather are raw W/R MEM bursts into
        # bank rows; broadcast stages one GPR vector and writes it with WR_ABK.
        @allo.unit(mode="host")
        def host():
            host_dram = allo.mem(name="host_dram", bytes=1 << 34)
            allo.move(
                "SCATTER_BANKS",
                src=host_dram,
                dst=gddr6_aim.banks,
                verb=allo.scatter,
                emit=lambda ctx: ctx.host_scatter(gddr6_aim.banks),
            )
            allo.move(
                "GATHER_BANKS",
                src=gddr6_aim.banks,
                dst=host_dram,
                verb=allo.gather,
                emit=lambda ctx: ctx.host_gather(gddr6_aim.banks),
            )
            allo.move(
                "BCAST_BANKS",
                src=host_dram,
                dst=gddr6_aim.banks,
                verb=allo.broadcast,
                emit=lambda ctx: ctx.host_broadcast(gddr6_aim.banks),
            )

    return aim


def build_upmem_target():
    """Return the structural target for one real UPMEM DIMM rank.

    The hierarchy and capacities follow the UPMEM architecture measured by
    Gomez-Luna et al.: one rank contains 64 independent DPUs; every DPU has
    64 MiB MRAM, 64 KiB WRAM, 24 KiB IRAM, and at most 24 tasklets.  The
    tasklets share the DPU pipeline and DMA engine, so tasklet count is a
    scheduling choice rather than another host-visible DPU partition.

    This target deliberately contains no latency constants.  Instruction,
    revolver-scheduling, DMA, and host-link cycles live in the standalone
    :mod:`allo.pim.costs.upmem` executable cost program.
    """

    @allo.target("upmem")
    def upmem():
        # ============================ device ============================ #
        @allo.device
        def dram_pim():
            # One rank is a containment/resource scope, not a degenerate
            # spatial program axis.  This keeps a workload mapping=[64]
            # aligned directly with the 64 DPU instances.
            @allo.unit()
            def rank():
                @allo.unit(mapping={"dpu": 64})
                def dpu():
                    mram = allo.mem(size_bytes=67108864, name="mram")
                    wram = allo.mem(size_bytes=65536, name="wram")
                    iram = allo.mem(size_bytes=24576, name="iram")
                    # Mutex/barrier state lives in the DPU's 256-byte atomic
                    # memory.  It is structural even though PolyBench kernels
                    # below only need the barrier runtime built on top of it.
                    atomic = allo.mem(size_bytes=256, name="atomic")

                    @allo.unit(mapping={"tasklet": 24})
                    def tasklet():
                        gprs = allo.reg(24, 32, name="gprs")

                        # -------- moves -------- #
                        allo.move(
                            "LD_MRAM",
                            src=mram,
                            dst=wram,
                            emit=lambda ctx: ctx.emit_c_line(
                                "mram_read(&{src}, &{dst}, BL);".format(
                                    src=ctx.handle_c_name(mram),
                                    dst=ctx.handle_c_name(wram),
                                )
                            ),
                        )
                        allo.move(
                            "ST_MRAM",
                            src=wram,
                            dst=mram,
                            emit=lambda ctx: ctx.emit_c_line(
                                "mram_write(&{src}, &{dst}, BL);".format(
                                    src=ctx.handle_c_name(wram),
                                    dst=ctx.handle_c_name(mram),
                                )
                            ),
                        )
                        # WRAM <-> GPR is folded by the DPU C compiler; these
                        # declarations retain the legal movement structure.
                        allo.move(
                            "LD_WRAM",
                            src=wram,
                            dst=gprs,
                            emit=lambda ctx: ctx.emit_c_line(
                                "/* WRAM->GPR fused by C compiler */"
                            ),
                        )
                        allo.move(
                            "ST_WRAM",
                            src=gprs,
                            dst=wram,
                            emit=lambda ctx: ctx.emit_c_line(
                                "/* GPR->WRAM fused by C compiler */"
                            ),
                        )

                        # -------- compute ops -------- #
                        any_wram = allo.any_(wram)
                        any_gpr = allo.any_([gprs])

                        allo.op(
                            "MUL",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y: x * y,
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = {a} * {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "ADD",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y: x + y,
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = {a} + {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "SUB",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y: x - y,
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = {a} - {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "DIV",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y: x / y,
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = {a} / {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        # The general MLIR-to-C path selects these primitives
                        # directly. CMP/SELECT/SQRT/BRANCH are not expression-
                        # matcher patterns because their MLIR forms are not the
                        # binary store tree recognized by spmw_match_engine.
                        allo.op(
                            "SQRT",
                            src=(allo.or_(any_wram, any_gpr),),
                            dst=any_gpr,
                            fn=lambda x: x,
                            matchable=False,
                            emit=lambda x, dst, ctx: ctx.emit_c_line(
                                "{d} = sqrtf({a});".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                )
                            ),
                        )

                        allo.op(
                            "CMP",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y: x,
                            matchable=False,
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = ({a} < {b});".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "SELECT",
                            src=(
                                any_gpr,
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda cond, x, y: x,
                            matchable=False,
                            emit=lambda cond, x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = {c} ? {a} : {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    c=ctx.handle_c_name(cond),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "MIN",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y: min(x, y),
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = {a} < {b} ? {a} : {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "MAX",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y: max(x, y),
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = {a} > {b} ? {a} : {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "BRANCH",
                            src=(any_gpr,),
                            dst=any_gpr,
                            fn=lambda cond: cond,
                            matchable=False,
                            # The MLIR C backend owns labels and structured
                            # control flow; this callback is only a diagnostic
                            # fallback for primitive-level emitters.
                            emit=lambda cond, dst, ctx: ctx.emit_c_line(
                                "/* branch on {c}; emitted by MLIR C lowering */".format(
                                    c=ctx.handle_c_name(cond)
                                )
                            ),
                        )

                        # UPMEM has no fused MAC; the MLIR-to-C path lowers it
                        # to ordinary multiply/add code. Loop structure stays
                        # in MLIR rather than being reconstructed by a matcher
                        # context.
                        allo.op(
                            "MAC",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            accumulates=True,
                            fn=lambda x, y, acc: acc + x * y,
                            emit=lambda x, y, acc, ctx: ctx.emit_c_line(
                                "{a} += {x} * {y};".format(
                                    a=ctx.handle_c_name(acc),
                                    x=ctx.handle_c_name(x),
                                    y=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        # Compile-time coefficients (spec 003 U4): GEVA's
                        # alpha*A + beta*B and scaled GEMV's alpha*acc.
                        allo.op(
                            "AXPBY",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y, alpha, beta: alpha * x + beta * y,
                            const_params=("alpha", "beta"),
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = alpha * {a} + beta * {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "SCALE",
                            src=(allo.or_(any_wram, any_gpr),),
                            dst=any_gpr,
                            fn=lambda x, alpha: alpha * x,
                            const_params=("alpha",),
                            emit=lambda x, dst, ctx: ctx.emit_c_line(
                                "{d} = alpha * {a};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                )
                            ),
                        )

                        # The int32 AXPBY template with the subtraction
                        # folded into its coefficient (alpha x + (-beta) y)
                        # and with one more int32 add of a literal constant.
                        allo.op(
                            "AXMBY",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y, alpha, beta: alpha * x - beta * y,
                            const_params=("alpha", "beta"),
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = alpha * {a} - beta * {b};".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        allo.op(
                            "AXPBYC",
                            src=(
                                allo.or_(any_wram, any_gpr),
                                allo.or_(any_wram, any_gpr),
                            ),
                            dst=any_gpr,
                            fn=lambda x, y, alpha, beta, gamma: alpha * x
                            + beta * y
                            + gamma,
                            const_params=("alpha", "beta", "gamma"),
                            emit=lambda x, y, dst, ctx: ctx.emit_c_line(
                                "{d} = alpha * {a} + beta * {b} + gamma;".format(
                                    d=ctx.handle_c_name(dst),
                                    a=ctx.handle_c_name(x),
                                    b=ctx.handle_c_name(y),
                                )
                            ),
                        )

                        # Spec 004: irregular-kernel ops. Guarded ops may
                        # match stores under an `if` (M5), "any" ops write a
                        # computed destination (M6), iv_params bind loop
                        # variables (M7). Families price them once per stream.
                        def _emit_assign(expression):
                            return lambda *args: args[-1].emit_c_line(
                                "/* " + expression + " */"
                            )

                        allo.op(
                            "INC",
                            src=(allo.or_(any_wram, any_gpr),),
                            dst=any_gpr,
                            accumulates=True,
                            guarded=True,
                            dst_index="any",
                            fn=lambda acc: acc + 1,
                            emit=_emit_assign("acc += 1"),
                        )
                        allo.op(
                            "SCATTER_ADD",
                            src=(allo.or_(any_wram, any_gpr),) * 2,
                            dst=any_gpr,
                            accumulates=True,
                            guarded=True,
                            dst_index="any",
                            fn=lambda x, acc: acc + x,
                            emit=_emit_assign("acc[idx] += x"),
                        )
                        allo.op(
                            "COMPACT",
                            src=(allo.or_(any_wram, any_gpr),),
                            dst=any_gpr,
                            guarded=True,
                            dst_index="any",
                            fn=lambda x: x,
                            emit=_emit_assign("out[cursor] = x"),
                        )
                        allo.op(
                            "SQDIST_ACC",
                            src=(allo.or_(any_wram, any_gpr),) * 3,
                            dst=any_gpr,
                            accumulates=True,
                            fn=lambda x, y, acc: acc + (x - y) * (x - y),
                            emit=_emit_assign("acc += (x - y) * (x - y)"),
                        )
                        allo.op(
                            "GRAD_LINEAR",
                            src=(allo.or_(any_wram, any_gpr),) * 3,
                            dst=any_gpr,
                            accumulates=True,
                            const_params=("alpha", "beta"),
                            fn=lambda x, y, acc, alpha, beta: acc
                            + (((x * y) * alpha) >> beta),
                            emit=_emit_assign("acc += ((x * y) * alpha) >> beta"),
                        )
                        allo.op(
                            "GRAD_LOGISTIC",
                            src=(allo.or_(any_wram, any_gpr),) * 3,
                            dst=any_gpr,
                            accumulates=True,
                            const_params=("alpha", "beta"),
                            fn=lambda x, y, acc, alpha, beta: acc
                            + x * (alpha - beta * y),
                            emit=_emit_assign("acc += x * (alpha - beta * y)"),
                        )
                        allo.op(
                            "MIN_SEL",
                            src=(allo.or_(any_wram, any_gpr),) * 2,
                            dst=any_gpr,
                            accumulates=True,
                            fn=lambda x, acc: select(x < acc, x, acc),
                            emit=_emit_assign("acc = x < acc ? x : acc"),
                        )
                        allo.op(
                            "ARGMIN_IDX",
                            src=(allo.or_(any_wram, any_gpr),) * 3,
                            dst=any_gpr,
                            accumulates=True,
                            iv_params=("i",),
                            fn=lambda x, best, i, acc: select(x < best, i, acc),
                            emit=_emit_assign("acc = x < best ? i : acc"),
                        )
                        allo.op(
                            "SELECT_ODD",
                            src=(allo.or_(any_wram, any_gpr),),
                            dst=any_gpr,
                            fn=lambda x: select((x & 1) != 0, x, 0),
                            emit=_emit_assign("y = (x & 1) ? x : 0"),
                        )

        # ============================= host ============================= #
        # Explicit host<->device transfer primitives over the UPMEM SDK; each
        # names device memory (dram_pim.mram) as one endpoint.
        @allo.unit(mode="host")
        def host():
            host_dram = allo.mem(name="host_dram", bytes=1 << 34)
            # Partition buf across DPUs: prepare per-DPU buffers + push the
            # transfer (dpu_prepare_xfer + dpu_push_xfer to DPU_MRAM_HEAP).
            allo.move(
                "SCATTER_MRAM",
                src=host_dram,
                dst=dram_pim.mram,
                verb=allo.scatter,
                emit=lambda ctx: (
                    ctx.dpu_prepare_xfer(dram_pim.mram),
                    ctx.dpu_push_xfer("DPU_XFER_TO_DPU"),
                ),
            )
            # Replicate buf to every DPU (dpu_broadcast_to).
            allo.move(
                "BCAST_MRAM",
                src=host_dram,
                dst=dram_pim.mram,
                verb=allo.broadcast,
                emit=lambda ctx: ctx.dpu_broadcast_to(dram_pim.mram),
            )
            # Readback per-DPU results to the host (dpu_copy_from). UPMEM has
            # no cross-DPU device reduce -> the output sum finishes host-side.
            allo.move(
                "GATHER_MRAM",
                src=dram_pim.mram,
                dst=host_dram,
                verb=allo.gather,
                emit=lambda ctx: ctx.dpu_copy_from(dram_pim.mram),
            )

    return upmem


def build_apu_v1_target():
    """Return the structural target for one GSI Gemini APU v1 device.

    The official GVML abstraction exposes four APUCs.  Each APUC has fifteen
    writable 32K x 16-bit VRs plus the read-only index VR, forty-eight 32K x
    16-bit VMRs in L1, one VIOR in L2, eight writable marker vectors, an ARC
    controller, an asynchronous section-execution unit (SEU), and a DMA engine.
    L4 is shared by the four APUCs.

    A group is not a fixed hardware child unit: it is a power-of-two partition
    view of a 32K-lane VR selected by each GVML call.  Workload LinearLayouts
    map logical ``(group, lane_in_group)`` coordinates to the target-declared
    ``lane`` axis.  This keeps group size in the programming abstraction while
    the target remains an accurate description of available storage and
    execution resources.

    No performance numbers live here.  Real-device calibrated formulas are in
    :mod:`allo.pim.costs.apu_v1`.
    """

    @allo.target("apu_v1")
    def device():
        # L4 is one shared address space, but the four APUCs have independent
        # DMA paths into disjoint slices. Real multicore profiling confirms
        # that one 32K stream per APUC overlaps rather than serializing.
        l4 = allo.mem(size_bytes=14 * 2**30, ports=4, name="l4")

        @allo.unit(mapping={"apuc": 4})
        def apuc():
            lane_axis = {"lane": 32768}
            # Per-APUC memory hierarchy from MICRO'25 Fig. 3 / Sec. 2.1.
            # L3 is the ARC control-processor cache used by indexed lookup;
            # L2 is the 32K x 16-bit DMA scratchpad.  The 48 VMRs below are
            # the 3 MiB L1 vector register file.  These are capacities only;
            # all transfer timing belongs to the executable cost spec.
            l3 = allo.mem(size_bytes=1 << 20, ports=2, name="l3")
            l2 = allo.mem(size_bytes=64 << 10, ports=2, name="l2")
            # VR16_0..VR16_14 are writable. VR16_IDX is library-owned.
            vrs = tuple(
                allo.reg(32768, 16, slots=1, axes=lane_axis, name=f"vr{i}")
                for i in range(15)
            )
            index_vr = allo.reg(32768, 16, slots=1, axes=lane_axis, name="index_vr")
            vmrs = allo.reg(32768, 16, slots=48, axes=lane_axis, name="vmrs")
            vior = allo.reg(32768, 16, slots=1, axes=lane_axis, name="vior")
            markers = allo.reg(32768, 1, slots=8, axes=lane_axis, name="markers")

            @allo.unit(capacity=1)
            def dma():
                any_vr = allo.any_(vrs)
                # Target-neutral movement vocabulary used by the vector-plan
                # realizer.  The older role-specific combined moves remain
                # below for the grouped-FP16 compatibility path.
                allo.move("DMA_L4_TO_L3", src=l4, dst=l3)
                allo.move("DMA_L4_TO_L2", src=l4, dst=l2)
                allo.move("DMA_L2_TO_L1_32K", src=l2, dst=vmrs)
                allo.move("DMA_L4_TO_L1_32K", src=l4, dst=vmrs)
                allo.move("DMA_L1_TO_L4_32K", src=vmrs, dst=l4)
                allo.move("LOAD_L1_TO_VR16", src=vmrs, dst=any_vr)
                allo.move("STORE_VR16_TO_L1", src=any_vr, dst=vmrs)
                allo.move("PIO_L4_TO_VR16", src=l4, dst=any_vr)
                allo.move("PIO_VR16_TO_L4", src=any_vr, dst=l4)

                # Role-specific combined helpers match the actual public
                # direct_dma_l4_to_l1_32k + gvml_load/store sequence.
                for role, vr, vm_index in (
                    ("X", vrs[0], 0),
                    ("Y", vrs[1], 1),
                    ("ACC", vrs[2], 2),
                ):
                    allo.move(
                        f"LD_{role}_L4_TO_VR",
                        src=l4,
                        dst=vr,
                        emit=lambda ctx, r=role.lower(), v=vr, m=vm_index: (
                            ctx.emit_l4_to_vr(r, v, m)
                        ),
                    )
                allo.move(
                    "ST_ACC_VR_TO_L4",
                    src=vrs[2],
                    dst=l4,
                    emit=lambda ctx: ctx.emit_vr_to_l4("acc", vrs[2], 2),
                )

            @allo.unit(capacity=1)
            def seu():
                any_vr = allo.any_(vrs)
                allo.op(
                    "ADD",
                    src=(any_vr, any_vr),
                    dst=any_vr,
                    fn=lambda x, y: x + y,
                    emit=lambda x, y, dst, ctx: ctx.cmd(
                        "gvml_add_f16", dst=dst, src0=x, src1=y
                    ),
                )
                allo.op(
                    "SUB",
                    src=(any_vr, any_vr),
                    dst=any_vr,
                    fn=lambda x, y: x - y,
                    emit=lambda x, y, dst, ctx: ctx.cmd(
                        "gvml_sub_f16", dst=dst, src0=x, src1=y
                    ),
                )
                allo.op(
                    "MUL",
                    src=(any_vr, any_vr),
                    dst=any_vr,
                    fn=lambda x, y: x * y,
                    emit=lambda x, y, dst, ctx: ctx.cmd(
                        "gvml_mul_f16", dst=dst, src0=x, src1=y
                    ),
                )
                allo.op(
                    "GROUP_REDUCE_ADD_F16",
                    src=(any_vr,),
                    dst=any_vr,
                    matchable=False,
                    fn=lambda x: x,
                    emit=lambda x, dst, ctx: ctx.emit_group_reduce_f16(dst, x),
                )
                # A source-level reduction maps to one full-VR multiply and
                # one group reduction, not a binary lookup-table surrogate.
                allo.op(
                    "MAC",
                    src=(any_vr, any_vr),
                    dst=any_vr,
                    accumulates=True,
                    fn=lambda x, y, acc: acc + x * y,
                    emit=lambda x, y, acc, ctx: ctx.emit_grouped_f16_mac(
                        acc=acc, x=x, y=y
                    ),
                )

                # Integer/logical and layout-realization primitives used by
                # the MICRO'25 binary-matmul plans.  They are deliberately
                # non-matchable: the region vectorizer recognizes a complete
                # loop/access pattern and emits these typed plan operations.
                for name, fn in (
                    ("RESET_16", lambda x: 0),
                    ("CPY_IMM_16", lambda x: x),
                    ("NOT_16", lambda x: ~x),
                    ("POPCOUNT_16", lambda x: x),
                    ("SHL_IMM_16", lambda x: x),
                    ("CREATE_GROUP_INDEX_16", lambda x: x),
                    ("CREATE_SUBGROUP_INDEX_16", lambda x: x),
                    ("LOOKUP_16", lambda x: x),
                ):
                    allo.op(
                        name,
                        src=(any_vr,),
                        dst=any_vr,
                        fn=fn,
                        matchable=False,
                    )
                for name, fn in (
                    ("XOR_16", lambda x, y: x ^ y),
                    ("AND_16", lambda x, y: x & y),
                    ("OR_16", lambda x, y: x | y),
                    ("ADD_U16", lambda x, y: x + y),
                    ("ADD_S16", lambda x, y: x + y),
                    ("SUB_U16", lambda x, y: x - y),
                    ("SUB_S16", lambda x, y: x - y),
                    ("MUL_U16", lambda x, y: x * y),
                    ("DUPLICATE_SUBGROUP_16", lambda x, y: x),
                ):
                    allo.op(
                        name,
                        src=(any_vr, any_vr),
                        dst=any_vr,
                        fn=fn,
                        matchable=False,
                    )
                # Marker and scalar-extraction operations used by complete
                # native reduction recipes.  They are deliberately distinct
                # from VR logical/reduction operations: marker counts return
                # ARC scalars, and an immediate comparison writes a marker.
                allo.op(
                    "EQ_IMM_16",
                    src=(any_vr,),
                    dst=markers,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "AND_M",
                    src=(markers, markers),
                    dst=markers,
                    fn=lambda x, y: x & y,
                    matchable=False,
                )
                allo.op(
                    "COUNT_M_G32K",
                    src=(markers,),
                    dst=vior,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "FAST_COUNT_2M_G32K",
                    src=(markers, markers),
                    dst=vior,
                    fn=lambda x, y: x,
                    matchable=False,
                )
                allo.op(
                    "GET_ENTRY_16",
                    src=(any_vr,),
                    dst=vior,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "GROUP_REDUCE_ADD_U16",
                    src=(any_vr,),
                    dst=any_vr,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "GROUP_REDUCE_ADD_S16",
                    src=(any_vr,),
                    dst=any_vr,
                    fn=lambda x: x,
                    matchable=False,
                )

            @allo.unit(capacity=1)
            def arc():
                # The ARC issues GVML/DMA calls and can execute scalar control
                # while an asynchronous SEU fragment is in flight.
                allo.op(
                    "SCALAR_C",
                    src=(vior,),
                    dst=vior,
                    fn=lambda x: x,
                    matchable=False,
                )
                # Whole-function programs of an ``APUv1Program`` record (gate
                # G9): the ARC executes the function's portable C over its L4
                # buffers, or issues one proven native GVML recipe over them.
                # Never matched from source; the record frontend states the
                # program's effects in the shared candidate contract.
                allo.op(
                    "ARC_SCALAR_PROGRAM",
                    src=(l4,),
                    dst=l4,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "NATIVE_VECTOR_PROGRAM",
                    src=(l4,),
                    dst=l4,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.move("ARC_STORE_L4_U16", src=vior, dst=l4)

    return device


def build_apu_v2_target():
    """Return one hardware-faithful GSI Gemini-II (APUg2) vector core.

    The logical Tenon grid is the sixteen 4K-column L1 groups.  A VL64
    instruction is *coalesced* across that grid: one issued operation covers
    all 16 groups, all 65,536 columns, and the four MMB sets.  Consequently the
    mapped ``pe`` unit is a layout/work partition, while the singleton
    ``vector_engine`` owns the executable L1<->MMB moves and arithmetic.

    Timing is deliberately absent.  Real-card calibration lives in
    :mod:`allo.pim.costs.apu_g2`.
    """

    @allo.target("apu_v2")
    def device():
        @allo.device
        def core():
            # One core's private L5/DRAM slot.
            l5 = allo.mem(
                size_bytes=256 << 20,
                alignment_bytes=256,
                name="l5",
            )
            # Two independently served 4 KiB halves, 16 x 256-byte blocks each.
            l2a = allo.mem(
                size_bytes=4 << 10,
                blocks_per_half=16,
                block_bytes=256,
                name="l2a",
            )
            l2b = allo.mem(
                size_bytes=4 << 10,
                blocks_per_half=16,
                block_bytes=256,
                name="l2b",
            )
            # Bit-sliced L1: every n-bit vector consumes n rows across 64K cols.
            l1 = allo.mem(
                banks=8,
                groups=16,
                groups_per_bank=2,
                cols_per_group=4096,
                rows=3072,
                cols=65536,
                width=1,
                name="l1",
            )
            # Four associative sets; rows 0..23 and 24..47 are distinct
            # operand segments enforced by the VL64 descriptor types.
            mmb = allo.mem(
                sets=4,
                rows_per_set=48,
                segment_rows=24,
                cols=65536,
                width=1,
                name="mmb",
            )
            rwen = allo.reg(
                65536,
                1,
                slots=1,
                axes={"column": 65536},
                name="rwen",
            )

            # The user-requested 1-D 16-PE grid.  These PEs partition columns;
            # they do not cause sixteen separate VL64 calls.
            @allo.unit(mapping={"group": 16})
            def pe():
                pass

            @allo.unit(capacity=1)
            def gdma_a():
                allo.move("DMA_A_L5_TO_L1", src=l5, dst=l1)
                allo.move("DMA_A_L1_TO_L5", src=l1, dst=l5)

            @allo.unit(capacity=1)
            def gdma_b():
                allo.move("DMA_B_L5_TO_L1", src=l5, dst=l1)
                allo.move("DMA_B_L1_TO_L5", src=l1, dst=l5)

            @allo.unit(capacity=1)
            def vector_engine():
                seg0 = mmb["seg0"]
                seg1 = mmb["seg1"]
                allo.move("L1_TO_MMB_SEG0", src=l1, dst=seg0)
                allo.move("L1_TO_MMB_SEG1", src=l1, dst=seg1)
                allo.move("MMB_TO_L1", src=seg1, dst=l1)
                allo.move("MMB_TO_L1_BITS", src=seg1, dst=l1)
                allo.op(
                    "ADD_U16",
                    src=(seg0, seg1),
                    dst=seg1,
                    fn=lambda x, y: x + y,
                    matchable=False,
                )
                # Full uint16 modular multiplication is lowered into three
                # byte products: lo*lo + ((lo*hi + hi*lo) << 8).  One 8x8
                # product fits the MMB segment's 24-row result envelope.
                allo.op(
                    "MUL_U8_TO_U16",
                    src=(l1, seg0),
                    dst=seg1,
                    fn=lambda x, y: (x * y) & 0xFFFF,
                    matchable=False,
                )
                allo.op(
                    "GROUP_REDUCE_ADD_U16_TO_U23",
                    src=(seg0,),
                    dst=seg1,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "SHIFT_LEFT_U16",
                    src=(seg1,),
                    dst=seg1,
                    fn=lambda x: (x << 8) & 0xFFFF,
                    matchable=False,
                )
                allo.op(
                    "SHIFT_RIGHT_U16",
                    src=(seg1,),
                    dst=seg1,
                    fn=lambda x: x >> 1,
                    matchable=False,
                )
                allo.op(
                    "LT_U16",
                    src=(seg0, seg1),
                    dst=mmb,
                    fn=lambda x, y: x < y,
                    matchable=False,
                )
                allo.op(
                    "MIN_U16",
                    src=(seg1, seg0),
                    dst=seg1,
                    fn=lambda x, y: min(x, y),
                    matchable=False,
                )
                allo.op(
                    "MAX_U16",
                    src=(seg1, seg0),
                    dst=seg1,
                    fn=lambda x, y: max(x, y),
                    matchable=False,
                )
                allo.op(
                    "DIV_U16",
                    src=(seg0, seg1),
                    dst=l1,
                    fn=lambda x, y: x // y,
                    matchable=False,
                )
                allo.op(
                    "SUB_U16",
                    src=(seg0, seg1),
                    dst=seg1,
                    fn=lambda x, y: (x - y) & 0xFFFF,
                    matchable=False,
                )
                # Width-polymorphic direct-VL64 primitives.  Exact scalar
                # widths and signedness live on the emitted descriptors, not
                # in workload-specific opcode names.  The older uint16 names
                # remain stable for archived schedules and calibrations.
                allo.op(
                    "ADD_TYPED",
                    src=(seg0, seg1),
                    dst=seg1,
                    fn=lambda x, y: x + y,
                    matchable=False,
                )
                allo.op(
                    "MUL_TYPED",
                    src=(seg0, seg0),
                    dst=seg1,
                    fn=lambda x, y: x * y,
                    matchable=False,
                )
                allo.op(
                    "GROUP_REDUCE_ADD_TYPED",
                    src=(seg0,),
                    dst=seg1,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "DIV_TYPED",
                    src=(seg0, seg1),
                    dst=l1,
                    fn=lambda x, y: x // y,
                    matchable=False,
                )
                allo.op(
                    "COPY_ODD_TO_EVEN_VECTORS",
                    src=(seg0,),
                    dst=seg1,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "SEU_BARRIER",
                    src=(seg1,),
                    dst=seg1,
                    fn=lambda x: x,
                    matchable=False,
                )
                # Resident ATAX layout transforms.  GTML lowers both to the
                # same VL64 engine; the intermediate never leaves L1.
                allo.op(
                    "SQUEEZE_ROWS_INPLACE",
                    src=(l1,),
                    dst=l1,
                    fn=lambda x: x,
                    matchable=False,
                )
                allo.op(
                    "SPREAD_BLOCK",
                    src=(l1,),
                    dst=l1,
                    fn=lambda x: x,
                    matchable=False,
                )

            @allo.unit(capacity=1)
            def arc():
                allo.op(
                    "DISPATCH",
                    src=(l2a, l2b),
                    dst=rwen,
                    fn=lambda x, _y: x,
                    matchable=False,
                )

        @allo.unit(mode="host")
        def host():
            host_dram = allo.mem(name="host_dram", bytes=1 << 34)
            allo.move(
                "COPY_TO_L5",
                src=host_dram,
                dst=core.l5,
                verb=allo.move_only,
            )
            allo.move(
                "COPY_FROM_L5",
                src=core.l5,
                dst=host_dram,
                verb=allo.move_only,
            )

    # The hardware description declares only unmatchable typed primitives;
    # ordinary source is matched against the source-idiom view, a declared
    # property of the target the shared pipeline consults
    # (`allo.spmw_pipeline.matcher_view`).
    device.spmw_match_view = build_apu_g2_contraction_patterns()
    return device


def build_apu_g2_contraction_patterns():
    """Matcher view of the Gemini-II source contraction idioms.

    The hardware target (:func:`build_apu_v2_target`) declares only the issued
    typed VL64 primitives, none of which is matchable on its own: a source
    reduction is realized by a whole recipe (L1->MMB copies, ``MUL_TYPED``,
    ``GROUP_REDUCE_ADD_TYPED`` and an epilogue), not by one primitive.  This
    view declares the two source-level idioms the composed-dot route
    (:mod:`allo.pim.apu_g2_source_route`) recognizes and lowers to such
    recipes:

    * ``MAC``: ``acc += x * y``, one integer dot-product reduction;
    * ``AXPBY``: ``alpha * x + beta * y`` with literal coefficients over two
      accumulators (``seg1`` operands), the two-term epilogue realized by
      ``MUL_TYPED``, ``COPY_ODD_TO_EVEN_VECTORS`` and ``ADD_TYPED`` over
      interleaved dots.

    The view is also what the shared legality stage checks candidate
    placements against: a ``MAC`` reads its inputs from ``seg0`` and
    accumulates in ``seg1``.

    It carries no cost rules and is never executed; costs and execution use
    the hardware target.
    """

    @allo.target("apu_v2")
    def patterns():
        @allo.device
        def core():
            mmb = allo.mem(
                sets=4,
                rows_per_set=48,
                segment_rows=24,
                cols=65536,
                width=1,
                name="mmb",
            )

            @allo.unit(capacity=1)
            def vector_engine():
                seg0 = mmb["seg0"]
                seg1 = mmb["seg1"]
                allo.op(
                    "MAC",
                    src=(seg0, seg0),
                    dst=seg1,
                    accumulates=True,
                    fn=lambda x, y, acc: acc + x * y,
                )
                # The epilogue is evaluated on the exact dot sums in typed
                # VL64 lanes of up to 24 bits (``MUL_TYPED``/``ADD_TYPED``
                # over the interleaved dots); the source route's width check
                # (`_check_widths`) proves the combined result fits.  The
                # frontend evaluates ``alpha * x + beta * y`` in the output's
                # type, wider than the accumulators, which this declares.
                allo.op(
                    "AXPBY",
                    src=(seg1, seg1),
                    dst=seg1,
                    fn=lambda x, y, alpha, beta: alpha * x + beta * y,
                    const_params=("alpha", "beta"),
                    intermediate="i24",
                )
                # Operations the typed program records
                # (`allo.pim.apu_g2_record_frontend`) state their semantics
                # with.  Not matchable from ordinary source yet: no source
                # lowering of an elementwise or block-sum typed program exists.
                allo.op(
                    "SUM",
                    src=(seg0,),
                    dst=seg1,
                    accumulates=True,
                    fn=lambda x, acc: acc + x,
                    matchable=False,
                )
                for name, fn in (
                    ("ADD", lambda x, y: x + y),
                    ("MUL", lambda x, y: x * y),
                    ("DIV", lambda x, y: x // y),
                ):
                    allo.op(name, src=(seg0, seg0), dst=seg1, fn=fn, matchable=False)

    return patterns


def build_apu_g2_target():
    """Preferred hardware name for :func:`build_apu_v2_target`.

    ``target.name`` remains ``"apu_v2"`` so existing Tenon registries and
    archived results keep a stable backend key.  Both builders return a
    target whose ``spmw_match_view`` is the source-idiom view
    (`build_apu_g2_contraction_patterns`) the shared pipeline matches
    ordinary source against.
    """

    return build_apu_v2_target()


# --------------------------------------------------------------------- #
# AttAcc (HBM3 PIM for attention, Park et al., ASPLOS 2024)
# --------------------------------------------------------------------- #


def build_attacc_target():
    """Return the structural AttAcc HBM3-PIM target (analytical backend).

    Geometry, all from sources the paper's study used:

    * five HBM3 PIM devices, 16 channels per device, 64 banks per channel,
      FP16 (paper ``tables/eval-platforms.tex:53-56``, "A100 + 5 HBM3 PIM
      devices; 16 pCH/device; 64 banks/pCH; FP16"; DCC ``inference/config.py``
      ``num_hbm=5``).  The paper's "pCH" is the Ramulator2 ``channel`` level
      below: Ramulator2-AttAcc runs one device with ``channel: 16``.
    * one channel = 2 pseudo-channels x 2 ranks x 4 bank groups x 4 banks
      = 64 banks of 2^14 rows x 2^5 columns, 32 B per column: Ramulator2-AttAcc
      ``src/dram/impl/HBM3-PIM.cpp`` preset ``HBM3_8Gb_2R``
      (``{8<<10, 32, {1, 2, 2, 4, 4, 1<<14, 1<<5}}``, MIT, SAFARI 2023).
    * one PIM unit per bank with a 16-lane FP16 MAC (``n_mac = 16``) fed from
      a per-bank GEMV buffer, one softmax unit per channel, and the commands
      ``WRGB`` / ``MVSB`` / ``MVGB`` / ``SFM`` / ``MACAB`` of the same
      ``HBM3-PIM.cpp`` and of the AttAcc trace generator
      (``pim_ramulator_src/trace_gen/gen_trace_attacc_bank.py`` of
      scale-snu/attacc_simulator, MIT: ``prefetch_size = 32``, ``n_mac = 16``).

    A kernel instance (one ``@allo.work(mapping=[1])`` item) is tiled onto one
    device's 16 channels x 64 units by the ``attacc_tiling`` knob
    (:mod:`allo.pim.attacc_tiling`); spreading heads over the five devices is
    the decode composition's split (DCC ``inference/devices.py`` divides the
    heads by ``NUM_HBM``), which is not a compiler decision here.

    The softmax unit declares the un-stabilized form (``exp``, ``sum``,
    ``divide``).  The max-subtracted form needs a ``SFM_MAX`` op whose
    accumulator starts at ``-inf``; the matcher accepts only literal-zero
    accumulator initializers today, so it is not declared.

    No timing: the closed-form cost lives in :mod:`allo.pim.costs.attacc`.
    There is no device or simulator runner; see ``docs/release/simulators.md``.
    """
    from allo.spmw_match import exp

    @allo.target("attacc")
    def attacc():
        @allo.device
        def hbm3_pim():
            @allo.unit(mapping={"stack": 5})
            def stack():
                @allo.unit(mapping={"channel": 16})
                def channel():
                    banks = allo.mem(
                        banks=64,
                        pseudochannels=2,
                        ranks=2,
                        bank_groups=4,
                        rows=1 << 14,
                        cols=1 << 5,
                        width=256,
                        element_bits=16,
                        name="banks",
                    )
                    # PIM_SFM is a channel-level command (HBM3-PIM.cpp:88).
                    softmax_buffer = allo.mem(width=256, name="softmax_buffer")
                    allo.op(
                        "SFM_EXP",
                        src=(softmax_buffer,),
                        dst=softmax_buffer,
                        fn=lambda x: exp(x),
                    )
                    allo.op(
                        "SFM_SUM",
                        src=(softmax_buffer,),
                        dst=softmax_buffer,
                        accumulates=True,
                        fn=lambda x, acc: acc + x,
                    )
                    allo.op(
                        "SFM_DIV",
                        src=(softmax_buffer, softmax_buffer),
                        dst=softmax_buffer,
                        fn=lambda x, s: x / s,
                    )

                    @allo.unit(mapping={"pim": 64})
                    def pim():
                        # WRGB / MVSB / MVGB are bank-level commands
                        # (HBM3-PIM.cpp:86-87): each bank's PIM unit owns its
                        # GEMV buffer and its 16-lane accumulator.
                        gemv_buffer = allo.mem(width=256, name="gemv_buffer")
                        acc = allo.reg(16, 16, name="acc")
                        allo.move("WR_GB", src=banks, dst=gemv_buffer)
                        allo.move("MV_SB", src=acc, dst=softmax_buffer)
                        allo.move("MV_GB", src=softmax_buffer, dst=gemv_buffer)
                        allo.op(
                            "MAC",
                            src=(banks, gemv_buffer),
                            dst=acc,
                            accumulates=True,
                            fn=lambda x, y, acc: acc + x * y,
                        )

        @allo.unit(mode="host")
        def host():
            host_dram = allo.mem(name="host_dram", bytes=1 << 34)
            allo.move("H2D", src=host_dram, dst=hbm3_pim.banks, verb=allo.scatter)
            allo.move("D2H", src=hbm3_pim.banks, dst=host_dram, verb=allo.gather)

    return attacc
