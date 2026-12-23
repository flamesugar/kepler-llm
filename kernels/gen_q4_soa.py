#!/usr/bin/env python3
"""Q4_0 SoA-8 (row-interleaved v4.u32) PTX kernel generator for Kepler (sm_30).

    gen_q4_soa.py <mode> <out.ptx> [sm] [B]

mode:
  b1   : single-token GEMV (R=8, W=4)  -> gemv_q4_soa8_R8W4.ptx
  b2   : 2-token batched GEMV (R=8, W=4) -> gemv_b2_q4_soa8_R8W4.ptx
  b3   : 3-token smem+prmt GEMV (R=4, W=16) -> gemv_b3_q4_soa8_R4W16.ptx
  smem : B=4..8 shared-memory GEMV (R=2, W=32) -> gemv_b{B}_q4_soa8_R2W32.ptx
  tile : B=64 tiled prefill GEMM -> gemm_tile_q4_soa8.ptx

SoA-8 layout (identical byte size to standard QF_Q4, requires K % 256 == 0, Mp % 8 == 0):
  q_soa[rg][c][pair][lane][rr]  u32   (rg=r/8, c=k/256, pair=(r/2)&3, lane=0..31, rr=r&1)
  s_soa[rg][c][pair][br][rr]    u16   (br=lane>>2 in 0..7, rr=r&1)
Every pair of rows is 256 contiguous bytes (ld.global.v2.u32, 100% coalesced for R=2,4,8).
"""
import hashlib
import os
import sys
from arch import ptx_version

MODE = sys.argv[1]
OUT  = sys.argv[2]
SM   = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("KLLM_SM", "30")
B_ARG = int(sys.argv[4]) if len(sys.argv) > 4 else 1

# Unpack mode: 'prmt' uses prmt.b32 with 0x43000000 (128+n) + -136*sum(x)
# (fastest on sm_30: ~100-107 GB/s); 'lop' uses pure bitmask+or+sub.f32
# (exact -8..+7 per weight, ~95-103 GB/s). KLLM_Q4_SOA_LOP=1 selects 'lop'.
USE_LOP = os.environ.get("KLLM_Q4_SOA_LOP", "0") == "1"


def emit_lop_u32(eb, qw, xlo, xhi, acc0, acc1):
    """Exact -8..+7 Q4_0 nibble unpack via LOP + FP32 magic bias (0 I2F, 1 shr)."""
    eb(f"    shr.u32 %r44, {qw}, 16;")
    # b=0
    eb(f"    and.b32 %r40, {qw}, 0x0000000f;")
    eb(f"    and.b32 %r41, {qw}, 0x000000f0;")
    eb("    or.b32 %r40, %r40, 0x4b000000;")
    eb("    or.b32 %r41, %r41, 0x49000000;")
    eb("    mov.b32 %f24, %r40;")
    eb("    mov.b32 %f25, %r41;")
    eb("    sub.f32 %f24, %f24, 0f4b000008;")
    eb("    sub.f32 %f25, %f25, 0f49000080;")
    eb(f"    mul.f32 {acc0}, %f24, {xlo[0]};")
    eb(f"    mul.f32 {acc1}, %f25, {xhi[0]};")
    # b=1
    eb(f"    and.b32 %r40, {qw}, 0x00000f00;")
    eb(f"    and.b32 %r41, {qw}, 0x0000f000;")
    eb("    or.b32 %r40, %r40, 0x47000000;")
    eb("    or.b32 %r41, %r41, 0x45000000;")
    eb("    mov.b32 %f24, %r40;")
    eb("    mov.b32 %f25, %r41;")
    eb("    sub.f32 %f24, %f24, 0f47000800;")
    eb("    sub.f32 %f25, %f25, 0f45008000;")
    eb(f"    fma.rn.f32 {acc0}, %f24, {xlo[1]}, {acc0};")
    eb(f"    fma.rn.f32 {acc1}, %f25, {xhi[1]}, {acc1};")
    # b=2
    eb("    and.b32 %r40, %r44, 0x0000000f;")
    eb("    and.b32 %r41, %r44, 0x000000f0;")
    eb("    or.b32 %r40, %r40, 0x4b000000;")
    eb("    or.b32 %r41, %r41, 0x49000000;")
    eb("    mov.b32 %f24, %r40;")
    eb("    mov.b32 %f25, %r41;")
    eb("    sub.f32 %f24, %f24, 0f4b000008;")
    eb("    sub.f32 %f25, %f25, 0f49000080;")
    eb(f"    fma.rn.f32 {acc0}, %f24, {xlo[2]}, {acc0};")
    eb(f"    fma.rn.f32 {acc1}, %f25, {xhi[2]}, {acc1};")
    # b=3
    eb("    and.b32 %r40, %r44, 0x00000f00;")
    eb("    and.b32 %r41, %r44, 0x0000f000;")
    eb("    or.b32 %r40, %r40, 0x47000000;")
    eb("    or.b32 %r41, %r41, 0x45000000;")
    eb("    mov.b32 %f24, %r40;")
    eb("    mov.b32 %f25, %r41;")
    eb("    sub.f32 %f24, %f24, 0f47000800;")
    eb("    sub.f32 %f25, %f25, 0f45008000;")
    eb(f"    fma.rn.f32 {acc0}, %f24, {xlo[3]}, {acc0};")
    eb(f"    fma.rn.f32 {acc1}, %f25, {xhi[3]}, {acc1};")
    eb(f"    add.f32 {acc0}, {acc0}, {acc1};")


def emit_prmt_u32(eb, qw, xlo, xhi, acc0, acc1):
    """Fast 128+n Q4_0 nibble unpack via prmt.b32 (0 I2F); caller subtracts 136*s*sum(x)."""
    eb(f"    and.b32 %r40, {qw}, 0x0f0f0f0f;")
    eb(f"    shr.u32 %r41, {qw}, 4;")
    eb("    and.b32 %r41, %r41, 0x0f0f0f0f;")
    for b in range(4):
        sel = 0x7044 + (b << 8)
        eb(f"    prmt.b32 %r42, %r40, %r45, 0x{sel:04x};")
        eb(f"    prmt.b32 %r43, %r41, %r45, 0x{sel:04x};")
        eb("    mov.b32 %f24, %r42;")
        eb("    mov.b32 %f25, %r43;")
        if b == 0:
            eb(f"    mul.f32 {acc0}, %f24, {xlo[0]};")
            eb(f"    mul.f32 {acc1}, %f25, {xhi[0]};")
        else:
            eb(f"    fma.rn.f32 {acc0}, %f24, {xlo[b]}, {acc0};")
            eb(f"    fma.rn.f32 {acc1}, %f25, {xhi[b]}, {acc1};")
    eb(f"    add.f32 {acc0}, {acc0}, {acc1};")


def gen_b1(out):
    R, W, unroll = 8, 4, 2
    nsub = 2
    L = []
    e = L.append
    e(f".version {ptx_version(SM)}")
    e(f".target sm_{SM}")
    e(".address_size 64\n")
    e(f"// kepler-llm gemv_q4_soa8  R={R} W={W} lop={int(USE_LOP)}")
    e(f"// gen_sha={hashlib.sha256(open(__file__,'rb').read()).hexdigest()[:16]}")
    e(".visible .entry gemv(")
    e("    .param .u64 s_ptr, .param .u64 mn_ptr, .param .u64 q_ptr,")
    e("    .param .u64 x_ptr, .param .u64 y_ptr, .param .u32 m, .param .u32 k")
    e(")\n{")
    e("    .reg .u32 %r<64>; .reg .u64 %rd<32>; .reg .f32 %f<128>; .reg .b16 %h<8>; .reg .pred %p<8>;")
    e("    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5;")
    e(f"    mad.lo.u32 %r8, %r1, {W}, %r3;")
    e(f"    mul.lo.u32 %r4, %r8, {R};")
    e("    ld.param.u32 %r5, [m]; ld.param.u32 %r7, [k];")
    e("    setp.ge.u32 %p1, %r4, %r5; @%p1 bra DONE;")
    e("    and.b32 %r6, %r2, 31;")
    e("    shr.u32 %r11, %r6, 2; and.b32 %r10, %r6, 3; shr.u32 %r9, %r7, 8;")
    e("    mul.wide.u32 %rd30, %r9, 1024;")
    e("    mul.wide.u32 %rd31, %r9, 128;")
    e("    ld.param.u64 %rd8, [q_ptr]; cvt.u64.u32 %rd9, %r8; mul.lo.s64 %rd9, %rd9, %rd30;")
    e("    mul.wide.u32 %rd10, %r6, 8; add.s64 %rd8, %rd8, %rd9; add.s64 %rd8, %rd8, %rd10;")
    e("    ld.param.u64 %rd12, [s_ptr]; cvt.u64.u32 %rd13, %r8; mul.lo.s64 %rd13, %rd13, %rd31;")
    e("    mul.wide.u32 %rd15, %r11, 4; add.s64 %rd12, %rd12, %rd13; add.s64 %rd12, %rd12, %rd15;")
    e("    ld.param.u64 %rd20, [x_ptr]; mul.wide.u32 %rd21, %r11, 128; mul.wide.u32 %rd22, %r10, 16;")
    e("    add.s64 %rd20, %rd20, %rd21; add.s64 %rd20, %rd20, %rd22;")
    if not USE_LOP:
        e("    mov.u32 %r45, 0x43000000;")
    for r in range(R):
        e(f"    mov.f32 %f{r}, 0f00000000;")
        if not USE_LOP:
            e(f"    mov.f32 %f{112+r}, 0f00000000;")

    BODY = []
    eb = BODY.append
    eb("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
    eb("    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd20+64];")
    for p in range(4):
        r0 = 16 + p * 2
        s0 = 24 + p
        eb(f"    ld.global.v2.u32 {{%r{r0},%r{r0+1}}}, [%rd8+{p*256}];")
        eb(f"    ld.global.u32 %r{s0}, [%rd12+{p*32}];")
    if not USE_LOP:
        eb("    add.f32 %f26, %f16, %f17; add.f32 %f27, %f18, %f19; add.f32 %f26, %f26, %f27;")
        eb("    add.f32 %f27, %f20, %f21; add.f32 %f28, %f22, %f23; add.f32 %f27, %f27, %f28;")
        eb("    add.f32 %f26, %f26, %f27;")
    xlo = ["%f16", "%f17", "%f18", "%f19"]
    xhi = ["%f20", "%f21", "%f22", "%f23"]
    for p in range(4):
        r0 = 16 + p * 2
        s0 = 24 + p
        eb(f"    mov.b32 {{%h0,%h1}}, %r{s0};")
        for rr in range(2):
            r = p * 2 + rr
            eb(f"    cvt.f32.f16 %f48, %h{rr};")
            if USE_LOP:
                emit_lop_u32(eb, f"%r{r0+rr}", xlo, xhi, "%f64", "%f65")
                eb(f"    fma.rn.f32 %f{r}, %f48, %f64, %f{r};")
            else:
                emit_prmt_u32(eb, f"%r{r0+rr}", xlo, xhi, "%f64", "%f65")
                eb(f"    fma.rn.f32 %f{r}, %f48, %f64, %f{r};")
                eb(f"    fma.rn.f32 %f{112+r}, %f48, %f26, %f{112+r};")
    ADV = [
        "    add.s64 %rd8, %rd8, 1024;",
        "    add.s64 %rd12, %rd12, 128;",
        "    add.s64 %rd20, %rd20, 1024;",
        "    add.u32 %r9, %r9, -1;",
    ]
    e("LOOP:\n    setp.ne.u32 %p2, %r9, 0; @!%p2 bra REDUCE;")
    for u in range(unroll):
        if u:
            e("    setp.eq.u32 %p3, %r9, 0; @%p3 bra REDUCE;")
        L.extend(BODY)
        L.extend(ADV)
    e("    bra LOOP;\nREDUCE:")
    for r in range(R):
        if not USE_LOP:
            e(f"    fma.rn.f32 %f{r}, %f{112+r}, 0fC3080000, %f{r};")
        for off in (16, 8, 4, 2, 1):
            e(f"    mov.b32 %r50, %f{r}; shfl.sync.down.b32 %r51, %r50, {off}, 0x1f, 0xffffffff; mov.b32 %f100, %r51; add.f32 %f{r}, %f{r}, %f100;")
    e("    setp.ne.u32 %p4, %r6, 0; @%p4 bra DONE;")
    for r in range(R):
        e(f"    add.u32 %r52, %r4, {r}; setp.ge.u32 %p5, %r52, %r5; @%p5 bra SKIP{r};")
        e("    ld.param.u64 %rd26, [y_ptr]; mul.wide.u32 %rd27, %r52, 4; add.s64 %rd26, %rd26, %rd27;")
        e(f"    st.global.f32 [%rd26], %f{r};\nSKIP{r}:")
    e("DONE:\n    ret;\n}")
    open(out, "w").write("\n".join(L) + "\n")


def gen_b2(out):
    """B=2 batched GEMV on SoA-8: R=8 rows/warp, W=4 warps/block, pair-chunked (regs=63, lmem=0).
    Reads the full 1024 B SoA-8 chunk contiguously like B=1, cutting B=2 latency by 23-39%.
    Unpack is prmt by default; KLLM_Q4_SOA_LOP=1 selects the exact LOP+magic-bias path
    (no 128-136 cancellation, so DC-biased inputs stay accurate like gen_b1's LOP mode)."""
    R, W, B = 8, 4, 2
    L = []
    e = L.append
    e(f".version {ptx_version(SM)}")
    e(f".target sm_{SM}")
    e(".address_size 64\n")
    e(f"// kepler-llm gemv_b2_q4_soa8  R={R} W={W} lop={int(USE_LOP)}")
    e(f"// gen_sha={hashlib.sha256(open(__file__,'rb').read()).hexdigest()[:16]}")
    e(".visible .entry gemv(")
    e("    .param .u64 s_ptr, .param .u64 mn_ptr, .param .u64 q_ptr,")
    e("    .param .u64 x_ptr, .param .u64 y_ptr, .param .u32 m, .param .u32 k")
    e(")\n{")
    e("    .reg .u32 %r<64>; .reg .u64 %rd<32>; .reg .f32 %f<128>; .reg .b16 %h<8>; .reg .pred %p<8>;")
    e("    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5;")
    e(f"    mad.lo.u32 %r8, %r1, {W}, %r3;")
    e(f"    mul.lo.u32 %r4, %r8, {R};")
    e("    ld.param.u32 %r5, [m]; ld.param.u32 %r7, [k];")
    e("    setp.ge.u32 %p1, %r4, %r5; @%p1 bra DONE;")
    e("    and.b32 %r6, %r2, 31;")
    e("    shr.u32 %r11, %r6, 2; and.b32 %r10, %r6, 3; shr.u32 %r9, %r7, 8;")
    e("    mul.wide.u32 %rd30, %r9, 1024; mul.wide.u32 %rd31, %r9, 128;")
    e("    ld.param.u64 %rd8, [q_ptr]; cvt.u64.u32 %rd9, %r8; mul.lo.s64 %rd9, %rd9, %rd30;")
    e("    mul.wide.u32 %rd10, %r6, 8; add.s64 %rd8, %rd8, %rd9; add.s64 %rd8, %rd8, %rd10;")
    e("    ld.param.u64 %rd12, [s_ptr]; cvt.u64.u32 %rd13, %r8; mul.lo.s64 %rd13, %rd13, %rd31;")
    e("    mul.wide.u32 %rd15, %r11, 4; add.s64 %rd12, %rd12, %rd13; add.s64 %rd12, %rd12, %rd15;")
    e("    ld.param.u64 %rd20, [x_ptr]; mul.wide.u32 %rd21, %r11, 128; mul.wide.u32 %rd22, %r10, 16;")
    e("    add.s64 %rd20, %rd20, %rd21; add.s64 %rd20, %rd20, %rd22;")
    e("    mul.wide.u32 %rd23, %r7, 4; add.s64 %rd21, %rd20, %rd23;")
    if not USE_LOP:
        e("    mov.u32 %r45, 0x43000000;")
    for r in range(R):
        for b in range(B):
            e(f"    mov.f32 %f{r*2+b}, 0f00000000;")

    BODY = []
    eb = BODY.append
    eb("    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd20];")
    eb("    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd20+64];")
    eb("    ld.global.v4.f32 {%f32,%f33,%f34,%f35}, [%rd21];")
    eb("    ld.global.v4.f32 {%f36,%f37,%f38,%f39}, [%rd21+64];")
    if not USE_LOP:
        eb("    add.f32 %f26, %f16, %f17; add.f32 %f27, %f18, %f19; add.f32 %f26, %f26, %f27;")
        eb("    add.f32 %f27, %f20, %f21; add.f32 %f28, %f22, %f23; add.f32 %f27, %f27, %f28; add.f32 %f26, %f26, %f27;")
        eb("    add.f32 %f29, %f32, %f33; add.f32 %f30, %f34, %f35; add.f32 %f29, %f29, %f30;")
        eb("    add.f32 %f30, %f36, %f37; add.f32 %f31, %f38, %f39; add.f32 %f30, %f30, %f31; add.f32 %f29, %f29, %f30;")
    for pg in (0, 2):
        for dp in range(2):
            p = pg + dp
            eb(f"    ld.global.v2.u32 {{%r{16+dp*2},%r{17+dp*2}}}, [%rd8+{p*256}];")
            eb(f"    ld.global.u32 %r{24+dp}, [%rd12+{p*32}];")
        for dp in range(2):
            p = pg + dp
            eb(f"    mov.b32 {{%h0,%h1}}, %r{24+dp};")
            for rr in range(2):
                r = p * 2 + rr
                qw = f"%r{16+dp*2+rr}"
                eb(f"    cvt.f32.f16 %f48, %h{rr};")
                if USE_LOP:
                    # Exact per-nibble (n-8) unpack via LOP + magic bias: batch 0
                    # into %f64/%f65, batch 1 into %f66 (%f65 reused, dead after
                    # batch 0's closing add). No 136*sum(x) cancellation.
                    emit_lop_u32(eb, qw, ["%f16", "%f17", "%f18", "%f19"],
                                 ["%f20", "%f21", "%f22", "%f23"], "%f64", "%f65")
                    emit_lop_u32(eb, qw, ["%f32", "%f33", "%f34", "%f35"],
                                 ["%f36", "%f37", "%f38", "%f39"], "%f66", "%f65")
                else:
                    eb(f"    and.b32 %r40, {qw}, 0x0f0f0f0f; shr.u32 %r41, {qw}, 4; and.b32 %r41, %r41, 0x0f0f0f0f;")
                    for k4 in range(4):
                        sel = 0x7044 + (k4 << 8)
                        eb(f"    prmt.b32 %r42, %r40, %r45, 0x{sel:04x}; prmt.b32 %r43, %r41, %r45, 0x{sel:04x};")
                        eb("    mov.b32 %f24, %r42; mov.b32 %f25, %r43;")
                        if k4 == 0:
                            eb(f"    mul.f32 %f64, %f24, %f{16+k4}; mul.f32 %f65, %f25, %f{20+k4};")
                            eb(f"    mul.f32 %f66, %f24, %f{32+k4}; mul.f32 %f67, %f25, %f{36+k4};")
                        else:
                            eb(f"    fma.rn.f32 %f64, %f24, %f{16+k4}, %f64; fma.rn.f32 %f65, %f25, %f{20+k4}, %f65;")
                            eb(f"    fma.rn.f32 %f66, %f24, %f{32+k4}, %f66; fma.rn.f32 %f67, %f25, %f{36+k4}, %f67;")
                    eb("    add.f32 %f64, %f64, %f65; add.f32 %f66, %f66, %f67;")
                    eb("    fma.rn.f32 %f64, %f26, 0fC3080000, %f64; fma.rn.f32 %f66, %f29, 0fC3080000, %f66;")
                eb(f"    fma.rn.f32 %f{r*2+0}, %f48, %f64, %f{r*2+0};")
                eb(f"    fma.rn.f32 %f{r*2+1}, %f48, %f66, %f{r*2+1};")

    ADV = [
        "    add.s64 %rd8, %rd8, 1024;",
        "    add.s64 %rd12, %rd12, 128;",
        "    add.s64 %rd20, %rd20, 1024;",
        "    add.s64 %rd21, %rd21, 1024;",
        "    add.u32 %r9, %r9, -1;",
    ]
    e("LOOP:\n    setp.ne.u32 %p2, %r9, 0; @!%p2 bra REDUCE;")
    for u in range(2):
        if u:
            e("    setp.eq.u32 %p3, %r9, 0; @%p3 bra REDUCE;")
        L.extend(BODY)
        L.extend(ADV)
    e("    bra LOOP;\nREDUCE:")
    for r in range(R):
        for b in range(B):
            f = f"%f{r*2+b}"
            for off in (16, 8, 4, 2, 1):
                e(f"    mov.b32 %r50, {f}; shfl.sync.down.b32 %r51, %r50, {off}, 0x1f, 0xffffffff; mov.b32 %f100, %r51; add.f32 {f}, {f}, %f100;")
    e("    setp.ne.u32 %p4, %r6, 0; @%p4 bra DONE;")
    e("    ld.param.u64 %rd24, [y_ptr]; mul.wide.u32 %rd25, %r5, 4; add.s64 %rd26, %rd24, %rd25;")
    for r in range(R):
        e(f"    add.u32 %r52, %r4, {r}; setp.ge.u32 %p5, %r52, %r5; @%p5 bra SKIP{r};")
        e("    mul.wide.u32 %rd27, %r52, 4;")
        e(f"    add.s64 %rd28, %rd24, %rd27; st.global.f32 [%rd28], %f{r*2+0};")
        e(f"    add.s64 %rd28, %rd26, %rd27; st.global.f32 [%rd28], %f{r*2+1};")
        e(f"SKIP{r}:")
    e("DONE:\n    ret;\n}")
    open(out, "w").write("\n".join(L) + "\n")


# Exact unpack constants per bit position p (0, 4, 8, 12): (mask, or-magic float
# bits, sub constant). mask|magic gives 2^e + n exactly; subtracting (2^e + 8)
# yields the exact nibble value n - 8 with zero cancellation. Nibbles at bits
# >= 16 are reached via %r44 = qw >> 16 (avoids sign-bit overlap at p=28),
# reusing the same p=0..12 constants. Mirrors emit_lop_u32's hard-coded values.
LOP_NIBBLE = {
    0:  (0x0000000f, 0x4b000000, "0f4b000008"),
    4:  (0x000000f0, 0x49000000, "0f49000080"),
    8:  (0x00000f00, 0x47000000, "0f47000800"),
    12: (0x0000f000, 0x45000000, "0f45008000"),
}


def gen_b3(out):
    """B=3 batched GEMV on SoA-8: R=4 rows/warp, W=16 warps/block, smem + prmt/LOP unpack (regs=63, smem=3072, lmem=0).
    KLLM_Q4_SOA_LOP=1 selects the exact LOP+magic-bias path (no 128-136 cancellation)."""
    R, W, B = 4, 16, 3
    VAL, NVL, BLOCKDIM = 256, 8, W * 32
    SMEM = NVL * B * 32 * 4
    ACC = lambda b: f"%f{0 + b}"
    RD  = lambda r, b: f"%f{16 + r * B + b}"
    SX  = lambda b: f"%f{48 + b}"
    L = []
    e = L.append
    e(f".version {ptx_version(SM)}")
    e(f".target sm_{SM}")
    e(".address_size 64\n")
    e(f"// kepler-llm gemv_b3_q4_soa8  R={R} W={W} smem+{'lop' if USE_LOP else 'prmt'}")
    e(f"// gen_sha={hashlib.sha256(open(__file__,'rb').read()).hexdigest()[:16]}")
    e(f".shared .align 4 .b8 xs[{SMEM}];")
    e(".visible .entry gemv(")
    e("    .param .u64 s_ptr, .param .u64 mn_ptr, .param .u64 q_ptr,")
    e("    .param .u64 x_ptr, .param .u64 y_ptr, .param .u32 m, .param .u32 k")
    e(")\n{")
    e("    .reg .u32 %r<64>; .reg .u64 %rd<32>; .reg .f32 %f<128>; .reg .b16 %h<8>; .reg .pred %p<8>;")
    e("    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5;")
    e(f"    mad.lo.u32 %r8, %r1, {W}, %r3;")
    e(f"    mul.lo.u32 %r4, %r8, {R};")
    e("    ld.param.u32 %r5, [m]; ld.param.u32 %r7, [k];")
    e("    shr.u32 %r9, %r7, 8; and.b32 %r6, %r2, 31; shr.u32 %r11, %r6, 2;")
    e("    shr.u32 %r14, %r5, 2; add.s32 %r14, %r14, -1; min.u32 %r15, %r8, %r14;")
    e("    shr.u32 %r16, %r15, 1; and.b32 %r17, %r15, 1;")
    e("    mul.wide.u32 %rd30, %r9, 1024; mul.wide.u32 %rd31, %r9, 128;")
    e("    ld.param.u64 %rd8, [q_ptr]; cvt.u64.u32 %rd9, %r16; mul.lo.s64 %rd9, %rd9, %rd30;")
    e("    mul.wide.u32 %rd10, %r17, 512; mul.wide.u32 %rd11, %r6, 8;")
    e("    add.s64 %rd8, %rd8, %rd9; add.s64 %rd8, %rd8, %rd10; add.s64 %rd8, %rd8, %rd11;")
    e("    ld.param.u64 %rd14, [s_ptr]; cvt.u64.u32 %rd15, %r16; mul.lo.s64 %rd15, %rd15, %rd31;")
    e("    mul.wide.u32 %rd16, %r17, 64; mul.wide.u32 %rd17, %r11, 4;")
    e("    add.s64 %rd14, %rd14, %rd15; add.s64 %rd14, %rd14, %rd16; add.s64 %rd14, %rd14, %rd17;")
    e("    ld.param.u64 %rd20, [x_ptr]; mov.u32 %r20, xs; mov.u32 %r45, 0;")
    if not USE_LOP:
        e("    mov.u32 %r55, 0x43000000;")
    for r in range(R):
        for b in range(B):
            e(f"    mov.f32 {RD(r, b)}, 0f00000000;")
    e("\nCHUNK:")
    e("    bar.sync 0;")
    e(f"    mov.u32 %r30, %r2; mov.u32 %r46, {B * VAL};")
    e("STLOOP:")
    e("    setp.ge.u32 %p1, %r30, %r46; @%p1 bra STDONE;")
    e("    shr.u32 %r31, %r30, 8; and.b32 %r32, %r30, 255;")
    e("    shr.u32 %r33, %r32, 5; and.b32 %r34, %r32, 31;")
    e("    setp.lt.u32 %p2, %r34, 16; shr.u32 %r35, %r34, 2; and.b32 %r36, %r34, 3;")
    e("    @%p2 bra ST_HAVE;")
    e("    sub.u32 %r37, %r34, 16; shr.u32 %r35, %r37, 2; and.b32 %r36, %r37, 3; add.u32 %r36, %r36, 4;")
    e("ST_HAVE:")
    e("    shl.b32 %r38, %r33, 2; add.u32 %r38, %r38, %r35;")
    e(f"    mul.lo.u32 %r39, %r36, {B}; add.u32 %r39, %r39, %r31; shl.b32 %r39, %r39, 5;")
    e("    add.u32 %r39, %r39, %r38; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r20;")
    e("    mul.lo.u32 %r40, %r31, %r7; add.u32 %r40, %r40, %r45; add.u32 %r40, %r40, %r32;")
    e("    shl.b32 %r40, %r40, 2; cvt.u64.u32 %rd21, %r40; add.s64 %rd22, %rd20, %rd21;")
    e("    ld.global.f32 %f127, [%rd22]; st.shared.f32 [%r39], %f127;")
    e(f"    add.u32 %r30, %r30, {BLOCKDIM}; bra STLOOP;")
    e("STDONE:")
    for p in range(2):
        e(f"    ld.global.v2.u32 {{%r{22+p*2},%r{23+p*2}}}, [%rd8+{p*256}];")
        e(f"    ld.global.u32 %r{26+p}, [%rd14+{p*32}];")
    e("    bar.sync 0;")
    e("    mad.lo.u32 %r39, %r6, 4, %r20;")
    if not USE_LOP:
        for b in range(B):
            e(f"    ld.shared.f32 {SX(b)}, [%r39+{b * 128}];")
            for v in range(1, 8):
                e(f"    ld.shared.f32 %f127, [%r39+{(v * B + b) * 128}]; add.f32 {SX(b)}, {SX(b)}, %f127;")
    for p in range(2):
        e(f"    mov.b32 {{%h{p*2},%h{p*2+1}}}, %r{26+p};")
    for r in range(R):
        qw = f"%r{22+r}"
        e(f"    cvt.f32.f16 %f110, %h{r};")
        if USE_LOP:
            e(f"    shr.u32 %r44, {qw}, 16;")
        else:
            e(f"    and.b32 %r40, {qw}, 0x0f0f0f0f; shr.u32 %r41, {qw}, 4; and.b32 %r41, %r41, 0x0f0f0f0f;")
        for b4 in range(4):
            if USE_LOP:
                # byte b4 lo nibble -> %f125 (smem class b4), hi nibble -> %f126
                # (class 4+b4); bytes 2-3 come from %r44 = qw >> 16.
                src = qw if b4 < 2 else "%r44"
                for dst, p in (("%f125", (b4 % 2) * 8), ("%f126", (b4 % 2) * 8 + 4)):
                    mask, magic, subc = LOP_NIBBLE[p]
                    e(f"    and.b32 %r40, {src}, 0x{mask:08x};")
                    e(f"    or.b32 %r40, %r40, 0x{magic:08x};")
                    e(f"    mov.b32 {dst}, %r40;")
                    e(f"    sub.f32 {dst}, {dst}, {subc};")
            else:
                sel = 0x7044 + (b4 << 8)
                e(f"    prmt.b32 %r42, %r40, %r55, 0x{sel:04x}; prmt.b32 %r43, %r41, %r55, 0x{sel:04x};")
                e("    mov.b32 %f125, %r42; mov.b32 %f126, %r43;")
            for b in range(B):
                e(f"    ld.shared.f32 %f127, [%r39+{(b4 * B + b) * 128}];")
                if b4 == 0: e(f"    mul.f32 {ACC(b)}, %f125, %f127;")
                else: e(f"    fma.rn.f32 {ACC(b)}, %f125, %f127, {ACC(b)};")
                e(f"    ld.shared.f32 %f127, [%r39+{((4 + b4) * B + b) * 128}];")
                e(f"    fma.rn.f32 {ACC(b)}, %f126, %f127, {ACC(b)};")
        for b in range(B):
            if not USE_LOP:
                e(f"    fma.rn.f32 {ACC(b)}, {SX(b)}, 0fC3080000, {ACC(b)};")
            e(f"    fma.rn.f32 {RD(r, b)}, %f110, {ACC(b)}, {RD(r, b)};")
    e("    add.s64 %rd8, %rd8, 1024; add.s64 %rd14, %rd14, 128;")
    e("    add.u32 %r45, %r45, 256; add.u32 %r9, %r9, -1;")
    e("    setp.ne.u32 %p3, %r9, 0; @%p3 bra CHUNK;")
    e("    bar.sync 0;\n")
    for r in range(R):
        for b in range(B):
            for off in (16, 8, 4, 2, 1):
                e(f"    mov.b32 %r50, {RD(r, b)}; shfl.sync.down.b32 %r51, %r50, {off}, 0x1f, 0xffffffff; mov.b32 %f127, %r51; add.f32 {RD(r, b)}, {RD(r, b)}, %f127;")
    e("    setp.ne.u32 %p4, %r6, 0; @%p4 bra DONE;")
    e("    ld.param.u64 %rd24, [y_ptr]; mul.wide.u32 %rd25, %r5, 4;")
    for r in range(R):
        e(f"    add.u32 %r52, %r4, {r}; setp.ge.u32 %p5, %r52, %r5; @%p5 bra SKIP{r};")
        e("    mul.wide.u32 %rd26, %r52, 4;")
        for b in range(B):
            e(f"    mul.lo.s64 %rd27, %rd25, {b}; add.s64 %rd27, %rd27, %rd26; add.s64 %rd27, %rd27, %rd24;")
            e(f"    st.global.f32 [%rd27], {RD(r, b)};")
        e(f"SKIP{r}:")
    e("DONE:\n    ret;\n}")
    open(out, "w").write("\n".join(L) + "\n")


def gen_smem(out, B):
    """Shared-memory batched GEMV for B=3..8 on SoA-8: R=2 rows/warp, W=32 warps/block.
    Loads 1x ld.global.v2.u32 + 1x ld.global.u32 per pair (100% coalesced, zero gaps, lmem=0)."""
    R, W = 2, 32
    VAL, NVL, BLOCKDIM = 256, 8, W * 32
    SMEM = NVL * B * 32 * 4
    ACC = lambda b: f"%f{0 + b}"
    RD  = lambda r, b: f"%f{16 + r * B + b}"
    L = []
    e = L.append
    e(f".version {ptx_version(SM)}")
    e(f".target sm_{SM}")
    e(".address_size 64\n")
    e(f"// kepler-llm gemm_smem_q4_soa8  B={B} R={R} W={W}")
    e(f"// gen_sha={hashlib.sha256(open(__file__,'rb').read()).hexdigest()[:16]}")
    e(f".shared .align 4 .b8 xs[{SMEM}];")
    e(".visible .entry gemv(")
    e("    .param .u64 s_ptr, .param .u64 mn_ptr, .param .u64 q_ptr,")
    e("    .param .u64 x_ptr, .param .u64 y_ptr, .param .u32 m, .param .u32 k")
    e(")\n{")
    e("    .reg .u32 %r<64>; .reg .u64 %rd<32>; .reg .f32 %f<128>; .reg .b16 %h<4>; .reg .pred %p<8>;")
    e("    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5;")
    e(f"    mad.lo.u32 %r8, %r1, {W}, %r3;")      # pair index (2 rows per warp)
    e(f"    mul.lo.u32 %r4, %r8, {R};")
    e("    ld.param.u32 %r5, [m]; ld.param.u32 %r7, [k];")
    e("    shr.u32 %r9, %r7, 8;")                 # nc = k/256
    e("    and.b32 %r6, %r2, 31;")
    e("    shr.u32 %r11, %r6, 2;")                # br 0..7
    # Clamp pair index so out-of-range warps still participate in bar.sync safely
    e("    shr.u32 %r14, %r5, 1; add.s32 %r14, %r14, -1; min.u32 %r15, %r8, %r14;")
    e("    shr.u32 %r16, %r15, 2;")               # rg8 = pair >> 2
    e("    and.b32 %r17, %r15, 3;")               # pair_in_rg = pair & 3 (0..3)
    e("    mul.wide.u32 %rd30, %r9, 1024; mul.wide.u32 %rd31, %r9, 128;")
    e("    ld.param.u64 %rd8, [q_ptr]; cvt.u64.u32 %rd9, %r16; mul.lo.s64 %rd9, %rd9, %rd30;")
    e("    mul.wide.u32 %rd10, %r17, 256; mul.wide.u32 %rd11, %r6, 8;")
    e("    add.s64 %rd8, %rd8, %rd9; add.s64 %rd8, %rd8, %rd10; add.s64 %rd8, %rd8, %rd11;")
    e("    ld.param.u64 %rd14, [s_ptr]; cvt.u64.u32 %rd15, %r16; mul.lo.s64 %rd15, %rd15, %rd31;")
    e("    mul.wide.u32 %rd16, %r17, 32; mul.wide.u32 %rd17, %r11, 4;")
    e("    add.s64 %rd14, %rd14, %rd15; add.s64 %rd14, %rd14, %rd16; add.s64 %rd14, %rd14, %rd17;")
    e("    ld.param.u64 %rd20, [x_ptr];")
    e("    mov.u32 %r20, xs; mov.u32 %r45, 0;")
    for r in range(R):
        for b in range(B):
            e(f"    mov.f32 {RD(r, b)}, 0f00000000;")

    e("\nCHUNK:")
    e("    bar.sync 0;")
    e(f"    mov.u32 %r30, %r2; mov.u32 %r46, {B * VAL};")
    e("STLOOP:")
    e("    setp.ge.u32 %p1, %r30, %r46; @%p1 bra STDONE;")
    e("    shr.u32 %r31, %r30, 8; and.b32 %r32, %r30, 255;")
    e("    shr.u32 %r33, %r32, 5; and.b32 %r34, %r32, 31;")
    e("    setp.lt.u32 %p2, %r34, 16; shr.u32 %r35, %r34, 2; and.b32 %r36, %r34, 3;")
    e("    @%p2 bra ST_HAVE;")
    e("    sub.u32 %r37, %r34, 16; shr.u32 %r35, %r37, 2; and.b32 %r36, %r37, 3; add.u32 %r36, %r36, 4;")
    e("ST_HAVE:")
    e("    shl.b32 %r38, %r33, 2; add.u32 %r38, %r38, %r35;")
    e(f"    mul.lo.u32 %r39, %r36, {B}; add.u32 %r39, %r39, %r31; shl.b32 %r39, %r39, 5;")
    e("    add.u32 %r39, %r39, %r38; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r20;")
    e("    mul.lo.u32 %r40, %r31, %r7; add.u32 %r40, %r40, %r45; add.u32 %r40, %r40, %r32;")
    e("    shl.b32 %r40, %r40, 2; cvt.u64.u32 %rd21, %r40; add.s64 %rd22, %rd20, %rd21;")
    e("    ld.global.f32 %f127, [%rd22]; st.shared.f32 [%r39], %f127;")
    e(f"    add.u32 %r30, %r30, {BLOCKDIM}; bra STLOOP;")
    e("STDONE:")
    e("    ld.global.v2.u32 {%r22,%r23}, [%rd8];")
    e("    ld.global.u32 %r26, [%rd14];")
    e("    bar.sync 0;")
    e("    mad.lo.u32 %r39, %r6, 4, %r20;")
    e("    mov.b32 {%h0,%h1}, %r26;")

    for r in range(R):
        qw = f"%r{22+r}"
        e(f"    cvt.f32.f16 %f110, %h{r};")
        e(f"    and.b32 %r40, {qw}, 0x0f0f0f0f;")
        e(f"    shr.u32 %r41, {qw}, 4;")
        e("    and.b32 %r41, %r41, 0x0f0f0f0f;")
        for b4 in range(4):
            e(f"    bfe.u32 %r42, %r40, {8 * b4}, 8;")
            e(f"    bfe.u32 %r43, %r41, {8 * b4}, 8;")
            e("    add.s32 %r42, %r42, -8;")
            e("    add.s32 %r43, %r43, -8;")
            e("    cvt.rn.f32.s32 %f125, %r42;")
            e("    cvt.rn.f32.s32 %f126, %r43;")
            for b in range(B):
                e(f"    ld.shared.f32 %f127, [%r39+{(b4 * B + b) * 128}];")
                if b4 == 0:
                    e(f"    mul.f32 {ACC(b)}, %f125, %f127;")
                else:
                    e(f"    fma.rn.f32 {ACC(b)}, %f125, %f127, {ACC(b)};")
                e(f"    ld.shared.f32 %f127, [%r39+{((4 + b4) * B + b) * 128}];")
                e(f"    fma.rn.f32 {ACC(b)}, %f126, %f127, {ACC(b)};")
        for b in range(B):
            e(f"    fma.rn.f32 {RD(r, b)}, %f110, {ACC(b)}, {RD(r, b)};")

    e("    add.s64 %rd8, %rd8, 1024; add.s64 %rd14, %rd14, 128;")
    e("    add.u32 %r45, %r45, 256; add.u32 %r9, %r9, -1;")
    e("    setp.ne.u32 %p3, %r9, 0; @%p3 bra CHUNK;")
    e("    bar.sync 0;\n")

    for r in range(R):
        for b in range(B):
            for off in (16, 8, 4, 2, 1):
                e(f"    mov.b32 %r50, {RD(r, b)}; shfl.sync.down.b32 %r51, %r50, {off}, 0x1f, 0xffffffff; mov.b32 %f127, %r51; add.f32 {RD(r, b)}, {RD(r, b)}, %f127;")
    e("    setp.ne.u32 %p4, %r6, 0; @%p4 bra DONE;")
    e("    ld.param.u64 %rd24, [y_ptr]; mul.wide.u32 %rd25, %r5, 4;")
    for r in range(R):
        e(f"    add.u32 %r52, %r4, {r}; setp.ge.u32 %p5, %r52, %r5; @%p5 bra SKIP{r};")
        e("    mul.wide.u32 %rd26, %r52, 4;")
        for b in range(B):
            e(f"    mul.lo.s64 %rd27, %rd25, {b}; add.s64 %rd27, %rd27, %rd26; add.s64 %rd27, %rd27, %rd24;")
            e(f"    st.global.f32 [%rd27], {RD(r, b)};")
        e(f"SKIP{r}:")
    e("DONE:\n    ret;\n}")
    open(out, "w").write("\n".join(L) + "\n")


def gen_tile(out):
    """Tiled B=64 prefill GEMM reading Q4_0 SoA-8 layout."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gemm_tile import kernel as kmod
    from gemm_tile.ptx import decode_half

    class FmtQ4SoA8:
        NAME = "q4_soa8"
        HAS_MIN = False

        @staticmethod
        def emit_global(e):
            # %r8 = row, %r14 = k0, %r9 = group (0..3), %r10 = nb (K/32)
            # SoA-8-v2: nc = nb>>3, rg = row>>3, pair = (row>>1)&3, rr = row&1
            #           chunk = k0>>5, c = chunk>>3, br = chunk&7, lane = (br<<2)|group
            #           idx_pair = (rg*nc + c)*4 + pair
            #           q_off = idx_pair*256 + lane*8 + rr*4
            #           s_off = idx_pair*32 + br*4 + rr*2
            e("    shr.u32 %r30, %r10, 3;")          # nc
            e("    shr.u32 %r32, %r8, 3;")           # rg
            e("    shr.u32 %r33, %r14, 8;")          # c = k0/256
            e("    mad.lo.u32 %r30, %r32, %r30, %r33;")  # rg*nc + c
            e("    shr.u32 %r32, %r8, 1;")
            e("    and.b32 %r32, %r32, 3;")          # pair (0..3)
            e("    shl.b32 %r30, %r30, 2;")
            e("    or.b32 %r30, %r30, %r32;")        # idx_pair
            e("    shr.u32 %r33, %r14, 5;")
            e("    and.b32 %r33, %r33, 7;")          # br
            e("    shl.b32 %r32, %r33, 2;")
            e("    or.b32 %r32, %r32, %r9;")         # lane = (br<<2)|group
            e("    and.b32 %r35, %r8, 1;")           # rr (0..1)
            # q_off in 64-bit
            e("    cvt.u64.u32 %rd5, %r30;")
            e("    shl.b64 %rd5, %rd5, 8;")          # idx_pair * 256
            e("    shl.b32 %r32, %r32, 3;")          # lane * 8
            e("    shl.b32 %r34, %r35, 2;")          # rr * 4
            e("    add.u32 %r32, %r32, %r34;")
            e("    cvt.u64.u32 %rd6, %r32;")
            e("    add.s64 %rd5, %rd5, %rd6;")
            e("    add.s64 %rd5, %rd1, %rd5;")
            e("    ld.global.u32 %r31, [%rd5];")
            # s_off in 64-bit
            e("    cvt.u64.u32 %rd6, %r30;")
            e("    shl.b64 %rd6, %rd6, 5;")          # idx_pair * 32
            e("    shl.b32 %r33, %r33, 2;")          # br * 4
            e("    shl.b32 %r35, %r35, 1;")          # rr * 2
            e("    add.u32 %r33, %r33, %r35;")
            e("    cvt.u64.u32 %rd5, %r33;")
            e("    add.s64 %rd6, %rd6, %rd5;")
            e("    add.s64 %rd6, %rd2, %rd6;")
            e("    ld.global.u16 %r34, [%rd6];")

        @staticmethod
        def emit_store_lo(e):
            decode_half(e, "%r34", "%f52", {"h": "%h0"})
            e("    mul.f32 %f53, %f52, 0fCB000008;")
            for i in range(4):
                if i == 0:
                    e("    and.b32 %r35, %r31, 0xf;")
                else:
                    e(f"    shr.u32 %r35, %r31, {8 * i};")
                    e("    and.b32 %r35, %r35, 0xf;")
                e("    or.b32 %r35, %r35, 0x4b000000;")
                e(f"    mov.b32 %f{40 + i}, %r35;")
                e(f"    fma.rn.f32 %f{40 + i}, %f{40 + i}, %f52, %f53;")
            e("    st.shared.v4.f32 [%r36], {%f40, %f41, %f42, %f43};")

        @staticmethod
        def emit_store_hi(e):
            for i in range(4):
                e(f"    shr.u32 %r35, %r31, {8 * i + 4};")
                e("    and.b32 %r35, %r35, 0xf;")
                e("    or.b32 %r35, %r35, 0x4b000000;")
                e(f"    mov.b32 %f{40 + i}, %r35;")
                e(f"    fma.rn.f32 %f{40 + i}, %f{40 + i}, %f52, %f53;")
            e("    st.shared.v4.f32 [%r36], {%f40, %f41, %f42, %f43};")

    kmod.emit(FmtQ4SoA8, out, SM)


if __name__ == "__main__":
    if MODE == "b1":
        gen_b1(OUT)
    elif MODE == "b2":
        gen_b2(OUT)
    elif MODE == "b3":
        gen_b3(OUT)
    elif MODE == "smem":
        gen_smem(OUT, B_ARG)
    elif MODE == "tile":
        gen_tile(OUT)
    else:
        sys.exit(f"unknown mode: {MODE}")
    print(f"wrote {OUT}  mode={MODE} B={B_ARG} sm_{SM} lop={int(USE_LOP)}")
