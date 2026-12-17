#!/usr/bin/env python3
"""ONNX-operator kernels for Kepler (sm_30+), emitted as one PTX module.

    gen_onnx.py <out.ptx> [sm]

This is the device side of src/onnx_gpu.c: the hot operators of an ONNX graph
(MatMulInteger, MatMul, elementwise, activations, Cast, DynamicQuantizeLinear,
Transpose, depthwise Conv, Softmax) implemented directly in PTX so the native
executor can keep activations on the card. Results are integer-exact where the
CPU path is (MatMulInteger accumulates in int32), and IEEE f32 elsewhere apart
from the usual fma/exp ordering.

Layout notes
------------
* MatMulInteger: A[M,K] uint8/int8, B[K,N] uint8/int8, scalar A zero point,
  per-column or scalar B zero points. Each thread owns 4 output columns and
  accumulates raw a*b, then applies the zero-point correction at the end.
* MatMul: same tiling, f32 accumulators.
* ew_*: broadcast binary op. The host pads the output to 6 leading dims and
  passes per-dimension strides; the kernel decomposes the row index once and
  walks the last dimension.
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch import ptx_version

OUT = sys.argv[1]
SM = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("KLLM_SM", "30")

L = []
e = L.append

e(f".version {ptx_version(SM)}")
e(f".target sm_{SM}")
e(".address_size 64")
e("")
e(f"// kepler-llm onnx ops  sm={SM}")
e(f"// gen_sha={hashlib.sha256(open(__file__,'rb').read()).hexdigest()[:16]}")
e("")


def hdr_regs(ints=32, i64=16, f32=16, preds=8):
    e(f"    .reg .b32 %r<{ints}>;")
    e(f"    .reg .b64 %rd<{i64}>;")
    e(f"    .reg .f32 %f<{f32}>;")
    e(f"    .reg .pred %p<{preds}>;")


def TILE4_COMMON(kernel, sign_a, sign_b, vec_a=False, fold_bz=False):
    """Batched MatMulInteger: A[batch,M,K] x B[K,N] or B[batch,K,N].

    Each thread owns four output columns of two consecutive rows: the B word
    is loaded once and reused for both rows, and eight accumulators keep the
    inner loop free of dependencies. Instead of subtracting the zero points
    per element, the loop accumulates sum(a), sum(b) and sum(a*b) and applies

        sum((a-azp)*(b-bzp)) = sum(a*b) - bzp*sum(a) - azp*sum(b) + K*azp*bzp

    outside the loop, which removes two instructions per loaded byte. When A
    is unsigned and K/astride are multiples of four, both A rows and B are
    read with 4-byte vector loads of bytes, so a 4-k step is three loads, 32
    multiply-adds and twelve additions instead of nine loads and sixteen
    shift/subtract pairs.
    """
    af = "s8" if sign_a else "u8"
    bf = "s8" if sign_b else "u8"
    e(f".visible .entry {kernel}(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u64 bz_ptr,")
    e("    .param .u32 M,")
    e("    .param .u32 K,")
    e("    .param .u32 N,")
    e("    .param .u32 batch,")
    e("    .param .u32 astride,")
    e("    .param .u32 bstride,")
    e("    .param .u32 ostride,")
    e("    .param .s32 azp,")
    e("    .param .s32 bscalar,")
    e("    .param .u32 flags")
    e(")")
    e("{")
    hdr_regs(ints=96, i64=16, f32=4, preds=12)
    e("    ld.param.u32 %r6, [K];")
    e("    ld.param.u32 %r7, [N];")
    e("    ld.param.s32 %r8, [azp];")
    e("    ld.param.s32 %r9, [bscalar];")
    e("    ld.param.u32 %r10, [flags];")
    e("    mov.u32 %r0, %ctaid.x;")
    e("    mov.u32 %r1, %tid.x;")
    e("    mad.lo.u32 %r0, %r0, 256, %r1;")
    e("    shl.b32 %r3, %r0, 2;")
    e("    mov.u32 %r4, %ctaid.y;")
    e("    shl.b32 %r4, %r4, 1;")
    e("    mov.u32 %r11, %ctaid.z;")
    e("    setp.ge.u32 %p0, %r3, %r7;")
    e("    @%p0 ret;")
    e("    add.u32 %r5, %r4, 1;")
    e("    ld.param.u32 %r12, [M];")
    e("    setp.lt.u32 %p6, %r5, %r12;")
    e("    selp.u32 %r12, %r5, %r4, %p6;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u32 %r13, [astride];")
    e("    mad.lo.u32 %r14, %r11, %r13, 0;")
    e("    cvt.u64.u32 %rd4, %r6;")
    e("    cvt.u64.u32 %rd3, %r4;")
    e("    mul.lo.u64 %rd3, %rd3, %rd4;")
    e("    cvt.u64.u32 %rd9, %r14;")
    e("    add.u64 %rd3, %rd3, %rd9;")
    e("    add.u64 %rd3, %rd3, %rd1;")
    e("    cvt.u64.u32 %rd12, %r12;")
    e("    mul.lo.u64 %rd12, %rd12, %rd4;")
    e("    add.u64 %rd12, %rd12, %rd9;")
    e("    add.u64 %rd12, %rd12, %rd1;")
    e("    ld.param.u32 %r15, [bstride];")
    e("    mad.lo.u32 %r16, %r11, %r15, 0;")
    e("    cvt.u64.u32 %rd5, %r3;")
    e("    cvt.u64.u32 %rd9, %r16;")
    e("    add.u64 %rd5, %rd5, %rd9;")
    e("    add.u64 %rd5, %rd5, %rd2;")
    e("    cvt.u64.u32 %rd6, %r7;")
    e("    ld.param.u32 %r17, [ostride];")
    e("    mad.lo.u32 %r18, %r11, %r17, 0;")
    e("    cvt.u64.u32 %rd8, %r7;")
    e("    cvt.u64.u32 %rd7, %r4;")
    e("    mul.lo.u64 %rd7, %rd7, %rd8;")
    e("    cvt.u64.u32 %rd9, %r3;")
    e("    add.u64 %rd7, %rd7, %rd9;")
    e("    cvt.u64.u32 %rd9, %r18;")
    e("    add.u64 %rd7, %rd7, %rd9;")
    e("    shl.b64 %rd7, %rd7, 2;")
    e("    add.u64 %rd7, %rd7, %rd0;")
    e("    cvt.u64.u32 %rd13, %r5;")
    e("    mul.lo.u64 %rd13, %rd13, %rd8;")
    e("    cvt.u64.u32 %rd9, %r3;")
    e("    add.u64 %rd13, %rd13, %rd9;")
    e("    cvt.u64.u32 %rd9, %r18;")
    e("    add.u64 %rd13, %rd13, %rd9;")
    e("    shl.b64 %rd13, %rd13, 2;")
    e("    add.u64 %rd13, %rd13, %rd0;")
    for q in range(4):
        e(f"    add.u32 %r{19+q}, %r3, {q};")
        e(f"    setp.lt.u32 %p{q+1}, %r{19+q}, %r7;")
    # acc0[q] = r40+q, acc1[q] = r44+q, sum(a) = r24/r25, sum(b)[q] = r70+q
    for q in range(8):
        e(f"    mov.s32 %r{40+q}, 0;")
    e("    mov.s32 %r24, 0;")
    e("    mov.s32 %r25, 0;")
    for q in range(4):
        e(f"    mov.s32 %r{70+q}, 0;")
    if fold_bz:
        # Zero activation zero-point: subtract the per-column weight zero
        # point from B once per loaded byte and drop all sum bookkeeping.
        e("    ld.param.u64 %rd10, [bz_ptr];")
        for q in range(4):
            e(f"    cvt.u64.u32 %rd11, %r{19+q};")
            e("    add.u64 %rd11, %rd11, %rd10;")
            e(f"    @%p{q+1} ld.global.u8 %r{66+q}, [%rd11];")
    e("    mov.u32 %r26, 0;")
    e("    and.b32 %r27, %r6, 3;")
    e("    sub.u32 %r27, %r6, %r27;")
    e("MM4:")
    e("    setp.ge.u32 %p0, %r26, %r27;")
    e("    @%p0 bra MMTAIL;")
    if vec_a:
        e("    ld.global.v4.u8 {%r58,%r59,%r60,%r61}, [%rd3];")
        e("    add.u64 %rd3, %rd3, 4;")
        e("    ld.global.v4.u8 {%r62,%r63,%r64,%r65}, [%rd12];")
        e("    add.u64 %rd12, %rd12, 4;")
    else:
        for d in range(4):
            e(f"    ld.global.{af} %r{58+d}, [%rd3];")
            e("    add.u64 %rd3, %rd3, 1;")
            e(f"    ld.global.{af} %r{62+d}, [%rd12];")
            e("    add.u64 %rd12, %rd12, 1;")
    for d in range(4):
        # B is a different row for every k, so it is loaded per k and reused
        # across the four columns and the two A rows.
        e("    ld.global.v4.u8 {%r32,%r33,%r34,%r35}, [%rd5];")
        e("    add.u64 %rd5, %rd5, %rd6;")
        if sign_b:
            # A vector load cannot sign-extend; int8 weights need the shift pair.
            for q in range(4):
                e(f"    shl.b32 %r{32+q}, %r{32+q}, 24;")
                e(f"    shr.s32 %r{32+q}, %r{32+q}, 24;")
        if fold_bz:
            for q in range(4):
                e(f"    sub.s32 %r{32+q}, %r{32+q}, %r{66+q};")
        else:
            e(f"    add.s32 %r24, %r24, %r{58+d};")
            e(f"    add.s32 %r25, %r25, %r{62+d};")
        for q in range(4):
            e(f"    mad.lo.s32 %r{40+q}, %r{58+d}, %r{32+q}, %r{40+q};")
            e(f"    mad.lo.s32 %r{44+q}, %r{62+d}, %r{32+q}, %r{44+q};")
            if not fold_bz:
                e(f"    add.s32 %r{70+q}, %r{70+q}, %r{32+q};")
    e("    add.u32 %r26, %r26, 4;")
    e("    bra MM4;")
    e("MMTAIL:")
    e("    setp.ge.u32 %p0, %r26, %r6;")
    e("    @%p0 bra MMDONE;")
    e(f"    ld.global.{af} %r58, [%rd3];")
    e("    add.u64 %rd3, %rd3, 1;")
    e(f"    ld.global.{af} %r62, [%rd12];")
    e("    add.u64 %rd12, %rd12, 1;")
    if not fold_bz:
        e("    add.s32 %r24, %r24, %r58;")
        e("    add.s32 %r25, %r25, %r62;")
    for q in range(4):
        e(f"    mov.s32 %r{32+q}, 0;")
        if q:
            e(f"    add.u64 %rd9, %rd5, {q};")
            e(f"    @%p{q+1} ld.global.{bf} %r{32+q}, [%rd9];")
        else:
            e(f"    @%p1 ld.global.{bf} %r32, [%rd5];")
        if fold_bz:
            e(f"    sub.s32 %r{32+q}, %r{32+q}, %r{66+q};")
        else:
            e(f"    add.s32 %r{70+q}, %r{70+q}, %r{32+q};")
        e(f"    mad.lo.s32 %r{40+q}, %r58, %r{32+q}, %r{40+q};")
        e(f"    mad.lo.s32 %r{44+q}, %r62, %r{32+q}, %r{44+q};")
    e("    add.u64 %rd5, %rd5, %rd6;")
    e("    add.u32 %r26, %r26, 1;")
    e("    bra MMTAIL;")
    e("MMDONE:")
    if fold_bz:
        for q in range(4):
            e(f"    @%p{q+1} st.global.s32 [%rd7+{4*q}], %r{40+q};")
            e(f"    and.pred %p7, %p{q+1}, %p6;")
            e(f"    @%p7 st.global.s32 [%rd13+{4*q}], %r{44+q};")
        e("    ret;")
        e("}")
        e("")
        return
    # corr = bzp*sumA + azp*sumB - K*azp*bzp
    e("    mul.lo.s32 %r36, %r6, %r8;")        # K*azp
    e("    and.b32 %r30, %r10, 1;")
    e("    setp.ne.u32 %p5, %r30, 0;")
    e("    ld.param.u64 %rd10, [bz_ptr];")
    for q in range(4):
        e("    mov.s32 %r33, %r9;")
        e(f"    @%p5 cvt.u64.u32 %rd11, %r{19+q};")
        e("    @%p5 add.u64 %rd11, %rd11, %rd10;")
        e("    @%p5 ld.global.u8 %r33, [%rd11];")
        e(f"    mul.lo.s32 %r38, %r8, %r{70+q};")   # azp*sumB[column]
        e("    mul.lo.s32 %r39, %r33, %r36;")   # K*azp*bzp
        e(f"    mul.lo.s32 %r37, %r33, %r24;")
        e(f"    sub.s32 %r{40+q}, %r{40+q}, %r37;")
        e(f"    sub.s32 %r{40+q}, %r{40+q}, %r38;")
        e(f"    add.s32 %r{40+q}, %r{40+q}, %r39;")
        e(f"    mul.lo.s32 %r37, %r33, %r25;")
        e(f"    sub.s32 %r{44+q}, %r{44+q}, %r37;")
        e(f"    sub.s32 %r{44+q}, %r{44+q}, %r38;")
        e(f"    add.s32 %r{44+q}, %r{44+q}, %r39;")
        e(f"    @%p{q+1} st.global.s32 [%rd7+{4*q}], %r{40+q};")
        e(f"    and.pred %p7, %p{q+1}, %p6;")
        e(f"    @%p7 st.global.s32 [%rd13+{4*q}], %r{44+q};")
    e("    ret;")
    e("}")
    e("")


for sa, sb, nm in ((0, 0, "mm_i8_uu"), (0, 1, "mm_i8_us"),
                   (1, 0, "mm_i8_su"), (1, 1, "mm_i8_ss")):
    TILE4_COMMON(nm, sa, sb)
for sa, sb, nm in ((0, 0, "mm_i8v_uu"), (0, 1, "mm_i8v_us")):
    TILE4_COMMON(nm, sa, sb, vec_a=True)
TILE4_COMMON("mm_i8_bz", 0, 0, vec_a=True, fold_bz=True)


def mm_i8_fs_var(rows, cols, name):
    """u8 x u8 MatMulInteger with sums supplied, `rows` rows x `cols` columns.

    The kernel is bandwidth bound: with R rows per thread every byte of B is
    read M/R times, so the row tile is what decides the speed. The 4x4 tile
    keeps 16 accumulators live and loads B four bytes at a time; the 8x2 tile
    halves the weight traffic but falls back to byte loads, which wins only
    when the weight row cannot be loaded as a vector (N not a multiple of 4).

    Register map: r19..r22 column indices, r23 batch*M, r26/r27 loop counter
    and limit, r28 a scratch, r32.. B bytes, r40.. accumulators, r72.. A bytes.
    """
    ACC = rows * cols
    assert ACC <= 32 and rows % 2 == 0 and 1 <= cols <= 4
    A = lambda r, d: 72 + 4 * r + d
    acc = lambda r, c: 40 + c * rows + r
    aptr = lambda r: 7 + r
    e(f".visible .entry {name}(")
    for pname, ptype in (("o_ptr", "u64"), ("a_ptr", "u64"), ("b_ptr", "u64"),
                         ("bz_ptr", "u64"), ("azp_ptr", "u64"),
                         ("sa_ptr", "u64"), ("sb_ptr", "u64"),
                         ("M", "u32"), ("K", "u32"), ("N", "u32"),
                         ("batch", "u32"), ("astride", "u32"), ("bstride", "u32"),
                         ("ostride", "u32"), ("azp", "s32"), ("bscalar", "s32"),
                         ("flags", "u32")):
        e(f"    .param .{ptype} {pname},")
    e("    .param .u32 dummy")
    e(")")
    e("{")
    hdr_regs(ints=72 + 4 * rows, i64=24, f32=4, preds=24)
    e("    ld.param.u32 %r6, [K];")
    e("    ld.param.u32 %r7, [N];")
    e("    ld.param.s32 %r8, [azp];")
    e("    ld.param.s32 %r9, [bscalar];")
    e("    ld.param.u32 %r10, [flags];")
    e("    mov.u32 %r0, %ctaid.x;")
    e("    mov.u32 %r1, %tid.x;")
    e("    mad.lo.u32 %r0, %r0, 256, %r1;")
    e(f"    shl.b32 %r3, %r0, {0 if cols == 1 else 1 if cols == 2 else 2};")
    e("    mov.u32 %r4, %ctaid.y;")
    e(f"    mad.lo.u32 %r4, %r4, {rows}, 0;")
    e("    mov.u32 %r11, %ctaid.z;")
    e("    setp.ge.u32 %p0, %r3, %r7;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r12, [M];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u32 %r13, [astride];")
    e("    mad.lo.u32 %r14, %r11, %r13, 0;")
    e("    cvt.u64.u32 %rd22, %r14;")
    e("    add.u64 %rd1, %rd1, %rd22;")
    e("    cvt.u64.u32 %rd23, %r6;")
    for r in range(rows):
        e(f"    add.u32 %r28, %r4, {r};")
        # Rows past the end duplicate the block's first row: clamping to M-1
        # would make all of them race on the last row with different values.
        e("    setp.lt.u32 %p8, %r28, %r12;")
        e("    selp.u32 %r28, %r28, %r4, %p8;")
        e(f"    cvt.u64.u32 %rd{aptr(r)}, %r28;")
        e(f"    mul.lo.u64 %rd{aptr(r)}, %rd{aptr(r)}, %rd23;")
        e(f"    add.u64 %rd{aptr(r)}, %rd{aptr(r)}, %rd1;")
    e("    cvt.u64.u32 %rd5, %r3;")
    e("    ld.param.u32 %r15, [bstride];")
    e("    mad.lo.u32 %r16, %r11, %r15, 0;")
    e("    cvt.u64.u32 %rd22, %r16;")
    e("    add.u64 %rd5, %rd5, %rd22;")
    e("    add.u64 %rd5, %rd5, %rd2;")
    e("    cvt.u64.u32 %rd6, %r7;")
    e("    ld.param.u32 %r17, [ostride];")
    e("    mad.lo.u32 %r18, %r11, %r17, 0;")
    for c in range(cols):
        e(f"    add.u32 %r{19+c}, %r3, {c};")
        e(f"    setp.lt.u32 %p{c+1}, %r{19+c}, %r7;")
    for i in range(ACC):
        e(f"    mov.s32 %r{40+i}, 0;")
    e("    mov.u32 %r26, 0;")
    e("    and.b32 %r27, %r6, 3;")
    e("    sub.u32 %r27, %r6, %r27;")
    e("MM4:")
    e("    setp.ge.u32 %p0, %r26, %r27;")
    e("    @%p0 bra MMTAIL;")
    for r in range(rows):
        v = ", ".join(f"%r{A(r,d)}" for d in range(4))
        e(f"    ld.global.v4.u8 {{{v}}}, [%rd{aptr(r)}];")
    for r in range(rows):
        e(f"    add.u64 %rd{aptr(r)}, %rd{aptr(r)}, 4;")
    for d in range(4):
        # A 4-byte vector load needs 4-byte alignment, which only holds for
        # four columns per thread and a weight row stride that is a multiple
        # of four. Narrower tiles load the bytes one at a time.
        if cols == 4:
            e("    ld.global.v4.u8 {%r32,%r33,%r34,%r35}, [%rd5];")
        else:
            e("    ld.global.u8 %r32, [%rd5];")
            for c in range(1, cols):
                e(f"    add.u64 %rd22, %rd5, {c};")
                e(f"    ld.global.u8 %r{32+c}, [%rd22];")
        e("    add.u64 %rd5, %rd5, %rd6;")
        for r in range(rows):
            for c in range(cols):
                e(f"    mad.lo.s32 %r{acc(r,c)}, %r{A(r,d)}, %r{32+c}, %r{acc(r,c)};")
    e("    add.u32 %r26, %r26, 4;")
    e("    bra MM4;")
    e("MMTAIL:")
    e("    setp.ge.u32 %p0, %r26, %r6;")
    e("    @%p0 bra MMDONE;")
    for r in range(rows):
        e(f"    ld.global.u8 %r{A(r,0)}, [%rd{aptr(r)}];")
        e(f"    add.u64 %rd{aptr(r)}, %rd{aptr(r)}, 1;")
    for c in range(cols):
        e(f"    mov.s32 %r{32+c}, 0;")
        if c:
            e(f"    add.u64 %rd22, %rd5, {c};")
            e(f"    @%p{c+1} ld.global.u8 %r{32+c}, [%rd22];")
        else:
            e("    @%p1 ld.global.u8 %r32, [%rd5];")
    for r in range(rows):
        for c in range(cols):
            e(f"    mad.lo.s32 %r{acc(r,c)}, %r{A(r,0)}, %r{32+c}, %r{acc(r,c)};")
    e("    add.u64 %rd5, %rd5, %rd6;")
    e("    add.u32 %r26, %r26, 1;")
    e("    bra MMTAIL;")
    e("MMDONE:")
    e("    ld.param.u32 %r12, [M];")
    e("    mul.lo.u32 %r23, %r11, %r12;")
    e("    ld.param.u64 %rd16, [sa_ptr];")
    e("    ld.param.u64 %rd17, [sb_ptr];")
    e("    ld.param.u64 %rd18, [bz_ptr];")
    e("    ld.param.u64 %rd21, [azp_ptr];")
    e("    and.b32 %r30, %r10, 2;")
    e("    setp.eq.u32 %p7, %r30, 0;")
    e("    @%p7 bra AZPDONE;")
    e("    ld.global.u8 %r8, [%rd21];")
    e("AZPDONE:")
    e("    mul.lo.s32 %r36, %r6, %r8;")
    e("    and.b32 %r30, %r10, 1;")
    e("    setp.ne.u32 %p5, %r30, 0;")
    for c in range(cols):
        e("    mov.s32 %r33, %r9;")
        e(f"    cvt.u64.u32 %rd22, %r{19+c};")
        e("    add.u64 %rd22, %rd22, %rd18;")
        e("    @%p5 ld.global.u8 %r33, [%rd22];")
        e(f"    cvt.u64.u32 %rd22, %r{19+c};")
        e("    shl.b64 %rd22, %rd22, 2;")
        e("    add.u64 %rd22, %rd22, %rd17;")
        e("    ld.global.s32 %r38, [%rd22];")
        e("    mul.lo.s32 %r38, %r8, %r38;")
        e("    mul.lo.s32 %r39, %r33, %r36;")
        for r in range(rows):
            e(f"    add.u32 %r28, %r4, {r};")
            e("    setp.lt.u32 %p8, %r28, %r12;")
            e("    selp.u32 %r28, %r28, %r4, %p8;")
            e("    add.u32 %r28, %r28, %r23;")
            e("    cvt.u64.u32 %rd22, %r28;")
            e("    shl.b64 %rd22, %rd22, 2;")
            e("    add.u64 %rd22, %rd22, %rd16;")
            e("    ld.global.s32 %r34, [%rd22];")
            e("    mul.lo.s32 %r37, %r33, %r34;")
            e(f"    sub.s32 %r{acc(r,c)}, %r{acc(r,c)}, %r37;")
            e(f"    sub.s32 %r{acc(r,c)}, %r{acc(r,c)}, %r38;")
            e(f"    add.s32 %r{acc(r,c)}, %r{acc(r,c)}, %r39;")
        for r in range(rows):
            e(f"    add.u32 %r28, %r4, {r};")
            e("    setp.lt.u32 %p8, %r28, %r12;")
            e("    selp.u32 %r28, %r28, %r4, %p8;")
            e("    mul.lo.u32 %r28, %r28, %r7;")
            e("    add.u32 %r28, %r28, %r3;")
            e("    add.u32 %r28, %r28, %r18;")
            e("    cvt.u64.u32 %rd22, %r28;")
            e("    shl.b64 %rd22, %rd22, 2;")
            e("    add.u64 %rd22, %rd22, %rd0;")
            e(f"    @%p{c+1} st.global.s32 [%rd22+{4*c}], %r{acc(r,c)};")
    e("    ret;")
    e("}")
    e("")


mm_i8_fs_var(4, 4, "mm_i8_fs")
mm_i8_fs_var(8, 2, "mm_i8_fs82")


def rowsum_u8():
    """suma[batch*M + row] = sum of K u8 values of A[batch,row,:]."""
    e(".visible .entry rowsum_u8(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 M,")
    e("    .param .u32 K,")
    e("    .param .u32 batch,")
    e("    .param .u32 astride")
    e(")")
    e("{")
    hdr_regs(ints=24, i64=8, f32=2, preds=4)
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r1, %tid.x;")
    e("    add.u32 %r1, %r0, %r1;")
    e("    ld.param.u32 %r3, [M];")
    e("    ld.param.u32 %r4, [batch];")
    e("    mul.lo.u32 %r5, %r3, %r4;")
    e("    setp.ge.u32 %p0, %r1, %r5;")
    e("    @%p0 ret;")
    e("    div.u32 %r6, %r1, %r3;")          # batch
    e("    rem.u32 %r7, %r1, %r3;")          # row
    e("    ld.param.u32 %r8, [K];")
    e("    ld.param.u32 %r9, [astride];")
    e("    mad.lo.u32 %r10, %r6, %r9, 0;")
    e("    mad.lo.u32 %r10, %r7, %r8, %r10;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    cvt.u64.u32 %rd2, %r10;")
    e("    add.u64 %rd2, %rd2, %rd1;")
    e("    mov.s32 %r11, 0;")
    e("    mov.u32 %r12, 0;")
    e("RS:")
    e("    setp.ge.u32 %p1, %r12, %r8;")
    e("    @%p1 bra RSD;")
    e("    ld.global.u8 %r13, [%rd2];")
    e("    add.u64 %rd2, %rd2, 1;")
    e("    add.s32 %r11, %r11, %r13;")
    e("    add.u32 %r12, %r12, 1;")
    e("    bra RS;")
    e("RSD:")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    cvt.u64.u32 %rd3, %r1;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e("    st.global.s32 [%rd3], %r11;")
    e("    ret;")
    e("}")
    e("")


rowsum_u8()


def colsum_u8():
    """sumb[batch*N + col] = sum of K u8 values of B[batch,:,col]."""
    e(".visible .entry colsum_u8(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 K,")
    e("    .param .u32 N,")
    e("    .param .u32 batch,")
    e("    .param .u32 bstride")
    e(")")
    e("{")
    hdr_regs(ints=24, i64=8, f32=2, preds=4)
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r1, %tid.x;")
    e("    add.u32 %r1, %r0, %r1;")
    e("    ld.param.u32 %r3, [N];")
    e("    ld.param.u32 %r4, [batch];")
    e("    mul.lo.u32 %r5, %r3, %r4;")
    e("    setp.ge.u32 %p0, %r1, %r5;")
    e("    @%p0 ret;")
    e("    div.u32 %r6, %r1, %r3;")
    e("    rem.u32 %r7, %r1, %r3;")
    e("    ld.param.u32 %r8, [K];")
    e("    ld.param.u32 %r9, [bstride];")
    e("    mad.lo.u32 %r10, %r6, %r9, 0;")
    e("    add.u32 %r10, %r10, %r7;")
    e("    ld.param.u64 %rd1, [b_ptr];")
    e("    cvt.u64.u32 %rd2, %r10;")
    e("    add.u64 %rd2, %rd2, %rd1;")
    e("    cvt.u64.u32 %rd4, %r3;")
    e("    mov.s32 %r11, 0;")
    e("    mov.u32 %r12, 0;")
    e("CS:")
    e("    setp.ge.u32 %p1, %r12, %r8;")
    e("    @%p1 bra CSD;")
    e("    ld.global.u8 %r13, [%rd2];")
    e("    add.u64 %rd2, %rd2, %rd4;")
    e("    add.s32 %r11, %r11, %r13;")
    e("    add.u32 %r12, %r12, 1;")
    e("    bra CS;")
    e("CSD:")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    cvt.u64.u32 %rd3, %r1;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e("    st.global.s32 [%rd3], %r11;")
    e("    ret;")
    e("}")
    e("")


colsum_u8()


def matmul_f32(kernel):
    """Batched MatMul, f32. Same tiling as MatMulInteger; K unrolled by 4."""
    e(f".visible .entry {kernel}(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 M,")
    e("    .param .u32 K,")
    e("    .param .u32 N,")
    e("    .param .u32 batch,")
    e("    .param .u32 astride,")
    e("    .param .u32 bstride,")
    e("    .param .u32 ostride")
    e(")")
    e("{")
    hdr_regs(ints=48, i64=20, f32=32, preds=8)
    e("    ld.param.u32 %r6, [K];")
    e("    ld.param.u32 %r7, [N];")
    # Two-dimensional block: x is the column group, y a row. Small attention
    # matrices (N=32) used to run one row per 256-thread block, i.e. with
    # seven eighths of the threads idle and B re-read per row; the host sizes
    # the block to the shape so every thread works and a block covers
    # several rows. For wide N, ny is 1 and this is the old geometry.
    e("    mov.u32 %r0, %ctaid.x;")
    e("    mov.u32 %r1, %tid.x;")
    e("    mov.u32 %r28, %ntid.x;")
    e("    mad.lo.u32 %r0, %r0, %r28, %r1;")
    e("    shl.b32 %r3, %r0, 2;")
    e("    ld.param.u32 %r30, [M];")
    e("    mov.u32 %r29, %ctaid.y;")
    e("    mov.u32 %r28, %ntid.y;")
    e("    mov.u32 %r2, %tid.y;")
    e("    mad.lo.u32 %r4, %r29, %r28, %r2;")
    e("    setp.ge.u32 %p6, %r4, %r30;")
    e("    @%p6 ret;")
    e("    mov.u32 %r11, %ctaid.z;")
    e("    setp.ge.u32 %p0, %r3, %r7;")
    e("    @%p0 ret;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u32 %r12, [astride];")
    e("    mad.lo.u32 %r13, %r11, %r12, 0;")
    e("    cvt.u64.u32 %rd3, %r4;")
    e("    cvt.u64.u32 %rd4, %r6;")
    e("    mul.lo.u64 %rd3, %rd3, %rd4;")
    e("    cvt.u64.u32 %rd9, %r13;")
    e("    add.u64 %rd3, %rd3, %rd9;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd1;")
    e("    ld.param.u32 %r14, [bstride];")
    e("    mad.lo.u32 %r15, %r11, %r14, 0;")
    e("    cvt.u64.u32 %rd5, %r3;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    cvt.u64.u32 %rd9, %r15;")
    e("    shl.b64 %rd9, %rd9, 2;")
    e("    add.u64 %rd5, %rd5, %rd9;")
    e("    add.u64 %rd5, %rd5, %rd2;")
    e("    cvt.u64.u32 %rd6, %r7;")
    e("    shl.b64 %rd6, %rd6, 2;")
    e("    ld.param.u32 %r16, [ostride];")
    e("    mad.lo.u32 %r17, %r11, %r16, 0;")
    e("    cvt.u64.u32 %rd7, %r4;")
    e("    cvt.u64.u32 %rd8, %r7;")
    e("    mul.lo.u64 %rd7, %rd7, %rd8;")
    e("    cvt.u64.u32 %rd8, %r3;")
    e("    add.u64 %rd7, %rd7, %rd8;")
    e("    cvt.u64.u32 %rd8, %r17;")
    e("    add.u64 %rd7, %rd7, %rd8;")
    e("    shl.b64 %rd7, %rd7, 2;")
    e("    add.u64 %rd7, %rd7, %rd0;")
    for q in range(4):
        e(f"    add.u32 %r{18+q}, %r3, {q};")
        e(f"    setp.lt.u32 %p{q+1}, %r{18+q}, %r7;")
    for q in range(16):
        e(f"    mov.f32 %f{q}, 0f00000000;")
    e("    mov.u32 %r25, 0;")
    e("    and.b32 %r26, %r6, 3;")
    e("    sub.u32 %r27, %r6, %r26;")
    e("FF4:")
    e("    setp.ge.u32 %p0, %r25, %r27;")
    e("    @%p0 bra FFTAIL;")
    for d in range(4):
        e(f"    ld.global.f32 %f{20+d}, [%rd3];")
        e("    add.u64 %rd3, %rd3, 4;")
    for d in range(4):
        e(f"    ld.global.v4.f32 {{%f24, %f25, %f26, %f27}}, [%rd5];")
        e("    add.u64 %rd5, %rd5, %rd6;")
        for q in range(4):
            e(f"    fma.rn.f32 %f{d*4+q}, %f{20+d}, %f{24+q}, %f{d*4+q};")
    e("    add.u32 %r25, %r25, 4;")
    e("    bra FF4;")
    e("FFTAIL:")
    e("    setp.ge.u32 %p0, %r25, %r6;")
    e("    @%p0 bra FFDONE;")
    e("    ld.global.f32 %f20, [%rd3];")
    e("    add.u64 %rd3, %rd3, 4;")
    for q in range(4):
        e(f"    mov.f32 %f{24+q}, 0f00000000;")
        if q:
            e(f"    add.u64 %rd9, %rd5, {4*q};")
            e(f"    @%p{q+1} ld.global.f32 %f{24+q}, [%rd9];")
        else:
            e(f"    @%p1 ld.global.f32 %f24, [%rd5];")
        e(f"    fma.rn.f32 %f{q}, %f20, %f{24+q}, %f{q};")
    e("    add.u64 %rd5, %rd5, %rd6;")
    e("    add.u32 %r25, %r25, 1;")
    e("    bra FFTAIL;")
    e("FFDONE:")
    for q in range(4):
        e(f"    add.f32 %f{q}, %f{q}, %f{4+q};")
        e(f"    add.f32 %f{q}, %f{q}, %f{8+q};")
        e(f"    add.f32 %f{q}, %f{q}, %f{12+q};")
    for q in range(4):
        e(f"    @%p{q+1} st.global.f32 [%rd7+{4*q}], %f{q};")
    e("    ret;")
    e("}")
    e("")


matmul_f32("mm_f32")


def matmul_f32_tile(name, rows=4, cols=4):
    """Batched f32 MatMul, `rows` rows x `cols` columns per thread.

    Every thread keeps rows*cols accumulators and reads A as one 4-wide vector
    per row and B as one 4-wide vector per K step, so a block re-reads B once
    for all `rows` rows. The flat thread index is split into a row group and a
    column group so narrow N still fills the block instead of idling seven
    eighths of it. The grid is flat: the block index is split into a batch
    slice and a local block, which avoids ctaid.z/ctaid.y.
    """
    a_base = rows * cols
    b_base = a_base + 4 * rows
    nf = b_base + 4
    e(f".visible .entry {name}(")
    plist = (("o_ptr", "u64"), ("a_ptr", "u64"), ("b_ptr", "u64"),
             ("M", "u32"), ("K", "u32"), ("N", "u32"),
             ("batch", "u32"), ("astride", "u32"), ("bstride", "u32"),
             ("ostride", "u32"), ("cg", "u32"), ("gxb", "u32"))
    for pi, (pname, ptype) in enumerate(plist):
        e(f"    .param .{ptype} {pname}" + ("," if pi + 1 < len(plist) else ""))
    e(")")
    e("{")
    hdr_regs(ints=40, i64=24, f32=nf, preds=12)
    e("    ld.param.u32 %r6, [K];")
    e("    ld.param.u32 %r7, [N];")
    e("    ld.param.u32 %r8, [M];")
    e("    ld.param.u32 %r9, [cg];")
    e("    ld.param.u32 %r25, [gxb];")      # blocks per batch
    e("    mov.u32 %r0, %ctaid.x;")
    e("    div.u32 %r10, %r0, %r25;")       # batch
    e("    rem.u32 %r11, %r0, %r25;")       # block within the batch
    e("    mov.u32 %r29, %tid.x;")
    e("    mad.lo.u32 %r11, %r11, 256, %r29;")  # flat thread index
    e("    div.u32 %r12, %r11, %r9;")       # row group
    e("    rem.u32 %r14, %r11, %r9;")       # column group
    e("    shl.b32 %r3, %r14, 2;")          # first column
    e(f"    mul.lo.u32 %r4, %r12, {rows};")  # first row
    e("    setp.ge.u32 %p0, %r3, %r7;")
    e("    setp.ge.u32 %p1, %r4, %r8;")
    e("    or.pred %p2, %p0, %p1;")
    e("    @%p2 ret;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u32 %r13, [astride];")
    e("    mad.lo.u32 %r14, %r10, %r13, 0;")
    e("    cvt.u64.u32 %rd22, %r14;")       # batch*astride, in elements
    e("    cvt.u64.u32 %rd23, %r6;")
    for r in range(rows):
        e(f"    add.u32 %r28, %r4, {r};")
        e("    setp.lt.u32 %p8, %r28, %r8;")
        e("    selp.u32 %r28, %r28, %r4, %p8;")   # duplicate the block's first row
        e(f"    cvt.u64.u32 %rd{7+r}, %r28;")
        e(f"    mul.lo.u64 %rd{7+r}, %rd{7+r}, %rd23;")
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, %rd22;")  # + batch offset (elements)
        e(f"    shl.b64 %rd{7+r}, %rd{7+r}, 2;")      # elements -> bytes
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, %rd1;")    # + a_ptr
    e("    ld.param.u32 %r15, [bstride];")
    e("    mad.lo.u32 %r16, %r10, %r15, 0;")
    e("    cvt.u64.u32 %rd5, %r3;")
    e("    cvt.u64.u32 %rd22, %r16;")
    e("    add.u64 %rd5, %rd5, %rd22;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd2;")
    e("    cvt.u64.u32 %rd6, %r7;")
    e("    shl.b64 %rd6, %rd6, 2;")
    e("    ld.param.u32 %r17, [ostride];")
    e("    mad.lo.u32 %r18, %r10, %r17, 0;")  # batch*ostride, added per element
    e("    ld.param.u64 %rd0, [o_ptr];")
    for c in range(cols):
        e(f"    add.u32 %r{19+c}, %r3, {c};")
        e(f"    setp.lt.u32 %p{3+c}, %r{19+c}, %r7;")
    for q in range(rows * cols):
        e(f"    mov.f32 %f{q}, 0f00000000;")
    e("    mov.u32 %r26, 0;")
    e("    and.b32 %r27, %r6, 3;")
    e("    sub.u32 %r27, %r6, %r27;")
    e("FT4:")
    e("    setp.ge.u32 %p0, %r26, %r27;")
    e("    @%p0 bra FTTAIL;")
    for r in range(rows):
        v = ", ".join(f"%f{a_base+4*r+d}" for d in range(4))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd{7+r}];")
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, 16;")
    for d in range(4):
        v = ", ".join(f"%f{b_base+c}" for c in range(4))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd5];")
        e("    add.u64 %rd5, %rd5, %rd6;")
        for c in range(cols):
            for r in range(rows):
                e(f"    fma.rn.f32 %f{rows*c+r}, %f{a_base+4*r+d}, %f{b_base+c}, %f{rows*c+r};")
    e("    add.u32 %r26, %r26, 4;")
    e("    bra FT4;")
    e("FTTAIL:")
    e("    setp.ge.u32 %p0, %r26, %r6;")
    e("    @%p0 bra FTDONE;")
    for r in range(rows):
        e(f"    ld.global.f32 %f{a_base+4*r}, [%rd{7+r}];")
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, 4;")
    for c in range(cols):
        e(f"    mov.f32 %f{b_base+c}, 0f00000000;")
        if c:
            e(f"    add.u64 %rd22, %rd5, {4*c};")
            e(f"    @%p{3+c} ld.global.f32 %f{b_base+c}, [%rd22];")
        else:
            e(f"    @%p3 ld.global.f32 %f{b_base+c}, [%rd5];")
        for r in range(rows):
            e(f"    fma.rn.f32 %f{rows*c+r}, %f{a_base+4*r}, %f{b_base+c}, %f{rows*c+r};")
    e("    add.u64 %rd5, %rd5, %rd6;")
    e("    add.u32 %r26, %r26, 1;")
    e("    bra FTTAIL;")
    e("FTDONE:")
    for c in range(cols):
        for r in range(rows):
            e(f"    add.u32 %r28, %r4, {r};")
            e("    setp.lt.u32 %p8, %r28, %r8;")
            e("    selp.u32 %r28, %r28, %r4, %p8;")
            e("    mul.lo.u32 %r28, %r28, %r7;")
            e("    add.u32 %r28, %r28, %r3;")
            e("    add.u32 %r28, %r28, %r18;")
            e("    cvt.u64.u32 %rd22, %r28;")
            e("    shl.b64 %rd22, %rd22, 2;")
            e("    add.u64 %rd22, %rd22, %rd0;")
            e(f"    @%p{3+c} st.global.f32 [%rd22+{4*c}], %f{rows*c+r};")
    e("    ret;")
    e("}")
    e("")


def matmul_f32_tile_warp(name, rows=4, warps=8, lanes=32):
    """A block covers `warps` row groups x `lanes` column groups: every warp
    reads the same B tile, so it hits L1 instead of one DRAM pass per row
    group as in the flat-index kernel."""
    cols = 4
    a_base = rows * cols
    b_base = a_base + 4 * rows
    nf = b_base + 4
    e(f".visible .entry {name}(")
    plist = (("o_ptr", "u64"), ("a_ptr", "u64"), ("b_ptr", "u64"),
             ("M", "u32"), ("K", "u32"), ("N", "u32"),
             ("batch", "u32"), ("astride", "u32"), ("bstride", "u32"),
             ("ostride", "u32"), ("cg", "u32"), ("gxb", "u32"))
    for pi, (pname, ptype) in enumerate(plist):
        e(f"    .param .{ptype} {pname}" + ("," if pi + 1 < len(plist) else ""))
    e(")")
    e("{")
    hdr_regs(ints=48, i64=24, f32=nf, preds=12)
    e("    ld.param.u32 %r6, [K];")
    e("    ld.param.u32 %r7, [N];")
    e("    ld.param.u32 %r8, [M];")
    e("    ld.param.u32 %r9, [cg];")
    e("    ld.param.u32 %r25, [gxb];")
    # row groups = ceil(M / rows)
    e(f"    add.u32 %r31, %r8, {rows - 1};")
    e(f"    mov.u32 %r32, {rows};")
    e("    div.u32 %r31, %r31, %r32;")
    e("    mov.u32 %r0, %ctaid.x;")
    e("    div.u32 %r10, %r0, %r25;")        # batch
    e("    rem.u32 %r11, %r0, %r25;")        # block within the batch
    e(f"    mov.u32 %r29, {lanes};")
    e(f"    add.u32 %r30, %r9, {lanes - 1};")
    e("    div.u32 %r12, %r30, %r29;")       # col tiles = ceil(cg / lanes)
    e("    setp.eq.u32 %p9, %r12, 0;")
    e("    @%p9 ret;")
    e("    rem.u32 %r14, %r11, %r12;")       # col tile
    e("    div.u32 %r15, %r11, %r12;")       # row tile
    e("    shl.b32 %r15, %r15, 3;")          # warps per block = 8
    e("    mov.u32 %r16, %tid.x;")
    e(f"    and.b32 %r17, %r16, {lanes - 1};")
    e("    shr.u32 %r18, %r16, 5;")
    e("    add.u32 %r12, %r15, %r18;")       # row group
    e(f"    mad.lo.u32 %r14, %r14, {lanes}, %r17;")   # column group
    e("    setp.ge.u32 %p0, %r12, %r31;")
    e("    @%p0 ret;")
    e("    shl.b32 %r3, %r14, 2;")           # first column
    e("    shl.b32 %r4, %r12, 2;")           # first row (rows == 4)
    if rows != 4:
        e(f"    mul.lo.u32 %r4, %r12, {rows};")
    e("    setp.ge.u32 %p0, %r3, %r7;")
    e("    setp.ge.u32 %p1, %r4, %r8;")
    e("    or.pred %p2, %p0, %p1;")
    e("    @%p2 ret;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u32 %r13, [astride];")
    e("    mad.lo.u32 %r14, %r10, %r13, 0;")
    e("    cvt.u64.u32 %rd22, %r14;")
    e("    cvt.u64.u32 %rd23, %r6;")
    for r in range(rows):
        e(f"    add.u32 %r28, %r4, {r};")
        e("    setp.lt.u32 %p8, %r28, %r8;")
        e("    selp.u32 %r28, %r28, %r4, %p8;")
        e(f"    cvt.u64.u32 %rd{7+r}, %r28;")
        e(f"    mul.lo.u64 %rd{7+r}, %rd{7+r}, %rd23;")
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, %rd22;")
        e(f"    shl.b64 %rd{7+r}, %rd{7+r}, 2;")
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, %rd1;")
    e("    ld.param.u32 %r15, [bstride];")
    e("    mad.lo.u32 %r16, %r10, %r15, 0;")
    e("    cvt.u64.u32 %rd5, %r3;")
    e("    cvt.u64.u32 %rd22, %r16;")
    e("    add.u64 %rd5, %rd5, %rd22;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd2;")
    e("    cvt.u64.u32 %rd6, %r7;")
    e("    shl.b64 %rd6, %rd6, 2;")
    e("    ld.param.u32 %r17, [ostride];")
    e("    mad.lo.u32 %r33, %r10, %r17, 0;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    for c in range(cols):
        e(f"    add.u32 %r{19+c}, %r3, {c};")
        e(f"    setp.lt.u32 %p{3+c}, %r{19+c}, %r7;")
    for q in range(rows * cols):
        e(f"    mov.f32 %f{q}, 0f00000000;")
    e("    mov.u32 %r26, 0;")
    e("    and.b32 %r27, %r6, 3;")
    e("    sub.u32 %r27, %r6, %r27;")
    e("WT4:")
    e("    setp.ge.u32 %p0, %r26, %r27;")
    e("    @%p0 bra WTTAIL;")
    for r in range(rows):
        v = ", ".join(f"%f{a_base+4*r+d}" for d in range(4))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd{7+r}];")
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, 16;")
    for d in range(4):
        v = ", ".join(f"%f{b_base+c}" for c in range(4))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd5];")
        e("    add.u64 %rd5, %rd5, %rd6;")
        for c in range(cols):
            for r in range(rows):
                e(f"    fma.rn.f32 %f{rows*c+r}, %f{a_base+4*r+d}, %f{b_base+c}, %f{rows*c+r};")
    e("    add.u32 %r26, %r26, 4;")
    e("    bra WT4;")
    e("WTTAIL:")
    e("    setp.ge.u32 %p0, %r26, %r6;")
    e("    @%p0 bra WTDONE;")
    for r in range(rows):
        e(f"    ld.global.f32 %f{a_base+4*r}, [%rd{7+r}];")
        e(f"    add.u64 %rd{7+r}, %rd{7+r}, 4;")
    for c in range(cols):
        e(f"    mov.f32 %f{b_base+c}, 0f00000000;")
        if c:
            e(f"    add.u64 %rd22, %rd5, {4*c};")
            e(f"    @%p{3+c} ld.global.f32 %f{b_base+c}, [%rd22];")
        else:
            e(f"    @%p3 ld.global.f32 %f{b_base+c}, [%rd5];")
        for r in range(rows):
            e(f"    fma.rn.f32 %f{rows*c+r}, %f{a_base+4*r}, %f{b_base+c}, %f{rows*c+r};")
    e("    add.u64 %rd5, %rd5, %rd6;")
    e("    add.u32 %r26, %r26, 1;")
    e("    bra WTTAIL;")
    e("WTDONE:")
    for c in range(cols):
        for r in range(rows):
            e(f"    add.u32 %r28, %r4, {r};")
            e("    setp.lt.u32 %p8, %r28, %r8;")
            e("    selp.u32 %r28, %r28, %r4, %p8;")
            e("    mul.lo.u32 %r28, %r28, %r7;")
            e("    add.u32 %r28, %r28, %r3;")
            e("    add.u32 %r28, %r28, %r33;")
            e("    cvt.u64.u32 %rd22, %r28;")
            e("    shl.b64 %rd22, %rd22, 2;")
            e("    add.u64 %rd22, %rd22, %rd0;")
            e(f"    @%p{3+c} st.global.f32 [%rd22+{4*c}], %f{rows*c+r};")
    e("    ret;")
    e("}")
    e("")


matmul_f32_tile("mm_f32_t4", 4, 4)
matmul_f32_tile("mm_f32_t5", 5, 4)
matmul_f32_tile("mm_f32_t6", 6, 4)
matmul_f32_tile("mm_f32_t8", 8, 4)
matmul_f32_tile_warp("mm_f32_w5", 5)


def ew_binary(kernel, insn):
    """Broadcast binary op over f32. Host pads leading dims to 6."""
    e(f".visible .entry {kernel}(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols,")
    e("    .param .u32 colblocks,")
    e("    .param .u32 ola,")
    e("    .param .u32 olb,")
    for i in range(6):
        e(f"    .param .u32 od{i},")
    for i in range(6):
        e(f"    .param .u32 as{i},")
    for i in range(6):
        e(f"    .param .u32 bs{i},")
    e("    .param .u32 nd")
    e(")")
    e("{")
    hdr_regs(ints=48, i64=16, f32=8, preds=8)
    e("    ld.param.u32 %r0, [colblocks];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    div.u32 %r2, %r1, %r0;")            # row
    e("    mul.lo.u32 %r3, %r2, %r0;")
    e("    sub.u32 %r3, %r1, %r3;")             # column block
    e("    shl.b32 %r3, %r3, 8;")
    e("    mov.u32 %r4, %tid.x;")
    e("    add.u32 %r3, %r3, %r4;")             # col
    e("    ld.param.u32 %r5, [cols];")
    e("    setp.ge.u32 %p0, %r3, %r5;")
    e("    @%p0 ret;")
    # decompose row over 6 padded leading dims
    e("    mov.u32 %r6, %r2;")                  # rem
    e("    mov.u32 %r7, 0;")                    # ia offset
    e("    mov.u32 %r8, 0;")                    # ib offset
    for i in range(5, -1, -1):
        e(f"    ld.param.u32 %r10, [od{i}];")
        e("    div.u32 %r11, %r6, %r10;")        # rem/d  (keep quotient)
        e("    mul.lo.u32 %r12, %r11, %r10;")
        e("    sub.u32 %r12, %r6, %r12;")        # idx = rem % d
        e("    mov.u32 %r6, %r11;")
        e(f"    ld.param.u32 %r13, [as{i}];")
        e("    mad.lo.u32 %r7, %r12, %r13, %r7;")
        e(f"    ld.param.u32 %r13, [bs{i}];")
        e("    mad.lo.u32 %r8, %r12, %r13, %r8;")
    e("    ld.param.u32 %r13, [ola];")
    e("    mad.lo.u32 %r7, %r3, %r13, %r7;")    # a index
    e("    ld.param.u32 %r13, [olb];")
    e("    mad.lo.u32 %r8, %r3, %r13, %r8;")    # b index
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    cvt.u64.u32 %rd3, %r7;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd1;")
    e("    cvt.u64.u32 %rd4, %r8;")
    e("    shl.b64 %rd4, %rd4, 2;")
    e("    add.u64 %rd4, %rd4, %rd2;")
    e("    ld.global.f32 %f0, [%rd3];")
    e("    ld.global.f32 %f1, [%rd4];")
    e(f"    {insn} %f2, %f0, %f1;")
    e("    mul.lo.u32 %r9, %r2, %r5;")
    e("    add.u32 %r9, %r9, %r3;")
    e("    cvt.u64.u32 %rd5, %r9;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd0;")
    e("    st.global.f32 [%rd5], %f2;")
    e("    ret;")
    e("}")
    e("")


ew_binary("ew_add", "add.f32")
ew_binary("ew_sub", "sub.f32")
ew_binary("ew_mul", "mul.f32")
ew_binary("ew_div", "div.rn.f32")


def where_f32():
    """Where(cond, x, y) with numpy broadcasting; cond is one byte."""
    e(".visible .entry where_f32(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 c_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols,")
    e("    .param .u32 colblocks,")
    for nm in ("oc", "oa", "ob"):
        e(f"    .param .u32 {nm},")
    for i in range(6):
        e(f"    .param .u32 od{i},")
    for i in range(6):
        e(f"    .param .u32 cs{i},")
    for i in range(6):
        e(f"    .param .u32 as{i},")
    for i in range(6):
        e(f"    .param .u32 bs{i},")
    e("    .param .u32 nd")
    e(")")
    e("{")
    hdr_regs(ints=48, i64=20, f32=8, preds=8)
    e("    ld.param.u32 %r0, [colblocks];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    div.u32 %r2, %r1, %r0;")
    e("    mul.lo.u32 %r3, %r2, %r0;")
    e("    sub.u32 %r3, %r1, %r3;")
    e("    shl.b32 %r3, %r3, 8;")
    e("    mov.u32 %r4, %tid.x;")
    e("    add.u32 %r3, %r3, %r4;")
    e("    ld.param.u32 %r5, [cols];")
    e("    setp.ge.u32 %p0, %r3, %r5;")
    e("    @%p0 ret;")
    e("    mov.u32 %r6, %r2;")
    e("    mov.u32 %r7, 0;")           # cond index
    e("    mov.u32 %r8, 0;")           # x index
    e("    mov.u32 %r9, 0;")           # y index
    for i in range(5, -1, -1):
        e(f"    ld.param.u32 %r10, [od{i}];")
        e("    div.u32 %r11, %r6, %r10;")
        e("    mul.lo.u32 %r12, %r11, %r10;")
        e("    sub.u32 %r12, %r6, %r12;")
        e("    mov.u32 %r6, %r11;")
        e(f"    ld.param.u32 %r13, [cs{i}];")
        e("    mad.lo.u32 %r7, %r12, %r13, %r7;")
        e(f"    ld.param.u32 %r13, [as{i}];")
        e("    mad.lo.u32 %r8, %r12, %r13, %r8;")
        e(f"    ld.param.u32 %r13, [bs{i}];")
        e("    mad.lo.u32 %r9, %r12, %r13, %r9;")
    e("    ld.param.u32 %r13, [oc];")
    e("    mad.lo.u32 %r7, %r3, %r13, %r7;")
    e("    ld.param.u32 %r13, [oa];")
    e("    mad.lo.u32 %r8, %r3, %r13, %r8;")
    e("    ld.param.u32 %r13, [ob];")
    e("    mad.lo.u32 %r9, %r3, %r13, %r9;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [c_ptr];")
    e("    ld.param.u64 %rd2, [a_ptr];")
    e("    ld.param.u64 %rd3, [b_ptr];")
    e("    cvt.u64.u32 %rd4, %r7;")
    e("    add.u64 %rd4, %rd4, %rd1;")
    e("    ld.global.u8 %r14, [%rd4];")
    e("    cvt.u64.u32 %rd5, %r8;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd2;")
    e("    ld.global.f32 %f0, [%rd5];")
    e("    cvt.u64.u32 %rd6, %r9;")
    e("    shl.b64 %rd6, %rd6, 2;")
    e("    add.u64 %rd6, %rd6, %rd3;")
    e("    ld.global.f32 %f1, [%rd6];")
    e("    setp.ne.u32 %p1, %r14, 0;")
    e("    selp.f32 %f2, %f0, %f1, %p1;")
    e("    mul.lo.u32 %r15, %r2, %r5;")
    e("    add.u32 %r15, %r15, %r3;")
    e("    cvt.u64.u32 %rd7, %r15;")
    e("    shl.b64 %rd7, %rd7, 2;")
    e("    add.u64 %rd7, %rd7, %rd0;")
    e("    st.global.f32 [%rd7], %f2;")
    e("    ret;")
    e("}")
    e("")


where_f32()


def reduce_last():
    """ReduceSum/Mean/Min/Max over the last axis. One thread per row."""
    e(".visible .entry reduce_last(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols,")
    e("    .param .u32 mode")             # 0 mean, 1 sum, 2 min, 3 max
    e(")")
    e("{")
    hdr_regs(ints=24, i64=12, f32=20, preds=8)
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r1, %tid.x;")
    e("    add.u32 %r1, %r0, %r1;")
    e("    ld.param.u32 %r2, [rows];")
    e("    setp.ge.u32 %p0, %r1, %r2;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [cols];")
    e("    mul.lo.u32 %r4, %r1, %r3;")       # first element of the row
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    cvt.u64.u32 %rd1, %r4;")
    e("    shl.b64 %rd1, %rd1, 2;")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.param.u32 %r5, [mode];")
    e("    setp.eq.u32 %p1, %r5, 2;")       # min
    e("    setp.eq.u32 %p2, %r5, 3;")       # max
    for q in range(4):
        e(f"    mov.f32 %f{q}, 0f00000000;")
    e("    mov.f32 %f4, 0f7F800000;")       # +inf for min
    e("    mov.f32 %f5, 0fFF800000;")       # -inf for max
    e("    mov.u32 %r6, 0;")
    e("RL4:")
    e("    setp.ge.u32 %p4, %r6, %r3;")
    e("    @%p4 bra RLTAIL;")
    # The row length is not necessarily a multiple of four: stop the vector
    # loop when fewer than four elements remain.
    e("    sub.u32 %r7, %r3, %r6;")
    e("    setp.lt.u32 %p6, %r7, 4;")
    e("    @%p6 bra RLTAIL;")
    for q in range(4):
        e(f"    ld.global.f32 %f{6 + q}, [%rd1+{4 * q}];")
    for q in range(4):
        lane = 6 + q
        e(f"    add.f32 %f{q}, %f{q}, %f{lane};")
        e(f"    min.f32 %f16, %f4, %f{lane};")
        e("    mov.f32 %f4, %f16;")
        e(f"    max.f32 %f17, %f5, %f{lane};")
        e("    mov.f32 %f5, %f17;")
    e("    add.u64 %rd1, %rd1, 16;")
    e("    add.u32 %r6, %r6, 4;")
    e("    bra RL4;")
    e("RLTAIL:")
    e("    setp.ge.u32 %p4, %r6, %r3;")
    e("    @%p4 bra RLDONE;")
    e("    ld.global.f32 %f6, [%rd1];")
    e("    add.f32 %f0, %f0, %f6;")
    e("    min.f32 %f16, %f4, %f6;")
    e("    mov.f32 %f4, %f16;")
    e("    max.f32 %f17, %f5, %f6;")
    e("    mov.f32 %f5, %f17;")
    e("    add.u64 %rd1, %rd1, 4;")
    e("    add.u32 %r6, %r6, 1;")
    e("    bra RLTAIL;")
    e("RLDONE:")
    e("    add.f32 %f0, %f0, %f1;")
    e("    add.f32 %f0, %f0, %f2;")
    e("    add.f32 %f0, %f0, %f3;")
    e("    selp.f32 %f10, %f4, %f0, %p1;")   # min value or sum
    e("    selp.f32 %f11, %f5, %f10, %p2;")  # max value or previous
    e("    setp.eq.u32 %p5, %r5, 0;")        # mean
    e("    cvt.rn.f32.u32 %f12, %r3;")
    e("    div.rn.f32 %f13, %f0, %f12;")
    e("    selp.f32 %f14, %f13, %f11, %p5;")
    e("    ld.param.u64 %rd2, [o_ptr];")
    e("    cvt.u64.u32 %rd3, %r1;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    st.global.f32 [%rd3], %f14;")
    e("    ret;")
    e("}")
    e("")


reduce_last()


def layernorm():
    """LayerNormalization over the last axis. One thread per row: three passes
    (mean, variance, scale+shift) so the row is never staged in registers."""
    e(".visible .entry layernorm(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 g_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols,")
    e("    .param .f32 eps,")
    e("    .param .u32 flags")           # bit0 gamma, bit1 beta
    e(")")
    e("{")
    hdr_regs(ints=24, i64=16, f32=20, preds=8)
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r1, %tid.x;")
    e("    add.u32 %r1, %r0, %r1;")
    e("    ld.param.u32 %r2, [rows];")
    e("    setp.ge.u32 %p0, %r1, %r2;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [cols];")
    e("    mul.lo.u32 %r4, %r1, %r3;")
    e("    cvt.u64.u32 %rd0, %r4;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.param.u64 %rd2, [o_ptr];")
    e("    add.u64 %rd2, %rd2, %rd0;")
    # pass 1: mean
    e("    mov.u32 %r6, 0;")
    e("    mov.f32 %f0, 0f00000000;")
    e("    mov.u64 %rd5, %rd1;")
    e("LNSUM:")
    e("    setp.ge.u32 %p1, %r6, %r3;")
    e("    @%p1 bra LNSUMD;")
    e("    ld.global.f32 %f2, [%rd5];")
    e("    add.f32 %f0, %f0, %f2;")
    e("    add.u64 %rd5, %rd5, 4;")
    e("    add.u32 %r6, %r6, 1;")
    e("    bra LNSUM;")
    e("LNSUMD:")
    e("    cvt.rn.f32.u32 %f4, %r3;")
    e("    div.rn.f32 %f4, %f0, %f4;")
    # pass 2: variance
    e("    mov.u32 %r6, 0;")
    e("    mov.f32 %f1, 0f00000000;")
    e("    mov.u64 %rd5, %rd1;")
    e("LNVAR:")
    e("    setp.ge.u32 %p1, %r6, %r3;")
    e("    @%p1 bra LNVARD;")
    e("    ld.global.f32 %f2, [%rd5];")
    e("    sub.f32 %f3, %f2, %f4;")
    e("    fma.rn.f32 %f1, %f3, %f3, %f1;")
    e("    add.u64 %rd5, %rd5, 4;")
    e("    add.u32 %r6, %r6, 1;")
    e("    bra LNVAR;")
    e("LNVARD:")
    e("    cvt.rn.f32.u32 %f5, %r3;")
    e("    div.rn.f32 %f1, %f1, %f5;")
    e("    ld.param.f32 %f6, [eps];")
    e("    add.f32 %f1, %f1, %f6;")
    e("    sqrt.rn.f32 %f1, %f1;")
    e("    mov.f32 %f5, 0f3F800000;")
    e("    div.rn.f32 %f1, %f5, %f1;")     # inverse std
    # optional scale/shift
    e("    ld.param.u32 %r7, [flags];")
    e("    and.b32 %r8, %r7, 1;")
    e("    setp.ne.u32 %p5, %r8, 0;")
    e("    and.b32 %r9, %r7, 2;")
    e("    setp.ne.u32 %p6, %r9, 0;")
    e("    mov.u64 %rd7, 0;")
    e("    ld.param.u64 %rd7, [g_ptr];")
    e("    mov.u64 %rd8, 0;")
    e("    ld.param.u64 %rd8, [b_ptr];")
    # pass 3: normalise
    e("    mov.u32 %r6, 0;")
    e("    mov.u64 %rd5, %rd1;")
    e("    mov.u64 %rd6, %rd2;")
    e("LNOUT:")
    e("    setp.ge.u32 %p1, %r6, %r3;")
    e("    @%p1 bra LNOUTD;")
    e("    ld.global.f32 %f2, [%rd5];")
    e("    sub.f32 %f2, %f2, %f4;")
    e("    mul.f32 %f2, %f2, %f1;")
    e("    mov.f32 %f6, 0f3F800000;")
    e("    @%p5 ld.global.f32 %f6, [%rd7];")
    e("    @%p5 add.u64 %rd7, %rd7, 4;")
    e("    mul.f32 %f2, %f2, %f6;")
    e("    mov.f32 %f7, 0f00000000;")
    e("    @%p6 ld.global.f32 %f7, [%rd8];")
    e("    @%p6 add.u64 %rd8, %rd8, 4;")
    e("    add.f32 %f2, %f2, %f7;")
    e("    st.global.f32 [%rd6], %f2;")
    e("    add.u64 %rd5, %rd5, 4;")
    e("    add.u64 %rd6, %rd6, 4;")
    e("    add.u32 %r6, %r6, 1;")
    e("    bra LNOUT;")
    e("LNOUTD:")
    e("    ret;")
    e("}")
    e("")


layernorm()


def reduce_axis():
    """ReduceSum/Mean/Min/Max over an axis that is not the last one.

    The tensor is folded to [outer, red, inner] and out[o*inner+i] sums
    in[(o*red+k)*inner+i] over k, so one kernel covers every single-axis
    reduce. The last-axis case keeps using the vectorised reduce_last.
    """
    e(".visible .entry reduce_axis(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 outer,")
    e("    .param .u32 red,")
    e("    .param .u32 inner,")
    e("    .param .u32 mode")             # 0 mean, 1 sum, 2 min, 3 max
    e(")")
    e("{")
    hdr_regs(ints=24, i64=12, f32=20, preds=8)
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r1, %tid.x;")
    e("    add.u32 %r0, %r0, %r1;")
    e("    ld.param.u32 %r2, [outer];")
    e("    ld.param.u32 %r3, [red];")
    e("    ld.param.u32 %r4, [inner];")
    e("    mul.lo.u32 %r1, %r2, %r4;")       # number of outputs
    e("    setp.ge.u32 %p0, %r0, %r1;")
    e("    @%p0 ret;")
    e("    div.u32 %r5, %r0, %r4;")          # outer index
    e("    rem.u32 %r6, %r0, %r4;")          # inner index
    e("    mul.lo.u32 %r7, %r5, %r3;")
    e("    mul.lo.u32 %r7, %r7, %r4;")
    e("    add.u32 %r7, %r7, %r6;")          # first element of the lane
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    cvt.u64.u32 %rd1, %r7;")
    e("    shl.b64 %rd1, %rd1, 2;")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    cvt.u64.u32 %rd2, %r4;")
    e("    shl.b64 %rd2, %rd2, 2;")          # byte step between reductions
    e("    ld.param.u32 %r9, [mode];")
    e("    setp.eq.u32 %p1, %r9, 2;")        # min
    e("    setp.eq.u32 %p2, %r9, 3;")        # max
    for q in range(4):
        e(f"    mov.f32 %f{q}, 0f00000000;")
    e("    mov.f32 %f4, 0f7F800000;")        # +inf for min
    e("    mov.f32 %f5, 0fFF800000;")        # -inf for max
    e("    mov.u32 %r8, 0;")
    e("RA4:")
    e("    sub.u32 %r10, %r3, %r8;")
    e("    setp.lt.u32 %p6, %r10, 4;")       # fewer than four left
    e("    @%p6 bra RATAIL;")
    for q in range(4):
        e(f"    ld.global.f32 %f{6 + q}, [%rd1];")
        e(f"    add.f32 %f{q}, %f{q}, %f{6 + q};")
        e(f"    min.f32 %f16, %f4, %f{6 + q};")
        e("    mov.f32 %f4, %f16;")
        e(f"    max.f32 %f17, %f5, %f{6 + q};")
        e("    mov.f32 %f5, %f17;")
        e("    add.u64 %rd1, %rd1, %rd2;")
    e("    add.u32 %r8, %r8, 4;")
    e("    bra RA4;")
    e("RATAIL:")
    e("    setp.ge.u32 %p4, %r8, %r3;")
    e("    @%p4 bra RADONE;")
    e("    ld.global.f32 %f6, [%rd1];")
    e("    add.f32 %f0, %f0, %f6;")
    e("    min.f32 %f16, %f4, %f6;")
    e("    mov.f32 %f4, %f16;")
    e("    max.f32 %f17, %f5, %f6;")
    e("    mov.f32 %f5, %f17;")
    e("    add.u64 %rd1, %rd1, %rd2;")
    e("    add.u32 %r8, %r8, 1;")
    e("    bra RATAIL;")
    e("RADONE:")
    e("    add.f32 %f0, %f0, %f1;")
    e("    add.f32 %f0, %f0, %f2;")
    e("    add.f32 %f0, %f0, %f3;")
    e("    selp.f32 %f10, %f4, %f0, %p1;")
    e("    selp.f32 %f11, %f5, %f10, %p2;")
    e("    setp.eq.u32 %p5, %r9, 0;")
    e("    cvt.rn.f32.u32 %f12, %r3;")
    e("    div.rn.f32 %f13, %f0, %f12;")
    e("    selp.f32 %f14, %f13, %f11, %p5;")
    e("    ld.param.u64 %rd2, [o_ptr];")
    e("    cvt.u64.u32 %rd3, %r0;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    st.global.f32 [%rd3], %f14;")
    e("    ret;")
    e("}")
    e("")


reduce_axis()




def scopy_kernel(esize, name):
    """Strided N-D copy (up to 6 axes, leading axes padded with 1s).

    The destination is addressed by the same flat iteration order as the
    extents, so one kernel covers Slice, Split, Concat, Pad and Expand: only
    the base pointers and the per-axis strides differ.
    """
    ldty = {1: "u8", 2: "u16", 4: "u32", 8: "u64"}[esize]
    params = ["    .param .u64 d_ptr", "    .param .u64 s_ptr",
              "    .param .u32 total"]
    params += [f"    .param .u32 ds{i}" for i in range(6)]
    params += [f"    .param .u32 ss{i}" for i in range(6)]
    params += [f"    .param .u32 ex{i}" for i in range(6)]
    e(f".visible .entry {name}(")
    for i, p in enumerate(params):
        e(p + ("," if i + 1 < len(params) else ""))
    e(")")
    e("{")
    hdr_regs(ints=48, i64=12, f32=2, preds=4)
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r1, %tid.x;")
    e("    add.u32 %r1, %r0, %r1;")
    e("    ld.param.u32 %r2, [total];")
    e("    setp.ge.u32 %p0, %r1, %r2;")
    e("    @%p0 ret;")
    e("    mov.u32 %r3, %r1;")            # remaining flat index
    e("    mov.u32 %r4, 0;")              # dst element offset
    e("    mov.u32 %r5, 0;")              # src element offset
    for i in range(5, -1, -1):
        e(f"    ld.param.u32 %r6, [ex{i}];")
        e("    div.u32 %r7, %r3, %r6;")
        e("    mul.lo.u32 %r8, %r7, %r6;")
        e("    sub.u32 %r9, %r3, %r8;")   # index along axis i
        e("    mov.u32 %r3, %r7;")
        e(f"    ld.param.u32 %r10, [ds{i}];")
        e("    mad.lo.u32 %r4, %r9, %r10, %r4;")
        e(f"    ld.param.u32 %r10, [ss{i}];")
        e("    mad.lo.u32 %r5, %r9, %r10, %r5;")
    e("    ld.param.u64 %rd0, [d_ptr];")
    e("    ld.param.u64 %rd1, [s_ptr];")
    if esize == 8:
        e("    cvt.u64.u32 %rd2, %r5;")
        e("    shl.b64 %rd2, %rd2, 3;")
        e("    add.u64 %rd2, %rd2, %rd1;")
        e("    ld.global.u64 %rd3, [%rd2];")
        e("    cvt.u64.u32 %rd4, %r4;")
        e("    shl.b64 %rd4, %rd4, 3;")
        e("    add.u64 %rd4, %rd4, %rd0;")
        e("    st.global.u64 [%rd4], %rd3;")
    else:
        shift = {1: 0, 2: 1, 4: 2}[esize]
        e("    cvt.u64.u32 %rd2, %r5;")
        if shift:
            e(f"    shl.b64 %rd2, %rd2, {shift};")
        e("    add.u64 %rd2, %rd2, %rd1;")
        e(f"    ld.global.{ldty} %r11, [%rd2];")
        e("    cvt.u64.u32 %rd4, %r4;")
        if shift:
            e(f"    shl.b64 %rd4, %rd4, {shift};")
        e("    add.u64 %rd4, %rd4, %rd0;")
        e(f"    st.global.{ldty} [%rd4], %r11;")
    e("    ret;")
    e("}")
    e("")


scopy_kernel(1, "scopy_1")
scopy_kernel(2, "scopy_2")
scopy_kernel(4, "scopy_4")
scopy_kernel(8, "scopy_8")


def unary_f32(kernel, body, out_dtype="f32", nf=6):
    e(f".visible .entry {kernel}(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 n,")
    e("    .param .f32 alpha")
    e(")")
    e("{")
    hdr_regs(ints=16, i64=8, f32=nf, preds=4)
    e("    ld.param.u32 %r0, [n];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    cvt.u64.u32 %rd2, %r1;")
    e("    shl.b64 %rd3, %rd2, 2;")
    e("    add.u64 %rd3, %rd3, %rd1;")
    e("    ld.global.f32 %f0, [%rd3];")
    for line in body:
        e("    " + line)
    if out_dtype == "f32":
        e("    shl.b64 %rd4, %rd2, 2;")
        e("    add.u64 %rd4, %rd4, %rd0;")
        e("    st.global.f32 [%rd4], %f0;")
    else:
        e("    add.u64 %rd4, %rd2, %rd0;")
        e("    st.global.u8 [%rd4], %r3;")
    e("    ret;")
    e("}")
    e("")


unary_f32("u_sqrt", ["sqrt.rn.f32 %f0, %f0;"])
unary_f32("u_recip", ["mov.f32 %f1, 0f3F800000;", "div.rn.f32 %f0, %f1, %f0;"])
unary_f32("u_sigmoid", [
    "neg.f32 %f0, %f0;",
    "mul.f32 %f0, %f0, 0f3FB8AA3B;",     # log2(e)
    "ex2.approx.f32 %f0, %f0;",
    "add.f32 %f0, %f0, 0f3F800000;",
    "mov.f32 %f1, 0f3F800000;",
    "div.rn.f32 %f0, %f1, %f0;",
])
unary_f32("u_isnan", [
    "setp.neu.f32 %p1, %f0, %f0;",
    "selp.u32 %r3, 1, 0, %p1;",
], out_dtype="u8")

# tanh via 2*sigmoid(2x)-1: no overflow, unlike (e^2x-1)/(e^2x+1).
unary_f32("u_tanh", [
    "mul.f32 %f0, %f0, 0f40000000;",
    "neg.f32 %f0, %f0;",
    "mul.f32 %f0, %f0, 0f3FB8AA3B;",
    "ex2.approx.f32 %f0, %f0;",
    "add.f32 %f0, %f0, 0f3F800000;",
    "mov.f32 %f1, 0f40000000;",
    "div.rn.f32 %f0, %f1, %f0;",
    "sub.f32 %f0, %f0, 0f3F800000;",
])
unary_f32("u_exp", [
    "mul.f32 %f0, %f0, 0f3FB8AA3B;",
    "ex2.approx.f32 %f0, %f0;",
])
unary_f32("u_neg", ["neg.f32 %f0, %f0;"])
unary_f32("u_ceil", ["cvt.rpi.f32.f32 %f0, %f0;"])
unary_f32("u_relu", ["max.f32 %f0, %f0, 0f00000000;"])
unary_f32("u_leaky", [
    "ld.param.f32 %f1, [alpha];",
    "setp.lt.f32 %p1, %f0, 0f00000000;",
    "mul.f32 %f1, %f0, %f1;",
    "selp.f32 %f0, %f1, %f0, %p1;",
])
# erf via Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7), which is what every
# GELU decomposition in the ONNX graphs needs. Six f32 registers are enough:
# %f0 x, %f1 t, %f2 poly, %f3 exp, %f4 sign, %f5 |x|.
unary_f32("u_erf", [
    "mov.f32 %f4, 0f3F800000;",
    "setp.lt.f32 %p1, %f0, 0f00000000;",
    "@%p1 neg.f32 %f4, %f4;",
    "abs.f32 %f5, %f0;",
    "mul.f32 %f1, %f5, 0f3EA7BA05;",       # p
    "add.f32 %f1, %f1, 0f3F800000;",
    "mov.f32 %f2, 0f3F800000;",
    "div.rn.f32 %f1, %f2, %f1;",           # t = 1/(1+p|x|)
    "mov.f32 %f2, 0f3F87DC22;",            # a5
    "fma.rn.f32 %f2, %f2, %f1, 0fBFBA00E3;",  # + a4
    "fma.rn.f32 %f2, %f2, %f1, 0f3FB5F0E3;",  # + a3
    "fma.rn.f32 %f2, %f2, %f1, 0fBE91A98E;",  # + a2
    "fma.rn.f32 %f2, %f2, %f1, 0f3E827906;",  # + a1
    "mul.f32 %f2, %f2, %f1;",
    "mul.f32 %f3, %f5, %f5;",
    "neg.f32 %f3, %f3;",
    "mul.f32 %f3, %f3, 0f3FB8AA3B;",       # log2(e)
    "ex2.approx.f32 %f3, %f3;",
    "mul.f32 %f2, %f2, %f3;",
    "mov.f32 %f3, 0f3F800000;",
    "sub.f32 %f2, %f3, %f2;",
    "mul.f32 %f0, %f2, %f4;",
])


def cast_kernel(kernel, load, store, conv=None, sb=4, db=4):
    e(f".visible .entry {kernel}(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 n")
    e(")")
    e("{")
    hdr_regs(ints=16, i64=12, f32=6, preds=4)
    e("    ld.param.u32 %r0, [n];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    cvt.u64.u32 %rd2, %r1;")
    e(f"    mul.wide.u32 %rd3, %r1, {sb};")
    e("    add.u64 %rd3, %rd3, %rd1;")
    e(f"    mul.wide.u32 %rd4, %r1, {db};")
    e("    add.u64 %rd4, %rd4, %rd0;")
    e(f"    {load}")
    for line in (conv or []):
        e("    " + line)
    e(f"    {store}")
    e("    ret;")
    e("}")
    e("")


# to float
cast_kernel("cast_i32_f32", "ld.global.s32 %r3, [%rd3];", "st.global.f32 [%rd4], %f0;",
            ["cvt.rn.f32.s32 %f0, %r3;"], sb=4, db=4)
cast_kernel("cast_u8_f32", "ld.global.u8 %r3, [%rd3];", "st.global.f32 [%rd4], %f0;",
            ["cvt.rn.f32.u32 %f0, %r3;"], sb=1, db=4)
cast_kernel("cast_i8_f32", "ld.global.s8 %r3, [%rd3];", "st.global.f32 [%rd4], %f0;",
            ["cvt.rn.f32.s32 %f0, %r3;"], sb=1, db=4)
cast_kernel("cast_bool_f32", "ld.global.u8 %r3, [%rd3];",
            "st.global.f32 [%rd4], %f0;",
            ["setp.ne.u32 %p1, %r3, 0;",
             "selp.f32 %f0, 0f3F800000, 0f00000000, %p1;"], sb=1, db=4)
cast_kernel("cast_i64_f32", "ld.global.s64 %rd5, [%rd3];",
            "st.global.f32 [%rd4], %f0;",
            ["cvt.rn.f32.s64 %f0, %rd5;"], sb=8, db=4)
# from float
cast_kernel("cast_f32_i32", "ld.global.f32 %f0, [%rd3];",
            "st.global.s32 [%rd4], %r3;", ["cvt.rzi.s32.f32 %r3, %f0;"], sb=4, db=4)
cast_kernel("cast_f32_u8", "ld.global.f32 %f0, [%rd3];",
            "st.global.u8 [%rd4], %r3;",
            ["cvt.rzi.s32.f32 %r3, %f0;", "cvt.u8.u32 %r3, %r3;"], sb=4, db=1)
cast_kernel("cast_f32_i8", "ld.global.f32 %f0, [%rd3];",
            "st.global.u8 [%rd4], %r3;",
            ["cvt.rzi.s32.f32 %r3, %f0;", "cvt.u8.u32 %r3, %r3;"], sb=4, db=1)
cast_kernel("cast_f32_bool", "ld.global.f32 %f0, [%rd3];",
            "st.global.u8 [%rd4], %r3;",
            ["setp.neu.f32 %p1, %f0, 0f00000000;", "selp.u32 %r3, 1, 0, %p1;"], sb=4, db=1)
cast_kernel("cast_f32_i64", "ld.global.f32 %f0, [%rd3];",
            "st.global.s64 [%rd4], %rd6;", ["cvt.rzi.s64.f32 %rd6, %f0;"], sb=4, db=8)
cast_kernel("cast_u8_i32", "ld.global.u8 %r3, [%rd3];",
            "st.global.s32 [%rd4], %r3;", sb=1, db=4)
cast_kernel("cast_i32_u8", "ld.global.s32 %r3, [%rd3];",
            "st.global.u8 [%rd4], %r3;", ["cvt.u8.u32 %r3, %r3;"], sb=4, db=1)
cast_kernel("cast_i32_bool", "ld.global.s32 %r3, [%rd3];",
            "st.global.u8 [%rd4], %r3;",
            ["setp.ne.u32 %p1, %r3, 0;", "selp.u32 %r3, 1, 0, %p1;"], sb=4, db=1)
cast_kernel("cast_u8_bool", "ld.global.u8 %r3, [%rd3];",
            "st.global.u8 [%rd4], %r3;",
            ["setp.ne.u32 %p1, %r3, 0;", "selp.u32 %r3, 1, 0, %p1;"], sb=1, db=1)


def dynquant():
    # dq_scan: one block, 256 threads, min/max reduction in shared memory.
    e(".visible .entry dq_scan(")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 mn_ptr,")
    e("    .param .u64 mx_ptr,")
    e("    .param .u32 n")
    e(")")
    e("{")
    e("    .reg .b32 %r<24>;")
    e("    .reg .b64 %rd<8>;")
    e("    .reg .f32 %f<8>;")
    e("    .reg .pred %p<4>;")
    e("    .shared .align 4 .f32 smn[256];")
    e("    .shared .align 4 .f32 smx[256];")
    e("    ld.param.u32 %r0, [n];")
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    mov.u32 %r1, %tid.x;")
    e("    mov.f32 %f0, 0f7F800000;")
    e("    neg.f32 %f1, %f0;")
    e("    mov.u32 %r2, %r1;")
    e("DQLOOP:")
    e("    setp.ge.u32 %p0, %r2, %r0;")
    e("    @%p0 bra DQDONE;")
    e("    cvt.u64.u32 %rd1, %r2;")
    e("    shl.b64 %rd1, %rd1, 2;")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.global.f32 %f2, [%rd1];")
    e("    min.f32 %f0, %f0, %f2;")
    e("    max.f32 %f1, %f1, %f2;")
    e("    add.u32 %r2, %r2, 256;")
    e("    bra DQLOOP;")
    e("DQDONE:")
    e("    shl.b32 %r3, %r1, 2;")
    e("    mov.u32 %r4, smn;")
    e("    add.u32 %r5, %r4, %r3;")
    e("    st.shared.f32 [%r5], %f0;")
    e("    mov.u32 %r4, smx;")
    e("    add.u32 %r6, %r4, %r3;")
    e("    st.shared.f32 [%r6], %f1;")
    e("    bar.sync 0;")
    stride = 128
    while stride >= 1:
        e(f"    setp.lt.u32 %p1, %r1, {stride};")
        e(f"    @!%p1 bra DQS{stride};")
        e(f"    shl.b32 %r7, {stride}, 2;")
        e("    add.u32 %r7, %r7, %r3;")
        e("    mov.u32 %r4, smn;")
        e("    add.u32 %r5, %r4, %r3;")
        e("    add.u32 %r6, %r4, %r7;")
        e("    ld.shared.f32 %f3, [%r5];")
        e("    ld.shared.f32 %f4, [%r6];")
        e("    min.f32 %f3, %f3, %f4;")
        e("    st.shared.f32 [%r5], %f3;")
        e("    mov.u32 %r4, smx;")
        e("    add.u32 %r8, %r4, %r3;")
        e("    add.u32 %r9, %r4, %r7;")
        e("    ld.shared.f32 %f3, [%r8];")
        e("    ld.shared.f32 %f4, [%r9];")
        e("    max.f32 %f3, %f3, %f4;")
        e("    st.shared.f32 [%r8], %f3;")
        e(f"DQS{stride}:")
        e("    bar.sync 0;")
        stride //= 2
    e("    setp.ne.u32 %p2, %r1, 0;")
    e("    @%p2 ret;")
    e("    mov.u32 %r4, smn;")
    e("    ld.shared.f32 %f0, [%r4];")
    e("    ld.param.u64 %rd4, [mn_ptr];")
    e("    st.global.f32 [%rd4], %f0;")
    e("    mov.u32 %r4, smx;")
    e("    ld.shared.f32 %f1, [%r4];")
    e("    ld.param.u64 %rd5, [mx_ptr];")
    e("    st.global.f32 [%rd5], %f1;")
    e("    ret;")
    e("}")
    e("")

    # dq_finish: one thread computes scale/zp exactly like the CPU path.
    e(".visible .entry dq_finish(")
    e("    .param .u64 mn_ptr,")
    e("    .param .u64 mx_ptr,")
    e("    .param .u64 scale_ptr,")
    e("    .param .u64 zp_ptr")
    e(")")
    e("{")
    e("    .reg .b32 %r<8>;")
    e("    .reg .b64 %rd<8>;")
    e("    .reg .f32 %f<12>;")
    e("    .reg .pred %p<4>;")
    e("    ld.param.u64 %rd0, [mn_ptr];")
    e("    ld.param.u64 %rd1, [mx_ptr];")
    e("    ld.global.f32 %f0, [%rd0];")
    e("    ld.global.f32 %f1, [%rd1];")
    e("    setp.gt.f32 %p0, %f0, 0f00000000;")
    e("    @%p0 mov.f32 %f0, 0f00000000;")
    e("    setp.lt.f32 %p1, %f1, 0f00000000;")
    e("    @%p1 mov.f32 %f1, 0f00000000;")
    e("    sub.f32 %f2, %f1, %f0;")
    e("    mov.f32 %f3, 0f437F0000;")
    e("    div.rn.f32 %f2, %f2, %f3;")
    e("    neg.f32 %f4, %f0;")
    e("    div.rn.f32 %f4, %f4, %f2;")
    e("    cvt.rni.f32.f32 %f4, %f4;")
    e("    setp.lt.f32 %p0, %f4, 0f00000000;")
    e("    @%p0 mov.f32 %f4, 0f00000000;")
    e("    setp.gt.f32 %p0, %f4, 0f437F0000;")
    e("    @%p0 mov.f32 %f4, 0f437F0000;")
    e("    setp.le.f32 %p0, %f2, 0f00000000;")
    e("    @%p0 mov.f32 %f2, 0f3F800000;")
    e("    ld.param.u64 %rd2, [scale_ptr];")
    e("    st.global.f32 [%rd2], %f2;")
    e("    cvt.rzi.u32.f32 %r0, %f4;")
    e("    ld.param.u64 %rd3, [zp_ptr];")
    e("    st.global.u8 [%rd3], %r0;")
    e("    ret;")
    e("}")
    e("")

    # dq_quant: y = clamp(rint(x/scale) + zp, 0, 255)
    e(".visible .entry dq_quant(")
    e("    .param .u64 y_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 scale_ptr,")
    e("    .param .u64 zp_ptr,")
    e("    .param .u32 n")
    e(")")
    e("{")
    e("    .reg .b32 %r<16>;")
    e("    .reg .b64 %rd<8>;")
    e("    .reg .f32 %f<8>;")
    e("    .reg .pred %p<8>;")
    e("    ld.param.u32 %r0, [n];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u64 %rd0, [y_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [scale_ptr];")
    e("    ld.param.u64 %rd3, [zp_ptr];")
    e("    ld.global.f32 %f0, [%rd2];")
    e("    ld.global.u8 %r3, [%rd3];")
    e("    cvt.u64.u32 %rd4, %r1;")
    e("    shl.b64 %rd5, %rd4, 2;")
    e("    add.u64 %rd5, %rd5, %rd1;")
    e("    ld.global.f32 %f1, [%rd5];")
    e("    div.rn.f32 %f1, %f1, %f0;")
    e("    cvt.rni.s32.f32 %r4, %f1;")
    e("    add.s32 %r4, %r4, %r3;")
    e("    setp.lt.s32 %p1, %r4, 0;")
    e("    @%p1 mov.s32 %r4, 0;")
    e("    setp.gt.s32 %p1, %r4, 255;")
    e("    @%p1 mov.s32 %r4, 255;")
    e("    add.u64 %rd6, %rd4, %rd0;")
    e("    st.global.u8 [%rd6], %r4;")
    e("    ret;")
    e("}")
    e("")


dynquant()


def transpose(width):
    nm = f"tr_{width}"
    ld = {1: "ld.global.u8", 2: "ld.global.u16", 4: "ld.global.u32",
          8: "ld.global.u64"}[width]
    st = {1: "st.global.u8", 2: "st.global.u16", 4: "st.global.u32",
          8: "st.global.u64"}[width]
    reg = {1: "%r20", 2: "%r20", 4: "%r20", 8: "%rd10"}[width]
    e(f".visible .entry {nm}(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols,")
    e("    .param .u32 colblocks,")
    e("    .param .u32 slast,")
    for i in range(6):
        e(f"    .param .u32 od{i},")
    for i in range(6):
        e(f"    .param .u32 ss{i},")
    e("    .param .u32 nd")
    e(")")
    e("{")
    hdr_regs(ints=32, i64=16, f32=2, preds=4)
    e("    ld.param.u32 %r0, [colblocks];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    div.u32 %r2, %r1, %r0;")
    e("    mul.lo.u32 %r3, %r2, %r0;")
    e("    sub.u32 %r3, %r1, %r3;")
    e("    shl.b32 %r3, %r3, 8;")
    e("    mov.u32 %r4, %tid.x;")
    e("    add.u32 %r3, %r3, %r4;")
    e("    ld.param.u32 %r5, [cols];")
    e("    setp.ge.u32 %p0, %r3, %r5;")
    e("    @%p0 ret;")
    e("    mov.u32 %r6, %r2;")
    e("    mov.u32 %r7, 0;")
    for i in range(5, -1, -1):
        e(f"    ld.param.u32 %r10, [od{i}];")
        e("    div.u32 %r11, %r6, %r10;")
        e("    mul.lo.u32 %r12, %r11, %r10;")
        e("    sub.u32 %r12, %r6, %r12;")
        e("    mov.u32 %r6, %r11;")
        e(f"    ld.param.u32 %r13, [ss{i}];")
        e("    mad.lo.u32 %r7, %r12, %r13, %r7;")
    e("    ld.param.u32 %r13, [slast];")
    e("    mad.lo.u32 %r7, %r3, %r13, %r7;")   # source element index
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    cvt.u64.u32 %rd2, %r7;")
    e(f"    mul.lo.u64 %rd2, %rd2, {width};")
    e("    add.u64 %rd2, %rd2, %rd1;")
    e("    mul.lo.u32 %r14, %r2, %r5;")
    e("    add.u32 %r14, %r14, %r3;")
    e("    cvt.u64.u32 %rd3, %r14;")
    e(f"    mul.lo.u64 %rd3, %rd3, {width};")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e(f"    {ld} {reg}, [%rd2];")
    e(f"    {st} [%rd3], {reg};")
    e("    ret;")
    e("}")
    e("")


for w in (1, 2, 4, 8):
    transpose(w)


def gather():
    """Gather along one axis with 1-D (or scalar) int32/int64 indices.

    One thread copies one output element. The source offset is rebuilt from
    (outer, k, inner), so the same kernel covers embedding lookups, shape
    picks and the rotary-embedding slice pattern.
    """
    e(".visible .entry gather(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 idx_ptr,")
    e("    .param .u32 outer,")
    e("    .param .u32 axis_dim,")
    e("    .param .u32 inner,")
    e("    .param .u32 K,")
    e("    .param .u32 total,")
    e("    .param .u32 esize,")
    e("    .param .u32 i64")
    e(")")
    e("{")
    hdr_regs(ints=32, i64=16, f32=2, preds=8)
    e("    mov.u32 %r0, %ctaid.x;")
    e("    mov.u32 %r1, %tid.x;")
    e("    mad.lo.u32 %r2, %r0, 256, %r1;")
    e("    ld.param.u32 %r3, [total];")
    e("    setp.ge.u32 %p0, %r2, %r3;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r4, [inner];")
    e("    div.u32 %r5, %r2, %r4;")
    e("    mul.lo.u32 %r6, %r5, %r4;")
    e("    sub.u32 %r6, %r2, %r6;")          # inner index
    e("    ld.param.u32 %r7, [K];")
    e("    div.u32 %r8, %r5, %r7;")
    e("    mul.lo.u32 %r9, %r8, %r7;")
    e("    sub.u32 %r9, %r5, %r9;")          # k
    e("    ld.param.u64 %rd1, [idx_ptr];")
    e("    cvt.u64.u32 %rd2, %r9;")
    e("    ld.param.u32 %r10, [i64];")
    e("    setp.ne.u32 %p1, %r10, 0;")
    e("    @%p1 mul.lo.u64 %rd3, %rd2, 8;")
    e("    @!%p1 mul.lo.u64 %rd3, %rd2, 4;")
    e("    add.u64 %rd3, %rd3, %rd1;")
    e("    @%p1 ld.global.s64 %rd4, [%rd3];")
    e("    @!%p1 ld.global.s32 %r11, [%rd3];")
    e("    @!%p1 cvt.s64.s32 %rd4, %r11;")
    e("    ld.param.u32 %r12, [axis_dim];")
    e("    cvt.u64.u32 %rd5, %r12;")
    e("    setp.lt.s64 %p2, %rd4, 0;")
    e("    @%p2 add.u64 %rd4, %rd4, %rd5;")   # negative index wraps
    e("    cvt.u64.u32 %rd6, %r8;")
    e("    mul.lo.u64 %rd6, %rd6, %rd5;")
    e("    add.u64 %rd6, %rd6, %rd4;")
    e("    cvt.u64.u32 %rd7, %r4;")
    e("    mul.lo.u64 %rd6, %rd6, %rd7;")
    e("    cvt.u64.u32 %rd8, %r6;")
    e("    add.u64 %rd6, %rd6, %rd8;")
    e("    ld.param.u32 %r13, [esize];")
    e("    cvt.u64.u32 %rd9, %r13;")
    e("    mul.lo.u64 %rd6, %rd6, %rd9;")
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    add.u64 %rd6, %rd6, %rd0;")        # source byte address
    e("    ld.param.u64 %rd10, [o_ptr];")
    e("    cvt.u64.u32 %rd11, %r2;")
    e("    mul.lo.u64 %rd11, %rd11, %rd9;")
    e("    add.u64 %rd11, %rd11, %rd10;")    # dest byte address
    e("    setp.eq.u32 %p3, %r13, 4;")
    e("    @%p3 ld.global.u32 %r14, [%rd6];")
    e("    @%p3 st.global.u32 [%rd11], %r14;")
    e("    setp.eq.u32 %p4, %r13, 8;")
    e("    @%p4 ld.global.u64 %rd12, [%rd6];")
    e("    @%p4 st.global.u64 [%rd11], %rd12;")
    e("    or.pred %p5, %p3, %p4;")
    e("    @%p5 bra GDONE;")
    e("    mov.u32 %r15, 0;")
    e("GLOOP:")
    e("    setp.ge.u32 %p6, %r15, %r13;")
    e("    @%p6 bra GDONE;")
    e("    cvt.u64.u32 %rd13, %r15;")
    e("    add.u64 %rd14, %rd6, %rd13;")
    e("    add.u64 %rd15, %rd11, %rd13;")
    e("    ld.global.u8 %r16, [%rd14];")
    e("    st.global.u8 [%rd15], %r16;")
    e("    add.u32 %r15, %r15, 1;")
    e("    bra GLOOP;")
    e("GDONE:")
    e("    ret;")
    e("}")
    e("")


gather()


def conv1d():
    e(".visible .entry conv1d(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 w_ptr,")
    e("    .param .u64 bias_ptr,")
    e("    .param .u32 N,")
    e("    .param .u32 C,")
    e("    .param .u32 L,")
    e("    .param .u32 M,")
    e("    .param .u32 Lout,")
    e("    .param .u32 K,")
    e("    .param .u32 Cg,")
    e("    .param .u32 group,")
    e("    .param .u32 stride,")
    e("    .param .u32 dil,")
    e("    .param .u32 pad,")
    e("    .param .u32 has_bias,")
    e("    .param .u32 total")
    e(")")
    e("{")
    e("    .reg .b32 %r<40>;")
    e("    .reg .b64 %rd<16>;")
    e("    .reg .f32 %f<8>;")
    e("    .reg .pred %p<8>;")
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [Lout];")
    e("    ld.param.u32 %r4, [M];")
    e("    mul.lo.u32 %r5, %r3, %r4;")          # per batch plane
    e("    div.u32 %r6, %r1, %r5;")             # nn
    e("    mul.lo.u32 %r7, %r6, %r5;")
    e("    sub.u32 %r7, %r1, %r7;")             # rem in plane
    e("    div.u32 %r8, %r7, %r3;")             # m
    e("    mul.lo.u32 %r9, %r8, %r3;")
    e("    sub.u32 %r9, %r7, %r9;")             # l
    # group = m / (M/group)
    e("    ld.param.u32 %r10, [group];")
    e("    ld.param.u32 %r11, [M];")
    e("    div.u32 %r12, %r11, %r10;")          # mg
    e("    div.u32 %r13, %r8, %r12;")           # g
    e("    ld.param.u32 %r14, [Cg];")
    e("    ld.param.u32 %r15, [C];")
    e("    ld.param.u32 %r16, [L];")
    e("    ld.param.u32 %r17, [K];")
    e("    ld.param.u32 %r18, [stride];")
    e("    ld.param.u32 %r19, [dil];")
    e("    ld.param.u32 %r20, [pad];")
    e("    mul.lo.u32 %r21, %r9, %r18;")
    e("    sub.u32 %r21, %r21, %r20;")         # l*stride - pad
    e("    mov.f32 %f0, 0f00000000;")
    e("    ld.param.u32 %r22, [has_bias];")
    e("    setp.ne.u32 %p1, %r22, 0;")
    e("    @!%p1 bra CONVNB;")
    e("    ld.param.u64 %rd6, [bias_ptr];")
    e("    cvt.u64.u32 %rd7, %r8;")
    e("    shl.b64 %rd7, %rd7, 2;")
    e("    add.u64 %rd6, %rd6, %rd7;")
    e("    ld.global.f32 %f0, [%rd6];")
    e("CONVNB:")
    e("    mov.u32 %r23, 0;")                  # c
    e("CONVC:")
    e("    setp.ge.u32 %p2, %r23, %r14;")
    e("    @%p2 bra CONVDONE;")
    e("    mov.u32 %r24, 0;")                  # k
    e("CONVK:")
    e("    setp.ge.u32 %p3, %r24, %r17;")
    e("    @%p3 bra CONVKN;")
    e("    mul.lo.u32 %r25, %r24, %r19;")
    e("    add.u32 %r25, %r25, %r21;")         # pos
    e("    setp.lt.s32 %p4, %r25, 0;")
    e("    @%p4 bra CONVS;")
    e("    setp.ge.u32 %p4, %r25, %r16;")
    e("    @%p4 bra CONVS;")
    # a index = ((nn*C + g*Cg + c)*L + pos)
    e("    mul.lo.u32 %r26, %r6, %r15;")
    e("    mad.lo.u32 %r27, %r13, %r14, %r23;")
    e("    add.u32 %r26, %r26, %r27;")
    e("    mul.lo.u32 %r26, %r26, %r16;")
    e("    add.u32 %r26, %r26, %r25;")
    # w index = (m*Cg + c)*K + k
    e("    mad.lo.u32 %r28, %r8, %r14, %r23;")
    e("    mul.lo.u32 %r28, %r28, %r17;")
    e("    add.u32 %r28, %r28, %r24;")
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    cvt.u64.u32 %rd1, %r26;")
    e("    shl.b64 %rd1, %rd1, 2;")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.global.f32 %f1, [%rd1];")
    e("    ld.param.u64 %rd2, [w_ptr];")
    e("    cvt.u64.u32 %rd3, %r28;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    ld.global.f32 %f2, [%rd3];")
    e("    fma.rn.f32 %f0, %f1, %f2, %f0;")
    e("CONVS:")
    e("    add.u32 %r24, %r24, 1;")
    e("    bra CONVK;")
    e("CONVKN:")
    e("    add.u32 %r23, %r23, 1;")
    e("    bra CONVC;")
    e("CONVDONE:")
    e("    ld.param.u64 %rd4, [o_ptr];")
    e("    cvt.u64.u32 %rd5, %r1;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd4;")
    e("    st.global.f32 [%rd5], %f0;")
    e("    ret;")
    e("}")
    e("")


conv1d()


# ConvTranspose1d, output-centric: one thread per output element. The gather
# form touches only the K/stride taps that land on the upsampled grid, so the
# wasted scatter work of the CPU loop (K taps per input) disappears.
def convt1d():
    e(".visible .entry convt1d(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 w_ptr,")
    e("    .param .u64 bias_ptr,")
    e("    .param .u32 N,")
    e("    .param .u32 Cin,")
    e("    .param .u32 L,")
    e("    .param .u32 Cg,")
    e("    .param .u32 mg,")
    e("    .param .u32 M,")
    e("    .param .u32 Lout,")
    e("    .param .u32 K,")
    e("    .param .u32 group,")
    e("    .param .u32 stride,")
    e("    .param .u32 dil,")
    e("    .param .u32 pad,")
    e("    .param .u32 has_bias,")
    e("    .param .u32 total")
    e(")")
    e("{")
    e("    .reg .b32 %r<48>;")
    e("    .reg .b64 %rd<20>;")
    e("    .reg .f32 %f<8>;")
    e("    .reg .pred %p<8>;")
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    # idx -> n, m, l over [N, M, Lout]
    e("    ld.param.u32 %r3, [Lout];")
    e("    ld.param.u32 %r4, [M];")
    e("    mul.lo.u32 %r5, %r3, %r4;")
    e("    div.u32 %r6, %r1, %r5;")         # n
    e("    mul.lo.u32 %r7, %r6, %r5;")
    e("    sub.u32 %r7, %r1, %r7;")
    e("    div.u32 %r8, %r7, %r3;")         # m
    e("    mul.lo.u32 %r9, %r8, %r3;")
    e("    sub.u32 %r9, %r7, %r9;")         # l
    e("    ld.param.u32 %r10, [mg];")
    e("    div.u32 %r11, %r8, %r10;")       # g = m / mg
    e("    mul.lo.u32 %r12, %r11, %r10;")
    e("    sub.u32 %r12, %r8, %r12;")       # co = m - g*mg
    e("    ld.param.u32 %r13, [Cg];")
    e("    ld.param.u32 %r14, [Cin];")
    e("    ld.param.u32 %r15, [L];")
    e("    ld.param.u32 %r16, [K];")
    e("    ld.param.u32 %r17, [stride];")
    e("    ld.param.u32 %r18, [dil];")
    e("    ld.param.u32 %r19, [pad];")
    e("    mov.f32 %f0, 0f00000000;")
    e("    ld.param.u32 %r20, [has_bias];")
    e("    setp.ne.u32 %p1, %r20, 0;")
    e("    @!%p1 bra CTNB;")
    e("    ld.param.u64 %rd6, [bias_ptr];")
    e("    cvt.u64.u32 %rd7, %r8;")
    e("    shl.b64 %rd7, %rd7, 2;")
    e("    add.u64 %rd6, %rd6, %rd7;")
    e("    ld.global.f32 %f0, [%rd6];")
    e("CTNB:")
    # Per-ci byte steps: input L*4, weight mg*K*4.
    e("    shl.b32 %r21, %r15, 2;")
    e("    cvt.u64.u32 %rd8, %r21;")         # a step in bytes
    e("    mul.lo.u32 %r22, %r10, %r16;")
    e("    shl.b32 %r22, %r22, 2;")
    e("    cvt.u64.u32 %rd9, %r22;")         # w step in bytes
    e("    mov.u32 %r23, 0;")                # k
    e("CTK:")
    e("    setp.ge.u32 %p2, %r23, %r16;")
    e("    @%p2 bra CTDONE;")
    e("    mul.lo.u32 %r24, %r23, %r18;")
    e("    sub.u32 %r24, %r9, %r24;")
    e("    add.u32 %r24, %r24, %r19;")       # pos = l + pad - k*dil
    e("    setp.lt.s32 %p3, %r24, 0;")
    e("    @%p3 bra CTSKIP;")
    e("    rem.s32 %r25, %r24, %r17;")
    e("    setp.ne.s32 %p3, %r25, 0;")
    e("    @%p3 bra CTSKIP;")
    e("    div.u32 %r25, %r24, %r17;")       # li
    e("    setp.ge.u32 %p3, %r25, %r15;")
    e("    @%p3 bra CTSKIP;")
    # a base index = (n*Cin + g*Cg)*L + li
    e("    mul.lo.u32 %r26, %r11, %r13;")
    e("    mad.lo.u32 %r26, %r6, %r14, %r26;")
    e("    mul.lo.u32 %r26, %r26, %r15;")
    e("    add.u32 %r26, %r26, %r25;")
    # w base index = (g*Cg*mg + co)*K + k
    e("    mul.lo.u32 %r27, %r11, %r13;")
    e("    mul.lo.u32 %r27, %r27, %r10;")
    e("    add.u32 %r27, %r27, %r12;")
    e("    mul.lo.u32 %r27, %r27, %r16;")
    e("    add.u32 %r27, %r27, %r23;")
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    cvt.u64.u32 %rd1, %r26;")
    e("    shl.b64 %rd1, %rd1, 2;")
    e("    add.u64 %rd0, %rd0, %rd1;")
    e("    ld.param.u64 %rd2, [w_ptr];")
    e("    cvt.u64.u32 %rd3, %r27;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd2, %rd2, %rd3;")
    e("    mov.u32 %r28, 0;")                # ci
    e("CTCI:")
    e("    setp.ge.u32 %p4, %r28, %r13;")
    e("    @%p4 bra CTCIDONE;")
    e("    ld.global.f32 %f1, [%rd0];")
    e("    ld.global.f32 %f2, [%rd2];")
    e("    fma.rn.f32 %f0, %f1, %f2, %f0;")
    e("    add.u64 %rd0, %rd0, %rd8;")
    e("    add.u64 %rd2, %rd2, %rd9;")
    e("    add.u32 %r28, %r28, 1;")
    e("    bra CTCI;")
    e("CTCIDONE:")
    e("CTSKIP:")
    e("    add.u32 %r23, %r23, 1;")
    e("    bra CTK;")
    e("CTDONE:")
    e("    ld.param.u64 %rd4, [o_ptr];")
    e("    cvt.u64.u32 %rd5, %r1;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd4;")
    e("    st.global.f32 [%rd5], %f0;")
    e("    ret;")
    e("}")
    e("")


convt1d()


# im2col for a batched Conv1d with group == 1 and batch 1: the output is the
# [C*K, Lout] matrix that the existing f32 GEMM consumes, so a convolution
# becomes one im2col pass plus the tuned MatMul kernel.
def conv_col():
    e(".visible .entry conv_col(")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 col_ptr,")
    e("    .param .u32 L,")
    e("    .param .u32 Lout,")
    e("    .param .u32 K,")
    e("    .param .u32 C,")
    e("    .param .u32 stride,")
    e("    .param .u32 dil,")
    e("    .param .u32 pad,")
    e("    .param .u32 l0,")
    e("    .param .u32 total")
    e(")")
    e("{")
    e("    .reg .b32 %r<32>;")
    e("    .reg .b64 %rd<8>;")
    e("    .reg .f32 %f<4>;")
    e("    .reg .pred %p<4>;")
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [Lout];")
    e("    div.u32 %r4, %r1, %r3;")         # kidx = c*K + k
    e("    mul.lo.u32 %r5, %r4, %r3;")
    e("    sub.u32 %r5, %r1, %r5;")         # lout within the tile
    e("    ld.param.u32 %r15, [l0];")
    e("    add.u32 %r5, %r5, %r15;")        # global lout
    e("    ld.param.u32 %r6, [K];")
    e("    div.u32 %r7, %r4, %r6;")         # c
    e("    mul.lo.u32 %r8, %r7, %r6;")
    e("    sub.u32 %r8, %r4, %r8;")         # k
    e("    ld.param.u32 %r9, [stride];")
    e("    ld.param.u32 %r10, [dil];")
    e("    ld.param.u32 %r11, [pad];")
    e("    ld.param.u32 %r12, [L];")
    e("    mul.lo.u32 %r13, %r5, %r9;")
    e("    sub.u32 %r13, %r13, %r11;")
    e("    mad.lo.u32 %r13, %r8, %r10, %r13;")   # pos
    e("    setp.lt.s32 %p1, %r13, 0;")
    e("    @%p1 bra COLZERO;")
    e("    setp.ge.u32 %p1, %r13, %r12;")
    e("    @%p1 bra COLZERO;")
    e("    mul.lo.u32 %r14, %r7, %r12;")
    e("    add.u32 %r14, %r14, %r13;")
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    cvt.u64.u32 %rd1, %r14;")
    e("    shl.b64 %rd1, %rd1, 2;")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.global.f32 %f0, [%rd1];")
    e("    bra COLSTORE;")
    e("COLZERO:")
    e("    mov.f32 %f0, 0f00000000;")
    e("COLSTORE:")
    e("    ld.param.u64 %rd2, [col_ptr];")
    e("    cvt.u64.u32 %rd3, %r1;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    st.global.f32 [%rd3], %f0;")
    e("    ret;")
    e("}")
    e("")


conv_col()


# O[m, l] += bias[m] after the GEMM produced [M, Lout] on the card.
def bias_col():
    e(".visible .entry bias_col(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 Lout,")
    e("    .param .u32 total")
    e(")")
    e("{")
    e("    .reg .b32 %r<16>;")
    e("    .reg .b64 %rd<8>;")
    e("    .reg .f32 %f<4>;")
    e("    .reg .pred %p<4>;")
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [Lout];")
    e("    div.u32 %r4, %r1, %r3;")         # m
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    cvt.u64.u32 %rd3, %r4;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    ld.global.f32 %f0, [%rd3];")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    cvt.u64.u32 %rd1, %r1;")
    e("    shl.b64 %rd1, %rd1, 2;")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.global.f32 %f1, [%rd1];")
    e("    add.f32 %f1, %f1, %f0;")
    e("    st.global.f32 [%rd1], %f1;")
    e("    ret;")
    e("}")
    e("")


bias_col()


def softmax(log):
    nm = "logsoftmax_last" if log else "softmax_last"
    e(f".visible .entry {nm}(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols")
    e(")")
    e("{")
    e("    .reg .b32 %r<32>;")
    e("    .reg .b64 %rd<12>;")
    e("    .reg .f32 %f<8>;")
    e("    .reg .pred %p<4>;")
    e("    .shared .align 4 .f32 sm[256];")
    e("    ld.param.u32 %r0, [rows];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r2, [cols];")
    e("    ld.param.u64 %rd0, [a_ptr];")
    e("    ld.param.u64 %rd1, [o_ptr];")
    e("    mul.lo.u32 %r3, %r1, %r2;")
    e("    cvt.u64.u32 %rd2, %r3;")
    e("    mov.u32 %r4, %tid.x;")
    e("    mov.f32 %f0, 0fFF800000;")
    e("    mov.u32 %r5, %r4;")
    e("SMXLOOP:")
    e("    setp.ge.u32 %p1, %r5, %r2;")
    e("    @%p1 bra SMXDONE;")
    e("    cvt.u64.u32 %rd3, %r5;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e("    ld.global.f32 %f1, [%rd3];")
    e("    max.f32 %f0, %f0, %f1;")
    e("    add.u32 %r5, %r5, 256;")
    e("    bra SMXLOOP;")
    e("SMXDONE:")
    e("    shl.b32 %r6, %r4, 2;")
    e("    mov.u32 %r7, sm;")
    e("    add.u32 %r8, %r7, %r6;")
    e("    st.shared.f32 [%r8], %f0;")
    e("    bar.sync 0;")
    stride = 128
    while stride >= 1:
        e(f"    setp.lt.u32 %p2, %r4, {stride};")
        e(f"    @!%p2 bra SMXS{stride};")
        e(f"    shl.b32 %r9, {stride}, 2;")
        e("    add.u32 %r9, %r9, %r6;")
        e("    mov.u32 %r7, sm;")
        e("    add.u32 %r8, %r7, %r6;")
        e("    add.u32 %r10, %r7, %r9;")
        e("    ld.shared.f32 %f1, [%r8];")
        e("    ld.shared.f32 %f2, [%r10];")
        e("    max.f32 %f1, %f1, %f2;")
        e("    st.shared.f32 [%r8], %f1;")
        e(f"SMXS{stride}:")
        e("    bar.sync 0;")
        stride //= 2
    e("    mov.u32 %r7, sm;")
    e("    ld.shared.f32 %f3, [%r7];")
    e("    mov.f32 %f4, 0f00000000;")
    e("    mov.u32 %r5, %r4;")
    e("SMSLOOP:")
    e("    setp.ge.u32 %p1, %r5, %r2;")
    e("    @%p1 bra SMSDONE;")
    e("    cvt.u64.u32 %rd3, %r5;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e("    ld.global.f32 %f1, [%rd3];")
    e("    sub.f32 %f1, %f1, %f3;")
    e("    mul.f32 %f1, %f1, 0f3FB8AA3B;")
    e("    ex2.approx.f32 %f1, %f1;")
    e("    add.f32 %f4, %f4, %f1;")
    e("    add.u32 %r5, %r5, 256;")
    e("    bra SMSLOOP;")
    e("SMSDONE:")
    e("    mov.u32 %r7, sm;")
    e("    add.u32 %r8, %r7, %r6;")
    e("    st.shared.f32 [%r8], %f4;")
    e("    bar.sync 0;")
    stride = 128
    while stride >= 1:
        e(f"    setp.lt.u32 %p2, %r4, {stride};")
        e(f"    @!%p2 bra SMSS{stride};")
        e(f"    shl.b32 %r9, {stride}, 2;")
        e("    add.u32 %r9, %r9, %r6;")
        e("    mov.u32 %r7, sm;")
        e("    add.u32 %r8, %r7, %r6;")
        e("    add.u32 %r10, %r7, %r9;")
        e("    ld.shared.f32 %f1, [%r8];")
        e("    ld.shared.f32 %f2, [%r10];")
        e("    add.f32 %f1, %f1, %f2;")
        e("    st.shared.f32 [%r8], %f1;")
        e(f"SMSS{stride}:")
        e("    bar.sync 0;")
        stride //= 2
    e("    mov.u32 %r7, sm;")
    e("    ld.shared.f32 %f5, [%r7];")
    if log:
        e("    lg2.approx.f32 %f6, %f5;")
        e("    mul.f32 %f6, %f6, 0f3F317218;")
    e("    mov.u32 %r5, %r4;")
    e("SMWLOOP:")
    e("    setp.ge.u32 %p1, %r5, %r2;")
    e("    @%p1 bra SMWDONE;")
    e("    cvt.u64.u32 %rd3, %r5;")
    e("    add.u64 %rd3, %rd3, %rd2;")       # element index in row
    e("    shl.b64 %rd4, %rd3, 2;")
    e("    add.u64 %rd4, %rd4, %rd0;")
    e("    ld.global.f32 %f1, [%rd4];")
    e("    sub.f32 %f1, %f1, %f3;")
    if log:
        e("    sub.f32 %f1, %f1, %f6;")
    else:
        e("    mul.f32 %f1, %f1, 0f3FB8AA3B;")
        e("    ex2.approx.f32 %f1, %f1;")
        e("    div.rn.f32 %f1, %f1, %f5;")
    e("    shl.b64 %rd5, %rd3, 2;")
    e("    add.u64 %rd5, %rd5, %rd1;")
    e("    st.global.f32 [%rd5], %f1;")
    e("    add.u32 %r5, %r5, 256;")
    e("    bra SMWLOOP;")
    e("SMWDONE:")
    e("    ret;")
    e("}")
    e("")


softmax(False)
softmax(True)


# ---------------------------------------------------------------------------
# Vision tower (CLIP ViT, src/vision_gpu.c)
#
# MatMul with the right operand transposed plus four cheap elementwise
# kernels. With these, the whole tower runs from the layouts the weights
# already have: `mm_f32_nt` reads a weight matrix as [out, in] and an
# activation as [row, in] with an explicit row stride, so nothing has to be
# transposed or repacked between operators. `vision_qkv_rope` folds the qkv
# bias and the 2D rotary embedding into one pass over the interleaved q/k/v
# rows.

def matmul_f32_tile_nt(name):
    """out[M,N] = A[M,K] * B[N,K]^T, one batch, explicit row strides.

    Same 4x4 register tile as matmul_f32_tile, but B is walked down its N
    rows instead of across its columns. A row and a B row are both read as
    one 4-wide vector per K step, so the lane's four outputs reuse the same
    two vectors and the inner loop stays at eight loads per 64 fma.
    astride/bstride/ostride are row strides in elements and must be multiples
    of four: the vector loads are 16-byte aligned.
    """
    rows = cols = 4
    a_base = 16
    b_base = 32
    e(f".visible .entry {name}(")
    plist = (("o_ptr", "u64"), ("a_ptr", "u64"), ("b_ptr", "u64"),
             ("M", "u32"), ("K", "u32"), ("N", "u32"),
             ("astride", "u32"), ("bstride", "u32"), ("ostride", "u32"),
             ("cg", "u32"))
    for pi, (pname, ptype) in enumerate(plist):
        e(f"    .param .{ptype} {pname}" + ("," if pi + 1 < len(plist) else ""))
    e(")")
    e("{")
    hdr_regs(ints=40, i64=24, f32=48, preds=12)
    e("    ld.param.u32 %r6, [K];")
    e("    ld.param.u32 %r7, [N];")
    e("    ld.param.u32 %r8, [M];")
    e("    ld.param.u32 %r9, [cg];")
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r29, %tid.x;")
    e("    add.u32 %r11, %r0, %r29;")
    e("    div.u32 %r12, %r11, %r9;")       # row group
    e("    rem.u32 %r14, %r11, %r9;")       # column group
    e("    shl.b32 %r3, %r14, 2;")          # first output column
    e("    shl.b32 %r4, %r12, 2;")          # first output row
    e("    setp.ge.u32 %p0, %r3, %r7;")
    e("    setp.ge.u32 %p1, %r4, %r8;")
    e("    or.pred %p2, %p0, %p1;")
    e("    @%p2 ret;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u32 %r13, [astride];")
    e("    ld.param.u32 %r15, [bstride];")
    e("    ld.param.u32 %r17, [ostride];")
    for r in range(rows):
        e(f"    add.u32 %r28, %r4, {r};")
        e("    setp.lt.u32 %p8, %r28, %r8;")
        e("    selp.u32 %r28, %r28, %r4, %p8;")   # duplicate the first row
        e("    mul.lo.u32 %r14, %r28, %r13;")
        e(f"    cvt.u64.u32 %rd{7 + r}, %r14;")
        e(f"    shl.b64 %rd{7 + r}, %rd{7 + r}, 2;")
        e(f"    add.u64 %rd{7 + r}, %rd{7 + r}, %rd1;")
    for c in range(cols):
        e(f"    add.u32 %r28, %r3, {c};")
        e(f"    setp.lt.u32 %p{3 + c}, %r28, %r7;")
        e(f"    selp.u32 %r28, %r28, %r3, %p{3 + c};")
        e("    mul.lo.u32 %r14, %r28, %r15;")
        e(f"    cvt.u64.u32 %rd{11 + c}, %r14;")
        e(f"    shl.b64 %rd{11 + c}, %rd{11 + c}, 2;")
        e(f"    add.u64 %rd{11 + c}, %rd{11 + c}, %rd2;")
    for q in range(rows * cols):
        e(f"    mov.f32 %f{q}, 0f00000000;")
    e("    mov.u32 %r26, 0;")
    e("    and.b32 %r27, %r6, 3;")
    e("    sub.u32 %r27, %r6, %r27;")
    e("FNT4:")
    e("    setp.ge.u32 %p0, %r26, %r27;")
    e("    @%p0 bra FNTT;")
    for r in range(rows):
        v = ", ".join(f"%f{a_base + 4 * r + d}" for d in range(4))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd{7 + r}];")
        e(f"    add.u64 %rd{7 + r}, %rd{7 + r}, 16;")
    for c in range(cols):
        v = ", ".join(f"%f{b_base + 4 * c + d}" for d in range(4))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd{11 + c}];")
        e(f"    add.u64 %rd{11 + c}, %rd{11 + c}, 16;")
    for d in range(4):
        for c in range(cols):
            for r in range(rows):
                e(f"    fma.rn.f32 %f{rows * c + r}, %f{a_base + 4 * r + d}, "
                  f"%f{b_base + 4 * c + d}, %f{rows * c + r};")
    e("    add.u32 %r26, %r26, 4;")
    e("    bra FNT4;")
    e("FNTT:")
    e("    setp.ge.u32 %p0, %r26, %r6;")
    e("    @%p0 bra FNTD;")
    for r in range(rows):
        e(f"    ld.global.f32 %f{a_base + 4 * r}, [%rd{7 + r}];")
        e(f"    add.u64 %rd{7 + r}, %rd{7 + r}, 4;")
    for c in range(cols):
        e(f"    ld.global.f32 %f{b_base + 4 * c}, [%rd{11 + c}];")
        e(f"    add.u64 %rd{11 + c}, %rd{11 + c}, 4;")
    for c in range(cols):
        for r in range(rows):
            e(f"    fma.rn.f32 %f{rows * c + r}, %f{a_base + 4 * r}, "
              f"%f{b_base + 4 * c}, %f{rows * c + r};")
    e("    add.u32 %r26, %r26, 1;")
    e("    bra FNTT;")
    e("FNTD:")
    for c in range(cols):
        for r in range(rows):
            e(f"    add.u32 %r28, %r4, {r};")
            e("    setp.lt.u32 %p8, %r28, %r8;")
            e(f"    and.pred %p9, %p8, %p{3 + c};")
            e("    mul.lo.u32 %r14, %r28, %r17;")
            e("    add.u32 %r14, %r14, %r3;")
            e(f"    add.u32 %r14, %r14, {c};")
            e("    cvt.u64.u32 %rd22, %r14;")
            e("    shl.b64 %rd22, %rd22, 2;")
            e("    add.u64 %rd22, %rd22, %rd0;")
            e(f"    @%p9 st.global.f32 [%rd22], %f{rows * c + r};")
    e("    ret;")
    e("}")
    e("")


matmul_f32_tile_nt("mm_f32_nt")


def matmul_f32_tile_nn(name):
    """out[M,N] = A[M,K] * B[K,N], one batch, explicit row strides.

    The mirror of mm_f32_nt: B is walked down K (a row of N columns per step),
    which is what the attention value matrix needs (P[n,n] * V[n,D]) and what
    the ONNX MatMul kernel already assumes, but here every stride is a
    parameter and the batch loop is gone.
    """
    rows = cols = 4
    a_base = 16
    b_base = 32
    e(f".visible .entry {name}(")
    plist = (("o_ptr", "u64"), ("a_ptr", "u64"), ("b_ptr", "u64"),
             ("M", "u32"), ("K", "u32"), ("N", "u32"),
             ("astride", "u32"), ("bstride", "u32"), ("ostride", "u32"),
             ("cg", "u32"))
    for pi, (pname, ptype) in enumerate(plist):
        e(f"    .param .{ptype} {pname}" + ("," if pi + 1 < len(plist) else ""))
    e(")")
    e("{")
    hdr_regs(ints=40, i64=24, f32=48, preds=12)
    e("    ld.param.u32 %r6, [K];")
    e("    ld.param.u32 %r7, [N];")
    e("    ld.param.u32 %r8, [M];")
    e("    ld.param.u32 %r9, [cg];")
    e("    mov.u32 %r0, %ctaid.x;")
    e("    shl.b32 %r0, %r0, 8;")
    e("    mov.u32 %r29, %tid.x;")
    e("    add.u32 %r11, %r0, %r29;")
    e("    div.u32 %r12, %r11, %r9;")
    e("    rem.u32 %r14, %r11, %r9;")
    e("    shl.b32 %r3, %r14, 2;")
    e("    shl.b32 %r4, %r12, 2;")
    e("    setp.ge.u32 %p0, %r3, %r7;")
    e("    setp.ge.u32 %p1, %r4, %r8;")
    e("    or.pred %p2, %p0, %p1;")
    e("    @%p2 ret;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    ld.param.u32 %r13, [astride];")
    e("    ld.param.u32 %r15, [bstride];")
    e("    ld.param.u32 %r17, [ostride];")
    for r in range(rows):
        e(f"    add.u32 %r28, %r4, {r};")
        e("    setp.lt.u32 %p8, %r28, %r8;")
        e("    selp.u32 %r28, %r28, %r4, %p8;")
        e("    mul.lo.u32 %r14, %r28, %r13;")
        e(f"    cvt.u64.u32 %rd{7 + r}, %r14;")
        e(f"    shl.b64 %rd{7 + r}, %rd{7 + r}, 2;")
        e(f"    add.u64 %rd{7 + r}, %rd{7 + r}, %rd1;")
    for c in range(cols):
        e(f"    add.u32 %r28, %r3, {c};")
        e(f"    setp.lt.u32 %p{3 + c}, %r28, %r7;")
    e("    cvt.u64.u32 %rd5, %r3;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd2;")
    e("    cvt.u64.u32 %rd6, %r15;")
    e("    shl.b64 %rd6, %rd6, 2;")
    for q in range(rows * cols):
        e(f"    mov.f32 %f{q}, 0f00000000;")
    e("    mov.u32 %r26, 0;")
    e("    and.b32 %r27, %r6, 3;")
    e("    sub.u32 %r27, %r6, %r27;")
    e("FNN4:")
    e("    setp.ge.u32 %p0, %r26, %r27;")
    e("    @%p0 bra FNNT;")
    for r in range(rows):
        v = ", ".join(f"%f{a_base + 4 * r + d}" for d in range(4))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd{7 + r}];")
        e(f"    add.u64 %rd{7 + r}, %rd{7 + r}, 16;")
    for d in range(4):
        v = ", ".join(f"%f{b_base + c}" for c in range(cols))
        e(f"    ld.global.v4.f32 {{{v}}}, [%rd5];")
        e("    add.u64 %rd5, %rd5, %rd6;")
        for c in range(cols):
            for r in range(rows):
                e(f"    fma.rn.f32 %f{rows * c + r}, %f{a_base + 4 * r + d}, "
                  f"%f{b_base + c}, %f{rows * c + r};")
    e("    add.u32 %r26, %r26, 4;")
    e("    bra FNN4;")
    e("FNNT:")
    e("    setp.ge.u32 %p0, %r26, %r6;")
    e("    @%p0 bra FNND;")
    for r in range(rows):
        e(f"    ld.global.f32 %f{a_base + 4 * r}, [%rd{7 + r}];")
        e(f"    add.u64 %rd{7 + r}, %rd{7 + r}, 4;")
    for c in range(cols):
        e(f"    mov.f32 %f{b_base + c}, 0f00000000;")
        if c:
            e(f"    add.u64 %rd22, %rd5, {4 * c};")
            e(f"    @%p{3 + c} ld.global.f32 %f{b_base + c}, [%rd22];")
        else:
            e(f"    @%p3 ld.global.f32 %f{b_base}, [%rd5];")
        for r in range(rows):
            e(f"    fma.rn.f32 %f{rows * c + r}, %f{a_base + 4 * r}, "
              f"%f{b_base + c}, %f{rows * c + r};")
    e("    add.u64 %rd5, %rd5, %rd6;")
    e("    add.u32 %r26, %r26, 1;")
    e("    bra FNNT;")
    e("FNND:")
    for c in range(cols):
        for r in range(rows):
            e(f"    add.u32 %r28, %r4, {r};")
            e("    setp.lt.u32 %p8, %r28, %r8;")
            e(f"    and.pred %p9, %p8, %p{3 + c};")
            e("    mul.lo.u32 %r14, %r28, %r17;")
            e("    add.u32 %r14, %r14, %r3;")
            e(f"    add.u32 %r14, %r14, {c};")
            e("    cvt.u64.u32 %rd22, %r14;")
            e("    shl.b64 %rd22, %rd22, 2;")
            e("    add.u64 %rd22, %rd22, %rd0;")
            e(f"    @%p9 st.global.f32 [%rd22], %f{rows * c + r};")
    e("    ret;")
    e("}")
    e("")


matmul_f32_tile_nn("mm_f32_nn")


# exact GELU: 0.5 x (1 + erf(x/sqrt(2))), same A&S 7.1.26 polynomial as u_erf.
# %f6 keeps x, %f0 carries erf(x/sqrt2); the polynomial reuses %f1..%f5.
unary_f32("vision_gelu", [
    "mov.f32 %f6, %f0;",
    "mul.f32 %f0, %f0, 0f3F3504F3;",
    "mov.f32 %f4, 0f3F800000;",
    "setp.lt.f32 %p1, %f0, 0f00000000;",
    "@%p1 neg.f32 %f4, %f4;",
    "abs.f32 %f5, %f0;",
    "mul.f32 %f1, %f5, 0f3EA7BA05;",
    "add.f32 %f1, %f1, 0f3F800000;",
    "mov.f32 %f2, 0f3F800000;",
    "div.rn.f32 %f1, %f2, %f1;",
    "mov.f32 %f2, 0f3F87DC22;",
    "fma.rn.f32 %f2, %f2, %f1, 0fBFBA00E3;",
    "fma.rn.f32 %f2, %f2, %f1, 0f3FB5F0E3;",
    "fma.rn.f32 %f2, %f2, %f1, 0fBE91A98E;",
    "fma.rn.f32 %f2, %f2, %f1, 0f3E827906;",
    "mul.f32 %f2, %f2, %f1;",
    "mul.f32 %f3, %f5, %f5;",
    "neg.f32 %f3, %f3;",
    "mul.f32 %f3, %f3, 0f3FB8AA3B;",
    "ex2.approx.f32 %f3, %f3;",
    "mul.f32 %f2, %f2, %f3;",
    "mov.f32 %f3, 0f3F800000;",
    "sub.f32 %f2, %f3, %f2;",
    "mul.f32 %f0, %f2, %f4;",
    "mul.f32 %f6, %f6, 0f3F000000;",
    "add.f32 %f0, %f0, 0f3F800000;",
    "mul.f32 %f0, %f6, %f0;",
], nf=8)


def vision_bias():
    """o[i] = a[i] + b[i % cols] for a [rows, cols] tile held flat."""
    e(".visible .entry vision_bias(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 cols,")
    e("    .param .u32 total")
    e(")")
    e("{")
    hdr_regs(ints=16, i64=8, f32=4, preds=4)
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [cols];")
    e("    rem.u32 %r4, %r1, %r3;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    cvt.u64.u32 %rd3, %r1;")
    e("    shl.b64 %rd4, %rd3, 2;")
    e("    add.u64 %rd5, %rd4, %rd1;")
    e("    add.u64 %rd6, %rd4, %rd0;")
    e("    ld.global.f32 %f0, [%rd5];")
    e("    cvt.u64.u32 %rd3, %r4;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    ld.global.f32 %f1, [%rd3];")
    e("    add.f32 %f0, %f0, %f1;")
    e("    st.global.f32 [%rd6], %f0;")
    e("    ret;")
    e("}")
    e("")


vision_bias()


def vision_add():
    """o[i] = a[i] + b[i], the residual connection of a ViT block."""
    e(".visible .entry vision_add(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 b_ptr,")
    e("    .param .u32 n")
    e(")")
    e("{")
    hdr_regs(ints=12, i64=8, f32=4, preds=4)
    e("    ld.param.u32 %r0, [n];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    cvt.u64.u32 %rd3, %r1;")
    e("    shl.b64 %rd4, %rd3, 2;")
    e("    ld.param.u64 %rd0, [o_ptr];")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    ld.param.u64 %rd2, [b_ptr];")
    e("    add.u64 %rd5, %rd4, %rd1;")
    e("    add.u64 %rd6, %rd4, %rd2;")
    e("    add.u64 %rd7, %rd4, %rd0;")
    e("    ld.global.f32 %f0, [%rd5];")
    e("    ld.global.f32 %f1, [%rd6];")
    e("    add.f32 %f0, %f0, %f1;")
    e("    st.global.f32 [%rd7], %f0;")
    e("    ret;")
    e("}")
    e("")


vision_add()


def vision_qkv_rope():
    """Bias + 2D vision RoPE on the interleaved qkv activations, in place.

    qkv is [n, 3*H*D] (q, k, v). Pairs are half-split (i with i+D/2); sectors
    0..D/4-1 rotate by the row position and the rest by the column position.
    cs/sn hold cos/sin(theta) per (token, pair) so the kernel does no trig.
    Only the i < D/2 thread of a pair writes, which keeps the in-place update
    race free. `scale` is applied to the q part only: the attention kernel then
    works on raw dot products, which is exactly softmax(q k^T / sqrt(D)).
    """
    e(".visible .entry vision_qkv_rope(")
    e("    .param .u64 qkv_ptr,")
    e("    .param .u64 bias_ptr,")
    e("    .param .u64 cs_ptr,")
    e("    .param .u64 sn_ptr,")
    e("    .param .u32 H,")
    e("    .param .u32 D,")
    e("    .param .u32 total,")
    e("    .param .f32 scale")            # folded into q: 1/sqrt(head_dim)
    e(")")
    e("{")
    hdr_regs(ints=24, i64=16, f32=10, preds=4)
    e("    ld.param.f32 %f8, [scale];")
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [H];")
    e("    ld.param.u32 %r4, [D];")
    e("    mul.lo.u32 %r5, %r3, %r4;")       # C
    e("    mul.lo.u32 %r6, %r5, 3;")         # row width
    e("    div.u32 %r7, %r1, %r6;")          # token
    e("    rem.u32 %r8, %r1, %r6;")          # index inside the row
    e("    div.u32 %r9, %r8, %r5;")          # part: 0 q, 1 k, 2 v
    e("    rem.u32 %r10, %r8, %r5;")
    e("    div.u32 %r11, %r10, %r4;")        # head
    e("    rem.u32 %r12, %r10, %r4;")        # i
    e("    cvt.u64.u32 %rd0, %r1;")
    e("    shl.b64 %rd1, %rd0, 2;")
    e("    ld.param.u64 %rd2, [qkv_ptr];")
    e("    add.u64 %rd3, %rd1, %rd2;")        # &qkv[idx]
    e("    ld.global.f32 %f0, [%rd3];")
    e("    cvt.u64.u32 %rd0, %r8;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd4, [bias_ptr];")
    e("    add.u64 %rd5, %rd0, %rd4;")
    e("    ld.global.f32 %f1, [%rd5];")
    e("    add.f32 %f0, %f0, %f1;")
    e("    setp.ge.u32 %p1, %r9, 2;")
    e("    @!%p1 bra VQROT;")
    e("    st.global.f32 [%rd3], %f0;")       # v: bias only
    e("    ret;")
    e("VQROT:")
    e("    shr.u32 %r13, %r4, 1;")           # rot = D/2
    e("    setp.ge.u32 %p2, %r12, %r13;")
    e("    @%p2 ret;")
    e("    add.u32 %r15, %r1, %r13;")         # partner element
    e("    cvt.u64.u32 %rd0, %r15;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    add.u64 %rd6, %rd0, %rd2;")
    e("    ld.global.f32 %f2, [%rd6];")
    e("    add.u32 %r16, %r8, %r13;")
    e("    cvt.u64.u32 %rd0, %r16;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    add.u64 %rd7, %rd0, %rd4;")
    e("    ld.global.f32 %f3, [%rd7];")
    e("    add.f32 %f2, %f2, %f3;")
    e("    mul.lo.u32 %r14, %r7, %r13;")
    e("    add.u32 %r14, %r14, %r12;")       # angle index
    e("    cvt.u64.u32 %rd0, %r14;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd8, [cs_ptr];")
    e("    add.u64 %rd9, %rd0, %rd8;")
    e("    ld.global.f32 %f4, [%rd9];")
    e("    ld.param.u64 %rd10, [sn_ptr];")
    e("    add.u64 %rd11, %rd0, %rd10;")
    e("    ld.global.f32 %f5, [%rd11];")
    e("    mul.f32 %f6, %f0, %f4;")
    e("    neg.f32 %f7, %f5;")
    e("    fma.rn.f32 %f6, %f2, %f7, %f6;")  # x0*c - x1*s
    e("    setp.eq.u32 %p3, %r9, 0;")
    e("    @%p3 mul.f32 %f6, %f6, %f8;")      # q carries the softmax scale
    e("    st.global.f32 [%rd3], %f6;")
    e("    mul.f32 %f6, %f0, %f5;")
    e("    fma.rn.f32 %f6, %f2, %f4, %f6;")  # x0*s + x1*c
    e("    @%p3 mul.f32 %f6, %f6, %f8;")
    e("    st.global.f32 [%rd6], %f6;")
    e("    ret;")
    e("}")
    e("")


vision_qkv_rope()


# ---------------------------------------------------------------------------
# Gemma 4 vision tower helpers (src/vision_gemma4_gpu.c). The 4x4 matmul
# kernels above already cover every projection; these are the RMSNorm,
# clamp, GEGLU, 2D NEOX RoPE, position add, 3x3 pool and strided softmax
# steps of that graph.

def g4_rmsnorm():
    e(".visible .entry g4_rmsnorm(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u64 w_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols,")
    e("    .param .f32 eps,")
    e("    .param .u32 weighted")
    e(")")
    e("{")
    hdr_regs(ints=16, i64=12, f32=12, preds=4)
    e("    ld.param.u32 %r0, [rows];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [cols];")
    e("    mul.lo.u32 %r4, %r1, %r3;")
    e("    cvt.u64.u32 %rd0, %r4;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.param.u64 %rd2, [o_ptr];")
    e("    add.u64 %rd2, %rd2, %rd0;")
    e("    ld.param.u64 %rd3, [w_ptr];")
    e("    mov.u32 %r5, 0;")
    e("    mov.f32 %f0, 0f00000000;")
    e("G4RMSU:")
    e("    setp.ge.u32 %p1, %r5, %r3;")
    e("    @%p1 bra G4RMSUD;")
    e("    cvt.u64.u32 %rd4, %r5;")
    e("    shl.b64 %rd4, %rd4, 2;")
    e("    add.u64 %rd5, %rd1, %rd4;")
    e("    ld.global.f32 %f1, [%rd5];")
    e("    fma.rn.f32 %f0, %f1, %f1, %f0;")
    e("    add.u32 %r5, %r5, 1;")
    e("    bra G4RMSU;")
    e("G4RMSUD:")
    e("    cvt.rn.f32.u32 %f2, %r3;")
    e("    div.rn.f32 %f0, %f0, %f2;")
    e("    ld.param.f32 %f3, [eps];")
    e("    add.f32 %f0, %f0, %f3;")
    e("    sqrt.rn.f32 %f0, %f0;")
    e("    mov.f32 %f4, 0f3F800000;")
    e("    div.rn.f32 %f0, %f4, %f0;")
    e("    ld.param.u32 %r6, [weighted];")
    e("    setp.ne.u32 %p2, %r6, 0;")
    e("    mov.u32 %r5, 0;")
    e("G4RMSW:")
    e("    setp.ge.u32 %p1, %r5, %r3;")
    e("    @%p1 bra G4RMSWD;")
    e("    cvt.u64.u32 %rd4, %r5;")
    e("    shl.b64 %rd4, %rd4, 2;")
    e("    add.u64 %rd5, %rd1, %rd4;")
    e("    ld.global.f32 %f1, [%rd5];")
    e("    add.u64 %rd6, %rd2, %rd4;")
    e("    mul.f32 %f5, %f1, %f0;")
    e("    @!%p2 bra G4RMSNW;")
    e("    add.u64 %rd7, %rd3, %rd4;")
    e("    ld.global.f32 %f6, [%rd7];")
    e("    mul.f32 %f5, %f5, %f6;")
    e("G4RMSNW:")
    e("    st.global.f32 [%rd6], %f5;")
    e("    add.u32 %r5, %r5, 1;")
    e("    bra G4RMSW;")
    e("G4RMSWD:")
    e("    ret;")
    e("}")
    e("")


g4_rmsnorm()


def g4_clamp():
    e(".visible .entry g4_clamp(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 n,")
    e("    .param .f32 lo,")
    e("    .param .f32 hi")
    e(")")
    e("{")
    hdr_regs(ints=12, i64=8, f32=6, preds=4)
    e("    ld.param.u32 %r0, [n];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    cvt.u64.u32 %rd0, %r1;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.param.u64 %rd2, [o_ptr];")
    e("    add.u64 %rd2, %rd2, %rd0;")
    e("    ld.global.f32 %f0, [%rd1];")
    e("    ld.param.f32 %f1, [lo];")
    e("    ld.param.f32 %f2, [hi];")
    e("    max.f32 %f0, %f0, %f1;")
    e("    min.f32 %f0, %f0, %f2;")
    e("    st.global.f32 [%rd2], %f0;")
    e("    ret;")
    e("}")
    e("")


g4_clamp()


def g4_pos_add():
    e(".visible .entry g4_pos_add(")
    e("    .param .u64 x_ptr,")
    e("    .param .u64 px_ptr,")
    e("    .param .u64 py_ptr,")
    e("    .param .u32 total,")
    e("    .param .u32 C,")
    e("    .param .u32 Wp")
    e(")")
    e("{")
    hdr_regs(ints=16, i64=8, f32=4, preds=4)
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r3, [C];")
    e("    ld.param.u32 %r4, [Wp];")
    e("    div.u32 %r5, %r1, %r3;")          # token
    e("    rem.u32 %r6, %r1, %r3;")          # channel
    e("    rem.u32 %r7, %r5, %r4;")          # px
    e("    div.u32 %r8, %r5, %r4;")          # py
    e("    mul.lo.u32 %r9, %r7, %r3;")
    e("    add.u32 %r9, %r9, %r6;")
    e("    mul.lo.u32 %r10, %r8, %r3;")
    e("    add.u32 %r10, %r10, %r6;")
    e("    cvt.u64.u32 %rd0, %r1;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd1, [x_ptr];")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    cvt.u64.u32 %rd2, %r9;")
    e("    shl.b64 %rd2, %rd2, 2;")
    e("    ld.param.u64 %rd3, [px_ptr];")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    cvt.u64.u32 %rd4, %r10;")
    e("    shl.b64 %rd4, %rd4, 2;")
    e("    ld.param.u64 %rd5, [py_ptr];")
    e("    add.u64 %rd5, %rd5, %rd4;")
    e("    ld.global.f32 %f0, [%rd1];")
    e("    ld.global.f32 %f1, [%rd3];")
    e("    ld.global.f32 %f2, [%rd5];")
    e("    add.f32 %f0, %f0, %f1;")
    e("    add.f32 %f0, %f0, %f2;")
    e("    st.global.f32 [%rd1], %f0;")
    e("    ret;")
    e("}")
    e("")


g4_pos_add()


def g4_geglu():
    """GEGLU with the tanh approximation: x * sigmoid(2*k*(x+c*x^3)) * up."""
    e(".visible .entry g4_geglu(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 gate_ptr,")
    e("    .param .u64 up_ptr,")
    e("    .param .u32 n")
    e(")")
    e("{")
    hdr_regs(ints=12, i64=8, f32=8, preds=4)
    e("    ld.param.u32 %r0, [n];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    cvt.u64.u32 %rd0, %r1;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd1, [gate_ptr];")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.param.u64 %rd2, [up_ptr];")
    e("    add.u64 %rd2, %rd2, %rd0;")
    e("    ld.param.u64 %rd3, [o_ptr];")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e("    ld.global.f32 %f0, [%rd1];")
    e("    ld.global.f32 %f1, [%rd2];")
    e("    mul.f32 %f2, %f0, %f0;")
    e("    mul.f32 %f2, %f2, %f0;")           # x^3
    e("    mul.f32 %f2, %f2, 0f3D372713;")    # 0.044715*x^3
    e("    add.f32 %f2, %f2, %f0;")           # x + ...
    e("    mul.f32 %f2, %f2, 0f3F4C422A;")    # * 0.7978845608
    e("    mul.f32 %f2, %f2, 0f40000000;")    # 2*y
    e("    neg.f32 %f2, %f2;")
    e("    mul.f32 %f2, %f2, 0f3FB8AA3B;")    # * log2(e)
    e("    ex2.approx.f32 %f2, %f2;")
    e("    add.f32 %f2, %f2, 0f3F800000;")
    e("    div.rn.f32 %f3, %f0, %f2;")        # x / (1 + exp(-2y))
    e("    mul.f32 %f3, %f3, %f1;")
    e("    st.global.f32 [%rd3], %f3;")
    e("    ret;")
    e("}")
    e("")


g4_geglu()


def g4_rope2d():
    """In-place 2D NEOX RoPE for Gemma 4 q/k tensors [n, H*D].

    Each thread owns one (token, head, sector) pair: sector p < D/4 is in the
    first half and rotates by cos/sin of the x position, the rest by y. The
    partner is p + D/4 inside the same D/2 half; the four tables are compact
    [Wp, D/4] / [Hp, D/4] views of the learned grid positions.
    """
    e(".visible .entry g4_rope2d(")
    e("    .param .u64 x_ptr,")
    e("    .param .u64 cosx_ptr,")
    e("    .param .u64 sinx_ptr,")
    e("    .param .u64 cosy_ptr,")
    e("    .param .u64 siny_ptr,")
    e("    .param .u32 Wp,")
    e("    .param .u32 H,")
    e("    .param .u32 D,")
    e("    .param .u32 total")
    e(")")
    e("{")
    hdr_regs(ints=24, i64=12, f32=10, preds=4)
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r2, [Wp];")
    e("    ld.param.u32 %r3, [H];")
    e("    ld.param.u32 %r4, [D];")
    e("    shr.u32 %r5, %r4, 1;")           # rot = D/2
    e("    shr.u32 %r6, %r4, 2;")           # half = D/4
    e("    rem.u32 %r7, %r1, %r5;")         # sector p
    e("    div.u32 %r8, %r1, %r5;")         # q = h + t*H
    e("    rem.u32 %r9, %r8, %r3;")         # head h
    e("    div.u32 %r10, %r8, %r3;")        # token t
    e("    setp.lt.u32 %p1, %r7, %r6;")
    e("    @!%p1 bra G4RPEY;")
    e("    mov.u32 %r11, %r7;")             # j
    e("    rem.u32 %r12, %r10, %r2;")       # tab_t = t % Wp
    e("    mov.u32 %r13, %r7;")             # off = p
    e("    bra G4RPEJ;")
    e("G4RPEY:")
    e("    sub.u32 %r11, %r7, %r6;")        # j = p - half
    e("    div.u32 %r12, %r10, %r2;")       # tab_t = t / Wp
    e("    add.u32 %r13, %r5, %r11;")       # off = rot + j
    e("G4RPEJ:")
    e("    mul.lo.u32 %r14, %r12, %r6;")
    e("    add.u32 %r14, %r14, %r11;")      # table element
    e("    cvt.u64.u32 %rd0, %r14;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    setp.lt.u32 %p1, %r7, %r6;")
    e("    @!%p1 bra G4RPETABY;")
    e("    ld.param.u64 %rd1, [cosx_ptr];")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.global.f32 %f0, [%rd1];")
    e("    ld.param.u64 %rd2, [sinx_ptr];")
    e("    add.u64 %rd2, %rd2, %rd0;")
    e("    ld.global.f32 %f1, [%rd2];")
    e("    bra G4RPETABD;")
    e("G4RPETABY:")
    e("    ld.param.u64 %rd1, [cosy_ptr];")
    e("    add.u64 %rd1, %rd1, %rd0;")
    e("    ld.global.f32 %f0, [%rd1];")
    e("    ld.param.u64 %rd2, [siny_ptr];")
    e("    add.u64 %rd2, %rd2, %rd0;")
    e("    ld.global.f32 %f1, [%rd2];")
    e("G4RPETABD:")
    e("    mul.lo.u32 %r15, %r3, %r4;")      # C
    e("    mul.lo.u32 %r16, %r10, %r15;")
    e("    mad.lo.u32 %r16, %r9, %r4, %r16;")
    e("    add.u32 %r16, %r16, %r13;")      # base element
    e("    add.u32 %r17, %r16, %r6;")       # partner
    e("    cvt.u64.u32 %rd3, %r16;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    ld.param.u64 %rd4, [x_ptr];")
    e("    add.u64 %rd3, %rd3, %rd4;")
    e("    cvt.u64.u32 %rd5, %r17;")
    e("    shl.b64 %rd5, %rd5, 2;")
    e("    add.u64 %rd5, %rd5, %rd4;")
    e("    ld.global.f32 %f2, [%rd3];")
    e("    ld.global.f32 %f3, [%rd5];")
    e("    mul.f32 %f4, %f2, %f0;")
    e("    neg.f32 %f5, %f1;")
    e("    fma.rn.f32 %f4, %f3, %f5, %f4;") # a*c - b*s
    e("    mul.f32 %f6, %f2, %f1;")
    e("    fma.rn.f32 %f6, %f3, %f0, %f6;") # a*s + b*c
    e("    st.global.f32 [%rd3], %f4;")
    e("    st.global.f32 [%rd5], %f6;")
    e("    ret;")
    e("}")
    e("")


g4_rope2d()


def g4_pool():
    """3x3 average pool in raster order, folded with sqrt(C)."""
    e(".visible .entry g4_pool(")
    e("    .param .u64 o_ptr,")
    e("    .param .u64 a_ptr,")
    e("    .param .u32 total,")
    e("    .param .u32 C,")
    e("    .param .u32 Wp,")
    e("    .param .u32 out_x,")
    e("    .param .u32 M,")
    e("    .param .f32 scale")
    e(")")
    e("{")
    hdr_regs(ints=24, i64=8, f32=6, preds=4)
    e("    ld.param.u32 %r0, [total];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    shl.b32 %r1, %r1, 8;")
    e("    mov.u32 %r2, %tid.x;")
    e("    add.u32 %r1, %r1, %r2;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r2, [C];")
    e("    ld.param.u32 %r3, [Wp];")
    e("    ld.param.u32 %r4, [out_x];")
    e("    ld.param.u32 %r5, [M];")
    e("    ld.param.f32 %f0, [scale];")
    e("    rem.u32 %r6, %r1, %r2;")          # channel
    e("    div.u32 %r7, %r1, %r2;")          # output token
    e("    rem.u32 %r8, %r7, %r4;")          # ox
    e("    div.u32 %r9, %r7, %r4;")          # oy
    e("    mov.f32 %f1, 0f00000000;")
    e("    mov.u32 %r10, 0;")                # dy
    e("G4POOLY:")
    e("    setp.ge.u32 %p1, %r10, %r5;")
    e("    @%p1 bra G4POOLD;")
    e("    mov.u32 %r11, 0;")                # dx
    e("G4POOLX:")
    e("    setp.ge.u32 %p2, %r11, %r5;")
    e("    @%p2 bra G4POOLYN;")
    e("    mad.lo.u32 %r12, %r9, %r5, %r10;")
    e("    mul.lo.u32 %r12, %r12, %r3;")
    e("    mad.lo.u32 %r13, %r8, %r5, %r11;")
    e("    add.u32 %r12, %r12, %r13;")
    e("    mul.lo.u32 %r12, %r12, %r2;")
    e("    add.u32 %r12, %r12, %r6;")
    e("    cvt.u64.u32 %rd0, %r12;")
    e("    shl.b64 %rd0, %rd0, 2;")
    e("    ld.param.u64 %rd1, [a_ptr];")
    e("    add.u64 %rd0, %rd0, %rd1;")
    e("    ld.global.f32 %f2, [%rd0];")
    e("    add.f32 %f1, %f1, %f2;")
    e("    add.u32 %r11, %r11, 1;")
    e("    bra G4POOLX;")
    e("G4POOLYN:")
    e("    add.u32 %r10, %r10, 1;")
    e("    bra G4POOLY;")
    e("G4POOLD:")
    e("    mul.f32 %f1, %f1, %f0;")
    e("    cvt.u64.u32 %rd2, %r1;")
    e("    shl.b64 %rd2, %rd2, 2;")
    e("    ld.param.u64 %rd3, [o_ptr];")
    e("    add.u64 %rd2, %rd2, %rd3;")
    e("    st.global.f32 [%rd2], %f1;")
    e("    ret;")
    e("}")
    e("")


g4_pool()


def g4_softmax():
    """In-place softmax over cols elements of each row with a row stride."""
    e(".visible .entry g4_softmax(")
    e("    .param .u64 p_ptr,")
    e("    .param .u32 rows,")
    e("    .param .u32 cols,")
    e("    .param .u32 stride")
    e(")")
    e("{")
    hdr_regs(ints=32, i64=12, f32=8, preds=4)
    e("    .shared .align 4 .f32 sm[256];")
    e("    ld.param.u32 %r0, [rows];")
    e("    mov.u32 %r1, %ctaid.x;")
    e("    setp.ge.u32 %p0, %r1, %r0;")
    e("    @%p0 ret;")
    e("    ld.param.u32 %r2, [cols];")
    e("    ld.param.u32 %r12, [stride];")
    e("    ld.param.u64 %rd0, [p_ptr];")
    e("    mul.lo.u32 %r3, %r1, %r12;")
    e("    cvt.u64.u32 %rd2, %r3;")
    e("    mov.u32 %r4, %tid.x;")
    e("    mov.f32 %f0, 0fFF800000;")
    e("    mov.u32 %r5, %r4;")
    e("G4SMXLOOP:")
    e("    setp.ge.u32 %p1, %r5, %r2;")
    e("    @%p1 bra G4SMXDONE;")
    e("    cvt.u64.u32 %rd3, %r5;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e("    ld.global.f32 %f1, [%rd3];")
    e("    max.f32 %f0, %f0, %f1;")
    e("    add.u32 %r5, %r5, 256;")
    e("    bra G4SMXLOOP;")
    e("G4SMXDONE:")
    e("    shl.b32 %r6, %r4, 2;")
    e("    mov.u32 %r7, sm;")
    e("    add.u32 %r8, %r7, %r6;")
    e("    st.shared.f32 [%r8], %f0;")
    e("    bar.sync 0;")
    stride = 128
    while stride >= 1:
        e(f"    setp.lt.u32 %p2, %r4, {stride};")
        e(f"    @!%p2 bra G4SMXS{stride};")
        e(f"    shl.b32 %r9, {stride}, 2;")
        e("    add.u32 %r9, %r9, %r6;")
        e("    mov.u32 %r7, sm;")
        e("    add.u32 %r8, %r7, %r6;")
        e("    add.u32 %r10, %r7, %r9;")
        e("    ld.shared.f32 %f1, [%r8];")
        e("    ld.shared.f32 %f2, [%r10];")
        e("    max.f32 %f1, %f1, %f2;")
        e("    st.shared.f32 [%r8], %f1;")
        e(f"G4SMXS{stride}:")
        e("    bar.sync 0;")
        stride //= 2
    e("    mov.u32 %r7, sm;")
    e("    ld.shared.f32 %f3, [%r7];")
    e("    mov.f32 %f4, 0f00000000;")
    e("    mov.u32 %r5, %r4;")
    e("G4SMSLOOP:")
    e("    setp.ge.u32 %p1, %r5, %r2;")
    e("    @%p1 bra G4SMSDONE;")
    e("    cvt.u64.u32 %rd3, %r5;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    shl.b64 %rd3, %rd3, 2;")
    e("    add.u64 %rd3, %rd3, %rd0;")
    e("    ld.global.f32 %f1, [%rd3];")
    e("    sub.f32 %f1, %f1, %f3;")
    e("    mul.f32 %f1, %f1, 0f3FB8AA3B;")
    e("    ex2.approx.f32 %f1, %f1;")
    e("    add.f32 %f4, %f4, %f1;")
    e("    add.u32 %r5, %r5, 256;")
    e("    bra G4SMSLOOP;")
    e("G4SMSDONE:")
    e("    mov.u32 %r7, sm;")
    e("    add.u32 %r8, %r7, %r6;")
    e("    st.shared.f32 [%r8], %f4;")
    e("    bar.sync 0;")
    stride = 128
    while stride >= 1:
        e(f"    setp.lt.u32 %p2, %r4, {stride};")
        e(f"    @!%p2 bra G4SMSS{stride};")
        e(f"    shl.b32 %r9, {stride}, 2;")
        e("    add.u32 %r9, %r9, %r6;")
        e("    mov.u32 %r7, sm;")
        e("    add.u32 %r8, %r7, %r6;")
        e("    add.u32 %r10, %r7, %r9;")
        e("    ld.shared.f32 %f1, [%r8];")
        e("    ld.shared.f32 %f2, [%r10];")
        e("    add.f32 %f1, %f1, %f2;")
        e("    st.shared.f32 [%r8], %f1;")
        e(f"G4SMSS{stride}:")
        e("    bar.sync 0;")
        stride //= 2
    e("    mov.u32 %r7, sm;")
    e("    ld.shared.f32 %f5, [%r7];")
    e("    mov.u32 %r5, %r4;")
    e("G4SMWLOOP:")
    e("    setp.ge.u32 %p1, %r5, %r2;")
    e("    @%p1 bra G4SMWDONE;")
    e("    cvt.u64.u32 %rd3, %r5;")
    e("    add.u64 %rd3, %rd3, %rd2;")
    e("    shl.b64 %rd4, %rd3, 2;")
    e("    add.u64 %rd4, %rd4, %rd0;")
    e("    ld.global.f32 %f1, [%rd4];")
    e("    sub.f32 %f1, %f1, %f3;")
    e("    mul.f32 %f1, %f1, 0f3FB8AA3B;")
    e("    ex2.approx.f32 %f1, %f1;")
    e("    div.rn.f32 %f1, %f1, %f5;")
    e("    st.global.f32 [%rd4], %f1;")
    e("    add.u32 %r5, %r5, 256;")
    e("    bra G4SMWLOOP;")
    e("G4SMWDONE:")
    e("    ret;")
    e("}")
    e("")


g4_softmax()


open(OUT, "w").write("\n".join(L) + "\n")
print(f"onnx.ptx: sm={SM} entries=mm_i8(4), mm_i8v(2), mm_i8bz(1), mm_i8fs(3), mm_i8fs82, mm_i8fs161, rowsum, colsum, mm_f32, ew(4), where, reduce, scopy(4), unary(10), cast(12), gather, "
      f"dynquant(3), transpose(4), conv1d, convt1d, softmax(2), layernorm, "
      f"mm_f32_nt, mm_f32_nn, vision_gelu, vision_bias, vision_add, "
      f"vision_qkv_rope, g4_rmsnorm, g4_clamp, g4_pos_add, g4_geglu, "
      f"g4_rope2d, g4_pool, g4_softmax")
